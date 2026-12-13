"""Measure Flink vertices and CLI phases on the full, verified taxi replay."""

import argparse
import json
import random
import re
import statistics
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from run_benchmark import CONTAINER_PREFIX, CONTAINER_ROOT, FLINK_USER, JOB_RUNTIME, LOCAL_ROOT, read_csv_map
from run_scaling_benchmark import canonical_digest, checked, prepare_shards


VARIANTS = {
    "buffered": ("buffered", "legacy"), "incremental": ("incremental", "legacy"),
    "combined": ("combined", "legacy"), "java-scalar": ("combined", "scalar"),
    "java-avx2": ("combined", "avx2"),
    "native-scalar": ("combined", "native-scalar"), "avx512": ("combined", "avx512"),
}
JOB_ID = re.compile(r"JobID\s+([0-9a-f]{32})", re.IGNORECASE)


def get_json(rest, path):
    with urlopen(f"{rest}/{path.lstrip('/')}", timeout=10) as response:
        return json.load(response)


def compact_vertex(vertex):
    metrics = vertex["metrics"]
    fields = ("read-records", "write-records", "read-bytes", "write-bytes", "accumulated-busy-time",
              "accumulated-backpressured-time", "accumulated-idle-time")
    return {"name": vertex["name"], "status": vertex["status"], "start_ms": vertex["start-time"],
            "end_ms": vertex["end-time"], "duration_ms": vertex["duration"],
            **{field: metrics[field] for field in fields if field in metrics},
            **{f"{field}-complete": metrics[f"{field}-complete"] for field in fields
               if f"{field}-complete" in metrics}}


def execute(args, variant, round_number, warmup, input_path, output_path, expected):
    mode, scanner = VARIANTS[variant]
    docker = ["docker", "exec", "--user", FLINK_USER, args.container, "/opt/flink/bin/flink"]
    cmd = [*docker, "run", "-c", "TaxiWindowJob", str(CONTAINER_ROOT / args.jar),
           "--mode", mode, "--csv-scanner", scanner, "--bounded-replay", "true",
           "--source-parallelism", "4", "--parallelism", "4",
           "--input", str(CONTAINER_ROOT / input_path.relative_to(args.workspace)),
           "--output", str(CONTAINER_ROOT / output_path.relative_to(args.workspace))]
    start_epoch = time.time_ns() / 1e6
    begin = time.perf_counter_ns()
    stdout = checked(cmd, timeout=300)
    cli_ms = (time.perf_counter_ns() - begin) / 1e6
    end_epoch = time.time_ns() / 1e6
    job = JOB_ID.search(stdout)
    runtime = JOB_RUNTIME.search(stdout)
    if job is None or runtime is None:
        raise RuntimeError(f"Expected JobID and Job Runtime in CLI output: {stdout}")
    if read_csv_map(output_path) != expected:
        raise ValueError(f"Incorrect DuckDB comparison for {variant}, round {round_number}")
    output_path.unlink()
    details = get_json(args.rest, f"jobs/{job[1]}")
    if details["state"] != "FINISHED" or details["duration"] != int(runtime[1]):
        raise ValueError(f"Job overview duration mismatch for {job[1]}")
    before_job = details["start-time"] - start_epoch
    after_job = end_epoch - details["end-time"]
    if min(before_job, after_job) < 0 or abs(before_job + details["duration"] + after_job - cli_ms) > 5:
        raise ValueError(f"CLI and JobManager timestamps do not reconcile for {job[1]}")
    vertices = [compact_vertex(v) for v in details["vertices"]]
    source, window, sink = vertices
    if not (source["name"].startswith("Source:") and window["name"] == "Window aggregation"
            and sink["name"].startswith("Sink:")):
        raise ValueError(f"Unexpected plan for {job[1]}")
    if not all(vertex.get(f"{field}-complete") for vertex in vertices
               for field in ("read-records", "write-records", "read-bytes", "write-bytes")):
        raise ValueError(f"Incomplete I/O metrics for {job[1]}")
    result = {"mode": variant, "round": round_number, "warmup": warmup, "job_id": job[1],
              "cli_ms": round(cli_ms, 3), "job_ms": details["duration"],
              "before_job_ms": round(before_job, 3), "after_job_ms": round(after_job, 3),
              "source_finish_from_job_start_ms": source["end_ms"] - details["start-time"],
              "job_finish_after_source_ms": details["end-time"] - source["end_ms"],
              "vertices": vertices}
    print(variant, round_number, "warmup" if warmup else "measured", result["job_ms"], flush=True)
    return result


def summarize(trials):
    summary = {}
    for mode in VARIANTS:
        runs = [r for r in trials if r["mode"] == mode and not r["warmup"]]
        if not runs:
            continue
        stats = {key: statistics.median(r[key] for r in runs)
                 for key in ("job_ms", "cli_ms", "before_job_ms", "after_job_ms",
                             "source_finish_from_job_start_ms", "job_finish_after_source_ms")}
        stats["vertices"] = {}
        for vertex in (v["name"] for v in runs[0]["vertices"]):
            samples = [v for trial in runs for v in trial["vertices"] if v["name"] == vertex]
            if len(samples) != len(runs):
                raise ValueError(f"Inconsistent vertex plan for {mode}: {vertex}")
            fields = ("read-records", "write-records", "read-bytes", "write-bytes", "duration_ms",
                      "accumulated-busy-time", "accumulated-backpressured-time")
            stats["vertices"][vertex] = {key: statistics.median(s[key] for s in samples)
                                         for key in fields if all(isinstance(s.get(key), (int, float)) for s in samples)}
        summary[mode] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=LOCAL_ROOT)
    parser.add_argument("--jar", type=Path, default=Path("experiment/build/taxi-window-avx512.jar"))
    parser.add_argument("--container", default=f"{CONTAINER_PREFIX}-stage-profile")
    parser.add_argument("--rest", default="http://127.0.0.1:18081")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", choices=tuple(VARIANTS), nargs="+", default=list(VARIANTS))
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("Require nonnegative warmups and positive repeats")
    args.workspace = args.workspace.resolve()
    overview = get_json(args.rest, "overview")
    data = args.workspace / "experiment" / "data"
    input_path = data / "full-shards"
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    input_file = metadata["outputs"]["full.csv"]
    input_info = prepare_shards(input_path, data / "full.csv", input_file["rows"], input_file["sha256"])
    expected = read_csv_map(data / "full-expected.csv")
    rng = random.Random(args.seed)
    results = []
    with tempfile.TemporaryDirectory(prefix="stage-profile-", dir=args.workspace) as scratch:
        Path(scratch).chmod(0o777)
        target = Path(scratch) / "trial.csv"
        for warmup, repeats in ((True, args.warmups), (False, args.repeats)):
            for number in range(1, repeats + 1):
                order = rng.sample(args.modes, len(args.modes))
                for variant in order:
                    results.append(execute(args, variant, number, warmup, input_path, target, expected))

    artifact = {"seed": args.seed, "overview": overview, "jar": str(args.jar), "input": input_info,
                "warmups_per_mode": args.warmups, "repeats_per_mode": args.repeats,
                "output_groups": len(expected), "output_sha256": canonical_digest(expected),
                "summary": summarize(results), "trials": results}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
