"""Profile CUDA phases and measure per-shard buffer allocation in full Flink jobs."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import random
import signal
import statistics
import time
from datetime import datetime, timezone

from run_benchmark import CONTAINER_PREFIX, CONTAINER_ROOT, FLINK_USER, LOCAL_ROOT, read_csv_map, run, save_results, sha256
from run_gpu_benchmark import bootstrap_median_ci
from run_scaling_benchmark import canonical_digest, checked, in_container, interrupted, prepare_shards


CONTAINER = f"{CONTAINER_PREFIX}-gpu-profile"
FLINK = ["docker", "exec", "--user", FLINK_USER, CONTAINER, "/opt/flink/bin/flink"]
PROFILE_PREFIX = "TAXI_GPU_PROFILE "
MODES = ("allocate", "reuse")
TIMES = (
    "h2d_ms", "clear_ms", "kernel_ms", "d2h_ms", "context_lease_ms", "setup_ms",
    "allocate_ms", "jni_input_copy_ms", "infer_windows_ms", "host_device_section_ms",
    "pack_ms", "free_ms", "native_ms",
)
PROFILE_COLUMNS = (
    "buffer_mode", "input_bytes", "device_result_bytes", "windows", "shard_groups",
    "allocated_input", "allocated_groups", *TIMES,
)


def profile_lines():
    logs = run(["docker", "logs", CONTAINER], timeout=30)
    if logs.returncode:
        raise RuntimeError(f"Unable to read TaskManager logs: {logs.stderr}")
    return [
        line.removeprefix(PROFILE_PREFIX)
        for line in (logs.stdout + "\n" + logs.stderr).splitlines()
        if line.startswith(PROFILE_PREFIX)
    ]


def match_shards(lines, job, mode, shard_names):
    seen = set()
    result = []
    for fields in csv.reader(lines):
        if len(fields) != len(PROFILE_COLUMNS) or fields[0] != mode:
            raise RuntimeError(f"Unexpected CUDA timing row: {fields}")
        values = dict(zip(PROFILE_COLUMNS, [fields[0], *map(int, fields[1:7]), *map(float, fields[7:])]))
        shard = shard_names.get(values["input_bytes"])
        if shard is None or shard in seen:
            raise RuntimeError(f"Unknown or repeated CUDA profile shard: {fields}")
        seen.add(shard)
        if mode == "allocate" and not (values["allocated_input"] and values["allocated_groups"]):
            raise RuntimeError(f"Per-call allocation was not applied: {fields}")
        result.append({"run_id": job["run_id"], "phase": job["phase"], "pair": job["pair"],
                       "shard": shard, **values})
    if seen != set(shard_names.values()):
        raise RuntimeError(f"Expected CUDA measurements for every shard, got {sorted(seen)}")
    return sorted(result, key=lambda row: row["shard"])


def summarize(jobs, shards, configuration):
    measured = [job for job in jobs if job["phase"] == "measured"]
    result = {"experiment": configuration, "configurations": [], "paired_comparisons": {}}
    for mode in MODES:
        job_rows = [job for job in measured if job["buffer_mode"] == mode]
        run_ids = {job["run_id"] for job in job_rows}
        shard_rows = [row for row in shards if row["run_id"] in run_ids]
        if job_rows:
            result["configurations"].append({
                "buffer_mode": mode, "jobs": len(job_rows), "shards": len(shard_rows),
                "shards_allocating_input": sum(row["allocated_input"] for row in shard_rows),
                "shards_allocating_groups": sum(row["allocated_groups"] for row in shard_rows),
                "job_median_ms": statistics.median(job["flink_job_runtime_ms"] for job in job_rows),
                "cli_median_ms": statistics.median(job["cli_wall_ms"] for job in job_rows),
                "shard_median_ms": {key: statistics.median(row[key] for row in shard_rows) for key in TIMES},
            })
    for metric in ("flink_job_runtime_ms", "cli_wall_ms"):
        by_mode = [{job["pair"]: job[metric] for job in measured if job["buffer_mode"] == mode} for mode in MODES]
        allocate, reuse = by_mode
        indices = sorted(allocate.keys() & reuse.keys())
        if indices:
            reductions = [100 * (allocate[index] - reuse[index]) / allocate[index] for index in indices]
            result["paired_comparisons"][metric] = {
                "pairs": len(indices), "reuse_faster": sum(item > 0 for item in reductions),
                "median_reduction_percent": statistics.median(reductions),
                "bootstrap_percentile_ci95": bootstrap_median_ci(reductions, configuration["seed"]),
            }
    return result


def profile(args):
    data = LOCAL_ROOT / "experiment" / "data"
    build = LOCAL_ROOT / "experiment" / "build"
    series = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = LOCAL_ROOT / "results" / "taxi-gpu-profile" / f"{'smoke' if args.smoke else 'full'}-{series}"
    out_dir = run_dir / "trial-outputs"
    out_dir.mkdir(parents=True)
    out_dir.chmod(0o777)
    (run_dir / "logs").mkdir()
    control = run_dir / "buffer-mode.txt"
    control.write_text("reuse\n", encoding="ascii")

    original = json.loads((data / "metadata.json").read_text(encoding="utf-8"))["outputs"]["full.csv"]
    input_path = data / "full-shards"
    input_info = prepare_shards(input_path, data / "full.csv", original["rows"], original["sha256"])
    shard_names = {shard["bytes"]: shard["name"] for shard in input_info["shards"]}
    if len(shard_names) != len(input_info["shards"]):
        raise RuntimeError("Profiling expects distinct byte sizes to identify shards")
    expected = read_csv_map(data / "full-expected.csv")
    expected_digest = canonical_digest(expected)
    image = checked(["docker", "image", "inspect", "--format", "{{.Id}}", args.image]).strip()
    library = build / "cuda-profile" / "libtaxi_gpu.so"
    jar = build / "taxi-window-gpu.jar"
    configuration = {
        "series": series, "image": image, "seed": args.seed, "input": input_info,
        "source_parallelism": 4, "aggregation_parallelism": 4,
        "cpu_quota": 4, "memory_bytes": 4 * 1024**3, "warmup_pairs": args.warmups,
        "measured_pairs": args.repeats, "output_groups": len(expected), "output_canonical_sha256": expected_digest,
        "native_library_sha256": sha256(library), "job_jar_sha256": sha256(jar),
        "device_stage_times": "On each shard's CUDA stream. Intervals can overlap across shards.",
        "host_native_ms": "JNI entry to output pack and optional free. Java's file read is outside this clock.",
    }

    checked([
        "docker", "run", "--detach", "--rm", "--pull", "never", "--name", CONTAINER, "--gpus", "all",
        "--cpus", "4", "--memory", "4g", "--memory-swap", "4g",
        "--mount", f"type=bind,source={LOCAL_ROOT},target={CONTAINER_ROOT}",
        "--mount", f"type=bind,source={build / 'taxi-gpu-bridge.jar'},target=/opt/flink/lib/taxi-gpu-bridge.jar,readonly",
        "--env", f"TAXI_GPU_LIBRARY={in_container(library)}",
        "--env", "TAXI_GPU_PROFILE=1", "--env", f"TAXI_GPU_PROFILE_MODE_FILE={in_container(control)}",
        "--env", "JDK_JAVA_OPTIONS=--add-modules=jdk.incubator.vector",
        "--env", "FLINK_ENV_JAVA_OPTS_JM=-XX:+UseG1GC -XX:ActiveProcessorCount=4",
        "--env", "FLINK_ENV_JAVA_OPTS_TM=-XX:+UseG1GC -XX:ActiveProcessorCount=4 -Xlog:gc",
        image,
    ])
    try:
        for _ in range(20):
            if run([*FLINK, "list", "--running"], timeout=15).returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Profiling TaskManager did not become ready")

        configuration["device"] = checked([
            "docker", "exec", CONTAINER, "nvidia-smi", "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]).strip()
        from run_gpu_benchmark import execute_trial

        print(f"Results directory: {run_dir}", flush=True)
        randomizer = random.Random(args.seed)
        jobs, shards, previous_lines = [], [], profile_lines()
        for phase, count in (("warmup", args.warmups), ("measured", args.repeats)):
            for pair in range(1, count + 1):
                for position, mode in enumerate(randomizer.sample(MODES, k=len(MODES)), start=1):
                    control.write_text(f"{mode}\n", encoding="ascii")
                    unique_trial = len(jobs) + 1
                    trial = execute_trial(CONTAINER, FLINK, jar, "gpu", phase, unique_trial, position,
                                          run_dir, input_path, original["rows"], expected, expected_digest)
                    job = {**trial, "pair": pair, "buffer_mode": mode}
                    current_lines = profile_lines()
                    if current_lines[:len(previous_lines)] != previous_lines:
                        raise RuntimeError("CUDA timing log changed while a job was running")
                    shard_rows = match_shards(current_lines[len(previous_lines):], job, mode, shard_names)
                    previous_lines = current_lines
                    jobs.append(job)
                    shards.extend(shard_rows)
                    save_results(run_dir / "jobs.csv", jobs)
                    save_results(run_dir / "shard-stages.csv", shards)
                    summary = summarize(jobs, shards, configuration)
                    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    print(f"{phase} pair {pair} {mode}: {job['flink_job_runtime_ms']} ms", flush=True)
    finally:
        run(["docker", "stop", "--timeout", "10", CONTAINER], timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--image", default=os.environ.get("TAXI_FLINK_IMAGE", "taxi-flink-repro:1.20.6"))
    args = parser.parse_args()
    args.warmups = args.warmups if args.warmups is not None else (0 if args.smoke else 3)
    args.repeats = args.repeats if args.repeats is not None else (1 if args.smoke else 12)
    if args.warmups < 0 or args.repeats < 1:
        parser.error("--warmups must be nonnegative and --repeats must be positive")
    signal.signal(signal.SIGTERM, interrupted)
    results_root = LOCAL_ROOT / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    with (results_root / "taxi-gpu-profile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile(args)


if __name__ == "__main__":
    main()
