"""Run matched Flink CPU-affinity and window-aggregation experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import statistics
from datetime import datetime, timezone
from pathlib import Path


LOCAL_ROOT = Path(os.environ.get("TAXI_WORKSPACE", Path(__file__).resolve().parents[1])).expanduser().resolve()
CONTAINER_PREFIX = os.environ.get("TAXI_CONTAINER_PREFIX", "taxi-bench")
FLINK_USER = os.environ.get("TAXI_FLINK_USER", "9999:9999")
CONTAINERS = {policy: f"{CONTAINER_PREFIX}-{policy}" for policy in ("free", "pinned")}
MODES = ("buffered", "incremental")
JOB_JAR = "/opt/flink/workspace/experiment/build/taxi-window-job.jar"
CONTAINER_ROOT = Path("/opt/flink/workspace")
JOB_RUNTIME = re.compile(r"Job Runtime:\s*(\d+)\s*ms")


def run(command: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for key, totals in sorted(read_csv_map(path).items()):
        digest.update(f"{key[0]},{key[1]},{totals[0]},{totals[1]}\n".encode("ascii"))
    return digest.hexdigest()


def read_csv_map(path: Path) -> dict[tuple[int, int], tuple[int, int]]:
    values: dict[tuple[int, int], tuple[int, int]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if len(row) != 4:
                raise ValueError(f"Expected four CSV columns in {path}, received {row!r}")
            key = (int(row[0]), int(row[1]))
            if key in values:
                raise ValueError(f"Duplicate window/zone key {key} in {path}")
            values[key] = (int(row[2]), int(row[3]))
    return values


def validate(actual_path: Path, expected_path: Path) -> dict[str, int | bool]:
    actual = read_csv_map(actual_path)
    expected = read_csv_map(expected_path)
    if actual != expected:
        missing = expected.keys() - actual.keys()
        extra = actual.keys() - expected.keys()
        different = [key for key in expected.keys() & actual.keys() if expected[key] != actual[key]]
        raise ValueError(
            "Output differs from the independent DuckDB result. "
            f"Missing={len(missing)}, extra={len(extra)}, different={len(different)}."
        )
    return {"valid": True, "output_groups": len(actual)}


def container_stats(name: str) -> tuple[int, int, int]:
    completed = run(["docker", "exec", name, "cat", "/sys/fs/cgroup/cpu.stat"])
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip())
    values = dict(line.split() for line in completed.stdout.splitlines())
    return (
        int(values["usage_usec"]),
        int(values.get("nr_throttled", 0)),
        int(values.get("throttled_usec", 0)),
    )


def gc_log_lines(container: str) -> list[str]:
    completed = run(["docker", "logs", container])
    if completed.returncode:
        raise RuntimeError(f"Could not read {container} logs: {completed.stderr.strip()}")
    return [line for line in completed.stdout.splitlines() if "[info][gc]" in line]


def prepare_container(selected: str) -> str:
    for label, name in CONTAINERS.items():
        status = run(["docker", "inspect", "--format", "{{.State.Status}}", name])
        if status.returncode:
            raise RuntimeError(f"Could not inspect {name}: {status.stderr.strip()}")
        state = status.stdout.strip()
        paused = run(["docker", "inspect", "--format", "{{.State.Paused}}", name])
        is_paused = paused.stdout.strip() == "true"

        if label == selected and is_paused:
            completed = run(["docker", "unpause", name])
            if completed.returncode:
                raise RuntimeError(f"Could not unpause {name}: {completed.stderr.strip()}")
        elif label == selected and state != "running":
            completed = run(["docker", "start", name])
            if completed.returncode:
                raise RuntimeError(f"Could not start {name}: {completed.stderr.strip()}")
        elif label != selected and state == "running" and not is_paused:
            completed = run(["docker", "pause", name])
            if completed.returncode:
                raise RuntimeError(f"Could not pause {name}: {completed.stderr.strip()}")

    for _ in range(30):
        ready = run(
            ["docker", "exec", "--user", FLINK_USER, CONTAINERS[selected],
             "/opt/flink/bin/flink", "list", "--running"],
            timeout=20,
        )
        if ready.returncode == 0:
            return CONTAINERS[selected]
        time.sleep(2)
    raise TimeoutError(f"Flink in {CONTAINERS[selected]} did not become ready")


def execute_trial(
    container: str,
    cpu_policy: str,
    mode: str,
    dataset: str,
    data_name: str,
    expected_name: str,
    run_id: str,
    base: Path,
    repeat: int,
    warmup: bool,
) -> dict[str, object]:
    input_path = base / "experiment" / "data" / data_name
    expected_path = base / "experiment" / "data" / expected_name
    output_dir = base / "results" / "taxi-window" / "trial-outputs"
    log_dir = base / "results" / "taxi-window" / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.chmod(0o777)
    log_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{run_id}.csv"
    log_path = log_dir / f"{run_id}.log"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")

    check = run(["docker", "exec", container, "test", "-r", str(CONTAINER_ROOT / input_path.relative_to(LOCAL_ROOT))])
    if check.returncode:
        raise FileNotFoundError(f"Container cannot read {input_path}")
    warm = run(["docker", "exec", container, "cat", str(CONTAINER_ROOT / input_path.relative_to(LOCAL_ROOT))], timeout=180)
    if warm.returncode:
        raise RuntimeError(f"Input-cache warmup failed: {warm.stderr.strip()}")

    before = container_stats(container)
    gc_before = gc_log_lines(container)
    command = [
        "docker", "exec", "--user", FLINK_USER, container,
        "/opt/flink/bin/flink", "run", "-c", "TaxiWindowJob", JOB_JAR,
        "--mode", mode,
        "--input", str(CONTAINER_ROOT / input_path.relative_to(LOCAL_ROOT)),
        "--output", str(CONTAINER_ROOT / output_path.relative_to(LOCAL_ROOT)),
        "--parallelism", "2",
    ]
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    completed = run(command, timeout=900)
    wall_ms = round((time.perf_counter() - started) * 1000)
    after = container_stats(container)
    gc_after = gc_log_lines(container)
    trial_gc = gc_after[len(gc_before):]
    gc_pause_durations = [
        float(match.group(1)) for line in trial_gc if "Pause" in line
        if (match := re.search(r"([0-9]+(?:\.[0-9]+)?)ms$", line))
    ]
    combined = completed.stdout + completed.stderr
    log_path.write_text(combined, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"Flink job failed. Inspect {log_path}.\n{combined[-5000:]}")
    runtime_match = JOB_RUNTIME.search(combined)
    if not runtime_match:
        raise RuntimeError(f"Flink job runtime was not reported. Inspect {log_path}.")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Flink job produced no output. Inspect {log_path}.")

    check_result = validate(output_path, expected_path)
    metadata = json.loads((base / "experiment" / "data" / "metadata.json").read_text(encoding="utf-8"))
    input_rows = metadata["outputs"][data_name]["rows"]
    usage_delta, throttle_delta, throttled_usec_delta = (
        after[index] - before[index] for index in range(3)
    )
    result = {
        "run_id": run_id,
        "started_utc": started_utc,
        "dataset": dataset,
        "cpu_policy": cpu_policy,
        "mode": mode,
        "repeat": repeat,
        "warmup": warmup,
        "input_rows": input_rows,
        "input_bytes": input_path.stat().st_size,
        "flink_job_runtime_ms": int(runtime_match.group(1)),
        "cli_wall_ms": wall_ms,
        "throughput_rows_per_second": round(input_rows * 1000 / int(runtime_match.group(1)), 2),
        "cpu_usage_ms": round(usage_delta / 1000, 2),
        "cpu_throttled_periods": throttle_delta,
        "cpu_throttled_ms": round(throttled_usec_delta / 1000, 2),
        "tm_gc_log_events": len(trial_gc),
        "tm_gc_pause_count": len(gc_pause_durations),
        "tm_gc_pause_ms": round(sum(gc_pause_durations), 3),
        "output_groups": check_result["output_groups"],
        "output_bytes": output_path.stat().st_size,
        "output_sha256": sha256(output_path),
        "output_canonical_sha256": canonical_sha256(output_path),
        "output_valid": check_result["valid"],
        "log_path": str(log_path.relative_to(base)),
        "output_path": str(output_path.relative_to(base)),
    }
    return result


def save_results(path: Path, rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_summary(path: Path, rows: list[dict[str, object]]) -> None:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        if not row["warmup"]:
            groups.setdefault((str(row["cpu_policy"]), str(row["mode"])), []).append(row)
    summary = []
    for (cpu_policy, mode), trials in sorted(groups.items()):
        timings = [int(row["flink_job_runtime_ms"]) for row in trials]
        throughput = [float(row["throughput_rows_per_second"]) for row in trials]
        summary.append({
            "cpu_policy": cpu_policy,
            "mode": mode,
            "repeats": len(trials),
            "all_outputs_valid": all(row["output_valid"] for row in trials),
            "job_runtime_median_ms": statistics.median(timings),
            "job_runtime_min_ms": min(timings),
            "job_runtime_max_ms": max(timings),
            "throughput_median_rows_per_second": round(statistics.median(throughput), 2),
            "tm_gc_pause_count_total": sum(int(row["tm_gc_pause_count"]) for row in trials),
            "tm_gc_pause_ms_total": round(sum(float(row["tm_gc_pause_ms"]) for row in trials), 3),
            "cpu_throttled_ms_total": round(sum(float(row["cpu_throttled_ms"]) for row in trials), 2),
        })
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("pilot", "full"), default="full")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("--repeats must be positive and --warmups must be non-negative")

    base = LOCAL_ROOT
    data_name = "pilot.csv" if args.dataset == "pilot" else "full.csv"
    expected_name = "pilot-expected.csv" if args.dataset == "pilot" else "full-expected.csv"
    results_dir = base / "results" / "taxi-window"
    results_dir.mkdir(parents=True, exist_ok=True)
    series = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_path = results_dir / f"full-{series}-results.csv" if args.dataset == "full" else results_dir / f"pilot-{series}-results.csv"
    summary_path = results_dir / f"{args.dataset}-{series}-summary.json"
    rows: list[dict[str, object]] = []
    randomizer = random.Random(args.seed)
    treatments = [(cpu_policy, mode) for cpu_policy in CONTAINERS for mode in MODES]

    try:
        for warmup_index in range(args.warmups):
            randomizer.shuffle(treatments)
            for cpu_policy, mode in treatments:
                container = prepare_container(cpu_policy)
                run_id = f"{args.dataset}-{series}-warmup-{warmup_index + 1}-{cpu_policy}-{mode}"
                result = execute_trial(
                    container, cpu_policy, mode, args.dataset, data_name, expected_name,
                    run_id, base, warmup_index + 1, True,
                )
                rows.append(result)
                save_results(results_path, rows)
                save_summary(summary_path, rows)
                print(json.dumps(result, ensure_ascii=False), flush=True)

        for repeat in range(1, args.repeats + 1):
            randomizer.shuffle(treatments)
            for cpu_policy, mode in treatments:
                container = prepare_container(cpu_policy)
                run_id = f"{args.dataset}-{series}-repeat-{repeat}-{cpu_policy}-{mode}"
                result = execute_trial(
                    container, cpu_policy, mode, args.dataset, data_name, expected_name,
                    run_id, base, repeat, False,
                )
                rows.append(result)
                save_results(results_path, rows)
                save_summary(summary_path, rows)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        for name in CONTAINERS.values():
            run(["docker", "stop", "--time", "10", name])


if __name__ == "__main__":
    main()
