"""Compare scalar and AVX2 CSV scanning at a fixed Docker CPU quota."""

from __future__ import annotations

import argparse
import json
import random
import signal
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from run_benchmark import (
    CONTAINER_PREFIX, FLINK_USER, JOB_RUNTIME, LOCAL_ROOT, container_stats, read_csv_map, run, save_results, sha256,
)
from run_scaling_benchmark import (
    PARALLELISM,
    canonical_digest,
    checked,
    in_container,
    interrupted,
    paired_comparison,
    prepare_shards,
)


CONTAINER = f"{CONTAINER_PREFIX}-simd"
FLINK = ["docker", "exec", "--user", FLINK_USER, CONTAINER, "/opt/flink/bin/flink"]
CPU_QUOTA = 4
SCANNERS = ("scalar", "avx2")
JOB_JAR = LOCAL_ROOT / "experiment" / "build" / "taxi-window-simd.jar"
GROUPS = dict[tuple[int, str], dict[int, dict[str, object]]]
OUTPUT = dict[tuple[int, int], tuple[int, int]]


def execute_trial(
    scanner: str,
    repeat: int,
    warmup: bool,
    run_dir: Path,
    input_path: Path,
    input_rows: int,
    expected: OUTPUT,
    expected_digest: str,
) -> dict[str, object]:
    jobs = checked([*FLINK, "list", "--running", "--scheduled"])
    if "No running jobs." not in jobs or "No scheduled jobs." not in jobs:
        raise RuntimeError(f"{CONTAINER} has a running or scheduled job:\n{jobs}")
    run_id = f"{'warmup' if warmup else 'repeat'}-{repeat:02d}-{scanner}"
    output = run_dir / "trial-outputs" / f"{run_id}.csv"
    log = run_dir / "logs" / f"{run_id}.log"
    command = [
        *FLINK, "run", "-c", "TaxiWindowJob", in_container(JOB_JAR),
        "--mode", "combined", "--input", in_container(input_path), "--output", in_container(output),
        "--parallelism", str(PARALLELISM), "--source-parallelism", str(PARALLELISM),
        "--bounded-replay", "true", "--csv-scanner", scanner,
    ]
    before = container_stats(CONTAINER)
    started_utc = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    try:
        completed = run(command, timeout=300)
    except subprocess.TimeoutExpired as error:
        log.write_bytes((error.stdout or b"") + (error.stderr or b""))
        raise RuntimeError(f"Flink CLI timed out. Inspect {log}.") from error
    wall_ms = (time.perf_counter() - start) * 1000
    after = container_stats(CONTAINER)
    cli_output = completed.stdout + completed.stderr
    log.write_text(cli_output, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"Flink job failed. Inspect {log}.\n{cli_output[-3000:]}")
    runtime = JOB_RUNTIME.search(cli_output)
    if not runtime or int(runtime.group(1)) <= 0:
        raise RuntimeError(f"Flink did not report a positive runtime. Inspect {log}.")
    runtime_ms = int(runtime.group(1))

    actual = read_csv_map(output)
    if actual != expected:
        missing = expected.keys() - actual.keys()
        extra = actual.keys() - expected.keys()
        different = sum(expected[key] != actual[key] for key in expected.keys() & actual.keys())
        raise RuntimeError(
            f"Output {output} differs from DuckDB. "
            f"Missing={len(missing)}, extra={len(extra)}, different={different}."
        )
    digest = canonical_digest(actual)
    if digest != expected_digest:
        raise RuntimeError(f"Canonical digest for {output} differs from DuckDB.")

    usage_usec, throttled_periods, throttled_usec = [
        end - begin for begin, end in zip(before, after)
    ]
    keep_output = not warmup and repeat == 1
    row = {
        "run_id": run_id,
        "started_utc": started_utc,
        "scanner": scanner,
        "repeat": repeat,
        "warmup": warmup,
        "flink_job_runtime_ms": runtime_ms,
        "cli_wall_ms": round(wall_ms, 3),
        "throughput_rows_per_second": round(input_rows * 1000 / runtime_ms, 2),
        "cpu_usage_ms": round(usage_usec / 1000, 3),
        "cpu_throttled_periods": throttled_periods,
        "cpu_throttled_ms": round(throttled_usec / 1000, 3),
        "output_groups": len(actual),
        "output_canonical_sha256": digest,
        "output_valid": True,
        "log_path": str(log.relative_to(LOCAL_ROOT)),
        "output_path": str(output.relative_to(LOCAL_ROOT)) if keep_output else "",
    }
    if not keep_output:
        output.unlink()
    return row


def save_summary(path: Path, rows: list[dict[str, object]], experiment: dict[str, object]) -> None:
    grouped: GROUPS = {}
    for row in rows:
        if not row["warmup"]:
            group = grouped.setdefault((CPU_QUOTA, str(row["scanner"])), {})
            group[int(row["repeat"])] = row
    configurations = []
    for (_, scanner), repeats in sorted(grouped.items()):
        trials = list(repeats.values())
        timings = [int(trial["flink_job_runtime_ms"]) for trial in trials]
        configurations.append({
            "scanner": scanner,
            "repeats": len(trials),
            "all_outputs_valid": all(trial["output_valid"] for trial in trials),
            "runtime_median_ms": statistics.median(timings),
            "runtime_min_ms": min(timings),
            "runtime_max_ms": max(timings),
            "cli_wall_median_ms": statistics.median(float(trial["cli_wall_ms"]) for trial in trials),
            "throughput_median_rows_per_second": statistics.median(
                float(trial["throughput_rows_per_second"]) for trial in trials
            ),
            "cpu_usage_median_ms": statistics.median(float(trial["cpu_usage_ms"]) for trial in trials),
            "cpu_throttled_periods_total": sum(int(trial["cpu_throttled_periods"]) for trial in trials),
        })
    comparison = paired_comparison("csv_scanner", (CPU_QUOTA, "scalar"), (CPU_QUOTA, "avx2"), grouped)
    if comparison:
        comparison["baseline"] = {"scanner": "scalar"}
        comparison["candidate"] = {"scanner": "avx2"}
    summary = {"experiment": experiment, "configurations": configurations, "paired_comparison": comparison}
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def benchmark(args: argparse.Namespace, results_root: Path) -> None:
    data = LOCAL_ROOT / "experiment" / "data"
    input_path = data / "full-shards"
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    source_info = metadata["outputs"]["full.csv"]
    input_rows = int(source_info["rows"])
    expected = read_csv_map(data / "full-expected.csv")
    expected_digest = canonical_digest(expected)
    if sum(count for count, _ in expected.values()) != input_rows:
        raise RuntimeError("Reference counts do not sum to the metadata input record count")
    # Reading and validating all shards primes the page cache for both variants.
    input_info = prepare_shards(input_path, data / "full.csv", input_rows, source_info["sha256"])
    inspect = json.loads(checked(["docker", "inspect", CONTAINER]))[0]
    if not inspect["State"]["Running"] or inspect["State"]["Paused"]:
        raise RuntimeError(f"{CONTAINER} must be running and unpaused.")
    if inspect["HostConfig"]["Memory"] != 4 * 1024**3:
        raise RuntimeError(f"{CONTAINER} must have a 4 GiB memory limit.")
    if inspect["HostConfig"]["NanoCpus"] != CPU_QUOTA * 1_000_000_000:
        raise RuntimeError(f"{CONTAINER} must have a {CPU_QUOTA} vCPU quota before starting.")
    quota, period = checked(["docker", "exec", CONTAINER, "cat", "/sys/fs/cgroup/cpu.max"]).split()
    if quota == "max" or int(quota) != int(period) * CPU_QUOTA:
        raise RuntimeError(f"Unexpected cgroup CPU quota {quota} {period}")

    series = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = results_root / f"{'smoke' if args.smoke else 'full'}-{series}"
    (run_dir / "logs").mkdir(parents=True)
    trial_dir = run_dir / "trial-outputs"
    trial_dir.mkdir()
    trial_dir.chmod(0o777)
    runtime_options = {
        "FLINK_ENV_JAVA_OPTS_JM", "FLINK_ENV_JAVA_OPTS_TM", "JDK_JAVA_OPTIONS", "JAVA_TOOL_OPTIONS",
    }
    experiment = {
        "series": series,
        "container": CONTAINER,
        "image": inspect["Image"],
        "jvm_environment": {
            key: value for entry in inspect["Config"]["Env"]
            for key, value in [entry.split("=", 1)] if key in runtime_options
        },
        "cpu_quota": CPU_QUOTA,
        "container_memory_bytes": inspect["HostConfig"]["Memory"],
        "job_jar_sha256": sha256(JOB_JAR),
        "source_parallelism": PARALLELISM,
        "aggregation_parallelism": PARALLELISM,
        "scanners": SCANNERS,
        "requested_warmups_per_scanner": args.warmups,
        "requested_repeats_per_scanner": args.repeats,
        "seed": args.seed,
        "input": input_info,
        "output_canonical_sha256": expected_digest,
    }
    rows = []
    randomizer = random.Random(args.seed)
    print(f"Results directory: {run_dir}", flush=True)
    for warmup, count in ((True, args.warmups), (False, args.repeats)):
        for repeat in range(1, count + 1):
            for scanner in randomizer.sample(SCANNERS, k=len(SCANNERS)):
                row = execute_trial(scanner, repeat, warmup, run_dir, input_path, input_rows, expected, expected_digest)
                rows.append(row)
                save_results(run_dir / "results.csv", rows)
                save_summary(run_dir / "summary.json", rows, experiment)
                print(json.dumps(row), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Default to one trial per scanner")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.smoke else 10
    if args.warmups is None:
        args.warmups = 0 if args.smoke else 2
    if args.repeats < 1 or args.warmups < 0:
        parser.error("--repeats must be positive and --warmups must be non-negative")

    import fcntl

    results_root = LOCAL_ROOT / "results"
    shared_lock = results_root / "taxi-scaling" / "benchmark.lock"
    shared_lock.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupted)
    with shared_lock.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A benchmark already holds {shared_lock}")
        benchmark(args, results_root / "taxi-simd")


if __name__ == "__main__":
    main()
