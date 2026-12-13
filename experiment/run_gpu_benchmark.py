"""Benchmark CUDA or AVX-512 taxi aggregation at a fixed Docker CPU quota."""

from __future__ import annotations

import argparse
import json
import random
import signal
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from run_benchmark import (
    CONTAINER_PREFIX, FLINK_USER, JOB_RUNTIME, LOCAL_ROOT, container_stats, read_csv_map, run, save_results, sha256,
)
from run_scaling_benchmark import PARALLELISM, canonical_digest, checked, in_container, interrupted, prepare_shards


CPU_QUOTA = 4
MEMORY_BYTES = 4 * 1024**3
BOOTSTRAP_RESAMPLES = 12_000
TARGET_REDUCTION_PERCENT = 10.0
OUTPUT = dict[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class Comparison:
    container: str
    jar_name: str
    results_dir: str
    library_env: str
    scanners: tuple[str, str]


COMPARISONS = {
    "gpu": Comparison(
        f"{CONTAINER_PREFIX}-gpu", "taxi-window-gpu.jar", "taxi-gpu", "TAXI_GPU_LIBRARY", ("scalar", "gpu"),
    ),
    "avx512": Comparison(
        f"{CONTAINER_PREFIX}-avx512", "taxi-window-avx512.jar", "taxi-avx512", "TAXI_SIMD_LIBRARY", ("native-scalar", "avx512"),
    ),
}


def execute_trial(
    container: str,
    flink: list[str],
    job_jar: Path,
    scanner: str,
    phase: str,
    repeat: int,
    position_in_pair: int,
    run_dir: Path,
    input_path: Path,
    input_rows: int,
    expected: OUTPUT,
    expected_digest: str,
) -> dict[str, object]:
    jobs = checked([*flink, "list", "--running", "--scheduled"])
    if "No running jobs." not in jobs or "No scheduled jobs." not in jobs:
        raise RuntimeError(f"{container} has a running or scheduled job:\n{jobs}")
    run_id = f"{phase}-{repeat:02d}-{scanner}"
    output = run_dir / "trial-outputs" / f"{run_id}.csv"
    log = run_dir / "logs" / f"{run_id}.log"
    command = [
        *flink, "run", "-c", "TaxiWindowJob", in_container(job_jar),
        "--mode", "combined", "--input", in_container(input_path), "--output", in_container(output),
        "--parallelism", str(PARALLELISM), "--source-parallelism", str(PARALLELISM),
        "--bounded-replay", "true", "--csv-scanner", scanner,
    ]
    before = container_stats(container)
    started_utc = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    try:
        completed = run(command, timeout=300)
    except subprocess.TimeoutExpired as error:
        log.write_bytes((error.stdout or b"") + (error.stderr or b""))
        raise RuntimeError(f"Flink CLI timed out. Inspect {log}.") from error
    wall_ms = (time.perf_counter() - start) * 1000
    after = container_stats(container)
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
    keep_output = phase == "cold" or (phase == "measured" and repeat == 1)
    row = {
        "run_id": run_id,
        "phase": phase,
        "repeat": repeat,
        "position_in_pair": position_in_pair,
        "started_utc": started_utc,
        "scanner": scanner,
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


def bootstrap_median_ci(values: list[float], seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    randomizer = random.Random(seed)
    medians = [
        statistics.median(randomizer.choices(values, k=len(values)))
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    percentiles = statistics.quantiles(medians, n=40, method="inclusive")
    return [percentiles[0], percentiles[-1]]


def summarize_pairs(
    rows: list[dict[str, object]],
    metric: str,
    seed: int,
    scanners: tuple[str, str],
) -> dict[str, object] | None:
    grouped = {scanner: {} for scanner in scanners}
    for row in rows:
        scanner = str(row["scanner"])
        if scanner in grouped:
            grouped[scanner][int(row["repeat"])] = float(row[metric])
    baseline, candidate = [grouped[scanner] for scanner in scanners]
    repeats = sorted(baseline.keys() & candidate.keys())
    if not repeats:
        return None
    reductions = [100 * (baseline[i] - candidate[i]) / baseline[i] for i in repeats]
    interval = bootstrap_median_ci(reductions, seed)
    median = statistics.median(reductions)
    return {
        "paired_repeats": len(repeats),
        f"{scanners[1]}_faster_repeats": sum(reduction > 0 for reduction in reductions),
        "median_reduction_ms": statistics.median(baseline[i] - candidate[i] for i in repeats),
        "median_reduction_percent": round(median, 3),
        "median_reduction_percent_ci95": [round(bound, 3) for bound in interval] if interval else None,
        "median_speedup_ratio": round(statistics.median(baseline[i] / candidate[i] for i in repeats), 4),
        "meets_target": bool(interval and interval[0] > 0 and median >= TARGET_REDUCTION_PERCENT),
    }


def save_summary(
    path: Path,
    rows: list[dict[str, object]],
    experiment: dict[str, object],
    comparison: Comparison,
    scanners: tuple[str, ...],
) -> None:
    measured = [row for row in rows if row["phase"] == "measured"]
    statistics_seed = int(experiment["seed"])
    configurations = []
    for scanner in scanners:
        trials = [row for row in measured if row["scanner"] == scanner]
        if not trials:
            continue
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
    metrics = ("flink_job_runtime_ms", "cli_wall_ms")
    summary = {
        "experiment": experiment,
        "cold_jobs": [row for row in rows if row["phase"] == "cold"],
        "configurations": configurations,
        "paired_comparisons": {
            metric: summarize_pairs(measured, metric, statistics_seed, comparison.scanners)
            for metric in metrics
        },
    }
    if "scalar" in scanners and "scalar" not in comparison.scanners:
        summary["java_reference_comparisons"] = {
            scanner: {
                metric: summarize_pairs(measured, metric, statistics_seed, ("scalar", scanner))
                for metric in metrics
            }
            for scanner in comparison.scanners
        }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def benchmark(args: argparse.Namespace, results_root: Path, comparison: Comparison) -> None:
    container = comparison.container
    flink = ["docker", "exec", "--user", FLINK_USER, container, "/opt/flink/bin/flink"]
    job_jar = LOCAL_ROOT / "experiment" / "build" / comparison.jar_name
    scanners = (*comparison.scanners, "scalar") if args.include_java_reference else comparison.scanners
    data = LOCAL_ROOT / "experiment" / "data"
    input_path = data / "full-shards"
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    source_info = metadata["outputs"]["full.csv"]
    input_rows = int(source_info["rows"])
    expected = read_csv_map(data / "full-expected.csv")
    expected_digest = canonical_digest(expected)
    if sum(count for count, _ in expected.values()) != input_rows:
        raise RuntimeError("Reference counts do not sum to the metadata input record count")
    # Validation reads each shard once and primes the same page cache for both variants.
    input_info = prepare_shards(input_path, data / "full.csv", input_rows, source_info["sha256"])
    inspect = json.loads(checked(["docker", "inspect", container]))[0]
    state = inspect["State"]
    if not state["Running"] or state["Paused"]:
        raise RuntimeError(f"{container} must be running and unpaused.")
    if inspect["HostConfig"]["Memory"] != MEMORY_BYTES:
        raise RuntimeError(f"{container} must have a 4 GiB memory limit.")
    if inspect["HostConfig"]["NanoCpus"] != CPU_QUOTA * 1_000_000_000:
        raise RuntimeError(f"{container} must have a {CPU_QUOTA} vCPU quota before starting.")
    quota, period = checked(["docker", "exec", container, "cat", "/sys/fs/cgroup/cpu.max"]).split()
    if quota == "max" or int(quota) != int(period) * CPU_QUOTA:
        raise RuntimeError(f"Unexpected cgroup CPU quota {quota} {period}")
    env = dict(entry.split("=", 1) for entry in inspect["Config"]["Env"])
    library = env.get(comparison.library_env, "")
    if not PurePosixPath(library).is_absolute():
        raise RuntimeError(f"{comparison.library_env} must name an absolute path inside the container")
    library_sha256 = checked(["docker", "exec", container, "sha256sum", "--", library]).split()[0]

    series = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = results_root / comparison.results_dir / f"{'smoke' if args.smoke else 'full'}-{series}"
    (run_dir / "logs").mkdir(parents=True)
    trial_dir = run_dir / "trial-outputs"
    trial_dir.mkdir()
    trial_dir.chmod(0o777)
    runtime_options = (
        "FLINK_ENV_JAVA_OPTS_JM", "FLINK_ENV_JAVA_OPTS_TM", "JDK_JAVA_OPTIONS", "JAVA_TOOL_OPTIONS",
    )
    experiment = {
        "series": series,
        "container": container,
        "container_id": inspect["Id"],
        "container_started_utc": state["StartedAt"],
        "image": inspect["Image"],
        "jvm_environment": {key: env[key] for key in runtime_options if key in env},
        "cpu_quota": CPU_QUOTA,
        "container_memory_bytes": MEMORY_BYTES,
        "native_library_path": library,
        "native_library_sha256": library_sha256,
        "job_jar_sha256": sha256(job_jar),
        "source_parallelism": PARALLELISM,
        "aggregation_parallelism": PARALLELISM,
        "scanners": scanners,
        "requested_warmups_per_scanner": args.warmups,
        "requested_repeats_per_scanner": args.repeats,
        "seed": args.seed,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "target_reduction_percent": TARGET_REDUCTION_PERCENT,
        "input": input_info,
        "output_canonical_sha256": expected_digest,
        "complete": False,
    }
    if args.comparison == "avx512":
        experiment["primary_scanners"] = comparison.scanners
        cpu_info = checked(["docker", "exec", container, "cat", "/proc/cpuinfo"])
        fields = {}
        for line in cpu_info.split("\n\n", 1)[0].splitlines():
            name, _, value = line.partition(":")
            fields[name.strip()] = value.strip()
        experiment["cpu_model"] = fields.get("model name")
        experiment["cpu_avx512_flags"] = sorted(flag for flag in fields.get("flags", "").split() if flag.startswith("avx512"))
        if not {"avx512f", "avx512bw"}.issubset(experiment["cpu_avx512_flags"]):
            raise RuntimeError(f"{container} must expose avx512f and avx512bw")
    rows = []
    randomizer = random.Random(args.seed)
    print(f"Results directory: {run_dir}", flush=True)
    phases = (("cold", 1), ("warmup", args.warmups), ("measured", args.repeats))
    for phase, count in phases:
        for repeat in range(1, count + 1):
            for position, scanner in enumerate(randomizer.sample(scanners, k=len(scanners)), start=1):
                row = execute_trial(
                    container, flink, job_jar, scanner, phase, repeat, position,
                    run_dir, input_path, input_rows, expected, expected_digest,
                )
                rows.append(row)
                save_results(run_dir / "results.csv", rows)
                print(json.dumps(row), flush=True)
            save_summary(run_dir / "summary.json", rows, experiment, comparison, scanners)
    experiment["complete"] = True
    if args.comparison == "gpu":
        gpu_info = run([
            "docker", "exec", container, "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
        ], timeout=15)
        if gpu_info.returncode == 0:
            experiment["nvidia_smi"] = gpu_info.stdout.strip().splitlines()
    save_summary(run_dir / "summary.json", rows, experiment, comparison, scanners)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", choices=COMPARISONS, default="gpu")
    parser.add_argument("--include-java-reference", action="store_true",
                        help="Include Java scalar measurements in the AVX-512 experiment")
    parser.add_argument("--smoke", action="store_true", help="Run one cold round and one measured round by default")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.include_java_reference and args.comparison != "avx512":
        parser.error("--include-java-reference requires --comparison avx512")
    if args.repeats is None:
        args.repeats = 1 if args.smoke else 20
    if args.warmups is None:
        args.warmups = 0 if args.smoke else 5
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
        benchmark(args, results_root, COMPARISONS[args.comparison])


if __name__ == "__main__":
    main()
