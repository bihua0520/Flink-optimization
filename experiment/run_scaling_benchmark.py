"""Benchmark taxi-window aggregation and CPU quotas in a dedicated Flink container."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import signal
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from run_benchmark import (
    CONTAINER_PREFIX,
    CONTAINER_ROOT,
    FLINK_USER,
    JOB_RUNTIME,
    LOCAL_ROOT,
    container_stats,
    read_csv_map,
    run,
    save_results,
    sha256,
)


CONTAINER = f"{CONTAINER_PREFIX}-scaling"
MODES = ("buffered", "incremental", "combined")
CPU_QUOTAS = (1, 2, 4)
PARALLELISM = 4
JOB_JAR = LOCAL_ROOT / "experiment" / "build" / "taxi-window-scaling.jar"
FLINK = ["docker", "exec", "--user", FLINK_USER, CONTAINER, "/opt/flink/bin/flink"]
DEFAULT_CONFIGS = [(cpu, mode) for cpu in (2, 4) for mode in MODES]


def checked(command: list[str], timeout: int = 30) -> str:
    completed = run(command, timeout=timeout)
    if completed.returncode:
        raise RuntimeError(f"{command} failed:\n{completed.stdout}{completed.stderr}")
    return completed.stdout


def in_container(path: Path) -> str:
    return str(CONTAINER_ROOT / path.relative_to(LOCAL_ROOT))


def inspect_quota() -> int:
    return int(checked([
        "docker", "inspect", "--format", "{{.HostConfig.NanoCpus}}", CONTAINER,
    ]))


def set_quota(nanocpus: int) -> None:
    if inspect_quota() != nanocpus:
        checked(["docker", "update", "--cpus", f"{nanocpus / 1_000_000_000:.9f}", CONTAINER])
    if inspect_quota() != nanocpus:
        raise RuntimeError(f"Docker did not apply the requested quota for {CONTAINER}")
    quota, period = checked([
        "docker", "exec", CONTAINER, "cat", "/sys/fs/cgroup/cpu.max",
    ]).split()
    if nanocpus == 0:
        matches = quota == "max"
    else:
        matches = quota != "max" and int(quota) * 1_000_000_000 == int(period) * nanocpus
    if not matches:
        raise RuntimeError(f"Unexpected cgroup CPU quota {quota} {period}")


def check_idle() -> None:
    output = checked([*FLINK, "list", "--running", "--scheduled"])
    if "No running jobs." not in output or "No scheduled jobs." not in output:
        raise RuntimeError(f"{CONTAINER} has a running or scheduled job:\n{output}")


def canonical_digest(rows: dict[tuple[int, int], tuple[int, int]]) -> str:
    digest = hashlib.sha256()
    for (window, zone), (count, fare) in sorted(rows.items()):
        digest.update(f"{window},{zone},{count},{fare}\n".encode("ascii"))
    return digest.hexdigest()


def prepare_shards(
    input_path: Path, original_csv: Path, input_rows: int, expected_hash: str,
) -> dict[str, object]:
    if input_rows < PARALLELISM:
        raise ValueError(f"At least {PARALLELISM} input rows are required")
    quotient, remainder = divmod(input_rows, PARALLELISM)
    sizes = [quotient + (index < remainder) for index in range(PARALLELISM)]

    def inspect_shards(directory: Path) -> dict[str, object]:
        paths = sorted(directory.iterdir())
        if len(paths) != PARALLELISM or any(
            not path.is_file() or path.suffix != ".csv" or path.name.startswith((".", "_"))
            for path in paths
        ):
            raise ValueError(f"Expected exactly {PARALLELISM} visible CSV shards in {directory}")

        combined = hashlib.sha256()
        total_bytes = 0
        shards = []
        for path, expected_rows in zip(paths, sizes):
            digest = hashlib.sha256()
            row_count = 0
            byte_count = 0
            ends_with_newline = False
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    row_count += chunk.count(b"\n")
                    byte_count += len(chunk)
                    ends_with_newline = chunk.endswith(b"\n")
                    digest.update(chunk)
                    combined.update(chunk)
            if byte_count and not ends_with_newline and path == paths[-1]:
                row_count += 1
            if row_count != expected_rows or (path != paths[-1] and not ends_with_newline):
                raise ValueError(f"CSV shard {path} does not contain {expected_rows} complete rows")
            total_bytes += byte_count
            shards.append({
                "name": path.name, "rows": row_count, "bytes": byte_count,
                "sha256": digest.hexdigest(),
            })
        if combined.hexdigest() != expected_hash:
            raise ValueError(f"Concatenated CSV shards in {directory} differ from the prepared input")
        return {"rows": input_rows, "bytes": total_bytes, "sha256": expected_hash, "shards": shards}

    if input_path.exists() or input_path.is_symlink():
        if not input_path.is_dir():
            raise ValueError(f"Expected a shard directory at {input_path}")
        return inspect_shards(input_path)

    with tempfile.TemporaryDirectory(prefix=f".{input_path.name}-", dir=input_path.parent) as temp:
        staging = Path(temp) / input_path.name
        staging.mkdir()
        with original_csv.open("rb") as source:
            for index, size in enumerate(sizes):
                with (staging / f"part-{index:02d}.csv").open("wb") as shard:
                    shard.writelines(islice(source, size))
            if source.read(1):
                raise ValueError(f"Original CSV {original_csv} is longer than {input_rows} rows")
        info = inspect_shards(staging)
        staging.rename(input_path)
    return info


def execute_trial(
    *,
    cpu: int,
    mode: str,
    repeat: int,
    warmup: bool,
    trial_dir: Path,
    run_dir: Path,
    input_path: Path,
    input_info: dict[str, object],
    expected: dict[tuple[int, int], tuple[int, int]],
    expected_digest: str,
) -> dict[str, object]:
    check_idle()
    set_quota(cpu * 1_000_000_000)
    label = "warmup" if warmup else "repeat"
    run_id = f"{label}-{repeat:02d}-{cpu}cpu-{mode}"
    output = trial_dir / f"{run_id}.csv"
    log = run_dir / "logs" / f"{run_id}.log"
    command = [
        *FLINK, "run", "-c", "TaxiWindowJob",
        in_container(JOB_JAR),
        "--mode", mode, "--input", in_container(input_path), "--output", in_container(output),
        "--parallelism", str(PARALLELISM), "--source-parallelism", str(PARALLELISM),
        "--bounded-replay", "true",
    ]
    before = container_stats(CONTAINER)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    try:
        completed = run(command, timeout=300)
    except subprocess.TimeoutExpired as error:
        partial = (error.stdout or b"") + (error.stderr or b"")
        log.write_bytes(partial)
        raise RuntimeError(f"Flink CLI timed out. Inspect {log}.") from error
    wall_ms = (time.perf_counter() - started) * 1000
    combined = completed.stdout + completed.stderr
    log.write_text(combined, encoding="utf-8")
    after = container_stats(CONTAINER)
    if completed.returncode:
        raise RuntimeError(f"Flink job failed. Inspect {log}.\n{combined[-3000:]}")
    runtime = JOB_RUNTIME.search(combined)
    if not runtime or int(runtime.group(1)) <= 0:
        raise RuntimeError(f"Flink did not report a positive runtime. Inspect {log}.")
    runtime_ms = int(runtime.group(1))
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Flink did not produce {output}. Inspect {log}.")

    actual = read_csv_map(output)
    if actual != expected:
        missing = expected.keys() - actual.keys()
        extra = actual.keys() - expected.keys()
        different = sum(expected[key] != actual[key] for key in expected.keys() & actual.keys())
        raise RuntimeError(
            f"Output {output} differs from DuckDB. "
            f"Missing={len(missing)}, extra={len(extra)}, different={different}."
        )
    actual_digest = canonical_digest(actual)
    if actual_digest != expected_digest:
        raise RuntimeError(f"Canonical digest for {output} differs from DuckDB.")

    usage_usec, throttled_periods, throttled_usec = [
        end - start for start, end in zip(before, after)
    ]
    keep_output = not warmup and repeat == 1
    result = {
        "run_id": run_id,
        "started_utc": started_utc,
        "cpu_quota": cpu,
        "mode": mode,
        "source_parallelism": PARALLELISM,
        "aggregation_parallelism": PARALLELISM,
        "repeat": repeat,
        "warmup": warmup,
        "input_rows": input_info["rows"],
        "input_bytes": input_info["bytes"],
        "flink_job_runtime_ms": runtime_ms,
        "cli_wall_ms": round(wall_ms, 3),
        "throughput_rows_per_second": round(int(input_info["rows"]) * 1000 / runtime_ms, 2),
        "cpu_usage_ms": round(usage_usec / 1000, 3),
        "cpu_throttled_periods": throttled_periods,
        "cpu_throttled_ms": round(throttled_usec / 1000, 3),
        "output_groups": len(actual),
        "output_bytes": output.stat().st_size,
        "output_canonical_sha256": actual_digest,
        "output_valid": True,
        "log_path": str(log.relative_to(LOCAL_ROOT)),
        "output_path": str(output.relative_to(LOCAL_ROOT)) if keep_output else "",
    }
    if not keep_output:
        output.unlink()
    return result


def paired_comparison(
    kind: str,
    baseline: tuple[int, str],
    candidate: tuple[int, str],
    grouped: dict[tuple[int, str], dict[int, dict[str, object]]],
) -> dict[str, object] | None:
    if baseline not in grouped or candidate not in grouped:
        return None
    first, second = grouped[baseline], grouped[candidate]
    repeats = sorted(first.keys() & second.keys())
    if not repeats:
        return None
    first_times = [int(first[repeat]["flink_job_runtime_ms"]) for repeat in repeats]
    second_times = [int(second[repeat]["flink_job_runtime_ms"]) for repeat in repeats]
    first_wall = [float(first[repeat]["cli_wall_ms"]) for repeat in repeats]
    second_wall = [float(second[repeat]["cli_wall_ms"]) for repeat in repeats]
    changes = [(a - b) for a, b in zip(first_times, second_times)]
    return {
        "kind": kind,
        "baseline": {"cpu_quota": baseline[0], "mode": baseline[1]},
        "candidate": {"cpu_quota": candidate[0], "mode": candidate[1]},
        "paired_repeats": len(repeats),
        "candidate_faster_repeats": sum(delta > 0 for delta in changes),
        "runtime_median_reduction_ms": statistics.median(changes),
        "runtime_median_reduction_percent": round(statistics.median(
            100 * (a - b) / a for a, b in zip(first_times, second_times)
        ), 3),
        "runtime_median_speedup_ratio": round(statistics.median(
            a / b for a, b in zip(first_times, second_times)
        ), 4),
        "cli_median_reduction_percent": round(statistics.median(
            100 * (a - b) / a for a, b in zip(first_wall, second_wall)
        ), 3),
    }


def save_summary(
    path: Path,
    rows: list[dict[str, object]],
    experiment: dict[str, object],
) -> None:
    grouped: dict[tuple[int, str], dict[int, dict[str, object]]] = {}
    for row in rows:
        if not row["warmup"]:
            grouped.setdefault((int(row["cpu_quota"]), str(row["mode"])), {})[
                int(row["repeat"])
            ] = row
    summary = []
    for (cpu, mode), repeats in sorted(grouped.items()):
        trials = list(repeats.values())
        timings = [int(trial["flink_job_runtime_ms"]) for trial in trials]
        summary.append({
            "cpu_quota": cpu,
            "mode": mode,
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
            "cpu_throttled_median_ms": statistics.median(
                float(trial["cpu_throttled_ms"]) for trial in trials
            ),
            "cpu_throttled_periods_total": sum(int(trial["cpu_throttled_periods"]) for trial in trials),
        })

    comparisons = []
    for cpu in CPU_QUOTAS:
        for first_index, baseline_mode in enumerate(MODES):
            for candidate_mode in MODES[first_index + 1:]:
                comparisons.append(paired_comparison(
                    "software", (cpu, baseline_mode), (cpu, candidate_mode), grouped,
                ))
    for mode in MODES:
        for first_index, baseline_cpu in enumerate(CPU_QUOTAS):
            for candidate_cpu in CPU_QUOTAS[first_index + 1:]:
                comparisons.append(paired_comparison(
                    "cpu_quota", (baseline_cpu, mode), (candidate_cpu, mode), grouped,
                ))
    comparisons.append(paired_comparison("joint", (2, "buffered"), (4, "combined"), grouped))
    data = {
        "experiment": experiment,
        "configurations": summary,
        "paired_comparisons": [comparison for comparison in comparisons if comparison],
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_config(value: str) -> tuple[int, str]:
    for cpu in CPU_QUOTAS:
        for mode in MODES:
            if value == f"{cpu}:{mode}":
                return cpu, mode
    raise argparse.ArgumentTypeError(f"Use CPU:MODE with CPUs {CPU_QUOTAS} and modes {MODES}")


def benchmark(args: argparse.Namespace, results_root: Path) -> None:
    input_path = LOCAL_ROOT / "experiment" / "data" / "full-shards"
    metadata = json.loads((input_path.parent / "metadata.json").read_text(encoding="utf-8"))
    expected = read_csv_map(input_path.parent / "full-expected.csv")
    expected_digest = canonical_digest(expected)
    source_info = metadata["outputs"]["full.csv"]
    input_rows = int(source_info["rows"])
    if sum(count for count, _ in expected.values()) != input_rows:
        raise RuntimeError("Reference counts do not sum to the metadata input record count")
    # Validating the shards also primes the Linux page cache for every configuration.
    input_info = prepare_shards(input_path, input_path.parent / "full.csv", input_rows, source_info["sha256"])
    job_jar_sha256 = sha256(JOB_JAR)
    inspect = json.loads(checked(["docker", "inspect", CONTAINER]))[0]
    if not inspect["State"]["Running"] or inspect["State"]["Paused"]:
        raise RuntimeError(f"{CONTAINER} must be running and unpaused.")
    if inspect["HostConfig"]["Memory"] != 4 * 1024**3:
        raise RuntimeError(f"{CONTAINER} must have a 4 GiB memory limit.")
    original_quota = inspect_quota()

    series = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = results_root / f"{'smoke' if args.smoke else 'full'}-{series}"
    trial_dir = run_dir / "trial-outputs"
    trial_dir.mkdir(parents=True, mode=0o775)
    trial_dir.chmod(0o777)
    (run_dir / "logs").mkdir()
    experiment = {
        "series": series,
        "container": CONTAINER,
        "image": inspect["Image"],
        "container_memory_bytes": inspect["HostConfig"]["Memory"],
        "job_jar_sha256": job_jar_sha256,
        "source_parallelism": PARALLELISM,
        "aggregation_parallelism": PARALLELISM,
        "cpu_quota_original_nanocpus": original_quota,
        "requested_configurations": [
            {"cpu_quota": cpu, "mode": mode} for cpu, mode in args.configs
        ],
        "requested_repeats_per_configuration": args.repeats,
        "requested_warmups_per_configuration": args.warmups,
        "seed": args.seed,
        "input": input_info,
        "output_canonical_sha256": expected_digest,
    }
    rows = []
    configs = list(args.configs)
    randomizer = random.Random(args.seed)
    print(f"Results directory: {run_dir}", flush=True)
    try:
        for warmup, count in ((True, args.warmups), (False, args.repeats)):
            for repeat in range(1, count + 1):
                randomizer.shuffle(configs)
                for cpu, mode in configs:
                    row = execute_trial(
                        cpu=cpu, mode=mode, repeat=repeat, warmup=warmup,
                        run_dir=run_dir, trial_dir=trial_dir, input_path=input_path,
                        input_info=input_info, expected=expected, expected_digest=expected_digest,
                    )
                    rows.append(row)
                    save_results(run_dir / "results.csv", rows)
                    save_summary(run_dir / "summary.json", rows, experiment)
                    print(json.dumps(row), flush=True)
    finally:
        set_quota(original_quota)


def interrupted(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Default to one run per configuration")
    parser.add_argument("--configs", nargs="+", type=parse_config, default=DEFAULT_CONFIGS,
                        metavar="CPU:MODE")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--warmups", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.smoke else 10
    if args.warmups is None:
        args.warmups = 0 if args.smoke else 1
    if args.repeats < 1 or args.warmups < 0:
        parser.error("--repeats must be positive and --warmups must be non-negative")
    if len(set(args.configs)) != len(args.configs):
        parser.error("--configs contains duplicates")

    import fcntl

    results_root = LOCAL_ROOT / "results" / "taxi-scaling"
    results_root.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupted)
    with (results_root / "benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A benchmark already holds {lock.name}")
        benchmark(args, results_root)


if __name__ == "__main__":
    main()
