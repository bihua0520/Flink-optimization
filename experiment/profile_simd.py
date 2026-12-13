"""Measure production scalar and SIMD functions separately over four CSV shards."""

import argparse
import csv
import json
import os
import shutil
import statistics
import tempfile
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

from run_benchmark import LOCAL_ROOT, run, sha256
from run_gpu_benchmark import summarize_pairs


SCANNERS = ("native-scalar", "simd")
STAGES = ("delimiter_scan", "timestamp_parse", "native_preaggregation")
COMPILER_FLAGS = ["-O3", "-std=c++17"]
JNI_FLAGS = ["-I$JAVA_HOME/include", "-I$JAVA_HOME/include/linux"]


def checked(command, timeout=120):
    completed = run(command, timeout=timeout)
    if completed.returncode:
        raise RuntimeError(completed.stderr or completed.stdout or str(command))
    return completed


def summarize(output, warmups, repeats, seed):
    rows = list(csv.DictReader(StringIO(output)))
    actual = {(row["phase"], int(row["round"]), row["stage"], row["scanner"]) for row in rows}
    expected = {
        (phase, round_number, stage, scanner)
        for phase, count in (("warmup", warmups), ("measured", repeats))
        for round_number in range(1, count + 1)
        for stage in STAGES
        for scanner in SCANNERS
    }
    if actual != expected or len(rows) != len(expected):
        raise RuntimeError("The stage benchmark returned incomplete or duplicate trials")

    results = {}
    for stage in STAGES:
        measurements = [
            {**row, "repeat": row["round"]}
            for row in rows
            if row["phase"] == "measured" and row["stage"] == stage
        ]
        comparison = summarize_pairs(measurements, "elapsed_ms", seed, SCANNERS)
        comparison.pop("meets_target")
        results[stage] = {
            "median_ms": {
                scanner: round(statistics.median(
                    float(row["elapsed_ms"]) for row in measurements if row["scanner"] == scanner
                ), 6)
                for scanner in SCANNERS
            },
            **comparison,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=LOCAL_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2, help="Use one Docker vCPU by CPU ID")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--image", default=os.environ.get("TAXI_NATIVE_IMAGE", "flink-experiment-native:local"))
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1 or args.warmups + args.repeats >= 2**32:
        parser.error("Require nonnegative warmups, positive repeats, and total rounds below 2^32")
    if args.cpu < 0 or not 0 <= args.seed < 2**32:
        parser.error("Require a nonnegative CPU ID and an unsigned 32-bit seed")
    if args.out_dir.exists():
        parser.error(f"Output directory already exists: {args.out_dir}")

    source = Path(__file__).resolve().parent / "simd"
    workspace_experiment = args.workspace.resolve() / "experiment"
    data = workspace_experiment / "data" / "full-shards"
    build = workspace_experiment / "build"
    names = [f"part-{i:02}.csv" for i in range(4)]
    inputs = [
        {"name": name, "bytes": (data / name).stat().st_size, "sha256": sha256(data / name)}
        for name in names
    ]
    image = checked(["docker", "image", "inspect", "--format", "{{.Id}}", args.image]).stdout.strip()
    docker = ["docker", "run", "--rm", "--pull", "never", "--network", "none"]
    compiler = checked([*docker, "--entrypoint", "/usr/bin/g++", image, "--version"]).stdout.splitlines()[0]
    build.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="simd-profile-", dir=build) as temp:
        for filename in ("profile_simd.cpp", "taxi_simd.cpp"):
            shutil.copyfile(source / filename, Path(temp) / filename)
        mount = ["--mount", f"type=bind,source={temp},target=/build"]
        checked([
            *docker, *mount, "--user", f"{os.getuid()}:{os.getgid()}",
            "--entrypoint", "/bin/bash", image, "-ec",
            'exec /usr/bin/g++ -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" "$@"', "g++",
            *COMPILER_FLAGS, "-o", "/build/profile_simd", "/build/profile_simd.cpp",
        ])
        source_hashes = {name: sha256(Path(temp) / name) for name in ("profile_simd.cpp", "taxi_simd.cpp")}
        started = datetime.now(timezone.utc).isoformat()
        completed = checked([
            *docker, *mount, "--mount", f"type=bind,source={data},target=/data,readonly",
            "--cpuset-cpus", str(args.cpu), "--entrypoint", "/build/profile_simd", image,
            str(args.warmups), str(args.repeats), str(args.seed), *(f"/data/{name}" for name in names),
        ], timeout=300)

    run_stats = {key: int(value) for key, value in (pair.split("=") for pair in completed.stderr.split())}
    if run_stats["bytes"] != sum(shard["bytes"] for shard in inputs):
        raise RuntimeError("Reported bytes differ from the input shard sizes")
    summary = {
        "started_utc": started,
        "image": image,
        "compiler": compiler,
        "compiler_flags": [*JNI_FLAGS, *COMPILER_FLAGS],
        "source_sha256": source_hashes,
        "cpu_model": next(line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")),
        "docker_vcpu_id": args.cpu,
        "warmups_per_stage_per_scanner": args.warmups,
        "repeats_per_stage_per_scanner": args.repeats,
        "seed": args.seed,
        "input_shards": inputs,
        "validation": run_stats,
        "stages": summarize(completed.stdout, args.warmups, args.repeats, args.seed),
    }
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "results.csv").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["stages"], indent=2))


if __name__ == "__main__":
    main()
