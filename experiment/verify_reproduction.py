"""Fail fast on input drift and verify the final inventory of a reproduced experiment."""

import argparse
import csv
import json
from pathlib import Path

from run_benchmark import sha256 as file_sha256


OUTPUT_DIGEST = "ff8306c7b329d2bcd5d8f8accf8f983211000a161101487c92d320b0c8951e01"
OUTPUT_GROUPS = 203180


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_data(reference, data):
    expected = read_json(reference / "metadata.json")
    regenerated = read_json(data / "metadata.json")
    check(regenerated == expected, "The regenerated metadata differs from the bundled experiment metadata")
    for filename, record in expected["outputs"].items():
        digest = record["sha256"]
        check(file_sha256(data / filename) == digest, f"Regenerated SHA-256 mismatch: {filename}")
        if (reference / filename).exists():
            check(file_sha256(reference / filename) == digest, f"Bundled SHA-256 mismatch: {filename}")
    check(file_sha256(reference / expected["source_file"]) == expected["source_sha256"],
          "Bundled Parquet SHA-256 mismatch")
    print(f"Verified the exact CSV contents and reference outputs for {expected['valid_rows']:,} rows.")


def verify_jobs(results, series, sessions, jobs_per_session, csv_name="results.csv"):
    files = sorted(file for file in (results / series).glob(f"*/{csv_name}")
                   if file.parent.name.startswith(("full-", "smoke-")))
    check(len(files) == sessions, f"{series}: expected {sessions} sessions, got {len(files)}")
    for file in files:
        with file.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        check(len(rows) == jobs_per_session, f"{file}: expected {jobs_per_session} jobs, got {len(rows)}")
        check(all(row["output_valid"] == "True" and int(row["output_groups"]) == OUTPUT_GROUPS
                  and row["output_canonical_sha256"] == OUTPUT_DIGEST for row in rows),
              f"{file}: a job has mismatching or unverified results")
    return [str(file.relative_to(results)) for file in files]


def verify_run(results, mode, native, smoke):
    with (results / "java-scan/scanner-trial.csv").open(newline="", encoding="utf-8") as stream:
        scanner = list(csv.DictReader(stream))
    check(len(scanner) == (4 if smoke else 46), "Missing Java scanner repetitions")
    check(len({(row["input_rows"], row["checksum"]) for row in scanner}) == 1,
          "Java scanner checksum mismatch")

    proof_path = results / "formal/proof-results.txt"
    proof_lines = proof_path.read_text(encoding="utf-8").splitlines()
    check(sum(line.startswith("UNSAT | ") for line in proof_lines) == 39, "Expected 39 Z3 obligations")
    contract = read_json(results / "formal/input-results.json")
    check(contract["rows"] == 2964606 and contract["groups"] == OUTPUT_GROUPS, "Input contract differs")

    suite = {
        "scaling": verify_jobs(results, "taxi-scaling", 1, 6 if smoke else 66),
        "java_simd": verify_jobs(results, "taxi-simd", 1, 2 if smoke else 34),
        "java_scanner": "java-scan/scanner-trial.csv",
        "proofs": "formal/proof-results.txt",
    }
    sessions, hardware_jobs = (1, 4) if smoke else (2, 52)
    if native:
        suite["avx512"] = verify_jobs(results, "taxi-avx512", sessions, hardware_jobs)
        stage = "taxi-avx512/stage-profile/summary.json"
        native_profile = read_json(results / stage)
        check(native_profile["validation"]["rows"] == 2964606
              and native_profile["repeats_per_stage_per_scanner"] == (2 if smoke else 30),
              "Native SIMD profiling did not complete")
        suite["native_stage_profile"] = stage
    if mode == "full":
        suite["cuda"] = verify_jobs(results, "taxi-gpu", sessions, hardware_jobs)
        suite["cuda_stage_profile"] = verify_jobs(results, "taxi-gpu-profile", 1, 2 if smoke else 30, "jobs.csv")
    stage = "taxi-flink-stages/summary.json"
    operator_profile = read_json(results / stage)
    check(len(operator_profile["trials"]) == (7 if native else 5) * (1 if smoke else 9)
          and operator_profile["output_groups"] == OUTPUT_GROUPS
          and operator_profile["output_sha256"] == OUTPUT_DIGEST,
          "Flink REST profiling did not complete or results differ")
    suite["flink_stage_profile"] = stage
    summary = {"status": "passed", "mode": mode, "smoke": bool(smoke), "native_avx512": bool(native),
               "output_groups": OUTPUT_GROUPS, "output_canonical_sha256": OUTPUT_DIGEST,
               "z3_obligations": 39, "results": suite}
    (results / "reproduction.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("data")
    inputs.add_argument("--reference", type=Path, required=True)
    inputs.add_argument("--data", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--results", type=Path, required=True)
    run.add_argument("--mode", choices=("cpu", "full"), required=True)
    run.add_argument("--native", type=int, choices=(0, 1), required=True)
    run.add_argument("--smoke", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if args.command == "data":
        verify_data(args.reference, args.data)
    else:
        verify_run(args.results, args.mode, args.native, args.smoke)


if __name__ == "__main__":
    main()
