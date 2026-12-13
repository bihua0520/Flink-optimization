"""Check the premises of the window and accelerator models on the replay files."""

import argparse
import hashlib
import json
import re
from pathlib import Path


WINDOW_MS = 900_000
START_MS = 1_704_085_200_000
END_MS = 1_706_763_600_000
MAX_ZONE = 265
LONG_MIN = -(2**63)
LONG_MAX = 2**63 - 1
MAX_JAVA_ARRAY_LENGTH = 2**31 - 1
MAX_WINDOWS = 31 * 24 * 4
SHARD_COUNT = 4
CSV_ROW = re.compile(rb"([1-9][0-9]{12}),([1-9][0-9]{0,2}),(0|-?[1-9][0-9]{0,18})\n")


def check_input(data_dir):
    full_path = data_dir / "full.csv"
    manifest = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    shard_dir = data_dir / "full-shards"
    shards = sorted(path for path in shard_dir.iterdir() if not path.name.startswith((".", "_")))
    expected_names = [f"part-{index:02d}.csv" for index in range(SHARD_COUNT)]
    if [path.name for path in shards] != expected_names:
        raise ValueError(f"Expected exactly the four replay files in {shard_dir}")

    budgets = {}
    previous_timestamp = START_MS
    full_hash = hashlib.sha256()
    total_rows = 0
    report_shards = []
    with full_path.open("rb") as full:
        for shard in shards:
            size = shard.stat().st_size
            if not 0 < size <= MAX_JAVA_ARRAY_LENGTH:
                raise ValueError(f"{shard}: invalid native shard length {size}")
            first_window = None
            shard_hash = hashlib.sha256()
            with shard.open("rb") as stream:
                for index, row in enumerate(stream, start=1):
                    match = CSV_ROW.fullmatch(row)
                    if match is None:
                        raise ValueError(f"{shard}:{index}: expected normalized, LF-terminated CSV")
                    if row != full.readline():
                        raise ValueError(f"{shard}:{index}: shard sequence differs from the original CSV")
                    timestamp, zone, fare = map(int, match.groups())
                    if not (previous_timestamp <= timestamp < END_MS and 1 <= zone <= MAX_ZONE
                            and LONG_MIN <= fare <= LONG_MAX):
                        raise ValueError(f"{shard}:{index}: field outside its domain or out-of-order timestamp")
                    previous_timestamp = timestamp
                    window = timestamp // WINDOW_MS
                    if first_window is None:
                        first_window = window

                    key = (window, zone)
                    count, positive, negative = budgets.get(key, (0, 0, 0))
                    budgets[key] = (count + 1, positive + max(fare, 0), negative + max(-fare, 0))
                    shard_hash.update(row)
                    full_hash.update(row)

            if first_window is None:
                raise ValueError(f"{shard}: no records")
            window_span = window - first_window + 1
            if not 1 <= window_span <= MAX_WINDOWS:
                raise ValueError(f"{shard}: invalid CUDA window span {window_span}")
            report_shards.append({"name": shard.name, "rows": index, "bytes": size,
                                  "window_span": window_span, "sha256": shard_hash.hexdigest()})
            total_rows += index

        if full.read(1):
            raise ValueError("The four shards do not cover the original CSV")

    digest = full_hash.hexdigest()
    expected = manifest["outputs"][full_path.name]
    if (total_rows, digest) != (expected["rows"], expected["sha256"]):
        raise ValueError("Original CSV does not match the prepared manifest")
    max_count = max(count for count, _, _ in budgets.values())
    max_positive = max(positive for _, positive, _ in budgets.values())
    max_negative = max(negative for _, _, negative in budgets.values())
    if max_count > LONG_MAX or max_positive > LONG_MAX or max_negative > -LONG_MIN:
        raise ValueError("Some group can overflow a signed long for a particular accumulation order")

    return {
        "rows": total_rows,
        "bytes": sum(shard["bytes"] for shard in report_shards),
        "sha256": digest,
        "groups": len(budgets),
        "max_group_count": max_count,
        "max_group_positive_fare_cents": max_positive,
        "max_group_negative_fare_magnitude_cents": max_negative,
        "shards": report_shards,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(check_input(args.data_dir), indent=2))


if __name__ == "__main__":
    main()
