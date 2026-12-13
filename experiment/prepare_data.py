"""Prepare replay and reference CSVs from the January 2024 TLC yellow taxi file."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import duckdb


PILOT_ROWS = 100_000
WINDOW_MS = 900_000
INPUT_COLUMNS = ("pickup_time_epoch_ms", "PULocationID", "fare_cents")
EXPECTED_COLUMNS = ("window_start_ms", "zone", "count", "sum_cents")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_csv(connection: duckdb.DuckDBPyConnection, query: str, path: Path) -> int:
    result = connection.execute(
        f"COPY ({query}) TO $1 (FORMAT CSV, HEADER FALSE, DELIMITER ',')",
        [str(path)],
    ).fetchone()
    return result[0]


def prepare(input_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temp_dir, duckdb.connect() as db:
        staging = Path(temp_dir)
        source_rows = db.execute(
            "SELECT count(*) FROM read_parquet(?)", [str(input_path)]
        ).fetchone()[0]

        # TLC timestamps are local wall times. New York observed UTC-05:00 for
        # all of January 2024, so conversion requires no host timezone data.
        db.execute(
            """
            CREATE TEMP TABLE trips AS
            WITH normalized AS (
                SELECT epoch_ms(tpep_pickup_datetime + INTERVAL '5 hours')
                           AS pickup_time_epoch_ms,
                       CAST(PULocationID AS INTEGER) AS PULocationID,
                       TRY_CAST(fare_amount AS DECIMAL(18, 2)) AS fare_dollars
                FROM read_parquet(?)
                WHERE tpep_pickup_datetime >= TIMESTAMP '2024-01-01'
                  AND tpep_pickup_datetime < TIMESTAMP '2024-02-01'
                  AND PULocationID BETWEEN 1 AND 265
            )
            SELECT pickup_time_epoch_ms, PULocationID,
                   CAST(fare_dollars * 100 AS BIGINT) AS fare_cents
            FROM normalized
            WHERE fare_dollars IS NOT NULL
            """,
            [str(input_path)],
        )

        ordered_trips = """
            SELECT pickup_time_epoch_ms, PULocationID, fare_cents
            FROM trips
            ORDER BY pickup_time_epoch_ms, PULocationID, fare_cents
        """
        db.execute(f"CREATE TEMP TABLE pilot AS {ordered_trips} LIMIT {PILOT_ROWS}")
        valid_rows = db.execute("SELECT count(*) FROM trips").fetchone()[0]

        metadata = {
            "duckdb_version": duckdb.__version__,
            "source_file": input_path.name,
            "source_sha256": file_sha256(input_path),
            "source_rows": source_rows,
            "valid_rows": valid_rows,
            "dropped_rows": source_rows - valid_rows,
            "time_zone": "America/New_York",
            "local_period_start_inclusive": "2024-01-01T00:00:00",
            "local_period_end_exclusive": "2024-02-01T00:00:00",
            "local_utc_offset": "-05:00",
            "pickup_zone_id_inclusive_range": [1, 265],
            "window_ms": WINDOW_MS,
            "pilot_row_limit": PILOT_ROWS,
            "input_columns": INPUT_COLUMNS,
            "expected_columns": EXPECTED_COLUMNS,
            "outputs": {},
        }

        for name, table in (("full", "trips"), ("pilot", "pilot")):
            replay_query = f"""
                SELECT pickup_time_epoch_ms, PULocationID, fare_cents
                FROM {table}
                ORDER BY pickup_time_epoch_ms, PULocationID, fare_cents
            """
            expected_query = f"""
                SELECT pickup_time_epoch_ms - (pickup_time_epoch_ms % {WINDOW_MS})
                           AS window_start_ms,
                       PULocationID AS zone,
                       count(*) AS trip_count,
                       sum(fare_cents) AS sum_cents
                FROM {table}
                GROUP BY window_start_ms, zone
                ORDER BY window_start_ms, zone
            """
            for filename, query in (
                (f"{name}.csv", replay_query),
                (f"{name}-expected.csv", expected_query),
            ):
                path = staging / filename
                rows = copy_csv(db, query, path)
                metadata["outputs"][filename] = {
                    "rows": rows,
                    "sha256": file_sha256(path),
                }

        manifest = staging / "metadata.json"
        manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for filename in (*metadata["outputs"], manifest.name):
            (staging / filename).replace(out_dir / filename)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="January 2024 yellow taxi Parquet")
    parser.add_argument("--out-dir", required=True, type=Path, help="CSV and metadata directory")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input file does not exist: {args.input}")

    metadata = prepare(args.input.resolve(), args.out_dir.resolve())
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
