"""Fail on integrity violations and optionally export aggregate SQL query CSVs."""

import argparse
import csv
import os
from pathlib import Path

import psycopg
import pyarrow.parquet as pq


QUERY_NAMES = ("source-class", "missing-and-duplicates", "shared-clusters", "features",
               "model-metrics", "false-negatives", "controlled-comparison")
SQL = Path(__file__).resolve().parent


def result_rows(connection, file):
    with connection.cursor() as cursor:
        cursor.execute((SQL / file).read_text(), prepare=False)
        while True:
            yield [field.name for field in cursor.description], cursor
            if not cursor.nextset():
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metrics", type=Path, required=True, help="Complete experiment inventory CSV")
    parser.add_argument("--processed", type=Path, help="Compare table counts with Parquet metadata")
    args = parser.parse_args()
    with args.metrics.open(newline="", encoding="utf-8-sig") as stream:
        inventory = list(csv.DictReader(stream))
    expected = {row["experiment_id"] for row in inventory}
    if len(expected) != len(inventory):
        raise SystemExit("Duplicate experiment ID in inventory")
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        actual = {row[0] for row in connection.execute("SELECT experiment_id FROM experiments")}
        if actual != expected:
            raise SystemExit("Database experiment IDs differ from inventory")
        checks = result_rows(connection, "validate.sql")
        names, rows = next(checks)
        counts = dict(zip(names, rows.fetchone()))
        print(counts)
        if counts["predictions"] != sum(int(row["test_records"]) for row in inventory):
            raise SystemExit("Prediction total differs from inventory")
        if args.processed:
            files = {"emails": "emails.parquet", "duplicate_pairs": "duplicate_pairs.parquet",
                     "features": "email_features.parquet"}
            for table, artifact in files.items():
                expected_count = pq.ParquetFile(args.processed / artifact).metadata.num_rows
                if expected_count != counts[table]:
                    raise SystemExit(f"{table} count differs from {artifact}")
        failed = False
        for names, rows in checks:
            count, = rows.fetchone()
            print(f"{names[0]}: {count}")
            failed |= count != 0
        if failed:
            raise SystemExit("SQL verification failed")
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            for name, (columns, rows) in zip(QUERY_NAMES, result_rows(connection, "queries.sql"), strict=True):
                with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(columns)
                    writer.writerows(rows)


if __name__ == "__main__":
    main()
