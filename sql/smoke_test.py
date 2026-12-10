"""Exercise the database with synthetic artifacts in a temporary PostgreSQL schema."""

import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import psycopg
from psycopg import sql
import pyarrow as pa
import pyarrow.parquet as pq

from ingest import ArtifactError, EMAIL_COLUMNS, FEATURE_COLUMNS, id_hash, ingest, validate_run_membership


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_parquet(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)


def make_fixture(root):
    processed, results = root / "processed", root / "results"
    processed.mkdir()
    (results / "splits").mkdir(parents=True)
    (results / "predictions").mkdir()
    emails, clustered, features, memberships = [], [], [], []
    for position, label in enumerate((0, 0, 1, 1, 0)):
        source = "synthetic_a" if position in (0, 2) else "synthetic_b"
        email_id = f"fixture_{position}"
        email = dict.fromkeys(EMAIL_COLUMNS)
        email.update(email_id=email_id, source=source, source_row=position,
                     date="bad date" if position == 0 else "2026-01-01T13:00:00+00:00",
                     subject="Fake\x00", body="Synthetic", text="Fake Synthetic",
                     raw_label=str(label), label=label, missing_subject=False, missing_body=False,
                     text_hash=f"hash{position}")
        emails.append(email)
        clustered.append(dict(email, duplicate_cluster_id=f"cluster_{max(1, position)}"))
        features.append(dict.fromkeys(FEATURE_COLUMNS, 0) | {"email_id": email_id})
        memberships.append(dict(email_id=email_id, source=source, target=label,
                                partition="train" if position < 3 else "test"))
    write_parquet(processed / "emails.parquet", emails)
    write_parquet(processed / "emails_clustered.parquet", clustered)
    write_parquet(processed / "email_features.parquet", features)
    write_parquet(processed / "duplicate_pairs.parquet", [
        dict(email_id_a="fixture_1", email_id_b="fixture_0", source_a="synthetic_b",
             source_b="synthetic_a", similarity=0.875)
    ])

    train_hash = hashlib.sha256(b"fixture_0\nfixture_1\nfixture_2").hexdigest()
    test_hash = hashlib.sha256(b"fixture_3\nfixture_4").hexdigest()
    base = dict(strategy="near", seed=42, label_column="label",
                train_ids_hash=train_hash, test_ids_hash=test_hash)
    split_id = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:20]
    write_csv(results / "splits" / f"{split_id}.csv", memberships)
    summaries = []
    configs = {
        "synthetic_baseline": ("pooled", None, None, memberships),
        "synthetic_dedup": ("pooled_deduplicated", "one_representative_per_near_cluster",
                            None, memberships[:1] + memberships[2:]),
        "synthetic_control": ("pooled_size_matched", "none", "source_label_size_matched_random",
                              memberships[:1] + memberships[2:]),
    }
    for exp_id, (name, dedup, sampling, members) in configs.items():
        fit = [row["email_id"] for row in members if row["partition"] == "train"]
        config = dict(base, split_id=split_id, mode="pooled", model="lr", experiment=name,
                      train_ids_hash=hashlib.sha256("\n".join(fit).encode()).hexdigest(),
                      preprocessing="standard", engineered=False, balance=False)
        if sampling:
            config["sampling_seed"] = 42
        path = results / "predictions" / f"{exp_id}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        if exp_id != "synthetic_baseline":
            write_csv(results / "splits" / f"{exp_id}_membership.csv",
                      [dict(row, experiment_id=exp_id, split_id=split_id) for row in members])
        write_csv(results / "predictions" / f"{exp_id}.csv", [
            dict(email_id=row["email_id"], source=row["source"], experiment_id=exp_id,
                 actual_label=row["target"], predicted_label=row["target"],
                 positive_probability=0.9 if row["target"] else 0.1)
            for row in members if row["partition"] == "test"
        ])
        summaries.append(dict(experiment_id=exp_id, split_id=split_id, experiment=name,
                              mode="pooled", strategy="near", model="lr", label_column="label",
                              train_records=len(fit), test_records=2, tn=1, fp=0, fn=0, tp=1,
                              accuracy=1, f1=1, average_precision="", false_negative_rate=0,
                              deduplication_method=dedup, sampling_method=sampling,
                              sampling_seed="42.0" if sampling else None))
    write_csv(results / "metrics.csv", summaries)
    return processed, results, results / "metrics.csv"


def check_validation_metadata():
    base = {"a": "train", "b": "train", "c": "test"}
    members = {**base, "b": "validation"}
    clustered = {key: {"duplicate_cluster_id": key, "text_hash": key} for key in base}
    summary = {"experiment_id": "synthetic_neural", "model": "distilbert", "label_column": "label"}
    config = {"validation_records": 1, "validation_ids_hash": id_hash(["b"]),
              "base_train_ids_hash": id_hash(["a", "b"])}
    assert validate_run_membership(base, members, clustered, config, summary) == ({"a"}, {"c"})
    for invalid in (dict(config, validation_ids_hash=id_hash(["a"])),
                    dict(config, base_train_ids_hash=id_hash(["a"]))):
        try:
            validate_run_membership(base, members, clustered, invalid, summary)
        except ArtifactError:
            pass
        else:
            raise AssertionError("Invalid neural membership metadata was accepted")
    clustered["b"]["text_hash"] = "a"
    try:
        validate_run_membership(base, members, clustered, config, summary)
    except ArtifactError:
        pass
    else:
        raise AssertionError("Exact duplicate leakage crossed fit and validation")



def main():
    check_validation_metadata()
    # Use a unique schema so existing project data is isolated from the fixture.
    name = sql.Identifier(f"cs210_smoke_{uuid4().hex}")
    directory = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix="cs210-synthetic-") as temporary:
        artifacts = make_fixture(Path(temporary))
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
            print(connection.execute("SHOW server_version").fetchone()[0], flush=True)
            connection.execute(sql.SQL("CREATE SCHEMA {}").format(name))
            try:
                connection.execute(sql.SQL("SET search_path TO {}").format(name))
                connection.execute((directory / "schema.sql").read_text(), prepare=False)
                missing = artifacts[1] / "predictions" / "synthetic_dedup.csv"
                saved = missing.read_bytes()
                missing.unlink()
                try:
                    ingest(connection, *artifacts)
                except ArtifactError as error:
                    assert "Missing required artifact" in str(error)
                else:
                    raise AssertionError("Missing prediction file was accepted")
                assert connection.execute("SELECT COUNT(*) FROM emails").fetchone() == (0,)
                assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone() == (0,)
                missing.write_bytes(saved)
                for _ in range(2):
                    ingest(connection, *artifacts)
                validation = connection.execute((directory / "validate.sql").read_text(), prepare=False)
                counts = validation.fetchone()
                assert counts == (2, 5, 5, 4, 1, 5, 1, 3, 6), counts
                while validation.nextset():
                    assert validation.fetchone() == (0,)
                queries = connection.execute((directory / "queries.sql").read_text(), prepare=False)
                for number in range(1, 8):
                    assert queries.fetchall(), f"Synthetic analysis query {number} returned no rows"
                    queries.nextset()
                assert connection.execute("""
                    SELECT subject, date_raw, sent_at IS NULL, canonical_label IS NULL
                    FROM emails WHERE email_id = 'fixture_0'
                """).fetchone() == ("Fake", "bad date", True, True)
                assert connection.execute("""
                    SELECT COUNT(*) FROM metrics WHERE metric = 'average_precision' AND value IS NULL
                """).fetchone() == (3,)
                try:
                    connection.execute("""
                        INSERT INTO predictions (experiment_id, email_id, actual_label,
                                                 predicted_label, positive_probability)
                        VALUES ('synthetic_baseline', 'fixture_0', 0, 0, 0.1)
                    """)
                except psycopg.errors.ForeignKeyViolation:
                    pass
                else:
                    raise AssertionError("Training prediction passed the foreign key")
                print("Synthetic validation counts:", counts)
                print("Rerun, seven queries, nullable metrics, test-only predictions, and rollback passed")
            finally:
                if not connection.closed:
                    connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(name))


if __name__ == "__main__":
    main()
