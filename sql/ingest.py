
import argparse
import csv
from collections import Counter
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
import re
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
import pyarrow.parquet as pq


EMAIL_COLUMNS = """email_id source source_row sender receiver date subject body text urls
raw_label label canonical_label missing_subject missing_body text_hash""".split()
FEATURE_COLUMNS = """email_id character_count word_count subject_length url_count
exclamation_count digit_ratio uppercase_ratio suspicious_keyword_count""".split()
METRIC_COLUMNS = """train_records test_records train_positive_rate test_positive_rate
balanced_train_records exact_overlap near_overlap accuracy precision recall f1 macro_f1
average_precision roc_auc false_negative_rate tn fp fn tp training_seconds
original_train_records removed_train_records unique_training_clusters validation_records
best_epoch epochs_completed best_validation_loss model_seed validation_seed sampling_seed
omitted_fit_records conflicting_fit_records""".split()
GROUP_COLUMNS = {"random": "email_id", "exact": "text_hash", "near": "duplicate_cluster_id"}


class ArtifactError(ValueError):
    """Validation message that contains no email contents."""


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
        yield from batch.to_pylist()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def load_rows(cursor, table, columns, key, rows):
    """COPY into a temporary table and reject changes to existing keys."""
    target = sql.Identifier(table)
    identifiers = sql.SQL(", ").join(map(sql.Identifier, columns))
    keys = sql.SQL(", ").join(map(sql.Identifier, key))
    cursor.execute(sql.SQL("CREATE TEMP TABLE incoming AS SELECT {} FROM {} WITH NO DATA")
                .format(identifiers, target))
    with cursor.copy(sql.SQL("COPY incoming ({}) FROM STDIN").format(identifiers)) as copy:
        for row in rows:
            copy.write_row(row)
    cursor.execute(sql.SQL("ALTER TABLE incoming ADD PRIMARY KEY ({})").format(keys))
    cursor.execute(sql.SQL("""
        INSERT INTO {} ({}) SELECT {} FROM incoming ON CONFLICT ({}) DO NOTHING
    """).format(target, identifiers, identifiers, keys))
    cursor.execute(sql.SQL("""
        SELECT EXISTS (SELECT {} FROM incoming EXCEPT
        SELECT {} FROM {} JOIN incoming USING ({}))
    """).format(
        identifiers,
        sql.SQL(", ").join(sql.SQL("saved.{}").format(sql.Identifier(c)) for c in columns),
        sql.SQL("{} AS saved").format(target),
        keys,
    ))
    if cursor.fetchone()[0]:
        raise ArtifactError(f"Conflicting existing rows in {table}; use a separate project database")
    cursor.execute("DROP TABLE incoming")


def clean(value):
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def parse_date(raw):
    if not raw or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip())
    except ValueError:
        try:
            parsed = parsedate_to_datetime(raw)
        except (ValueError, OverflowError):
            return None
    # Preserve the raw date even when the time zone is unknown.
    try:
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
    except (ValueError, OverflowError):
        return None


def email_rows(base_path, clustered):
    remaining = set(clustered)
    for row in parquet_rows(base_path, EMAIL_COLUMNS):
        email_id = row["email_id"]
        if email_id not in remaining:
            raise ArtifactError("Duplicate email ID or email missing from clustered artifact")
        remaining.remove(email_id)
        clustered_row = clustered[email_id]
        for column in ("source", "source_row", "text_hash", "label", "canonical_label"):
            if clean(row[column]) != clean(clustered_row[column]):
                raise ArtifactError(f"Processed Parquets disagree on {column}")
        values = [clean(row[column]) for column in EMAIL_COLUMNS]
        values.insert(EMAIL_COLUMNS.index("date") + 1, parse_date(clean(row["date"])))
        yield (*values, clustered_row["duplicate_cluster_id"])
    if remaining:
        raise ArtifactError("Clustered artifact contains email IDs absent from emails.parquet")


def pair_rows(path, clustered):
    columns = ["email_id_a", "email_id_b", "source_a", "source_b", "similarity"]
    for row in parquet_rows(path, columns):
        first, second = row["email_id_a"], row["email_id_b"]
        if (clustered[first]["source"] != row["source_a"]
                or clustered[second]["source"] != row["source_b"]
                or clustered[first]["duplicate_cluster_id"] != clustered[second]["duplicate_cluster_id"]):
            raise ArtifactError("Duplicate pair disagrees with source or cluster membership")
        yield (*sorted((first, second)), row["similarity"])


def require(path):
    if not path.is_file():
        raise ArtifactError(f"Missing required artifact: {path}")
    return path


def id_hash(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def partitions(rows, clustered, label_column, roles):
    membership = {}
    for row in rows:
        email_id = row["email_id"]
        email = clustered[email_id]
        role = row["partition"]
        if (role not in roles or email_id in membership
                or email["source"] != row["source"] or email[label_column] != int(row["target"])):
            raise ArtifactError("Invalid partition, duplicate membership, or mismatched source/target")
        membership[email_id] = role
    return membership


def load_split(cursor, results, summary, config, clustered):
    split_id = summary["split_id"]
    strategy = summary["strategy"]
    label_column = summary["label_column"]
    path = require(results / "splits" / f"{split_id}.csv")
    members = partitions(csv_rows(path), clustered, label_column, {"train", "test"})
    train_hash, test_hash = (
        id_hash(email for email, role in members.items() if role == partition)
        for partition in ("train", "test")
    )
    if set(members.values()) != {"train", "test"}:
        raise ArtifactError("Base split must contain both partitions")
    seed = int(config["seed"])
    split_config = dict(strategy=strategy, seed=seed, label_column=label_column,
                        train_ids_hash=train_hash, test_ids_hash=test_hash)
    expected_id = hashlib.sha256(json.dumps(split_config, sort_keys=True).encode("utf-8")).hexdigest()[:20]
    if split_id != expected_id:
        raise ArtifactError(f"Saved IDs do not reproduce split ID {split_id}")

    policy = "allow" if strategy == "random" else (
        "exclude_test" if summary["mode"] == "cross" else "grouped"
    )
    columns = "split_id strategy seed label_column overlap_policy train_ids_hash test_ids_hash".split()
    load_rows(cursor, "splits", columns, ["split_id"],
            [(split_id, strategy, seed, label_column, policy, train_hash, test_hash)])

    group_column = GROUP_COLUMNS[strategy]
    groups = {}
    for email_id, role in members.items():
        group = clustered[email_id][group_column]
        if groups.setdefault(group, role) != role:
            raise ArtifactError(f"Leakage group crosses partitions in {split_id}")
    load_rows(cursor, "split_groups", ["split_id", "leakage_group", "partition"],
            ["split_id", "leakage_group"], ((split_id, group, role) for group, role in groups.items()))
    load_rows(cursor, "split_membership", ["split_id", "email_id", "target", "partition", "leakage_group"],
            ["split_id", "email_id"], (
                (split_id, email_id, clustered[email_id][label_column], role,
                clustered[email_id][group_column]) for email_id, role in members.items()
            ))
    return members


def prediction_rows(path, experiment_id, test_ids, clustered, label_column, counts):
    seen = set()
    for row in csv_rows(path):
        email_id = row["email_id"]
        actual, predicted = int(row["actual_label"]), int(row["predicted_label"])
        if (row["experiment_id"] != experiment_id or email_id not in test_ids or email_id in seen
                or row["source"] != clustered[email_id]["source"]
                or actual != clustered[email_id][label_column] or predicted not in (0, 1)):
            raise ArtifactError(f"Invalid prediction in {path.name}")
        probability = float(row["positive_probability"])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ArtifactError(f"Invalid probability in {path.name}")
        counts[actual, predicted] += 1
        seen.add(email_id)
        yield experiment_id, email_id, actual, predicted, probability
    if seen != test_ids:
        raise ArtifactError(f"Incomplete test predictions in {path.name}")


def validate_run_membership(base, members, clustered, config, summary):
    exp_id = summary["experiment_id"]
    roles = {role: {email for email, saved_role in members.items() if role == saved_role}
             for role in ("train", "validation", "test")}
    base_train = {email for email, role in base.items() if role == "train"}
    base_test = set(base) - base_train
    fit, validation, test = (roles[role] for role in ("train", "validation", "test"))
    if test != base_test or not (fit | validation) <= base_train:
        raise ArtifactError(f"Experiment roles disagree with base split for {exp_id}")
    if "base_train_ids_hash" in config and config["base_train_ids_hash"] != id_hash(base_train):
        raise ArtifactError(f"Wrong base training hash for {exp_id}")
    neural = is_neural(summary["model"])
    if neural or validation or "validation_records" in config:
        if (not validation or config.get("validation_records") != len(validation)
                or config.get("validation_ids_hash") != id_hash(validation)
                or config.get("base_train_ids_hash") != id_hash(base_train)):
            raise ArtifactError(f"Validation metadata disagrees with membership for {exp_id}")
        if summary.get("validation_records") and float(summary["validation_records"]) != len(validation):
            raise ArtifactError(f"CSV validation count disagrees with membership for {exp_id}")
        for column in ("duplicate_cluster_id", "text_hash"):
            groups = {}
            for email, role in members.items():
                group = clustered[email][column]
                if groups.setdefault(group, role) != role:
                    raise ArtifactError(f"{column} crosses neural partitions for {exp_id}")
        if config.get("condition", "original") == "original":
            omitted = base_train - fit - validation
            if config.get("conflicting_cluster_policy") == "exclude_fit":
                labels = {}
                for email in base_train - validation:
                    row = clustered[email]
                    labels.setdefault(row["duplicate_cluster_id"], set()).add(row[summary["label_column"]])
                expected = {email for email in base_train - validation
                            if len(labels[clustered[email]["duplicate_cluster_id"]]) > 1}
            else:
                expected = set()
            if omitted != expected:
                raise ArtifactError(f"Original neural fit does not cover its eligible pool for {exp_id}")
    return fit, test


def is_neural(model):
    return model.lower() == "mlp" or any(
        name in model.lower() for name in ("bert", "transformer", "roberta")
    )


def verify_prediction_metrics(summary, counts):
    tn, fp, fn, tp = (counts[pair] for pair in ((0, 0), (0, 1), (1, 0), (1, 1)))
    both = bool(tn + fp and fn + tp)

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    positive_f1 = ratio(2 * tp, 2 * tp + fp + fn)
    expected = {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / (tn + fp + fn + tp),
        "precision": ratio(tp, tp + fp) if both else None,
        "recall": ratio(tp, tp + fn) if tp + fn else None,
        "f1": positive_f1 if both else None,
        "macro_f1": (positive_f1 + ratio(2 * tn, 2 * tn + fp + fn)) / 2 if both else None,
        "false_negative_rate": ratio(fn, fn + tp) if fn + tp else None,
    }
    for name, verification in expected.items():
        if name not in summary:
            continue
        value = clean(float(summary[name])) if summary[name] else None
        if (value is None) != (verification is None) or (
            value is not None and not math.isclose(value, verification, rel_tol=1e-8, abs_tol=1e-10)
        ):
            raise ArtifactError(f"Metric {name} disagrees with predictions for {summary['experiment_id']}")


def load_experiments(cursor, results, metrics_path, clustered):
    splits = {}
    seen_experiments = set()
    for summary in csv_rows(metrics_path):
        exp_id, split_id = summary["experiment_id"], summary["split_id"]
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", value or "") for value in (exp_id, split_id)):
            raise ArtifactError("Invalid experiment or split identifier")
        if exp_id in seen_experiments:
            raise ArtifactError(f"Duplicate experiment ID: {exp_id}")
        seen_experiments.add(exp_id)
        path = require(results / "predictions" / f"{exp_id}.json")
        config = json.loads(path.read_text(encoding="utf-8"))
        for field in ("split_id", "model", "strategy", "label_column", "mode", "experiment"):
            if config[field] != summary[field]:
                raise ArtifactError(f"Config and metrics disagree on {field} for {exp_id}")
        if config.get("experiment_id", exp_id) != exp_id:
            raise ArtifactError(f"Config experiment ID does not match {exp_id}")
        signature = (summary["strategy"], summary["label_column"], summary["mode"], int(config["seed"]))
        if split_id not in splits:
            splits[split_id] = (signature, load_split(cursor, results, summary, config, clustered))
        saved_signature, base = splits[split_id]
        if saved_signature != signature:
            raise ArtifactError(f"Conflicting metadata for split {split_id}")

        if summary.get("balanced", "").lower() == "true":
            raise ArtifactError("Balanced experiments require a separate resampling representation")
        membership_path = results / "splits" / f"{exp_id}_membership.csv"
        label_column = summary["label_column"]
        dedup, sampling = summary.get("deduplication_method") or None, summary.get("sampling_method") or None
        # pandas serializes this nullable integer as e.g. "42.0".
        sampling_value = summary.get("sampling_seed")
        sampling_seed = None
        if sampling_value:
            try:
                parsed_seed = Decimal(sampling_value)
            except InvalidOperation as error:
                raise ArtifactError(f"Invalid sampling seed for {exp_id}") from error
            if not parsed_seed.is_finite() or parsed_seed != parsed_seed.to_integral_value():
                raise ArtifactError(f"Invalid sampling seed for {exp_id}")
            sampling_seed = int(parsed_seed)
            if config.get("sampling_seed") != sampling_seed:
                raise ArtifactError(f"Config and metrics disagree on sampling seed for {exp_id}")
        if membership_path.is_file():
            rows = list(csv_rows(membership_path))
            if any(row["experiment_id"] != exp_id or row["split_id"] != split_id for row in rows):
                raise ArtifactError(f"Wrong IDs in {membership_path.name}")
            members = partitions(rows, clustered, label_column, {"train", "validation", "test"})
        elif dedup not in (None, "none") or sampling or is_neural(summary["model"]):
            require(membership_path)
        else:
            members = base
        fit_ids, test_ids = validate_run_membership(base, members, clustered, config, summary)
        fit_distribution = Counter((clustered[email]["source"], clustered[email][label_column])
                                   for email in fit_ids)
        if "fit_distribution" in config:
            expected = {(row["source"], row["target"]): row["records"]
                        for row in config["fit_distribution"]}
            if fit_distribution != expected:
                raise ArtifactError(f"Fit source/label counts disagree for {exp_id}")
        if (len(fit_ids) != int(summary["train_records"]) or len(test_ids) != int(summary["test_records"])
                or id_hash(fit_ids) != config["train_ids_hash"] or id_hash(test_ids) != config["test_ids_hash"]):
            raise ArtifactError(f"Membership does not match recorded counts/hashes for {exp_id}")

        columns = "experiment_id split_id experiment model mode deduplication_method sampling_method sampling_seed config".split()
        load_rows(cursor, "experiments", columns, ["experiment_id"], [
            (exp_id, split_id, summary["experiment"], summary["model"], summary["mode"], dedup,
            sampling, sampling_seed, Jsonb(config))
        ])
        load_rows(cursor, "experiment_membership", ["experiment_id", "split_id", "email_id", "partition"],
                ["experiment_id", "email_id"], (
                    (exp_id, split_id, email, role) for email, role in members.items()
                ))
        counts = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
        predictions = require(results / "predictions" / f"{exp_id}.csv")
        columns = "experiment_id email_id actual_label predicted_label positive_probability".split()
        load_rows(cursor, "predictions", columns, ["experiment_id", "email_id"],
                prediction_rows(predictions, exp_id, test_ids, clustered, label_column, counts))
        verify_prediction_metrics(summary, counts)
        load_rows(cursor, "metrics", ["experiment_id", "metric", "value"], ["experiment_id", "metric"],
                ((exp_id, metric, clean(float(summary[metric])) if summary[metric] else None)
                for metric in METRIC_COLUMNS if metric in summary))
    if not seen_experiments:
        raise ArtifactError(f"No experiments in {metrics_path}")


def ingest(connection, processed, results, metrics_path):
    base = require(processed / "emails.parquet")
    clustered_path = require(processed / "emails_clustered.parquet")
    features = require(processed / "email_features.parquet")
    pairs = require(processed / "duplicate_pairs.parquet")
    require(metrics_path)
    cluster_columns = "email_id source source_row text_hash label canonical_label duplicate_cluster_id".split()
    clustered = {}
    for row in parquet_rows(clustered_path, cluster_columns):
        if row["email_id"] in clustered:
            raise ArtifactError("Duplicate ID in clustered Parquet")
        clustered[row["email_id"]] = row
    with connection.transaction(), connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(21012010)")
        load_rows(cursor, "datasets", ["source"], ["source"],
                ((source,) for source in {row["source"] for row in clustered.values()}))
        load_rows(cursor, "duplicate_clusters", ["duplicate_cluster_id"], ["duplicate_cluster_id"],
                ((group,) for group in {row["duplicate_cluster_id"] for row in clustered.values()}))
        columns = [column if column != "date" else "date_raw" for column in EMAIL_COLUMNS]
        columns.insert(columns.index("date_raw") + 1, "sent_at")
        load_rows(cursor, "emails", columns + ["duplicate_cluster_id"], ["email_id"], email_rows(base, clustered))
        load_rows(cursor, "duplicate_pairs", ["email_id_a", "email_id_b", "similarity"],
                ["email_id_a", "email_id_b"], pair_rows(pairs, clustered))

        # Validate coverage against the input snapshot, even on a rerun.
        feature_ids = set()

        def feature_rows():
            for row in parquet_rows(features, FEATURE_COLUMNS):
                feature_ids.add(row["email_id"])
                yield tuple(clean(row[column]) for column in FEATURE_COLUMNS)

        load_rows(cursor, "email_features", FEATURE_COLUMNS, ["email_id"], feature_rows())
        if feature_ids != clustered.keys():
            raise ArtifactError("Feature IDs differ from the input email IDs")
        load_experiments(cursor, results, metrics_path, clustered)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=root / "data" / "processed")
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--metrics", type=Path, help="Defaults to metrics.csv inside --results")
    args = parser.parse_args()
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        parser.error("Set DATABASE_URL for the project database")
    try:
        with psycopg.connect(database_url) as connection:
            ingest(connection, args.processed, args.results, args.metrics or args.results / "metrics.csv")
    except ArtifactError as error:
        parser.exit(1, f"Ingestion failed: {error}\n")
    except (ValueError, KeyError, OSError, OverflowError) as error:
        # Avoid echoing any parsed email field.
        if isinstance(error, KeyError):
            parser.exit(1, "Ingestion failed: unknown ID or missing artifact field\n")
        parser.exit(1, f"Ingestion failed: {type(error).__name__}. Check artifact format and coverage.\n")
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL ingestion failed: {type(error).__name__} "
                    f"(SQLSTATE {error.sqlstate or 'unavailable'}). Transaction rolled back.\n")
    print("CS210 ingestion complete")


if __name__ == "__main__":
    main()
