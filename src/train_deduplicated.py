import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SPLITS = RESULTS / "splits"
PREDICTIONS = RESULTS / "predictions"

SEED = 42
MAX_FEATURES = 10000
RF_TREES = 50
RF_MAX_DEPTH = 40
JOBS = 4

MODELS = ["lr", "nb", "rf"]


def hash_ids(ids):
    content = "\n".join(sorted(str(x) for x in ids))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def make_id(config):
    content = json.dumps(config, sort_keys=True)
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()[:20]


def load_original_split():
    metrics = pd.read_csv(RESULTS / "metrics.csv")

    baseline = metrics[
        (metrics["experiment"] == "pooled")
        & (metrics["strategy"] == "near")
        & (metrics["label_column"] == "label")
        & (metrics["engineered"] == False)
        & (metrics["balanced"] == False)
        & (metrics["preprocessing"] == "standard")
        & (metrics["max_features"] == MAX_FEATURES)
        & (metrics["rf_trees"] == RF_TREES)
        & (metrics["rf_max_depth"] == RF_MAX_DEPTH)
    ].copy()

    if baseline.empty:
        raise RuntimeError(
            "Original pooled near-aware baseline not found."
        )

    if baseline["split_id"].nunique() != 1:
        raise RuntimeError(
            "Multiple baseline splits found. "
            "Cannot determine the original split."
        )

    split_id = str(baseline["split_id"].iloc[0])

    if set(baseline["model"]) != set(MODELS):
        raise RuntimeError(
            "Baseline results for all three models are required."
        )

    membership_path = SPLITS / f"{split_id}.csv"

    if not membership_path.exists():
        raise FileNotFoundError(membership_path)

    membership = pd.read_csv(membership_path)

    emails = pd.read_parquet(
        PROCESSED / "emails_clustered.parquet"
    )

    if membership["email_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate email IDs in original split."
        )

    data = membership[
        ["email_id", "partition", "target"]
    ].merge(
        emails,
        on="email_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not data["_merge"].eq("both").all():
        raise RuntimeError(
            "Some split records were not found in the email data."
        )

    data = data.drop(columns="_merge")

    if not data["target"].eq(data["label"]).all():
        raise RuntimeError(
            "Saved targets do not match supplied labels."
        )

    train = data[
        data["partition"] == "train"
    ].copy()

    test = data[
        data["partition"] == "test"
    ].copy()

    expected_train = int(
        baseline["train_records"].iloc[0]
    )

    expected_test = int(
        baseline["test_records"].iloc[0]
    )

    assert len(train) == expected_train
    assert len(test) == expected_test

    assert not set(train["email_id"]).intersection(
        test["email_id"]
    )

    assert not set(train["text_hash"]).intersection(
        test["text_hash"]
    )

    assert not set(
        train["duplicate_cluster_id"]
    ).intersection(
        test["duplicate_cluster_id"]
    )

    if data["duplicate_cluster_id"].isna().any():
        raise RuntimeError("Missing duplicate cluster IDs.")

    return split_id, train, test, baseline


def deduplicate_training(train):
    original_count = len(train)

    label_counts = train.groupby(
        "duplicate_cluster_id"
    )["target"].nunique()

    conflicting_clusters = set(
        label_counts[label_counts > 1].index
    )

    conflict_mask = train[
        "duplicate_cluster_id"
    ].isin(conflicting_clusters)

    conflicting_records = int(conflict_mask.sum())

    clean = train.loc[~conflict_mask].copy()

    # Prefer records with complete subject/body fields.
    clean["missing_fields"] = (
        clean["missing_subject"].astype(int)
        + clean["missing_body"].astype(int)
    )

    # Deterministic representative selection.
    # Do not use test performance to select records.
    clean = clean.sort_values(
        [
            "duplicate_cluster_id",
            "missing_fields",
            "email_id",
        ]
    )

    deduplicated = clean.drop_duplicates(
        subset="duplicate_cluster_id",
        keep="first",
    ).copy()

    deduplicated = deduplicated.drop(
        columns="missing_fields"
    )

    redundant_records = len(clean) - len(deduplicated)

    assert deduplicated[
        "duplicate_cluster_id"
    ].is_unique

    assert deduplicated["target"].nunique() == 2

    summary = {
        "original_training_records": original_count,
        "conflicting_training_clusters": len(
            conflicting_clusters
        ),
        "conflicting_training_records_removed":
            conflicting_records,
        "redundant_training_records_removed":
            redundant_records,
        "deduplicated_training_records":
            len(deduplicated),
        "total_training_records_removed":
            original_count - len(deduplicated),
        "training_reduction_percent":
            100 * (
                original_count - len(deduplicated)
            ) / original_count,
    }

    return deduplicated, summary


def make_model(name):
    if name == "lr":
        return LogisticRegression(
            max_iter=1000,
            random_state=SEED,
        )

    if name == "nb":
        return MultinomialNB(alpha=1.0)

    if name == "rf":
        return RandomForestClassifier(
            n_estimators=RF_TREES,
            max_depth=RF_MAX_DEPTH,
            max_features="sqrt",
            n_jobs=JOBS,
            random_state=SEED,
        )

    raise ValueError(f"Unknown model: {name}")


def save_metrics(rows):
    path = RESULTS / "metrics.csv"

    new = pd.DataFrame(rows)

    if path.exists():
        old = pd.read_csv(path)

        old = old[
            ~old["experiment_id"].isin(
                new["experiment_id"]
            )
        ]

        combined = pd.concat(
            [old, new],
            ignore_index=True,
        )
    else:
        combined = new

    combined.to_csv(path, index=False)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CS210 CONTROLLED DEDUPLICATED TRAINING")
    print("=" * 60)

    print(
        "WARNING: Preliminary supplied-label "
        "classification experiment"
    )

    split_id, original_train, test, baseline = (
        load_original_split()
    )

    print(f"\nOriginal split ID: {split_id}")
    print(f"Original training records: {len(original_train):,}")
    print(f"Fixed testing records: {len(test):,}")

    train, summary = deduplicate_training(
        original_train
    )

    summary["split_id"] = split_id
    summary["test_records"] = len(test)

    summary["original_train_positive_rate"] = float(
        original_train["target"].mean()
    )

    summary["deduplicated_train_positive_rate"] = float(
        train["target"].mean()
    )

    summary["test_positive_rate"] = float(
        test["target"].mean()
    )

    print("\nDEDUPLICATION SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    pd.DataFrame([summary]).to_csv(
        RESULTS / "deduplicated_training_summary.csv",
        index=False,
    )

    source_counts = pd.concat(
        [
            original_train.groupby("source")
            .size()
            .rename("original_records"),

            train.groupby("source")
            .size()
            .rename("retained_records"),
        ],
        axis=1,
    ).fillna(0).astype(int)

    source_counts["removed_records"] = (
        source_counts["original_records"]
        - source_counts["retained_records"]
    )

    source_counts["retained_percent"] = (
        100 * source_counts["retained_records"]
        / source_counts["original_records"]
    )

    source_counts.to_csv(
        RESULTS / "deduplicated_training_sources.csv"
    )

    print("\nPER-SOURCE RETENTION")
    print(source_counts.to_string())

    exact_overlap = len(
        set(train["text_hash"]).intersection(
            test["text_hash"]
        )
    )

    near_overlap = len(
        set(train["duplicate_cluster_id"]).intersection(
            test["duplicate_cluster_id"]
        )
    )

    assert exact_overlap == 0
    assert near_overlap == 0

    print(f"\nExact hash overlap: {exact_overlap}")
    print(f"Near cluster overlap: {near_overlap}")

    print("\nFitting TF-IDF on deduplicated training records...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_train = vectorizer.fit_transform(
        train["text"].fillna("")
    )

    X_test = vectorizer.transform(
        test["text"].fillna("")
    )

    y_train = train["target"].astype(int).to_numpy()
    y_test = test["target"].astype(int).to_numpy()

    print(f"Training matrix: {X_train.shape}")
    print(f"Testing matrix: {X_test.shape}")

    membership = pd.concat(
        [
            train[
                ["email_id", "source", "target"]
            ].assign(partition="train"),

            test[
                ["email_id", "source", "target"]
            ].assign(partition="test"),
        ],
        ignore_index=True,
    )

    rows = []

    for name in MODELS:
        config = {
            "split_id": split_id,
            "experiment": "pooled_deduplicated",
            "mode": "pooled",
            "strategy": "near",
            "model": name,
            "label_column": "label",
            "seed": SEED,
            "max_features": MAX_FEATURES,
            "rf_trees": RF_TREES,
            "rf_max_depth": RF_MAX_DEPTH,
            "engineered": False,
            "balance": False,
            "preprocessing": "standard",
            "deduplication_method":
                "one_representative_per_near_cluster",
            "conflicting_cluster_policy": "exclude",
            "representative_policy":
                "fewest_missing_fields_then_email_id",
            "train_sources": sorted(
                train["source"].unique().tolist()
            ),
            "test_sources": sorted(
                test["source"].unique().tolist()
            ),
            "train_ids_hash": hash_ids(
                train["email_id"]
            ),
            "test_ids_hash": hash_ids(
                test["email_id"]
            ),
        }

        experiment_id = make_id(config)

        print("\n" + "=" * 60)
        print(f"Training {name.upper()}...")
        print("=" * 60)

        model = make_model(name)

        start = time.perf_counter()
        model.fit(X_train, y_train)
        training_seconds = time.perf_counter() - start

        predicted = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predicted,
            labels=[0, 1],
        ).ravel()

        row = {
            "experiment_id": experiment_id,
            "split_id": split_id,
            "experiment": "pooled_deduplicated",
            "model": name,
            "mode": "pooled",
            "strategy": "near",
            "label_column": "label",
            "train_sources": ",".join(
                config["train_sources"]
            ),
            "test_sources": ",".join(
                config["test_sources"]
            ),
            "train_records": len(train),
            "test_records": len(test),
            "train_positive_rate": float(y_train.mean()),
            "test_positive_rate": float(y_test.mean()),
            "balanced_train_records": len(train),
            "engineered": False,
            "balanced": False,
            "preprocessing": "standard",
            "max_features": MAX_FEATURES,
            "rf_trees": RF_TREES,
            "rf_max_depth": RF_MAX_DEPTH,
            "exact_overlap": exact_overlap,
            "near_overlap": near_overlap,
            "accuracy": accuracy_score(
                y_test, predicted
            ),
            "precision": precision_score(
                y_test, predicted, zero_division=0
            ),
            "recall": recall_score(
                y_test, predicted, zero_division=0
            ),
            "f1": f1_score(
                y_test, predicted, zero_division=0
            ),
            "macro_f1": f1_score(
                y_test,
                predicted,
                average="macro",
                zero_division=0,
            ),
            "average_precision": average_precision_score(
                y_test, probabilities
            ),
            "roc_auc": roc_auc_score(
                y_test, probabilities
            ),
            "false_negative_rate": (
                fn / (fn + tp)
                if fn + tp > 0
                else np.nan
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "training_seconds": training_seconds,
            "deduplication_method":
                config["deduplication_method"],
            "original_train_records": len(original_train),
            "removed_train_records":
                len(original_train) - len(train),
        }

        predictions = pd.DataFrame({
            "email_id": test["email_id"].to_numpy(),
            "source": test["source"].to_numpy(),
            "experiment_id": experiment_id,
            "actual_label": y_test,
            "predicted_label": predicted,
            "positive_probability": probabilities,
        })

        predictions.to_csv(
            PREDICTIONS / f"{experiment_id}.csv",
            index=False,
        )

        # Verify identical test membership and targets
        # against the original model's predictions.
        original_id = baseline.loc[
            baseline["model"] == name,
            "experiment_id",
        ].iloc[0]

        original_predictions = pd.read_csv(
            PREDICTIONS / f"{original_id}.csv"
        )

        original_targets = original_predictions.set_index(
            "email_id"
        )["actual_label"].sort_index()

        current_targets = predictions.set_index(
            "email_id"
        )["actual_label"].sort_index()

        pd.testing.assert_series_equal(
            original_targets,
            current_targets,
            check_dtype=False,
        )

        with open(
            PREDICTIONS / f"{experiment_id}.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(config, file, indent=2)

        # Save actual experiment membership separately
        # without overwriting the original shared split.
        membership.assign(
            experiment_id=experiment_id,
            split_id=split_id,
        ).to_csv(
            SPLITS / f"{experiment_id}_membership.csv",
            index=False,
        )

        rows.append(row)
        save_metrics([row])

        print(f"\n{name.upper()} RESULTS")

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "roc_auc",
            "false_negative_rate",
        ]:
            print(f"{metric}: {row[metric]:.4f}")

        print("\nConfusion matrix:")
        print(np.array([[tn, fp], [fn, tp]]))

        print(f"Training time: {training_seconds:.2f}s")

    deduplicated_results = pd.DataFrame(rows)

    comparison = baseline[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "roc_auc",
            "training_seconds",
            "train_records",
            "test_records",
        ]
    ].merge(
        deduplicated_results[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "macro_f1",
                "roc_auc",
                "training_seconds",
                "train_records",
                "test_records",
            ]
        ],
        on="model",
        suffixes=("_baseline", "_deduplicated"),
        validate="one_to_one",
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "roc_auc",
    ]:
        comparison[f"{metric}_change_pp"] = 100 * (
            comparison[f"{metric}_deduplicated"]
            - comparison[f"{metric}_baseline"]
        )

    comparison["training_time_change_percent"] = (
        100 * (
            comparison["training_seconds_deduplicated"]
            - comparison["training_seconds_baseline"]
        )
        / comparison["training_seconds_baseline"]
    )

    comparison.to_csv(
        RESULTS / "deduplicated_training_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("CONTROLLED COMPARISON")
    print("=" * 60)

    print(
        comparison[
            [
                "model",
                "accuracy_baseline",
                "accuracy_deduplicated",
                "accuracy_change_pp",
                "f1_baseline",
                "f1_deduplicated",
                "f1_change_pp",
                "training_time_change_percent",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print("  results/deduplicated_training_summary.csv")
    print("  results/deduplicated_training_sources.csv")
    print("  results/deduplicated_training_comparison.csv")
    print("  results/metrics.csv (updated)")
    print("  results/predictions/ (new experiment files)")
    print("  results/splits/ (experiment membership files)")

    print("\nDeduplicated training completed successfully.")


if __name__ == "__main__":
    main()