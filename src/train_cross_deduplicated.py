"""Controlled training deduplication under cross-source evaluation."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.train import ROOT

from src.train_deduplicated import (
    RESULTS,
    SPLITS,
    PREDICTIONS,
    SEED,
    MAX_FEATURES,
    RF_TREES,
    RF_MAX_DEPTH,
    MODELS,
    hash_ids,
    make_id,
    make_model,
    save_metrics,
    deduplicate_training,
)

from src.train_size_matched import (
    sample_matched_training,
    validate_test_partition,
    verify_original_predictions,
    distribution,
)


PROCESSED = ROOT / "data" / "processed"

EXPERIMENTS = {
    "pooled": "pooled",
    "ceas-to-enron": "cross_ceas_to_enron",
    "enron-to-ceas": "cross_enron_to_ceas",
    "five-to-spamassassin":
        "cross_ceas_enron_ling_nazario_nigerian_fraud_to_spamassassin",
}

CROSS_SPLITS = [
    "ceas-to-enron",
    "enron-to-ceas",
    "five-to-spamassassin",
]

SAMPLING_SEEDS = [42, 43, 44, 45, 46]

METRIC_NAMES = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "average_precision",
    "roc_auc",
    "false_negative_rate",
    "training_seconds",
]


def load_base(name):
    metrics = pd.read_csv(RESULTS / "metrics.csv")

    baseline = metrics.loc[
        metrics["experiment"].eq(EXPERIMENTS[name])
        & metrics["strategy"].eq("near")
        & metrics["model"].isin(MODELS)
        & metrics["label_column"].eq("label")
        & metrics["preprocessing"].eq("standard")
        & metrics["engineered"].eq(False)
        & metrics["balanced"].eq(False)
        & metrics["max_features"].eq(MAX_FEATURES)
        & metrics["rf_trees"].eq(RF_TREES)
        & metrics["rf_max_depth"].eq(RF_MAX_DEPTH)
    ].copy()

    if "deduplication_method" in baseline:
        baseline = baseline.loc[
            baseline["deduplication_method"].isna()
            | baseline["deduplication_method"].eq("none")
        ]

    if "sampling_method" in baseline:
        baseline = baseline.loc[
            baseline["sampling_method"].isna()
            | baseline["sampling_method"].eq("none")
        ]

    if len(baseline) != len(MODELS):
        raise ValueError(f"Invalid baseline rows for {name}")

    if set(baseline["model"]) != set(MODELS):
        raise ValueError("Missing baseline models.")

    if baseline["split_id"].nunique() != 1:
        raise ValueError("Baseline split IDs disagree.")

    split_id = str(baseline["split_id"].iloc[0])

    members = pd.read_csv(SPLITS / f"{split_id}.csv")

    if not members["email_id"].is_unique:
        raise ValueError("Duplicate IDs in base split.")

    if set(members["partition"]) != {"train", "test"}:
        raise ValueError("Invalid partition roles.")

    emails = pd.read_parquet(
        PROCESSED / "emails_clustered.parquet",
        columns=[
            "email_id",
            "source",
            "label",
            "text",
            "text_hash",
            "duplicate_cluster_id",
            "missing_subject",
            "missing_body",
        ],
    )

    data = members.merge(
        emails,
        on="email_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_data"),
    )

    required = [
        "label",
        "text",
        "text_hash",
        "duplicate_cluster_id",
    ]

    if data[required].isna().any().any():
        raise ValueError("Missing processed records.")

    if not data["target"].eq(data["label"]).all():
        raise ValueError("Saved labels disagree.")

    if not data["source"].eq(data["source_data"]).all():
        raise ValueError("Saved sources disagree.")

    train = data.loc[
        data["partition"].eq("train")
    ].reset_index(drop=True)

    test = data.loc[
        data["partition"].eq("test")
    ].reset_index(drop=True)

    for _, row in baseline.iterrows():
        config = json.loads(
            (
                PREDICTIONS / f"{row['experiment_id']}.json"
            ).read_text(encoding="utf-8")
        )

        if hash_ids(train["email_id"]) != config["train_ids_hash"]:
            raise ValueError("Original training membership changed.")

        if hash_ids(test["email_id"]) != config["test_ids_hash"]:
            raise ValueError("Original testing membership changed.")

        if len(train) != int(row["train_records"]):
            raise ValueError("Training count mismatch.")

        if len(test) != int(row["test_records"]):
            raise ValueError("Testing count mismatch.")

    validate_test_partition(train, test)

    if train["target"].nunique() != 2:
        raise ValueError("Training requires both classes.")

    if test["target"].nunique() != 2:
        raise ValueError("Testing requires both classes.")

    return train, test, baseline, split_id


def text_matrices(train, test):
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

    return X_train, X_test


def evaluate_models(
    name,
    train,
    test,
    baseline,
    split_id,
    condition,
    original_count,
    sampling_seed=None,
    representative_policy=None,
    matrices=None,
):
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    if not train["email_id"].is_unique:
        raise ValueError("Duplicate training IDs.")

    if not test["email_id"].is_unique:
        raise ValueError("Duplicate testing IDs.")

    exact_overlap, near_overlap = validate_test_partition(
        train, test
    )

    if train["target"].nunique() != 2:
        raise ValueError("Training requires both classes.")

    features_only = condition == "features_only"

    deduplication_method = (
        "one_representative_per_near_cluster"
        if condition in (
            "deduplicated",
            "representative_sensitivity",
        )
        else "none"
    )

    sampling_method = (
        "source_label_size_matched_random"
        if condition == "size_matched"
        else None
    )

    experiment = f"{EXPERIMENTS[name]}_{condition}"

    print("\n" + "=" * 60)
    print("EXPERIMENT:", experiment)
    print("Sampling seed:", sampling_seed)
    print("Representative policy:", representative_policy)
    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Exact overlap:", exact_overlap)
    print("Near overlap:", near_overlap)
    print("=" * 60, flush=True)

    if matrices is None:
        X_train, X_test = text_matrices(train, test)
    else:
        X_train, X_test = matrices

    if X_train.shape[0] != len(train):
        raise ValueError("Training matrix length mismatch.")

    if X_test.shape[0] != len(test):
        raise ValueError("Testing matrix length mismatch.")

    y_train = train["target"].astype(int).to_numpy()
    y_test = test["target"].astype(int).to_numpy()

    rows = []

    for model_name in MODELS:
        config = {
            "split_id": split_id,
            "experiment": experiment,
            "mode": "pooled" if name == "pooled" else "cross",
            "strategy": "near",
            "model": model_name,
            "label_column": "label",
            "seed": SEED,
            "max_features": MAX_FEATURES,
            "rf_trees": RF_TREES,
            "rf_max_depth": RF_MAX_DEPTH,
            "engineered": features_only,
            "balance": False,
            "preprocessing": "standard",
            "feature_mode": (
                "structural_only" if features_only else "tfidf"
            ),
            "deduplication_method": deduplication_method,
            "sampling_method": sampling_method,
            "sampling_seed": sampling_seed,
            "representative_policy": representative_policy,
            "conflicting_cluster_policy": (
                "retain" if features_only else "exclude"
            ),
            "train_sources": sorted(
                train["source"].unique().tolist()
            ),
            "test_sources": sorted(
                test["source"].unique().tolist()
            ),
            "train_ids_hash": hash_ids(train["email_id"]),
            "test_ids_hash": hash_ids(test["email_id"]),
        }

        experiment_id = make_id(config)

        model = make_model(model_name)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        training_seconds = time.perf_counter() - start

        predicted = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]

        if not np.isfinite(probability).all():
            raise ValueError("Invalid probabilities.")

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predicted,
            labels=[0, 1],
        ).ravel()

        predictions = test[
            ["email_id", "source"]
        ].assign(
            experiment_id=experiment_id,
            actual_label=y_test,
            predicted_label=predicted,
            positive_probability=probability,
        )

        verify_original_predictions(
            baseline,
            model_name,
            predictions,
        )

        row = {
            **config,
            "experiment_id": experiment_id,
            "train_sources": ",".join(config["train_sources"]),
            "test_sources": ",".join(config["test_sources"]),
            "train_records": len(train),
            "test_records": len(test),
            "train_positive_rate": float(y_train.mean()),
            "test_positive_rate": float(y_test.mean()),
            "balanced_train_records": len(train),
            "balanced": False,
            "exact_overlap": exact_overlap,
            "near_overlap": near_overlap,
            "original_train_records": original_count,
            "removed_train_records": original_count - len(train),
            "unique_training_clusters": int(
                train["duplicate_cluster_id"].nunique()
            ),
            "accuracy": accuracy_score(y_test, predicted),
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
                y_test, probability
            ),
            "roc_auc": roc_auc_score(
                y_test, probability
            ),
            "false_negative_rate": float(fn / (fn + tp)),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "training_seconds": training_seconds,
        }

        membership = pd.concat([
            train[
                ["email_id", "source", "target"]
            ].assign(partition="train"),

            test[
                ["email_id", "source", "target"]
            ].assign(partition="test"),

        ], ignore_index=True).assign(
            experiment_id=experiment_id,
            split_id=split_id,
        )

        predictions.to_csv(
            PREDICTIONS / f"{experiment_id}.csv",
            index=False,
        )

        (
            PREDICTIONS / f"{experiment_id}.json"
        ).write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )

        membership.to_csv(
            SPLITS / f"{experiment_id}_membership.csv",
            index=False,
        )

        save_metrics([row])
        rows.append(row)

        print(
            f"{model_name.upper()} | "
            f"Accuracy {row['accuracy']:.4f} | "
            f"F1 {row['f1']:.4f} | "
            f"FNR {row['false_negative_rate']:.4f} | "
            f"{training_seconds:.2f}s",
            flush=True,
        )

    return pd.DataFrame(rows)


def run_split(name):
    train, test, baseline, split_id = load_base(name)

    deduplicated, summary = deduplicate_training(train)

    if not deduplicated["duplicate_cluster_id"].is_unique:
        raise ValueError("Deduplication failed.")

    print("\nOriginal training count:", len(train))
    print("Deduplicated training count:", len(deduplicated))
    print("Deduplicated distribution:")
    print(distribution(deduplicated))

    dedup_results = evaluate_models(
        name,
        deduplicated,
        test,
        baseline,
        split_id,
        "deduplicated",
        len(train),
        representative_policy=(
            "fewest_missing_fields_then_email_id"
        ),
    )

    control_frames = []
    sampling_rows = []

    for seed in SAMPLING_SEEDS:
        matched = sample_matched_training(
            train,
            deduplicated,
            seed,
        )

        pd.testing.assert_series_equal(
            distribution(matched),
            distribution(deduplicated),
        )

        if len(matched) != len(deduplicated):
            raise ValueError("Matched size differs.")

        sampling_rows.append({
            "split": name,
            "sampling_seed": seed,
            "original_records": len(train),
            "deduplicated_records": len(deduplicated),
            "matched_records": len(matched),
            "matched_unique_clusters": int(
                matched["duplicate_cluster_id"].nunique()
            ),
        })

        control_frames.append(
            evaluate_models(
                name,
                matched,
                test,
                baseline,
                split_id,
                "size_matched",
                len(train),
                sampling_seed=seed,
            )
        )

    controls = pd.concat(
        control_frames,
        ignore_index=True,
    )

    comparisons = []

    for model_name in MODELS:
        base = baseline.loc[
            baseline["model"].eq(model_name)
        ].iloc[0]

        dedup = dedup_results.loc[
            dedup_results["model"].eq(model_name)
        ].iloc[0]

        matched = controls.loc[
            controls["model"].eq(model_name)
        ]

        if len(matched) != len(SAMPLING_SEEDS):
            raise ValueError("Missing matched repetitions.")

        for metric in METRIC_NAMES:
            mean = float(matched[metric].mean())
            value = float(dedup[metric])

            comparisons.append({
                "split": name,
                "model": model_name,
                "metric": metric,
                "baseline": float(base[metric]),
                "deduplicated": value,
                "matched_mean": mean,
                "matched_std": float(matched[metric].std()),
                "matched_min": float(matched[metric].min()),
                "matched_max": float(matched[metric].max()),
                "dedup_minus_matched": value - mean,
                "dedup_minus_matched_pp": (
                    100 * (value - mean)
                    if metric != "training_seconds"
                    else np.nan
                ),
                "control_repetitions": len(matched),
            })

    return (
        pd.concat(
            [dedup_results, controls],
            ignore_index=True,
        ),
        pd.DataFrame(comparisons),
        pd.DataFrame(sampling_rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--split",
        choices=["all", *CROSS_SPLITS],
        default="all",
    )

    args = parser.parse_args()

    names = (
        CROSS_SPLITS if args.split == "all"
        else [args.split]
    )

    result_frames = []
    comparison_frames = []
    sampling_frames = []

    for name in names:
        results, comparisons, sampling = run_split(name)

        result_frames.append(results)
        comparison_frames.append(comparisons)
        sampling_frames.append(sampling)

        # Save per-split summaries immediately.
        results.to_csv(
            RESULTS / f"cross_dedup_{name}_results.csv",
            index=False,
        )

        comparisons.to_csv(
            RESULTS / f"cross_dedup_{name}_comparison.csv",
            index=False,
        )

        sampling.to_csv(
            RESULTS / f"cross_dedup_{name}_sampling.csv",
            index=False,
        )

    if args.split == "all":
        pd.concat(
            result_frames, ignore_index=True
        ).to_csv(
            RESULTS / "cross_deduplication_results.csv",
            index=False,
        )

        pd.concat(
            comparison_frames, ignore_index=True
        ).to_csv(
            RESULTS / "cross_deduplication_comparison.csv",
            index=False,
        )

        pd.concat(
            sampling_frames, ignore_index=True
        ).to_csv(
            RESULTS / "cross_deduplication_sampling.csv",
            index=False,
        )

    print("\nCross-source controlled experiments completed.")
    print("Evaluations:", sum(map(len, result_frames)))


if __name__ == "__main__":
    main()