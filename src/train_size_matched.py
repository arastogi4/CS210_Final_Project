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
    load_original_split,
    deduplicate_training,
)


SAMPLING_SEEDS = [42, 43, 44, 45, 46]


def remove_conflicting_clusters(train):
    label_counts = train.groupby(
        "duplicate_cluster_id"
    )["target"].nunique()

    conflicting = set(
        label_counts[label_counts > 1].index
    )

    return train[
        ~train["duplicate_cluster_id"].isin(conflicting)
    ].copy()


def distribution(data):
    return data.groupby(
        ["source", "target"]
    ).size().sort_index()


def sample_matched_training(
    original_train,
    deduplicated_train,
    seed,
):
    # Apply the same conflicting-label policy
    # as the deduplicated experiment.
    eligible = remove_conflicting_clusters(
        original_train
    )

    target_counts = distribution(
        deduplicated_train
    )

    rng = np.random.default_rng(seed)

    samples = []

    for (source, label), count in target_counts.items():
        pool = eligible[
            (eligible["source"] == source)
            & (eligible["target"] == label)
        ]

        if len(pool) < count:
            raise RuntimeError(
                f"Insufficient records for "
                f"{source}, label {label}"
            )

        sampled = pool.sample(
            n=int(count),
            replace=False,
            random_state=int(
                rng.integers(0, 2**31 - 1)
            ),
        )

        samples.append(sampled)

    matched = pd.concat(
        samples,
        ignore_index=True,
    )

    matched = matched.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)

    # Verify the control has the same size,
    # source composition and class distribution.
    assert len(matched) == len(deduplicated_train)

    assert matched["email_id"].is_unique

    pd.testing.assert_series_equal(
        distribution(matched),
        distribution(deduplicated_train),
    )

    assert set(matched["email_id"]).issubset(
        set(original_train["email_id"])
    )

    return matched


def validate_test_partition(train, test):
    assert not set(train["email_id"]).intersection(
        test["email_id"]
    )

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

    return exact_overlap, near_overlap


def verify_original_predictions(
    baseline,
    name,
    predictions,
):
    original_id = baseline.loc[
        baseline["model"] == name,
        "experiment_id",
    ].iloc[0]

    original = pd.read_csv(
        PREDICTIONS / f"{original_id}.csv"
    )

    original_targets = original.set_index(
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


def run_control(
    train,
    test,
    split_id,
    sampling_seed,
    baseline,
    original_train_count,
):
    exact_overlap, near_overlap = (
        validate_test_partition(train, test)
    )

    print("\n" + "=" * 60)
    print(f"SIZE-MATCHED CONTROL: SEED {sampling_seed}")
    print("=" * 60)

    print(f"Training records: {len(train):,}")
    print(f"Testing records: {len(test):,}")

    print(
        "Unique training clusters: "
        f"{train['duplicate_cluster_id'].nunique():,}"
    )

    print(f"Exact hash overlap: {exact_overlap}")
    print(f"Near cluster overlap: {near_overlap}")

    print("\nTraining distribution:")
    print(distribution(train).to_string())

    print("\nFitting TF-IDF on training records...")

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
            "experiment": "pooled_size_matched",
            "mode": "pooled",
            "strategy": "near",
            "model": name,
            "label_column": "label",
            "seed": SEED,
            "sampling_seed": sampling_seed,
            "max_features": MAX_FEATURES,
            "rf_trees": RF_TREES,
            "rf_max_depth": RF_MAX_DEPTH,
            "engineered": False,
            "balance": False,
            "preprocessing": "standard",
            "deduplication_method": "none",
            "sampling_method":
                "source_label_size_matched_random",
            "conflicting_cluster_policy": "exclude",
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

        print(f"\nTraining {name.upper()}...")

        model = make_model(name)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        training_seconds = (
            time.perf_counter() - start
        )

        predicted = model.predict(X_test)

        probabilities = (
            model.predict_proba(X_test)[:, 1]
        )

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predicted,
            labels=[0, 1],
        ).ravel()

        row = {
            "experiment_id": experiment_id,
            "split_id": split_id,
            "experiment": "pooled_size_matched",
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
            "train_positive_rate": float(
                y_train.mean()
            ),
            "test_positive_rate": float(
                y_test.mean()
            ),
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
                y_test,
                predicted,
                zero_division=0,
            ),
            "recall": recall_score(
                y_test,
                predicted,
                zero_division=0,
            ),
            "f1": f1_score(
                y_test,
                predicted,
                zero_division=0,
            ),
            "macro_f1": f1_score(
                y_test,
                predicted,
                average="macro",
                zero_division=0,
            ),
            "average_precision":
                average_precision_score(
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
            "deduplication_method": "none",
            "sampling_method":
                config["sampling_method"],
            "sampling_seed": sampling_seed,
            "original_train_records":
                original_train_count,
            "removed_train_records":
                original_train_count - len(train),
            "unique_training_clusters": int(
                train["duplicate_cluster_id"].nunique()
            ),
        }

        predictions = pd.DataFrame({
            "email_id": test["email_id"].to_numpy(),
            "source": test["source"].to_numpy(),
            "experiment_id": experiment_id,
            "actual_label": y_test,
            "predicted_label": predicted,
            "positive_probability": probabilities,
        })

        verify_original_predictions(
            baseline,
            name,
            predictions,
        )

        predictions.to_csv(
            PREDICTIONS / f"{experiment_id}.csv",
            index=False,
        )

        with open(
            PREDICTIONS / f"{experiment_id}.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(config, file, indent=2)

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

        print(
            f"Training time: "
            f"{training_seconds:.2f}s"
        )

    return rows


def summarize_results(
    baseline,
    deduplicated_results,
    control_results,
):
    metrics = [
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

    summary = []

    for model in MODELS:
        base = baseline[
            baseline["model"] == model
        ].iloc[0]

        dedup = deduplicated_results[
            deduplicated_results["model"] == model
        ].iloc[0]

        controls = control_results[
            control_results["model"] == model
        ]

        assert len(controls) == len(SAMPLING_SEEDS)

        for metric in metrics:
            control_mean = float(
                controls[metric].mean()
            )

            control_std = float(
                controls[metric].std(ddof=1)
            )

            difference = (
                float(dedup[metric]) - control_mean
            )

            summary.append({
                "model": model,
                "metric": metric,
                "baseline": float(base[metric]),
                "deduplicated": float(dedup[metric]),
                "random_control_mean": control_mean,
                "random_control_std": control_std,
                "random_control_min": float(
                    controls[metric].min()
                ),
                "random_control_max": float(
                    controls[metric].max()
                ),
                "dedup_minus_random": difference,
                "dedup_minus_random_pp": (
                    100 * difference
                    if metric != "training_seconds"
                    else np.nan
                ),
                "control_repetitions":
                    len(controls),
            })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        RESULTS / "controlled_training_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("FINAL CONTROLLED COMPARISON")
    print("=" * 60)

    print(
        summary[
            summary["metric"].isin(
                ["accuracy", "f1", "macro_f1"]
            )
        ][
            [
                "model",
                "metric",
                "baseline",
                "deduplicated",
                "random_control_mean",
                "random_control_std",
                "dedup_minus_random_pp",
            ]
        ].to_string(index=False)
    )


def main():
    print("=" * 60)
    print("CS210 SIZE-MATCHED RANDOM CONTROL")
    print("=" * 60)

    print(
        "WARNING: Preliminary supplied-label "
        "classification experiments"
    )

    split_id, original_train, test, baseline = (
        load_original_split()
    )

    deduplicated_train, _ = (
        deduplicate_training(original_train)
    )

    metrics = pd.read_csv(
        RESULTS / "metrics.csv"
    )

    deduplicated_results = metrics[
        (metrics["experiment"] == "pooled_deduplicated")
        & (metrics["split_id"] == split_id)
    ].copy()

    if (
        len(deduplicated_results) != len(MODELS)
        or set(deduplicated_results["model"]) != set(MODELS)
    ):
        raise RuntimeError(
            "Run src.train_deduplicated first."
        )

    assert deduplicated_results[
        "train_records"
    ].eq(len(deduplicated_train)).all()

    assert deduplicated_results[
        "test_records"
    ].eq(len(test)).all()

    # Verify the reconstructed deduplicated training
    # set matches the previously saved experiment.
    for _, row in deduplicated_results.iterrows():
        experiment_id = row["experiment_id"]

        membership = pd.read_csv(
            SPLITS / f"{experiment_id}_membership.csv"
        )

        saved_train_ids = set(
            membership.loc[
                membership["partition"] == "train",
                "email_id",
            ]
        )

        saved_test_ids = set(
            membership.loc[
                membership["partition"] == "test",
                "email_id",
            ]
        )

        assert saved_train_ids == set(
            deduplicated_train["email_id"]
        )

        assert saved_test_ids == set(
            test["email_id"]
        )

    print(f"\nShared split ID: {split_id}")

    print(
        f"Original training records: "
        f"{len(original_train):,}"
    )

    print(
        f"Deduplicated training records: "
        f"{len(deduplicated_train):,}"
    )

    print(f"Fixed testing records: {len(test):,}")

    print(
        f"Random control repetitions: "
        f"{len(SAMPLING_SEEDS)}"
    )

    print("\nTarget source-label distribution:")
    print(distribution(deduplicated_train).to_string())

    all_rows = []
    sampling_rows = []

    for seed in SAMPLING_SEEDS:
        matched_train = sample_matched_training(
            original_train,
            deduplicated_train,
            seed,
        )

        sampling_rows.append({
            "split_id": split_id,
            "sampling_seed": seed,
            "train_records": len(matched_train),
            "test_records": len(test),
            "unique_training_clusters":
                matched_train[
                    "duplicate_cluster_id"
                ].nunique(),
            "redundant_cluster_records":
                len(matched_train)
                - matched_train[
                    "duplicate_cluster_id"
                ].nunique(),
            "positive_rate": float(
                matched_train["target"].mean()
            ),
            "source_label_distribution_matched": True,
        })

        rows = run_control(
            matched_train,
            test,
            split_id,
            seed,
            baseline,
            len(original_train),
        )

        all_rows.extend(rows)

    control_results = pd.DataFrame(all_rows)

    control_results.to_csv(
        RESULTS / "size_matched_results.csv",
        index=False,
    )

    pd.DataFrame(sampling_rows).to_csv(
        RESULTS / "size_matched_sampling_summary.csv",
        index=False,
    )

    summarize_results(
        baseline,
        deduplicated_results,
        control_results,
    )

    print("\nGenerated files:")
    print("  results/size_matched_results.csv")
    print("  results/size_matched_sampling_summary.csv")
    print("  results/controlled_training_comparison.csv")
    print("  results/metrics.csv (updated)")
    print("  results/predictions/ (new experiments)")
    print("  results/splits/ (experiment memberships)")

    print("\nSize-matched experiments completed successfully.")


if __name__ == "__main__":
    main()