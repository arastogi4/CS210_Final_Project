"""Evaluate structural email features without TF-IDF vocabulary."""

import argparse

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from src.features import FEATURE_COLUMNS

from src.train_cross_deduplicated import (
    RESULTS,
    PROCESSED,
    EXPERIMENTS,
    MODELS,
    METRIC_NAMES,
    load_base,
    evaluate_models,
)


def structural_matrices(train, test):
    features = pd.read_parquet(
        PROCESSED / "email_features.parquet"
    )

    columns = ["email_id", *FEATURE_COLUMNS]

    if not features["email_id"].is_unique:
        raise ValueError("Duplicate feature IDs.")

    fit_features = train[["email_id"]].merge(
        features[columns],
        on="email_id",
        how="left",
        validate="one_to_one",
    )

    test_features = test[["email_id"]].merge(
        features[columns],
        on="email_id",
        how="left",
        validate="one_to_one",
    )

    if not fit_features["email_id"].equals(train["email_id"]):
        raise ValueError("Training feature order changed.")

    if not test_features["email_id"].equals(test["email_id"]):
        raise ValueError("Testing feature order changed.")

    X_train = fit_features[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    X_test = test_features[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    if not np.isfinite(X_train).all():
        raise ValueError("Invalid training features.")

    if not np.isfinite(X_test).all():
        raise ValueError("Invalid testing features.")

    scaler = MinMaxScaler(clip=True)

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Multinomial NB requires nonnegative input.
    X_train = np.maximum(X_train, 0)
    X_test = np.maximum(X_test, 0)

    return X_train, X_test


def run_split(name):
    train, test, baseline, split_id = load_base(name)

    matrices = structural_matrices(train, test)

    print("\nStructural features:")
    print(FEATURE_COLUMNS)
    print("Training matrix:", matrices[0].shape)
    print("Testing matrix:", matrices[1].shape)

    results = evaluate_models(
        name,
        train,
        test,
        baseline,
        split_id,
        "features_only",
        len(train),
        matrices=matrices,
    )

    comparisons = []

    for model_name in MODELS:
        base = baseline.loc[
            baseline["model"].eq(model_name)
        ].iloc[0]

        structural = results.loc[
            results["model"].eq(model_name)
        ].iloc[0]

        for metric in METRIC_NAMES:
            base_value = float(base[metric])
            feature_value = float(structural[metric])

            comparisons.append({
                "split": name,
                "model": model_name,
                "metric": metric,
                "tfidf": base_value,
                "structural_only": feature_value,
                "structural_minus_tfidf": (
                    feature_value - base_value
                ),
                "difference_pp": (
                    100 * (feature_value - base_value)
                    if metric != "training_seconds"
                    else np.nan
                ),
            })

    return results, pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--split",
        choices=["all", *EXPERIMENTS],
        default="all",
    )

    args = parser.parse_args()

    names = (
        list(EXPERIMENTS)
        if args.split == "all"
        else [args.split]
    )

    result_frames = []
    comparison_frames = []

    for name in names:
        results, comparisons = run_split(name)

        result_frames.append(results)
        comparison_frames.append(comparisons)

        results.to_csv(
            RESULTS / f"features_only_{name}_results.csv",
            index=False,
        )

        comparisons.to_csv(
            RESULTS / f"features_only_{name}_comparison.csv",
            index=False,
        )

    if args.split == "all":
        pd.concat(
            result_frames, ignore_index=True
        ).to_csv(
            RESULTS / "features_only_results.csv",
            index=False,
        )

        pd.concat(
            comparison_frames, ignore_index=True
        ).to_csv(
            RESULTS / "features_only_comparison.csv",
            index=False,
        )

    print("\nStructural-only experiments completed.")
    print("Evaluations:", sum(map(len, result_frames)))


if __name__ == "__main__":
    main()