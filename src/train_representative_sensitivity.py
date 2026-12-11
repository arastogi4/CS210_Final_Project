"""Sensitivity of deduplication to representative selection."""

import json

import numpy as np
import pandas as pd

from src.train_deduplicated import (
    deduplicate_training,
)

from src.train_size_matched import (
    remove_conflicting_clusters,
    distribution,
)

from src.train_cross_deduplicated import (
    RESULTS,
    PREDICTIONS,
    SEED,
    MODELS,
    METRIC_NAMES,
    hash_ids,
    load_base,
    evaluate_models,
)


POLICIES = [
    "longest_text_then_email_id",
    "random_representative",
]


def select_representatives(train, policy):
    eligible = remove_conflicting_clusters(train)

    if policy == "longest_text_then_email_id":
        eligible["text_length"] = (
            eligible["text"].fillna("").str.len()
        )

        ordered = eligible.sort_values(
            [
                "duplicate_cluster_id",
                "text_length",
                "email_id",
            ],
            ascending=[True, False, True],
        )

    elif policy == "random_representative":
        ordered = eligible.sort_values(
            "email_id"
        ).sample(
            frac=1,
            random_state=SEED,
        )

    else:
        raise ValueError(f"Unknown policy: {policy}")

    result = ordered.drop_duplicates(
        "duplicate_cluster_id"
    ).reset_index(drop=True)

    if not result["duplicate_cluster_id"].is_unique:
        raise ValueError("Duplicate representatives.")

    return result


def load_original_dedup(split_id, reference):
    metrics = pd.read_csv(RESULTS / "metrics.csv")

    original = metrics.loc[
        metrics["experiment"].eq("pooled_deduplicated")
        & metrics["split_id"].eq(split_id)
        & metrics["model"].isin(MODELS)
    ].copy()

    if len(original) != len(MODELS):
        raise ValueError("Original deduplicated results missing.")

    expected_hash = hash_ids(reference["email_id"])

    for _, row in original.iterrows():
        config = json.loads(
            (
                PREDICTIONS / f"{row['experiment_id']}.json"
            ).read_text(encoding="utf-8")
        )

        if config["train_ids_hash"] != expected_hash:
            raise ValueError(
                "Original representative membership changed."
            )

    return original


def main():
    train, test, baseline, split_id = load_base("pooled")

    reference, _ = deduplicate_training(train)

    original = load_original_dedup(
        split_id,
        reference,
    )

    result_frames = []
    comparisons = []
    distribution_rows = []
    selection_rows = []

    reference_ids = set(reference["email_id"])
    reference_clusters = set(
        reference["duplicate_cluster_id"]
    )

    for (source, target), count in distribution(
        reference
    ).items():
        distribution_rows.append({
            "policy": "fewest_missing_fields_then_email_id",
            "source": source,
            "target": int(target),
            "records": int(count),
        })

    for policy in POLICIES:
        selected = select_representatives(train, policy)

        if len(selected) != len(reference):
            raise ValueError("Representative count changed.")

        if set(selected["duplicate_cluster_id"]) != reference_clusters:
            raise ValueError("Selected cluster set changed.")

        shared = len(
            reference_ids.intersection(selected["email_id"])
        )

        selection_rows.append({
            "policy": policy,
            "records": len(selected),
            "unique_clusters": int(
                selected["duplicate_cluster_id"].nunique()
            ),
            "shared_reference_ids": shared,
            "changed_representatives": len(selected) - shared,
            "positive_rate": float(selected["target"].mean()),
        })

        for (source, target), count in distribution(
            selected
        ).items():
            distribution_rows.append({
                "policy": policy,
                "source": source,
                "target": int(target),
                "records": int(count),
            })

        results = evaluate_models(
            "pooled",
            selected,
            test,
            baseline,
            split_id,
            "representative_sensitivity",
            len(train),
            representative_policy=policy,
        )

        result_frames.append(results)

        for model_name in MODELS:
            base = baseline.loc[
                baseline["model"].eq(model_name)
            ].iloc[0]

            standard = original.loc[
                original["model"].eq(model_name)
            ].iloc[0]

            alternative = results.loc[
                results["model"].eq(model_name)
            ].iloc[0]

            for metric in METRIC_NAMES:
                reference_value = float(standard[metric])
                alternative_value = float(alternative[metric])

                comparisons.append({
                    "policy": policy,
                    "model": model_name,
                    "metric": metric,
                    "original_training": float(base[metric]),
                    "standard_representative": reference_value,
                    "alternative_representative": alternative_value,
                    "alternative_minus_standard": (
                        alternative_value - reference_value
                    ),
                    "difference_pp": (
                        100 * (
                            alternative_value - reference_value
                        )
                        if metric != "training_seconds"
                        else np.nan
                    ),
                })

    pd.concat(
        result_frames,
        ignore_index=True,
    ).to_csv(
        RESULTS / "representative_sensitivity_results.csv",
        index=False,
    )

    pd.DataFrame(comparisons).to_csv(
        RESULTS / "representative_sensitivity_comparison.csv",
        index=False,
    )

    pd.DataFrame(distribution_rows).to_csv(
        RESULTS / "representative_sensitivity_distribution.csv",
        index=False,
    )

    pd.DataFrame(selection_rows).to_csv(
        RESULTS / "representative_sensitivity_selection.csv",
        index=False,
    )

    print("\nRepresentative sensitivity completed.")
    print("Evaluations:", sum(map(len, result_frames)))


if __name__ == "__main__":
    main()