"""Unit tests for transformer partitioning and evaluation."""

import unittest

import numpy as np
import pandas as pd

from src.train_transformer import (
    deduplicate,
    matched_sample,
    validate_partitions,
    calculate_metrics,
)


def make_data():
    return pd.DataFrame({
        "email_id": ["a", "b", "c", "d", "e", "f"],
        "source": ["ceas"] * 6,
        "target": [0, 0, 1, 1, 0, 1],
        "text_hash": ["h1", "h1", "h2", "h3", "h4", "h5"],
        "duplicate_cluster_id": [
            "g1", "g1", "g2", "g2", "g3", "g4"
        ],
        "missing_subject": [True, False, False, False, False, False],
        "missing_body": [False] * 6,
    })


class TransformerTests(unittest.TestCase):

    def test_deduplication(self):
        data = make_data()
        result = deduplicate(data)

        self.assertEqual(len(result), 4)
        self.assertTrue(result["duplicate_cluster_id"].is_unique)
        self.assertIn("b", result["email_id"].tolist())
        self.assertNotIn("a", result["email_id"].tolist())

    def test_matched_sampling(self):
        data = make_data()
        reference = deduplicate(data)
        control = matched_sample(data, reference, 42)

        self.assertEqual(len(control), len(reference))

        pd.testing.assert_series_equal(
            control.groupby(["source", "target"]).size(),
            reference.groupby(["source", "target"]).size(),
        )

        self.assertTrue(control["email_id"].is_unique)

    def test_conflicting_cluster(self):
        data = make_data()
        data.loc[data["email_id"].eq("b"), "target"] = 1

        result = deduplicate(data)

        self.assertNotIn(
            "g1",
            result["duplicate_cluster_id"].tolist(),
        )

    def test_leakage_rejected(self):
        data = make_data()

        fit = data.iloc[[0, 2]]
        validation = data.iloc[[1]]
        test = data.iloc[[4, 5]]

        with self.assertRaises(ValueError):
            validate_partitions(fit, validation, test)

    def test_valid_partitions(self):
        data = make_data()

        fit = data.iloc[[0, 1, 2, 3]]
        validation = data.iloc[[4]]
        test = data.iloc[[5]]

        validate_partitions(fit, validation, test)

    def test_metrics(self):
        actual = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.8, 0.2, 0.9])

        predicted, metrics = calculate_metrics(
            actual,
            probabilities,
        )

        np.testing.assert_array_equal(
            predicted,
            [0, 1, 0, 1],
        )

        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["false_negative_rate"], 0.5)

        for key in ("tn", "fp", "fn", "tp"):
            self.assertEqual(metrics[key], 1)


if __name__ == "__main__":
    unittest.main()