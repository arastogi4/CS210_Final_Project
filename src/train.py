from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

from src.splits import (
    within_source_split,
    cross_source_split
)

from src.features import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["within", "pooled", "cross", "loso"],
        default="pooled"
    )

    parser.add_argument(
        "--strategy",
        choices=["random", "exact", "near"],
        default="exact"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["lr", "nb", "rf"],
        default=["lr", "nb", "rf"]
    )

    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--train-sources", nargs="+")
    parser.add_argument("--test-sources", nargs="+")

    parser.add_argument(
        "--label-column",
        choices=["label", "canonical_label"],
        default="label"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--max-features",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--rf-trees",
        type=int,
        default=50
    )

    parser.add_argument(
        "--rf-max-depth",
        type=int,
        default=40
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=4
    )

    parser.add_argument(
        "--engineered",
        action="store_true"
    )

    parser.add_argument(
        "--balance",
        action="store_true"
    )

    parser.add_argument(
        "--preprocessing",
        choices=["standard", "minimal"],
        default="standard"
    )

    return parser.parse_args()


def load_data(args):
    clustered = PROCESSED / "emails_clustered.parquet"

    if args.strategy == "near":
        if not clustered.exists():
            raise FileNotFoundError(
                "Run src.deduplicate first"
            )

        path = clustered

    elif clustered.exists():
        path = clustered

    else:
        path = PROCESSED / "emails.parquet"

    df = pd.read_parquet(path)

    original_count = len(df)

    df = df[
        df[args.label_column].notna()
        & df["text"].str.strip().ne("")
        & ~df["label_conflict"]
    ].copy()

    df["target"] = df[args.label_column].astype(int)

    if args.sources:
        df = df[
            df["source"].isin(args.sources)
        ].copy()

    if args.engineered:
        features = pd.read_parquet(
            PROCESSED / "email_features.parquet"
        )

        df = df.merge(
            features,
            on="email_id",
            how="left",
            validate="one_to_one"
        )

        if df[FEATURE_COLUMNS].isna().any().any():
            raise RuntimeError(
                "Missing structural features"
            )

    print(f"Original records: {original_count:,}")
    print(f"Eligible records: {len(df):,}")

    if df.empty:
        raise ValueError("No eligible records")

    return df.reset_index(drop=True)


def make_model(name, args):
    if name == "lr":
        return LogisticRegression(
            max_iter=1000,
            random_state=args.seed
        )

    if name == "nb":
        return MultinomialNB(
            alpha=1.0
        )

    if name == "rf":
        return RandomForestClassifier(
            n_estimators=args.rf_trees,
            max_depth=args.rf_max_depth,
            max_features="sqrt",
            n_jobs=args.jobs,
            random_state=args.seed
        )

    raise ValueError(f"Unknown model: {name}")


def make_features(train, test, args):
    standard = args.preprocessing == "standard"

    vectorizer = TfidfVectorizer(
        lowercase=standard,
        strip_accents="unicode" if standard else None,
        ngram_range=(1, 2),
        min_df=2,
        max_features=args.max_features,
        sublinear_tf=True,
        dtype=np.float32
    )

    print("Fitting TF-IDF on training records...", flush=True)

    # Fit exclusively on training data.
    x_train = vectorizer.fit_transform(
        train["text"]
    )

    # Transform test records without fitting.
    x_test = vectorizer.transform(
        test["text"]
    )

    if args.engineered:
        print("Adding structural features...")

        scaler = MinMaxScaler(clip=True)

        train_extra = scaler.fit_transform(
            train[FEATURE_COLUMNS]
        ).astype(np.float32)

        test_extra = scaler.transform(
            test[FEATURE_COLUMNS]
        ).astype(np.float32)

        x_train = hstack(
            [x_train, csr_matrix(train_extra)],
            format="csr"
        )

        x_test = hstack(
            [x_test, csr_matrix(test_extra)],
            format="csr"
        )

    print(f"Training matrix: {x_train.shape}")
    print(f"Testing matrix: {x_test.shape}")

    return x_train, x_test


def balance_training(x, y, seed):
    rng = np.random.default_rng(seed)

    classes, counts = np.unique(
        y,
        return_counts=True
    )

    target_size = counts.max()
    selected = []

    for label in classes:
        indices = np.flatnonzero(y == label)

        extra = rng.choice(
            indices,
            size=target_size - len(indices),
            replace=True
        )

        selected.extend(indices.tolist())
        selected.extend(extra.tolist())

    selected = np.asarray(selected)
    rng.shuffle(selected)

    return x[selected], y[selected]


def hash_ids(ids):
    return hashlib.sha256(
        "\n".join(sorted(ids)).encode("utf-8")
    ).hexdigest()


def make_id(config):
    serialized = json.dumps(
        config,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:20]


def save_metrics(row):
    path = RESULTS / "metrics.csv"

    new = pd.DataFrame([row])

    if path.exists():
        old = pd.read_csv(path)

        old = old[
            old["experiment_id"] != row["experiment_id"]
        ]

        new = pd.concat(
            [old, new],
            ignore_index=True
        )

    new.to_csv(path, index=False)


def run_experiment(train, test, args, name):
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    if train.empty or test.empty:
        raise ValueError("Empty experiment partition")

    if train["target"].nunique() < 2:
        raise ValueError("Single-class training data")

    train_ids = set(train["email_id"])
    test_ids = set(test["email_id"])

    if train_ids & test_ids:
        raise RuntimeError("Email ID leakage detected")

    exact_overlap = len(
        set(train["text_hash"])
        & set(test["text_hash"])
    )

    near_overlap = None

    if "duplicate_cluster_id" in train:
        near_overlap = len(
            set(train["duplicate_cluster_id"])
            & set(test["duplicate_cluster_id"])
        )

    if args.strategy in ["exact", "near"] and exact_overlap:
        raise RuntimeError("Exact duplicate leakage")

    if args.strategy == "near" and near_overlap:
        raise RuntimeError("Near-duplicate leakage")

    split_config = {
        "strategy": args.strategy,
        "seed": args.seed,
        "label_column": args.label_column,
        "train_ids_hash": hash_ids(train_ids),
        "test_ids_hash": hash_ids(test_ids)
    }

    split_id = make_id(split_config)

    config = {
        **split_config,
        "split_id": split_id,
        "experiment": name,
        "mode": args.mode,
        "train_sources":
            sorted(train["source"].unique().tolist()),
        "test_sources":
            sorted(test["source"].unique().tolist()),
        "max_features": args.max_features,
        "rf_trees": args.rf_trees,
        "rf_max_depth": args.rf_max_depth,
        "engineered": args.engineered,
        "balance": args.balance,
        "preprocessing": args.preprocessing
    }

    membership = pd.concat([
        train[
            ["email_id", "source", "target"]
        ].assign(partition="train"),

        test[
            ["email_id", "source", "target"]
        ].assign(partition="test")
    ])

    membership.to_csv(
        RESULTS / "splits" / f"{split_id}.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {name}")
    print("=" * 60)

    print(f"Strategy: {args.strategy}")
    print(f"Training records: {len(train):,}")
    print(f"Testing records: {len(test):,}")
    print(f"Training sources: {config['train_sources']}")
    print(f"Testing sources: {config['test_sources']}")
    print(f"Exact hash overlap: {exact_overlap}")
    print(f"Near cluster overlap: {near_overlap}")

    print("\nTraining label distribution:")
    print(train["target"].value_counts().sort_index())

    print("\nTesting label distribution:")
    print(test["target"].value_counts().sort_index())

    x_train, x_test = make_features(
        train,
        test,
        args
    )

    y_train = train["target"].to_numpy()
    y_test = test["target"].to_numpy()

    if args.balance:
        x_train, y_train = balance_training(
            x_train,
            y_train,
            args.seed
        )

        print(
            f"Balanced training records: "
            f"{len(y_train):,}"
        )

    for model_name in args.models:
        model = make_model(
            model_name,
            args
        )

        print(
            f"\nTraining {model_name.upper()}...",
            flush=True
        )

        start = time.perf_counter()

        model.fit(
            x_train,
            y_train
        )

        training_seconds = (
            time.perf_counter() - start
        )

        predicted = model.predict(x_test)

        positive_index = list(
            model.classes_
        ).index(1)

        probability = model.predict_proba(
            x_test
        )[:, positive_index]

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predicted,
            labels=[0, 1]
        ).ravel()

        both_classes = (
            len(np.unique(y_test)) == 2
        )

        has_positive = (
            y_test == 1
        ).any()

        exp_id = make_id({
            **config,
            "model": model_name
        })

        row = {
            "experiment_id": exp_id,
            "split_id": split_id,
            "experiment": name,
            "model": model_name,
            "mode": args.mode,
            "strategy": args.strategy,
            "label_column": args.label_column,
            "train_sources":
                ",".join(config["train_sources"]),
            "test_sources":
                ",".join(config["test_sources"]),
            "train_records": len(train),
            "test_records": len(test),
            "train_positive_rate":
                train["target"].mean(),
            "test_positive_rate":
                test["target"].mean(),
            "balanced_train_records": len(y_train),
            "engineered": args.engineered,
            "balanced": args.balance,
            "preprocessing": args.preprocessing,
            "max_features": args.max_features,
            "rf_trees": args.rf_trees,
            "rf_max_depth": args.rf_max_depth,
            "exact_overlap": exact_overlap,
            "near_overlap": near_overlap,
            "accuracy":
                accuracy_score(y_test, predicted),
            "precision": (
                precision_score(
                    y_test,
                    predicted,
                    zero_division=0
                )
                if both_classes else np.nan
            ),
            "recall": (
                recall_score(
                    y_test,
                    predicted,
                    zero_division=0
                )
                if has_positive else np.nan
            ),
            "f1": (
                f1_score(
                    y_test,
                    predicted,
                    zero_division=0
                )
                if both_classes else np.nan
            ),
            "macro_f1": (
                f1_score(
                    y_test,
                    predicted,
                    average="macro"
                )
                if both_classes else np.nan
            ),
            "average_precision": (
                average_precision_score(
                    y_test,
                    probability
                )
                if both_classes else np.nan
            ),
            "roc_auc": (
                roc_auc_score(
                    y_test,
                    probability
                )
                if both_classes else np.nan
            ),
            "false_negative_rate": (
                fn / (fn + tp)
                if fn + tp else np.nan
            ),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "training_seconds": training_seconds
        }

        predictions = test[
            ["email_id", "source"]
        ].copy()

        predictions["experiment_id"] = exp_id
        predictions["actual_label"] = y_test
        predictions["predicted_label"] = predicted
        predictions["positive_probability"] = probability

        predictions.to_csv(
            RESULTS / "predictions" / f"{exp_id}.csv",
            index=False
        )

        with open(
            RESULTS / "predictions" / f"{exp_id}.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                {
                    **config,
                    "model": model_name,
                    "experiment_id": exp_id
                },
                file,
                indent=2
            )

        save_metrics(row)

        print(f"\n{model_name.upper()} RESULTS")
        print(f"Accuracy:  {row['accuracy']:.4f}")
        print(f"Precision: {row['precision']:.4f}")
        print(f"Recall:    {row['recall']:.4f}")
        print(f"F1:        {row['f1']:.4f}")
        print(f"Macro F1:  {row['macro_f1']:.4f}")
        print(f"ROC-AUC:   {row['roc_auc']:.4f}")
        print(f"FNR:       {row['false_negative_rate']:.4f}")

        print("\nConfusion matrix:")
        print(np.array([
            [tn, fp],
            [fn, tp]
        ]))

        print(
            f"Training time: "
            f"{training_seconds:.2f} seconds"
        )


def main():
    args = parse_args()

    for folder in [
        RESULTS,
        RESULTS / "splits",
        RESULTS / "predictions"
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    print("=" * 60)
    print("CS210 EMAIL CLASSIFICATION EXPERIMENTS")
    print("=" * 60)

    if args.label_column == "label":
        print(
            "WARNING: Preliminary supplied-label "
            "classification experiments"
        )

    df = load_data(args)

    sources = sorted(
        df["source"].unique().tolist()
    )

    eligible = [
        source
        for source in sources
        if df[
            df["source"] == source
        ]["target"].nunique() == 2
    ]

    if args.mode == "pooled":
        train_idx, test_idx = within_source_split(
            df,
            args.strategy,
            args.seed
        )

        run_experiment(
            df.iloc[train_idx],
            df.iloc[test_idx],
            args,
            "pooled"
        )

    elif args.mode == "within":
        for source in eligible:
            subset = df[
                df["source"] == source
            ].reset_index(drop=True)

            train_idx, test_idx = within_source_split(
                subset,
                args.strategy,
                args.seed
            )

            run_experiment(
                subset.iloc[train_idx],
                subset.iloc[test_idx],
                args,
                f"within_{source}"
            )

    elif args.mode == "cross":
        if not args.train_sources or not args.test_sources:
            raise ValueError(
                "Specify --train-sources and --test-sources"
            )

        train, test = cross_source_split(
            df,
            args.train_sources,
            args.test_sources,
            args.strategy
        )

        name = (
            "cross_"
            + "_".join(args.train_sources)
            + "_to_"
            + "_".join(args.test_sources)
        )

        run_experiment(
            train,
            test,
            args,
            name
        )

    elif args.mode == "loso":
        for test_source in sources:
            train_sources = [
                source
                for source in sources
                if source != test_source
            ]

            train, test = cross_source_split(
                df,
                train_sources,
                [test_source],
                args.strategy
            )

            run_experiment(
                train,
                test,
                args,
                f"loso_{test_source}"
            )

    print("\nAll requested experiments completed.")
    print("Metrics saved to results/metrics.csv")


if __name__ == "__main__":
    main()