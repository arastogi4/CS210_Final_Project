import numpy as np

from sklearn.model_selection import (
    train_test_split,
    StratifiedGroupKFold
)


GROUP_COLUMNS = {
    "exact": "text_hash",
    "near": "duplicate_cluster_id"
}


def validate_partition(train, test, strategy):
    train_ids = set(train["email_id"])
    test_ids = set(test["email_id"])

    if train_ids & test_ids:
        raise RuntimeError(
            "Email ID overlap between train and test"
        )

    if train.empty or test.empty:
        raise ValueError(
            "Empty training or testing partition"
        )

    if train["target"].nunique() < 2:
        raise ValueError(
            "Training partition contains only one class"
        )

    if strategy in GROUP_COLUMNS:
        column = GROUP_COLUMNS[strategy]

        overlap = (
            set(train[column])
            & set(test[column])
        )

        if overlap:
            raise RuntimeError(
                f"{strategy} duplicate leakage detected"
            )


def within_source_split(df, strategy, seed=42):
    indices = np.arange(len(df))
    labels = df["target"].to_numpy()

    if len(np.unique(labels)) < 2:
        raise ValueError(
            "Binary classification requires two classes"
        )

    if strategy == "random":
        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.2,
            random_state=seed,
            stratify=labels
        )

    elif strategy in GROUP_COLUMNS:
        group_col = GROUP_COLUMNS[strategy]

        if group_col not in df:
            raise ValueError(
                f"Missing group column: {group_col}"
            )

        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed
        )

        candidates = []

        for train_idx, test_idx in splitter.split(
            indices,
            labels,
            groups=df[group_col]
        ):
            if len(np.unique(labels[train_idx])) < 2:
                continue

            if len(np.unique(labels[test_idx])) < 2:
                continue

            size_error = abs(
                len(test_idx) / len(df) - 0.2
            )

            class_error = abs(
                labels[test_idx].mean()
                - labels.mean()
            )

            candidates.append((
                size_error + class_error,
                train_idx,
                test_idx
            ))

        if not candidates:
            raise ValueError(
                "Unable to construct valid grouped split"
            )

        _, train_idx, test_idx = min(
            candidates,
            key=lambda item: item[0]
        )

    else:
        raise ValueError(
            f"Unknown split strategy: {strategy}"
        )

    validate_partition(
        df.iloc[train_idx],
        df.iloc[test_idx],
        strategy
    )

    return train_idx, test_idx


def cross_source_split(
    df,
    train_sources,
    test_sources,
    strategy="exact"
):
    train_sources = set(train_sources)
    test_sources = set(test_sources)

    if train_sources & test_sources:
        raise ValueError(
            "Training and testing sources overlap"
        )

    available = set(df["source"])

    unknown = (
        train_sources | test_sources
    ) - available

    if unknown:
        raise ValueError(
            f"Unknown or unavailable sources: {unknown}"
        )

    train = df[
        df["source"].isin(train_sources)
    ].copy()

    test = df[
        df["source"].isin(test_sources)
    ].copy()

    initial_test_count = len(test)

    if strategy in GROUP_COLUMNS:
        group_col = GROUP_COLUMNS[strategy]

        if group_col not in df:
            raise ValueError(
                f"Missing group column: {group_col}"
            )

        training_groups = set(train[group_col])

        test = test[
            ~test[group_col].isin(training_groups)
        ].copy()

    elif strategy != "random":
        raise ValueError(
            f"Unknown split strategy: {strategy}"
        )

    removed = initial_test_count - len(test)

    print(
        f"Cross-source overlap exclusions: {removed:,}"
    )

    validate_partition(
        train,
        test,
        strategy
    )

    return train, test