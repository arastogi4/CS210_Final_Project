"""Train a PyTorch MLP on one saved near-aware CS210 split."""

import argparse
import copy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
import torch
from torch import nn

from src.splits import within_source_split
from src.train import ROOT, hash_ids, make_id


PRIORITY_SPLITS = {
    "pooled": ("pooled", "pooled"),
    "ceas-to-enron": ("cross", "cross_ceas_to_enron"),
    "enron-to-ceas": ("cross", "cross_enron_to_ceas"),
    "five-to-spamassassin": ("cross", "cross_ceas_enron_ling_nazario_nigerian_fraud_to_spamassassin"),
}
HIDDEN_WIDTHS = (256, 128)
THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--split", choices=PRIORITY_SPLITS)
    selection.add_argument("--split-id")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, required=True, help="Separate staging directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42, help="Model and validation seed")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive epochs and batch size, and a seed in [0, 2**32).")
    return args


def load_split(args, metrics):
    baseline = metrics.loc[
        metrics["strategy"].eq("near") & metrics["label_column"].eq("label")
        & metrics["model"].isin(["lr", "nb", "rf"])
        & metrics["deduplication_method"].astype("string").fillna("none").eq("none")
        & metrics["sampling_method"].isna()
    ]
    if args.split:
        mode, name = PRIORITY_SPLITS[args.split]
        baseline = baseline.loc[baseline["mode"].eq(mode) & baseline["experiment"].eq(name)]
    else:
        baseline = baseline.loc[baseline["split_id"].eq(args.split_id)]
    if baseline["split_id"].nunique() != 1:
        raise ValueError("Expected exactly one near-aware supplied-label split in metrics.csv")

    row = baseline.iloc[0]
    split_id = row["split_id"]
    if len(split_id) != 20 or any(c not in "0123456789abcdef" for c in split_id):
        raise ValueError("Invalid split ID in baseline metrics")
    config_path = args.results / "predictions" / f"{row['experiment_id']}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for field in ("split_id", "strategy", "label_column", "mode", "experiment"):
        if config[field] != row[field]:
            raise ValueError(f"Baseline config differs from metrics on {field}")

    split_path = args.results / "splits" / f"{split_id}.csv"
    saved = pd.read_csv(split_path, dtype={"email_id": str, "source": str})
    if (saved["email_id"].isna().any() or not saved["email_id"].is_unique
            or set(saved["partition"]) != {"train", "test"}
            or not saved["target"].isin([0, 1]).all()):
        raise ValueError("Invalid saved split membership")
    split_config = {field: config[field] for field in ("strategy", "label_column", "seed")}
    for role in ("train", "test"):
        key = f"{role}_ids_hash"
        split_config[key] = hash_ids(saved.loc[saved["partition"].eq(role), "email_id"])
        if split_config[key] != config[key]:
            raise ValueError(f"Saved {role} IDs differ from the baseline config")
    if make_id(split_config) != split_id:
        raise ValueError("Saved membership does not reproduce its split ID")

    emails = pd.read_parquet(
        args.processed / "emails_clustered.parquet",
        columns=["email_id", "source", "label", "text", "text_hash", "duplicate_cluster_id"],
    )
    data = saved.merge(emails, on="email_id", how="left", validate="one_to_one", suffixes=("", "_data"))
    if (data[["text", "text_hash", "duplicate_cluster_id"]].isna().any().any()
            or not data["source"].eq(data["source_data"]).all()
            or not data["target"].eq(data["label"]).all()
            or data["text"].str.strip().eq("").any()):
        raise ValueError("Saved split does not match the processed email data")
    return row, split_config, split_path, data


def partition(data, seed):
    base_train = data.loc[data["partition"].eq("train")].reset_index(drop=True)
    test = data.loc[data["partition"].eq("test")]
    fit_idx, validation_idx = within_source_split(base_train, "near", seed)
    fit, validation = base_train.iloc[fit_idx], base_train.iloc[validation_idx]
    partitions = (fit, validation, test)
    for column in ("duplicate_cluster_id", "text_hash"):
        seen = set()
        for frame in partitions:
            groups = set(frame[column])
            if seen & groups:
                raise ValueError(f"{column} crosses fit, validation or test partitions")
            seen.update(groups)
    return fit, validation, test


def make_vectorizer():
    return TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=2,
        max_features=10_000, sublinear_tf=True, dtype=np.float32,
    )


def batches(matrix, labels, order, size, device):
    for start in range(0, len(order), size):
        indices = order[start:start + size]
        # Keep the full representation sparse and densify only the current batch.
        inputs = torch.from_numpy(matrix[indices].toarray()).to(device)
        targets = torch.from_numpy(labels[indices]).to(device)
        yield inputs, targets


def train_model(x_fit, y_fit, x_val, y_val, args, device):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    first, second = HIDDEN_WIDTHS
    model = nn.Sequential(
        nn.Linear(x_fit.shape[1], first), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(first, second), nn.ReLU(), nn.Dropout(0.3), nn.Linear(second, 1),
    ).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    best_loss, best_weights, best_epoch = float("inf"), None, 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for inputs, targets in batches(x_fit, y_fit, rng.permutation(len(y_fit)), args.batch_size, device):
            optimizer.zero_grad()
            loss = loss_fn(model(inputs).squeeze(1), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for inputs, targets in batches(x_val, y_val, np.arange(len(y_val)), args.batch_size, device):
                loss = loss_fn(model(inputs).squeeze(1), targets)
                validation_loss += loss.item() * len(targets)
        validation_loss /= len(y_val)
        if not np.isfinite(validation_loss):
            raise ValueError("Validation loss diverged")
        print(f"Epoch {epoch}: validation loss {validation_loss:.6f}", flush=True)
        if validation_loss < best_loss:
            best_loss, best_weights, best_epoch = validation_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= 3:
            break

    model.load_state_dict(best_weights)
    return model, time.perf_counter() - start, epoch, best_epoch, best_loss


def test_metrics(actual, predicted, probability):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    both = len(np.unique(actual)) == 2
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0) if both else np.nan,
        "recall": recall_score(actual, predicted, zero_division=0) if fn + tp else np.nan,
        "f1": f1_score(actual, predicted, zero_division=0) if both else np.nan,
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0) if both else np.nan,
        "average_precision": average_precision_score(actual, probability) if both else np.nan,
        "roc_auc": roc_auc_score(actual, probability) if both else np.nan,
        "false_negative_rate": fn / (fn + tp) if fn + tp else np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def save_outputs(output, split_path, config, metrics, predictions, members):
    exp_id = config["experiment_id"]
    destination = output / exp_id
    if destination.exists():
        raise FileExistsError(f"Run already staged at {destination}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mlp-", dir=output) as temporary:
        stage = Path(temporary) / exp_id
        (stage / "splits").mkdir(parents=True)
        (stage / "predictions").mkdir()
        shutil.copyfile(split_path, stage / "splits" / split_path.name)
        metrics.to_csv(stage / "metrics_mlp.csv", index=False)
        predictions.to_csv(stage / "predictions" / f"{exp_id}.csv", index=False)
        members.to_csv(stage / "splits" / f"{exp_id}_membership.csv", index=False)
        (stage / "predictions" / f"{exp_id}.json").write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        stage.rename(destination)
    return destination


def run(args):
    # Staging must not be placed under the authoritative results directory.
    if args.output.resolve().is_relative_to(args.results.resolve()):
        raise ValueError("Choose a staging directory outside --results")
    metrics = pd.read_csv(args.results / "metrics.csv", dtype={"split_id": str, "experiment_id": str})
    row, split_config, split_path, data = load_split(args, metrics)
    fit, validation, test = partition(data, args.seed)
    selected_device = args.device
    if selected_device == "auto":
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but PyTorch cannot access it")
    device = torch.device(selected_device)

    vectorizer = make_vectorizer()
    x_fit = vectorizer.fit_transform(fit["text"])
    x_val = vectorizer.transform(validation["text"])
    y_fit = fit["target"].to_numpy(dtype=np.float32)
    y_val = validation["target"].to_numpy(dtype=np.float32)
    train_hash, validation_hash = (hash_ids(frame["email_id"]) for frame in (fit, validation))
    config = {
        **split_config,
        "split_id": row["split_id"], "experiment": row["experiment"], "model": "mlp",
        "mode": row["mode"], "model_seed": args.seed, "validation_seed": args.seed,
        "base_train_ids_hash": split_config["train_ids_hash"], "train_ids_hash": train_hash,
        "validation_ids_hash": validation_hash, "validation_records": len(validation),
        "train_records": len(fit), "test_records": len(test), "original_train_records": len(fit) + len(validation),
        "train_sources": sorted(fit["source"].unique().tolist()),
        "test_sources": sorted(test["source"].unique().tolist()),
        "max_features": 10_000, "input_features": x_fit.shape[1], "hidden_widths": HIDDEN_WIDTHS,
        "ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True, "preprocessing": "standard",
        "engineered": False, "balance": False, "deduplication_method": "none",
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": 0.001,
        "weight_decay": 0.01, "dropout": 0.3, "patience": 3, "threshold": THRESHOLD,
        "device": selected_device, "torch_version": str(torch.__version__),
    }
    exp_id = make_id(config)
    if (args.output / exp_id).exists():
        raise FileExistsError(f"Run already staged at {args.output / exp_id}")
    print(f"Device {device} | fit {len(fit)} | validation {len(validation)} | test {len(test)}", flush=True)
    model, seconds, epochs, best_epoch, best_loss = train_model(x_fit, y_fit, x_val, y_val, args, device)

    x_test = vectorizer.transform(test["text"])
    actual = test["target"].to_numpy(dtype=np.int64)
    with torch.no_grad():
        probability = np.concatenate([
            torch.sigmoid(model(inputs).squeeze(1)).cpu().numpy()
            for inputs, _ in batches(x_test, actual, np.arange(len(actual)), args.batch_size, device)
        ])
    predicted = (probability >= THRESHOLD).astype(np.int64)
    config.update(experiment_id=exp_id, epochs_completed=epochs, best_epoch=best_epoch, best_validation_loss=best_loss)
    summary = {
        **config, **test_metrics(actual, predicted, probability),
        "train_sources": ",".join(config["train_sources"]), "test_sources": ",".join(config["test_sources"]),
        "train_positive_rate": float(y_fit.mean()), "test_positive_rate": float(actual.mean()),
        "balanced_train_records": len(fit), "balanced": False,
        "unique_training_clusters": fit["duplicate_cluster_id"].nunique(),
        "training_seconds": seconds, "exact_overlap": 0, "near_overlap": 0,
    }
    predictions = test[["email_id", "source"]].assign(
        experiment_id=exp_id, actual_label=actual, predicted_label=predicted, positive_probability=probability,
    )
    members = pd.concat([
        frame[["email_id", "source", "target"]].assign(partition=role)
        for frame, role in ((fit, "train"), (validation, "validation"), (test, "test"))
    ]).assign(experiment_id=exp_id, split_id=config["split_id"])
    destination = save_outputs(
        args.output, split_path, config, pd.DataFrame([summary]).reindex(columns=metrics.columns),
        predictions, members,
    )
    print(f"Staged results in {destination}", flush=True)


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"MLP failed: {error}") from None
