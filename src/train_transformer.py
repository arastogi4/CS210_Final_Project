"""Fine-tune DistilBERT on saved duplicate-aware email splits."""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

from src.train import ROOT, hash_ids, make_id
from src.splits import within_source_split


MODEL_NAME = "distilbert/distilbert-base-uncased"
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"

SPLITS = {
    "pooled": "pooled",
    "ceas-to-enron": "cross_ceas_to_enron",
    "enron-to-ceas": "cross_enron_to_ceas",
    "five-to-spamassassin":
        "cross_ceas_enron_ling_nazario_nigerian_fraud_to_spamassassin",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-seed", type=int, default=42)

    parser.add_argument(
        "--condition",
        choices=["original", "deduplicated", "matched"],
        default="original",
    )

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )

    parser.add_argument("--smoke-test", action="store_true")

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.eval_batch_size,
        args.max_length,
        args.accumulation,
    ) < 1:
        parser.error("Training parameters must be positive.")

    if args.max_length > 512:
        parser.error("Maximum supported sequence length is 512.")

    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(args):
    metrics = pd.read_csv(RESULTS / "metrics.csv")

    baseline = metrics.loc[
        metrics["experiment"].eq(SPLITS[args.split])
        & metrics["strategy"].eq("near")
        & metrics["model"].eq("lr")
        & metrics["label_column"].eq("label")
        & metrics["preprocessing"].eq("standard")
        & metrics["engineered"].eq(False)
        & metrics["balanced"].eq(False)
    ]

    if baseline.empty or baseline["split_id"].nunique() != 1:
        raise ValueError("Unable to identify original baseline split.")

    row = baseline.iloc[0]
    split_id = str(row["split_id"])

    config_path = (
        RESULTS / "predictions" / f"{row['experiment_id']}.json"
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))

    saved = pd.read_csv(
        RESULTS / "splits" / f"{split_id}.csv"
    )

    if not saved["email_id"].is_unique:
        raise ValueError("Duplicate email IDs in saved split.")

    if set(saved["partition"]) != {"train", "test"}:
        raise ValueError("Invalid base split partitions.")

    split_config = {
        "strategy": config["strategy"],
        "seed": config["seed"],
        "label_column": config["label_column"],
    }

    for role in ("train", "test"):
        ids = saved.loc[
            saved["partition"].eq(role), "email_id"
        ]

        key = f"{role}_ids_hash"
        split_config[key] = hash_ids(ids)

        if split_config[key] != config[key]:
            raise ValueError(f"{role} membership hash mismatch.")

    if make_id(split_config) != split_id:
        raise ValueError("Split ID verification failed.")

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

    data = saved.merge(
        emails,
        on="email_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_data"),
    )

    required = ["text", "text_hash", "duplicate_cluster_id", "label"]

    if data[required].isna().any().any():
        raise ValueError("Missing processed email records.")

    if not data["source"].eq(data["source_data"]).all():
        raise ValueError("Source mismatch.")

    if not data["target"].eq(data["label"]).all():
        raise ValueError("Label mismatch.")

    return row, split_config, data


def validate_partitions(fit, validation, test):
    for frame in (fit, validation, test):
        if frame.empty:
            raise ValueError("Empty partition.")

        if not frame["email_id"].is_unique:
            raise ValueError("Duplicate email IDs within partition.")

        if not frame["target"].isin([0, 1]).all():
            raise ValueError("Invalid binary labels.")

    for column in (
        "email_id",
        "text_hash",
        "duplicate_cluster_id",
    ):
        seen = set()

        for frame in (fit, validation, test):
            values = set(frame[column])

            if seen & values:
                raise ValueError(f"Partition leakage: {column}")

            seen.update(values)

    if fit["target"].nunique() != 2:
        raise ValueError("Fitting partition requires both classes.")


def remove_conflicts(frame):
    counts = frame.groupby("duplicate_cluster_id")["target"].nunique()
    conflicting = counts[counts > 1].index

    return frame.loc[
        ~frame["duplicate_cluster_id"].isin(conflicting)
    ].copy()


def deduplicate(frame):
    frame = remove_conflicts(frame)

    frame["missing_fields"] = (
        frame["missing_subject"].astype(int)
        + frame["missing_body"].astype(int)
    )

    return (
        frame.sort_values([
            "duplicate_cluster_id",
            "missing_fields",
            "email_id",
        ])
        .drop_duplicates("duplicate_cluster_id")
        .reset_index(drop=True)
    )


def matched_sample(frame, reference, seed):
    rng = np.random.default_rng(seed)
    eligible = remove_conflicts(frame)

    counts = reference.groupby(["source", "target"]).size()
    pieces = []

    for (source, target), count in counts.items():
        candidates = eligible.loc[
            eligible["source"].eq(source)
            & eligible["target"].eq(target)
        ]

        if len(candidates) < count:
            raise ValueError("Insufficient matched candidates.")

        pieces.append(
            candidates.sample(
                n=int(count),
                replace=False,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
        )

    result = pd.concat(pieces, ignore_index=True)

    if not result.groupby(["source", "target"]).size().equals(counts):
        raise ValueError("Matched source-label counts differ.")

    return result.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)


def partition_data(data, args):
    base_train = data.loc[
        data["partition"].eq("train")
    ].reset_index(drop=True)

    test = data.loc[
        data["partition"].eq("test")
    ].reset_index(drop=True)

    fit_idx, val_idx = within_source_split(
        base_train,
        "near",
        args.seed,
    )

    original_fit = base_train.iloc[fit_idx].copy()
    validation = base_train.iloc[val_idx].copy()

    if args.condition == "original":
        fit = original_fit.copy()

    elif args.condition == "deduplicated":
        fit = deduplicate(original_fit)

    else:
        reference = deduplicate(original_fit)

        fit = matched_sample(
            original_fit,
            reference,
            args.sampling_seed,
        )

    validate_partitions(fit, validation, test)

    return (
        fit.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
        len(original_fit),
    )


class EmailDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length):
        self.labels = frame["target"].astype(int).tolist()
        self.encodings = []

        texts = frame["text"].astype(str).tolist()

        for start in range(0, len(texts), 512):
            encoded = tokenizer(
                texts[start:start + 512],
                truncation=True,
                max_length=max_length,
                padding=False,
            )

            for i in range(len(encoded["input_ids"])):
                self.encodings.append({
                    key: values[i]
                    for key, values in encoded.items()
                })

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            **self.encodings[index],
            "labels": self.labels[index],
        }


def make_loader(frame, tokenizer, args, training=False):
    dataset = EmailDataset(
        frame,
        tokenizer,
        args.max_length,
    )

    def collate(items):
        labels = torch.tensor(
            [item["labels"] for item in items],
            dtype=torch.long,
        )

        inputs = [
            {k: v for k, v in item.items() if k != "labels"}
            for item in items
        ]

        batch = tokenizer.pad(
            inputs,
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )

        batch["labels"] = labels

        return batch

    generator = torch.Generator().manual_seed(args.seed)

    return DataLoader(
        dataset,
        batch_size=(
            args.batch_size if training else args.eval_batch_size
        ),
        shuffle=training,
        collate_fn=collate,
        num_workers=0,
        pin_memory=args.device == "cuda",
        generator=generator,
    )


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
    }


def evaluate(model, loader, device):
    model.eval()

    losses = 0.0
    records = 0
    probabilities = []
    actual = []

    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(**batch)

            labels = batch["labels"]

            losses += float(output.loss.item()) * len(labels)
            records += len(labels)

            probability = torch.softmax(
                output.logits.float(),
                dim=1,
            )[:, 1]

            probabilities.extend(probability.cpu().numpy())
            actual.extend(labels.cpu().numpy())

    return (
        losses / records,
        np.asarray(actual, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float64),
    )


def train_model(model, fit_loader, val_loader, args, device):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    history = []

    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        records = 0
        epoch_start = time.perf_counter()

        for step, batch in enumerate(fit_loader, start=1):
            batch = move_batch(batch, device)

            group_start = (
                (step - 1) // args.accumulation
            ) * args.accumulation

            group_steps = min(
                args.accumulation,
                len(fit_loader) - group_start,
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(**batch)
                loss = output.loss / group_steps

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            scaler.scale(loss).backward()

            if (
                step % args.accumulation == 0
                or step == len(fit_loader)
            ):
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0,
                )

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            count = len(batch["labels"])

            running_loss += float(output.loss.item()) * count
            records += count

            if step == 1 or step % 100 == 0 or step == len(fit_loader):
                elapsed = time.perf_counter() - epoch_start

                eta = elapsed / step * (len(fit_loader) - step)

                print(
                    f"Epoch {epoch} | "
                    f"Step {step}/{len(fit_loader)} | "
                    f"Loss {running_loss / records:.4f} | "
                    f"Epoch ETA {eta / 60:.1f} min",
                    flush=True,
                )

        validation_loss, _, _ = evaluate(
            model,
            val_loader,
            device,
        )

        if not np.isfinite(validation_loss):
            raise RuntimeError("Non-finite validation loss.")

        history.append({
            "epoch": epoch,
            "training_loss": running_loss / records,
            "validation_loss": validation_loss,
        })

        print(
            f"Epoch {epoch} validation loss: {validation_loss:.6f}",
            flush=True,
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        elif epoch - best_epoch >= 2:
            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint.")

    model.load_state_dict(best_state)

    return (
        time.perf_counter() - start,
        best_epoch,
        best_loss,
        history,
    )


def calculate_metrics(actual, probability):
    if not np.isfinite(probability).all():
        raise ValueError("Non-finite prediction probabilities.")

    predicted = (probability >= 0.5).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    ).ravel()

    both = len(np.unique(actual)) == 2

    return predicted, {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ) if both else np.nan,
        "recall": recall_score(
            actual, predicted, zero_division=0
        ) if fn + tp else np.nan,
        "f1": f1_score(
            actual, predicted, zero_division=0
        ) if both else np.nan,
        "macro_f1": f1_score(
            actual, predicted, average="macro", zero_division=0
        ) if both else np.nan,
        "average_precision": average_precision_score(
            actual, probability
        ) if both else np.nan,
        "roc_auc": roc_auc_score(
            actual, probability
        ) if both else np.nan,
        "false_negative_rate": (
            fn / (fn + tp) if fn + tp else np.nan
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_results(config, summary, predictions, members):
    experiment_id = config["experiment_id"]

    root = RESULTS / "transformer_runs"
    root.mkdir(parents=True, exist_ok=True)

    output = root / experiment_id
    temporary = root / f"{experiment_id}.tmp"

    if output.exists() or temporary.exists():
        raise FileExistsError("Experiment output already exists.")

    temporary.mkdir()
    (temporary / "predictions").mkdir()
    (temporary / "splits").mkdir()

    predictions.to_csv(
        temporary / "predictions" / f"{experiment_id}.csv",
        index=False,
    )

    members.to_csv(
        temporary / "splits" / f"{experiment_id}_membership.csv",
        index=False,
    )

    (
        temporary / "predictions" / f"{experiment_id}.json"
    ).write_text(
        json.dumps(config, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    pd.DataFrame([summary]).to_csv(
        temporary / "metrics_transformer.csv",
        index=False,
    )

    pd.DataFrame(config["training_history"]).to_csv(
        temporary / "training_history.csv",
        index=False,
    )

    temporary.rename(output)

    print(f"Results saved: {output}", flush=True)


def main():
    args = parse_args()
    seed_everything(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    device = torch.device(args.device)

    row, split_config, data = load_split(args)

    fit, validation, test, original_fit_count = partition_data(
        data,
        args,
    )

    if args.smoke_test:
        fit = fit.sample(
            n=min(256, len(fit)),
            random_state=args.seed,
        )

        validation = validation.sample(
            n=min(128, len(validation)),
            random_state=args.seed,
        )

        test = test.sample(
            n=min(128, len(test)),
            random_state=args.seed,
        )

    validate_partitions(fit, validation, test)

    print("=" * 60)
    print("DISTILBERT EMAIL CLASSIFICATION")
    print("=" * 60)
    print("Device:", device)
    print("Condition:", args.condition)
    print("Fitting records:", len(fit))
    print("Validation records:", len(validation))
    print("Testing records:", len(test))
    print("Partition leakage checks passed.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    ).to(device)

    config = {
        **split_config,
        "split_id": str(row["split_id"]),
        "experiment": str(row["experiment"]),
        "mode": str(row["mode"]),
        "model": "distilbert",
        "pretrained_model": MODEL_NAME,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "model_seed": args.seed,
        "validation_seed": args.seed,
        "base_train_ids_hash": split_config["train_ids_hash"],
        "train_ids_hash": hash_ids(fit["email_id"]),
        "validation_ids_hash": hash_ids(validation["email_id"]),
        "test_ids_hash": hash_ids(test["email_id"]),
        "train_records": len(fit),
        "validation_records": len(validation),
        "test_records": len(test),
        "original_train_records": int(
            data["partition"].eq("train").sum()
        ),
        "original_fit_records": int(original_fit_count),
        "removed_train_records": int(original_fit_count - len(fit)),
        "train_sources": sorted(fit["source"].unique().tolist()),
        "test_sources": sorted(test["source"].unique().tolist()),
        "condition": args.condition,
        "deduplication_method": (
            "one_representative_per_near_cluster"
            if args.condition == "deduplicated"
            else "none"
        ),
        "sampling_method": (
            "source_label_size_matched_random"
            if args.condition == "matched"
            else None
        ),
        "sampling_seed": (
            args.sampling_seed
            if args.condition == "matched"
            else None
        ),
        "conflicting_cluster_policy": (
            "exclude" if args.condition != "original" else "retain"
        ),
        "preprocessing": "distilbert_tokenizer",
        "engineered": False,
        "balance": False,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation": args.accumulation,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "epochs": args.epochs,
        "threshold": 0.5,
        "device": args.device,
        "mixed_precision": args.device == "cuda",
        "torch_version": str(torch.__version__),
    }

    experiment_id = make_id(config)

    if not args.smoke_test:
        destination = RESULTS / "transformer_runs" / experiment_id

        if destination.exists():
            raise FileExistsError(f"Already completed: {destination}")

    print("Tokenizing fitting and validation records...", flush=True)

    fit_loader = make_loader(
        fit,
        tokenizer,
        args,
        training=True,
    )

    val_loader = make_loader(
        validation,
        tokenizer,
        args,
    )

    seconds, best_epoch, best_loss, history = train_model(
        model,
        fit_loader,
        val_loader,
        args,
        device,
    )

    print("Tokenizing and evaluating test records...", flush=True)

    test_loader = make_loader(test, tokenizer, args)

    test_loss, actual, probability = evaluate(
        model,
        test_loader,
        device,
    )

    if not np.array_equal(actual, test["target"].to_numpy()):
        raise ValueError("Test prediction order mismatch.")

    predicted, metrics = calculate_metrics(actual, probability)

    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")

    if args.smoke_test:
        print("Smoke test passed. No research artifacts saved.")
        return

    config.update({
        "experiment_id": experiment_id,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "training_history": history,
    })

    summary = {
        **config,
        **metrics,
        "train_sources": ",".join(config["train_sources"]),
        "test_sources": ",".join(config["test_sources"]),
        "train_positive_rate": float(fit["target"].mean()),
        "test_positive_rate": float(test["target"].mean()),
        "balanced_train_records": len(fit),
        "balanced": False,
        "exact_overlap": 0,
        "near_overlap": 0,
        "unique_training_clusters": int(
            fit["duplicate_cluster_id"].nunique()
        ),
        "training_seconds": seconds,
        "test_loss": test_loss,
    }

    summary.pop("training_history", None)

    predictions = test[["email_id", "source"]].assign(
        experiment_id=experiment_id,
        actual_label=actual,
        predicted_label=predicted,
        positive_probability=probability,
    )

    members = pd.concat([
        frame[["email_id", "source", "target"]].assign(
            partition=role
        )
        for frame, role in (
            (fit, "train"),
            (validation, "validation"),
            (test, "test"),
        )
    ], ignore_index=True).assign(
        experiment_id=experiment_id,
        split_id=config["split_id"],
    )

    save_results(config, summary, predictions, members)

    print("Transformer experiment completed.")


if __name__ == "__main__":
    main()