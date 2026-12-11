"""Check the MLP CLI on disposable synthetic data. Run from the repository root."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd


def hash_ids(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def make_fixture(root, fields):
    processed, results = root / "processed", root / "results"
    processed.mkdir()
    (results / "splits").mkdir(parents=True)
    (results / "predictions").mkdir()
    emails, members = [], []
    for group in range(22):
        label = group % 2
        role = "train" if group < 20 else "test"
        for copy in range(2):
            email_id = f"synthetic_{group:02d}_{copy}"
            text = "positive synthetic offer" if label else "negative synthetic meeting"
            if role == "test":
                text += " heldoutvocabulary"
            emails.append({
                "email_id": email_id, "source": "synthetic", "label": label,
                "text": text, "text_hash": f"hash_{group}", "missing_subject": False, "missing_body": False, "duplicate_cluster_id": f"group_{group}",
            })
            members.append(dict(email_id=email_id, source="synthetic", target=label, partition=role))
    pd.DataFrame(emails).to_parquet(processed / "emails_clustered.parquet", index=False)
    base = dict(strategy="near", label_column="label", seed=42, **{
        f"{role}_ids_hash": hash_ids(row["email_id"] for row in members if row["partition"] == role)
        for role in ("train", "test")
    })
    split_id = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:20]
    baseline = dict(base, split_id=split_id, experiment="pooled", model="lr", mode="pooled",
                    preprocessing="standard", engineered=False, balanced=False)
    exp_id = hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()[:20]
    (results / "predictions" / f"{exp_id}.json").write_text(json.dumps(baseline), encoding="utf-8")
    pd.DataFrame(members).to_csv(results / "splits" / f"{split_id}.csv", index=False)
    pd.DataFrame([dict(baseline, experiment_id=exp_id)]).reindex(columns=fields).to_csv(
        results / "metrics.csv", index=False,
    )
    return processed, results, split_id, emails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--script", help=argparse.SUPPRESS)
    args = parser.parse_args()
    fields = pd.read_csv("results/metrics.csv", nrows=0).columns.tolist()
    with TemporaryDirectory(prefix="cs210-synthetic-mlp-") as temporary:
        root = Path(temporary)
        processed, results, split_id, emails = make_fixture(root, fields)
        authoritative = {file: file.read_bytes() for file in results.rglob("*") if file.is_file()}
        output = root / "staged"
        entry = [args.script] if args.script else ["-m", "src.train_mlp"]
        cmd = [
            sys.executable, *entry, "--split-id", split_id, "--results", str(results),
            "--processed", str(processed), "--output", str(output), "--device", args.device,
            "--epochs", "2", "--batch-size", "8",
        ]
        subprocess.run(cmd, check=True)
        stage, = list(output.iterdir())
        exp_id = stage.name
        config = json.loads((stage / "predictions" / f"{exp_id}.json").read_text())
        metrics = pd.read_csv(stage / "metrics_mlp.csv", dtype={"split_id": str})
        predictions = pd.read_csv(stage / "predictions" / f"{exp_id}.csv")
        members = pd.read_csv(stage / "splits" / f"{exp_id}_membership.csv")
        groups = members.merge(pd.DataFrame(emails)[["email_id", "duplicate_cluster_id"]], on="email_id")
        assert config["model"] == "mlp" and config["split_id"] == split_id
        assert config["input_features"] == 9  # Held-out-only unigram and bigram are absent.
        assert metrics.columns.tolist()[:len(fields)] == fields
        assert metrics.loc[0, "validation_records"] == 8
        assert predictions.columns.tolist() == [
            "email_id", "source", "experiment_id", "actual_label", "predicted_label", "positive_probability",
        ]
        assert members.columns.tolist() == [
            "email_id", "source", "target", "partition", "experiment_id", "split_id",
        ]
        assert groups.groupby("duplicate_cluster_id")["partition"].nunique().eq(1).all()
        assert members.groupby("partition").size().to_dict() == {"train": 32, "validation": 8, "test": 4}
        assert config["train_ids_hash"] == hash_ids(members.loc[members.partition.eq("train"), "email_id"])
        assert config["validation_ids_hash"] == hash_ids(members.loc[members.partition.eq("validation"), "email_id"])
        assert config["test_ids_hash"] == hash_ids(predictions["email_id"])
        assert len(predictions) == 4 and predictions["positive_probability"].between(0, 1).all()
        assert predictions["predicted_label"].eq(predictions["positive_probability"].ge(0.5)).all()
        assert metrics[["tn", "fp", "fn", "tp"]].to_numpy().sum() == 4
        assert (stage / "splits" / f"{split_id}.csv").read_bytes() == (
            results / "splits" / f"{split_id}.csv"
        ).read_bytes()
        assert all(file.read_bytes() == content for file, content in authoritative.items())
        duplicate = subprocess.run(cmd, capture_output=True, text=True)
        assert duplicate.returncode != 0 and "Run already staged" in duplicate.stderr
        plans = []
        for condition, seed in [("original", None), ("deduplicated", None),
                                *(("size-matched", number) for number in range(42, 47))]:
            options = ["--plan-only", "--condition", condition]
            if seed is not None:
                options += ["--sampling-seed", str(seed)]
            plans.append(json.loads(subprocess.check_output([*cmd, *options], text=True)))
        assert len({row["validation_ids_hash"] for row in plans}) == 1
        assert len({row["test_ids_hash"] for row in plans}) == 1
        assert [row["fit"] for row in plans] == [32] + [16] * 6
        assert all(row["fit_distribution"] == plans[1]["fit_distribution"] for row in plans[2:])
        missing = results / "splits" / f"{split_id}.csv"
        split_bytes = missing.read_bytes()
        missing.unlink()
        absent = subprocess.run([*cmd, "--plan-only"], capture_output=True, text=True)
        assert absent.returncode != 0 and missing.name in absent.stderr
        missing.write_bytes(split_bytes)
        altered = pd.read_csv(missing)
        altered.loc[0, "target"] = 1 - altered.loc[0, "target"]
        altered.to_csv(missing, index=False)
        mismatch = subprocess.run([*cmd, "--plan-only"], capture_output=True, text=True)
        assert mismatch.returncode != 0 and "does not match the processed email data" in mismatch.stderr
        missing.write_bytes(split_bytes)
        print("Seven synthetic plans share validation/test IDs and all five controls match.")
        print("Synthetic MLP smoke passed: 32 fit, 8 validation, 4 test; writer formats and rerun guard verified.")


if __name__ == "__main__":
    main()
