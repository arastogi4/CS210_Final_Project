"""Check the MLP CLI on disposable synthetic data. Run from the repository root."""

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
                "text": text, "text_hash": f"hash_{group}", "duplicate_cluster_id": f"group_{group}",
            })
            members.append(dict(email_id=email_id, source="synthetic", target=label, partition=role))
    pd.DataFrame(emails).to_parquet(processed / "emails_clustered.parquet", index=False)
    base = dict(strategy="near", label_column="label", seed=42, **{
        f"{role}_ids_hash": hash_ids(row["email_id"] for row in members if row["partition"] == role)
        for role in ("train", "test")
    })
    split_id = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:20]
    baseline = dict(base, split_id=split_id, experiment="pooled", model="lr", mode="pooled")
    exp_id = hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()[:20]
    (results / "predictions" / f"{exp_id}.json").write_text(json.dumps(baseline), encoding="utf-8")
    pd.DataFrame(members).to_csv(results / "splits" / f"{split_id}.csv", index=False)
    pd.DataFrame([dict(baseline, experiment_id=exp_id)]).reindex(columns=fields).to_csv(
        results / "metrics.csv", index=False,
    )
    return processed, results, split_id, emails


def main():
    fields = pd.read_csv("results/metrics.csv", nrows=0).columns.tolist()
    with TemporaryDirectory(prefix="cs210-synthetic-mlp-") as temporary:
        root = Path(temporary)
        processed, results, split_id, emails = make_fixture(root, fields)
        authoritative = {file: file.read_bytes() for file in results.rglob("*") if file.is_file()}
        output = root / "staged"
        entry = [sys.argv[1]] if len(sys.argv) == 2 else ["-m", "src.train_mlp"]
        cmd = [
            sys.executable, *entry, "--split", "pooled", "--results", str(results),
            "--processed", str(processed), "--output", str(output), "--device", "cpu",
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
        assert metrics.columns.tolist() == fields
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
        print("Synthetic MLP smoke passed: 32 fit, 8 validation, 4 test; writer formats and rerun guard verified.")


if __name__ == "__main__":
    main()
