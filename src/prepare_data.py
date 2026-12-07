from pathlib import Path
import hashlib
import re
import unicodedata
import zipfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

SOURCES = {
    "ceas": "CEAS_08.csv.zip",
    "enron": "Enron.csv.zip",
    "ling": "Ling.csv",
    "nazario": "Nazario.csv",
    "nigerian_fraud": "Nigerian_Fraud.csv",
    "spamassassin": "SpamAssasin.csv",
}

OPTIONAL_COLUMNS = [
    "sender",
    "receiver",
    "date",
    "urls"
]


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def make_hash(subject, body):
    text = normalize_text(subject)
    text += "\n" + normalize_text(body)

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def read_dataset(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as archive:
            csv_files = [
                name
                for name in archive.namelist()
                if name.lower().endswith(".csv")
                and "__MACOSX" not in Path(name).parts
                and not Path(name).name.startswith("._")
            ]

            if len(csv_files) != 1:
                raise ValueError(
                    f"{path.name}: Expected one CSV, "
                    f"found {csv_files}"
                )

            with archive.open(csv_files[0]) as file:
                return pd.read_csv(
                    file,
                    low_memory=False
                )

    return pd.read_csv(
        path,
        low_memory=False
    )


def load_source(source, filename):
    path = DATASETS / filename

    print(f"Reading {filename}...", flush=True)

    df = read_dataset(path)

    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    required = {"subject", "body", "label"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{source}: Missing required columns {missing}"
        )

    df["source"] = source
    df["source_row"] = range(len(df))

    df["email_id"] = [
        f"{source}_{i}"
        for i in range(len(df))
    ]

    # Record missing values before replacing them.
    for col in ["subject", "body"]:
        df[f"missing_{col}"] = (
            df[col].isna()
            | df[col]
                .fillna("")
                .astype(str)
                .str.strip()
                .eq("")
        )

        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
            .str.replace("\x00", "", regex=False)
        )

    # Preserve the original supplied labels.
    df["raw_label"] = df["label"].astype("string")

    numeric = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df["label"] = numeric.where(
        numeric.isin([0, 1])
    ).astype("Int64")

    # Reserved for independently verified labels.
    df["canonical_label"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64"
    )

    # Standardize optional metadata columns.
    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

        df[col] = (
            df[col]
            .astype("string")
            .str.replace("\x00", "", regex=False)
        )

    # Combine subject and body for model training.
    df["text"] = (
        df["subject"] + "\n" + df["body"]
    ).str.strip()

    # Generate normalized exact-duplicate hashes.
    df["text_hash"] = [
        make_hash(subject, body)
        for subject, body in zip(
            df["subject"],
            df["body"]
        )
    ]

    columns = [
        "email_id",
        "source",
        "source_row",
        "sender",
        "receiver",
        "date",
        "subject",
        "body",
        "text",
        "urls",
        "raw_label",
        "label",
        "canonical_label",
        "missing_subject",
        "missing_body",
        "text_hash"
    ]

    print(
        f"Loaded {source}: {len(df):,} records",
        flush=True
    )

    return df[columns]


def audit_data(emails):
    rows = []

    for source, group in emails.groupby("source"):
        duplicates = group.duplicated(
            "text_hash"
        ).sum()

        rows.append({
            "source": source,
            "records": len(group),
            "label_0": group["label"].eq(0).sum(),
            "label_1": group["label"].eq(1).sum(),
            "missing_labels": group["label"].isna().sum(),
            "missing_subjects": group["missing_subject"].sum(),
            "missing_bodies": group["missing_body"].sum(),
            "empty_text": group["text"].eq("").sum(),
            "unique_hashes": group["text_hash"].nunique(),
            "redundant_records": duplicates,
            "duplicate_rate": duplicates / len(group)
        })

    return pd.DataFrame(rows)


def main():
    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("CS210 EMAIL DATA PREPARATION")
    print("=" * 60)

    # Load all six individual sources.
    frames = [
        load_source(source, filename)
        for source, filename in SOURCES.items()
    ]

    emails = pd.concat(
        frames,
        ignore_index=True
    )

    if not emails["email_id"].is_unique:
        raise RuntimeError(
            "Duplicate email IDs detected"
        )

    print("\nCalculating dataset statistics...")

    audit = audit_data(emails)

    # Analyze exact hashes across all sources.
    hashes = (
        emails.groupby("text_hash")
        .agg(
            records=("email_id", "size"),
            source_count=("source", "nunique"),
            label_count=("label", "nunique")
        )
        .reset_index()
    )

    duplicates = hashes[
        hashes["records"] > 1
    ].copy()

    cross_source = hashes[
        hashes["source_count"] > 1
    ].copy()

    conflicts = hashes[
        hashes["label_count"] > 1
    ].copy()

    emails["exact_duplicate"] = (
        emails.duplicated(
            "text_hash",
            keep=False
        )
    )

    emails["label_conflict"] = (
        emails["text_hash"].isin(
            conflicts["text_hash"]
        )
    )

    summary = pd.DataFrame([{
        "total_records": len(emails),
        "total_sources": emails["source"].nunique(),
        "label_0": emails["label"].eq(0).sum(),
        "label_1": emails["label"].eq(1).sum(),
        "missing_labels": emails["label"].isna().sum(),
        "unique_hashes": emails["text_hash"].nunique(),
        "redundant_records":
            emails.duplicated("text_hash").sum(),
        "records_in_duplicate_groups":
            emails["exact_duplicate"].sum(),
        "duplicate_hash_groups": len(duplicates),
        "cross_source_hashes": len(cross_source),
        "conflicting_label_hashes": len(conflicts),
        "missing_subjects":
            emails["missing_subject"].sum(),
        "missing_bodies":
            emails["missing_body"].sum(),
        "empty_text":
            emails["text"].eq("").sum()
    }])

    print("\nSaving standardized dataset...")

    emails.to_parquet(
        PROCESSED / "emails.parquet",
        index=False
    )

    audit.to_csv(
        RESULTS / "dataset_audit.csv",
        index=False
    )

    duplicates.to_csv(
        RESULTS / "exact_duplicates.csv",
        index=False
    )

    cross_source.to_csv(
        RESULTS / "cross_source_duplicates.csv",
        index=False
    )

    conflicts.to_csv(
        RESULTS / "label_conflicts.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "audit_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("DATASET AUDIT")
    print("=" * 60)

    print(audit.to_string(index=False))

    print("\n" + "=" * 60)
    print("OVERALL SUMMARY")
    print("=" * 60)

    for column in summary.columns:
        value = summary.iloc[0][column]
        print(f"{column}: {value:,}")

    print("\nGenerated files:")
    print("  data/processed/emails.parquet")
    print("  results/dataset_audit.csv")
    print("  results/audit_summary.csv")
    print("  results/exact_duplicates.csv")
    print("  results/cross_source_duplicates.csv")
    print("  results/label_conflicts.csv")

    print("\nData preparation completed successfully.")


if __name__ == "__main__":
    main()