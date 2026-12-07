from pathlib import Path
import re

import pandas as pd
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


KEYWORDS = [
    "urgent",
    "verify",
    "password",
    "account",
    "suspended",
    "immediately",
    "click",
    "login",
    "security",
    "payment",
    "confirm",
    "limited time",
    "bank",
    "refund",
    "winner",
    "prize",
    "update"
]

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.IGNORECASE
)

KEYWORD_PATTERN = re.compile(
    r"\b(?:" +
    "|".join(map(re.escape, KEYWORDS)) +
    r")\b",
    re.IGNORECASE
)

FEATURE_COLUMNS = [
    "character_count",
    "word_count",
    "subject_length",
    "url_count",
    "exclamation_count",
    "digit_ratio",
    "uppercase_ratio",
    "suspicious_keyword_count"
]


def extract_features(email_id, subject, text):
    length = len(text)
    denominator = max(length, 1)

    return {
        "email_id": email_id,
        "character_count": length,
        "word_count": len(text.split()),
        "subject_length": len(subject),
        "url_count": len(URL_PATTERN.findall(text)),
        "exclamation_count": text.count("!"),
        "digit_ratio":
            sum(c.isdigit() for c in text) / denominator,
        "uppercase_ratio":
            sum(c.isupper() for c in text) / denominator,
        "suspicious_keyword_count":
            len(KEYWORD_PATTERN.findall(text))
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CS210 STRUCTURAL FEATURE EXTRACTION")
    print("=" * 60)

    emails = pd.read_parquet(
        PROCESSED / "emails.parquet",
        columns=[
            "email_id",
            "source",
            "label",
            "subject",
            "text"
        ]
    )

    rows = []

    for row in tqdm(
        emails.itertuples(index=False),
        total=len(emails),
        desc="Extracting features",
        unit="email"
    ):
        rows.append(
            extract_features(
                row.email_id,
                row.subject,
                row.text
            )
        )

    features = pd.DataFrame(rows)

    if not features["email_id"].is_unique:
        raise RuntimeError("Duplicate feature IDs")

    if len(features) != len(emails):
        raise RuntimeError("Missing feature records")

    features.to_parquet(
        PROCESSED / "email_features.parquet",
        index=False
    )

    analysis = emails[
        ["email_id", "source", "label"]
    ].merge(
        features,
        on="email_id",
        validate="one_to_one"
    )

    summary = (
        analysis.groupby("source")[FEATURE_COLUMNS]
        .mean()
        .reset_index()
    )

    summary.to_csv(
        RESULTS / "feature_source_summary.csv",
        index=False
    )

    label_summary = (
        analysis.groupby(
            ["source", "label"]
        )[FEATURE_COLUMNS]
        .mean()
        .reset_index()
    )

    label_summary.to_csv(
        RESULTS / "feature_label_summary.csv",
        index=False
    )

    print(f"\nProcessed {len(features):,} emails")
    print(f"Extracted {len(FEATURE_COLUMNS)} features")

    print("\nPER-SOURCE FEATURE MEANS")
    print(summary.to_string(index=False))

    print("\nGenerated files:")
    print("  data/processed/email_features.parquet")
    print("  results/feature_source_summary.csv")
    print("  results/feature_label_summary.csv")

    print("\nFeature extraction completed successfully.")


if __name__ == "__main__":
    main()