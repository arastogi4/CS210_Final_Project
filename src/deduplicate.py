from pathlib import Path
from functools import lru_cache
import argparse
import re
import time
import unicodedata

import pandas as pd
from datasketch import MinHash, MinHashLSH
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]

        return x

    def union(self, a, b):
        a = self.find(a)
        b = self.find(b)

        if a != b:
            self.parent[max(a, b)] = min(a, b)


def make_shingles(text, size):
    text = unicodedata.normalize("NFKC", str(text))
    tokens = re.findall(r"\w+", text.casefold())

    return {
        " ".join(tokens[i:i + size])
        for i in range(len(tokens) - size + 1)
    }


def make_signature(items, num_perm):
    mh = MinHash(
        num_perm=num_perm,
        seed=42
    )

    encoded = [
        item.encode("utf-8")
        for item in items
    ]

    for start in range(0, len(encoded), 1024):
        mh.update_batch(
            encoded[start:start + 1024]
        )

    return mh


def jaccard(a, b):
    intersection = len(a & b)
    union = len(a) + len(b) - intersection

    if union == 0:
        return 0.0

    return intersection / union


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85
    )

    parser.add_argument(
        "--lsh-threshold",
        type=float,
        default=0.75
    )

    parser.add_argument(
        "--num-perm",
        type=int,
        default=128
    )

    parser.add_argument(
        "--shingle-size",
        type=int,
        default=3
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not 0 < args.lsh_threshold <= args.threshold <= 1:
        raise ValueError("Invalid similarity thresholds")

    if args.shingle_size < 1:
        raise ValueError("Shingle size must be positive")

    start_time = time.perf_counter()

    RESULTS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CS210 EXACT AND NEAR-DUPLICATE DETECTION")
    print("=" * 60)

    print(f"Jaccard threshold: {args.threshold}")
    print(f"LSH threshold: {args.lsh_threshold}")
    print(f"MinHash permutations: {args.num_perm}")
    print(f"Shingle size: {args.shingle_size}")

    emails = pd.read_parquet(
        PROCESSED / "emails.parquet"
    ).reset_index(drop=True)

    print(f"\nLoaded {len(emails):,} records")

    uf = UnionFind(len(emails))

    representatives = {}
    pairs = []

    print("\nGrouping normalized exact duplicates...")

    for i, text_hash in enumerate(emails["text_hash"]):
        if text_hash in representatives:
            uf.union(
                i,
                representatives[text_hash]
            )
        else:
            representatives[text_hash] = i

    print(
        f"Unique exact representatives: "
        f"{len(representatives):,}"
    )

    texts = emails["text"].tolist()
    ids = emails["email_id"].tolist()
    sources = emails["source"].tolist()

    @lru_cache(maxsize=512)
    def get_shingles(i):
        return make_shingles(
            texts[i],
            args.shingle_size
        )

    lsh = MinHashLSH(
        threshold=args.lsh_threshold,
        num_perm=args.num_perm
    )

    candidate_count = 0
    verified_count = 0
    skipped_short = 0

    print("\nStarting MinHash LSH candidate search...")

    progress = tqdm(
        representatives.values(),
        total=len(representatives),
        desc="Near duplicates",
        unit="email"
    )

    for i in progress:
        current = get_shingles(i)

        if not current:
            skipped_short += 1
            continue

        mh = make_signature(
            current,
            args.num_perm
        )

        candidates = lsh.query(mh)

        for candidate in candidates:
            j = int(candidate)
            candidate_count += 1

            other = get_shingles(j)

            if not other:
                continue

            # Maximum possible Jaccard similarity
            # given the two set sizes.
            upper_bound = (
                min(len(current), len(other))
                / max(len(current), len(other))
            )

            if upper_bound < args.threshold:
                continue

            similarity = jaccard(
                current,
                other
            )

            if similarity >= args.threshold:
                uf.union(i, j)

                verified_count += 1

                pairs.append({
                    "email_id_a": ids[i],
                    "email_id_b": ids[j],
                    "source_a": sources[i],
                    "source_b": sources[j],
                    "similarity": similarity
                })

        lsh.insert(str(i), mh)

        if i % 100 == 0:
            progress.set_postfix(
                candidates=candidate_count,
                matches=verified_count
            )

    print("\nConstructing duplicate clusters...")

    emails["duplicate_cluster_id"] = [
        f"cluster_{uf.find(i)}"
        for i in range(len(emails))
    ]

    clusters = (
        emails.groupby("duplicate_cluster_id")
        .agg(
            records=("email_id", "size"),
            sources=("source", "nunique"),
            labels=("label", "nunique"),
            exact_hashes=("text_hash", "nunique")
        )
        .reset_index()
    )

    emails["cluster_size"] = (
        emails.groupby("duplicate_cluster_id")[
            "email_id"
        ].transform("size")
    )

    near_clusters = set(
        clusters.loc[
            clusters["exact_hashes"] > 1,
            "duplicate_cluster_id"
        ]
    )

    cross_clusters = set(
        clusters.loc[
            clusters["sources"] > 1,
            "duplicate_cluster_id"
        ]
    )

    conflicting_clusters = set(
        clusters.loc[
            clusters["labels"] > 1,
            "duplicate_cluster_id"
        ]
    )

    emails["near_duplicate"] = (
        emails["duplicate_cluster_id"]
        .isin(near_clusters)
    )

    emails["cross_source_cluster"] = (
        emails["duplicate_cluster_id"]
        .isin(cross_clusters)
    )

    emails["cluster_label_conflict"] = (
        emails["duplicate_cluster_id"]
        .isin(conflicting_clusters)
    )

    pair_df = pd.DataFrame(
        pairs,
        columns=[
            "email_id_a",
            "email_id_b",
            "source_a",
            "source_b",
            "similarity"
        ]
    )

    source_rows = []

    for source, group in emails.groupby("source"):
        source_rows.append({
            "source": source,
            "records": len(group),
            "exact_duplicate_records":
                group["exact_duplicate"].sum(),
            "near_duplicate_cluster_records":
                group["near_duplicate"].sum(),
            "cross_source_cluster_records":
                group["cross_source_cluster"].sum(),
            "conflicting_cluster_records":
                group["cluster_label_conflict"].sum(),
            "unique_clusters":
                group["duplicate_cluster_id"].nunique(),
            "records_in_any_duplicate_cluster":
                group["cluster_size"].gt(1).sum()
        })

    source_summary = pd.DataFrame(source_rows)

    cross_pairs = pair_df[
        pair_df["source_a"] != pair_df["source_b"]
    ].copy()

    elapsed = time.perf_counter() - start_time

    summary = pd.DataFrame([{
        "threshold": args.threshold,
        "lsh_threshold": args.lsh_threshold,
        "num_perm": args.num_perm,
        "shingle_size": args.shingle_size,
        "total_records": len(emails),
        "exact_unique_hashes":
            emails["text_hash"].nunique(),
        "total_clusters": len(clusters),
        "candidate_pairs": candidate_count,
        "verified_near_duplicate_pairs":
            verified_count,
        "cross_source_near_duplicate_pairs":
            len(cross_pairs),
        "multi_record_clusters":
            clusters["records"].gt(1).sum(),
        "near_duplicate_clusters":
            len(near_clusters),
        "records_in_near_duplicate_clusters":
            emails["near_duplicate"].sum(),
        "cross_source_clusters":
            len(cross_clusters),
        "conflicting_label_clusters":
            len(conflicting_clusters),
        "largest_cluster":
            clusters["records"].max(),
        "skipped_short_representatives":
            skipped_short,
        "elapsed_seconds":
            round(elapsed, 2)
    }])

    print("\nSaving duplicate analysis...")

    emails.to_parquet(
        PROCESSED / "emails_clustered.parquet",
        index=False
    )

    pair_df.to_parquet(
        PROCESSED / "duplicate_pairs.parquet",
        index=False
    )

    clusters.to_csv(
        RESULTS / "duplicate_clusters.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "duplicate_summary.csv",
        index=False
    )

    source_summary.to_csv(
        RESULTS / "duplicate_source_summary.csv",
        index=False
    )

    cross_pairs.to_csv(
        RESULTS / "cross_source_near_duplicates.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("DUPLICATE ANALYSIS SUMMARY")
    print("=" * 60)

    for column in summary.columns:
        print(f"{column}: {summary.iloc[0][column]}")

    print("\nPER-SOURCE SUMMARY")
    print(source_summary.to_string(index=False))

    print(f"\nRuntime: {elapsed / 60:.2f} minutes")

    print("\nGenerated files:")
    print("  data/processed/emails_clustered.parquet")
    print("  data/processed/duplicate_pairs.parquet")
    print("  results/duplicate_clusters.csv")
    print("  results/duplicate_summary.csv")
    print("  results/duplicate_source_summary.csv")
    print("  results/cross_source_near_duplicates.csv")

    print("\nDuplicate detection completed successfully.")


if __name__ == "__main__":
    main()