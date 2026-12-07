# Dataset Label Policy

## 1. Purpose

The six datasets used in this project originate from different email
collections. Their original classification objectives are not necessarily
identical. Some collections distinguish legitimate emails from general
spam, while others specifically contain phishing or fraudulent emails.

A consistent label policy is necessary to avoid treating different
classification tasks as equivalent during cross-source evaluation.

## 2. Dataset Inventory

| Dataset | Records | Label 0 | Label 1 |
|---|---:|---:|---:|
| CEAS 2008 | 39,154 | 17,312 | 21,842 |
| Enron | 29,767 | 15,791 | 13,976 |
| Ling-Spam | 2,859 | 2,401 | 458 |
| Nazario | 1,565 | 0 | 1,565 |
| Nigerian Fraud | 3,332 | 0 | 3,332 |
| SpamAssassin | 5,809 | 4,091 | 1,718 |
| Total | 82,486 | 39,595 | 42,891 |

All records retain their original dataset source and source row.

## 3. Label Representation

Three label fields are maintained:

- `raw_label`: Original label supplied by the dataset.
- `label`: Standardized binary version of the supplied label.
- `canonical_label`: Independently verified label for strict phishing
  classification.

The supplied binary labels are interpreted as follows:

- 0: Negative class, generally legitimate or non-spam email.
- 1: Positive class, potentially spam, phishing, or fraud.

The canonical labels are defined as follows:

- 0: Verified legitimate email.
- 1: Verified phishing email.
- NULL: Unverified, ambiguous, or incompatible with the strict
  phishing classification task.

Canonical labels remain unassigned until their meanings can be
verified using dataset documentation or additional annotation.

## 4. Source-Specific Label Considerations

| Dataset | Original corpus purpose | Label consideration |
|---|---|---|
| CEAS 2008 | Spam filtering | Positive labels may include generic spam |
| Enron | Spam classification | Positive labels are not necessarily phishing |
| Ling-Spam | Spam filtering | Positive labels are not necessarily phishing |
| Nazario | Phishing collection | Positive labels are phishing candidates |
| Nigerian Fraud | Advance-fee fraud collection | Positive labels represent fraud or social engineering |
| SpamAssassin | Spam filtering | Positive labels may include generic spam |

These interpretations are based on the documented purposes of the
original collections. The precise transformations and label mappings
used in the downloaded versions require further verification.

Generic spam must not automatically be treated as confirmed phishing.

## 5. Preliminary Classification Task

The current experiments use the standardized supplied labels.

These experiments evaluate broad email threat classification rather
than independently verified phishing-only classification.

Results are therefore reported as preliminary supplied-label
classification results.

This distinction is particularly important for cross-source evaluation,
where differences in label definitions may contribute to observed
performance degradation.

## 6. Missing Values

Missing subjects and bodies are recorded using separate indicators.

Missing text fields are replaced with empty strings for processing.
Records containing no usable text are excluded from model training.

The initial audit identified:

- 347 missing subjects.
- 5 missing bodies.
- 0 missing binary labels.
- 0 records with completely empty combined text.

## 7. Duplicate Label Conflicts

Exact duplicate groups are identified using normalized SHA-256
text hashes.

Near-duplicate clusters are identified using MinHash, locality-sensitive
hashing, and Jaccard similarity.

Exact duplicate groups containing conflicting supplied labels are
excluded from model training.

Near-duplicate clusters containing conflicting labels are flagged for
review. The preliminary baseline experiments retain these clusters
within a single partition.

The controlled deduplicated and size-matched training experiments
exclude conflicting-label training clusters.

The initial audit identified:

- 0 conflicting exact duplicate groups.
- 1 conflicting near-duplicate cluster.

Conflicting labels must not be resolved automatically through majority
voting without additional evidence.

## 8. Single-Class Datasets

Nazario and Nigerian Fraud contain only positive supplied labels.

These datasets can contribute positive examples to pooled training
experiments.

When evaluated independently, positive-only datasets cannot support
meaningful two-class discrimination metrics such as ROC-AUC.

Positive-class recall and false-negative rate may be reported for
these datasets with appropriate qualifications.

## 9. Data Provenance

Primary download source:

https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset

Related curated dataset collection:

https://zenodo.org/records/8339691

The relationship between the downloaded files and the curated
collection should be verified before claiming identical provenance
or licensing.

Original corpus documentation, redistribution permissions, and
source-specific label definitions will be documented as verification
progresses.

## 10. Limitations and Future Work

The supplied labels may represent different classification objectives
across datasets.

Consequently, cross-source performance differences may reflect both
distribution shift and differences in label semantics.

Future work includes:

- Verifying source-specific label definitions.
- Establishing a strict phishing classification subset.
- Reviewing ambiguous and conflicting labels.
- Comparing supplied-label and verified-label experiments.
- Documenting dataset provenance and licensing.