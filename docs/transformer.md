# DistilBERT Email Classification

## Objective

Evaluate whether contextual representations from a pretrained
transformer improve supplied-label email classification and
cross-source generalization compared with classical classifiers
and a TF-IDF-based multilayer perceptron.

## Configuration

- Model: distilbert/distilbert-base-uncased
- Full-model fine-tuning
- Maximum sequence length: 128 tokens
- Training batch size: 16
- Evaluation batch size: 32
- Gradient accumulation: 2
- Nominal effective batch size: 32
- Optimizer: AdamW
- Learning rate: 2e-5
- Weight decay: 0.01
- Gradient clipping: 1.0
- Initial epoch budget: 1
- Random seed: 42
- Mixed precision: FP16 on CUDA
- Classification threshold: 0.5

## Experimental Methodology

Original saved near-duplicate-aware test partitions are preserved.

A grouped validation partition is constructed exclusively from
the original training partition. Exact hashes and near-duplicate
clusters cannot cross fitting, validation, or testing partitions.

The original, deduplicated, and matched-control conditions use
identical validation and test memberships for a given split and seed.

Deduplication retains one representative per fitting cluster,
preferring records with fewer missing fields and then sorting
by email ID. Conflicting-label fitting clusters are excluded
from deduplicated and matched-control conditions.

Random controls match the deduplicated fitting partition's
sample count and joint source-label distribution.

Control sampling seeds are 42 through 46.

## Installation

Install the shared project dependencies and CUDA-enabled PyTorch.
The tested environment uses Python 3.11.9, PyTorch 2.11.0+cu128,
Transformers 5.27.0, Datasets 5.2.0, and Accelerate 1.16.0.

## Testing

Run the unit tests:

    python -m unittest discover -s tests -p smoke_test_transformer.py

Run a small end-to-end GPU smoke test:

    python -m src.train_transformer --split pooled --smoke-test --batch-size 8

Smoke-test outputs are not saved as research results.

## Training

    python -m src.train_transformer --split pooled --epochs 1

Other supported splits:

- ceas-to-enron
- enron-to-ceas
- five-to-spamassassin

Controlled experiments use --condition deduplicated or
--condition matched with --sampling-seed.

## Outputs

Completed experiments are saved under:

    results/transformer_runs/EXPERIMENT_ID/

Each experiment includes:

- metrics_transformer.csv
- training_history.csv
- predictions/EXPERIMENT_ID.csv
- predictions/EXPERIMENT_ID.json
- splits/EXPERIMENT_ID_membership.csv

Separate output directories prevent concurrent writes to the
classical metrics file. Final integration must validate and
consolidate these artifacts before database ingestion.

## Limitations

The supplied positive labels do not necessarily represent
independently verified phishing emails.

Truncation to 128 tokens may remove important email content.

Neural models reserve training records for validation, so their
fitting-set sizes differ from classical models.

GPU training is seeded but may not be completely deterministic.

Identical validation membership across MLP and DistilBERT must
be verified using the saved membership hashes before claiming
directly matched neural-model comparisons.