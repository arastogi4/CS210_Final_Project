# CS210 email classification project

We compare supplied-label email classifiers across six sources and measure how near duplicates, training deduplication, and source shift affect evaluation.

1. Install the Python requirements with `python -m pip install -r requirements.txt`. The MLP uses the additional dependencies in `requirements-mlp.txt`.
2. Review [data sources](datasets/README.md), [label definitions](docs/label_policy.md), and the [pipeline and baseline commands](docs/methodology.md#15-reproducibility).
3. For the original experiments, obtain the private processed artifacts and saved splits/results. See [PostgreSQL setup, import, and verification](sql/README.md).
4. See [MLP setup, synthetic smoke check, GPU commands, and integration](docs/mlp.md). The CPU smoke test uses temporary synthetic inputs.
