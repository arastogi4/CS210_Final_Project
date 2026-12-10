# MLP training

From the repository root, install the project dependencies and a PyTorch build for the target machine. The extra requirements file installs PyTorch's default build. On the GPU machine, use a CUDA-compatible PyTorch build and confirm that PyTorch can access CUDA.

```sh
python -m pip install -r requirements.txt -r requirements-mlp.txt
python -c "import torch; print(torch.cuda.is_available())"
```

The script needs the original `emails_clustered.parquet`, tracked `metrics.csv`, saved base split CSVs, and corresponding baseline configuration JSONs. Use `--processed` and `--results` if those inputs are stored elsewhere.

## Synthetic CPU check

```sh
python tests/smoke_test_mlp.py
```

The test uses temporary synthetic data and does not write to the project results.

## GPU commands for Saim

```sh
python -m src.train_mlp --split pooled --device cuda --output checkpoints/mlp
python -m src.train_mlp --split ceas-to-enron --device cuda --output checkpoints/mlp
python -m src.train_mlp --split enron-to-ceas --device cuda --output checkpoints/mlp
python -m src.train_mlp --split five-to-spamassassin --device cuda --output checkpoints/mlp
```

Use `--device cpu` for a CPU run or omit the option for automatic CUDA/CPU selection. Use `--split-id <id>` to select a different saved near-aware supplied-label baseline. The MLP never regenerates a base split. It verifies saved membership hashes and excludes the held-out test partition from fitting and checkpoint selection.

The model uses the existing standard subject/body TF-IDF settings and a 256 → 128 → 1 MLP with ReLU, dropout 0.3, BCE with logits, and AdamW at 0.001. At most 20 epochs run with batch size 256 and patience 3. The model and validation seed default to 42. Validation uses duplicate-cluster groups within the base training partition. The script fits TF-IDF on the fit subset and converts sparse features to dense one batch at a time. It selects weights by validation loss, then evaluates the original test set once at threshold 0.5. Compare with full-training baselines with the smaller MLP fit set in mind. CUDA results may vary across devices and PyTorch versions.

Each experiment gets its own staging directory with `metrics_mlp.csv`, the standard prediction CSV and JSON config, the unchanged base split CSV, and an experiment membership CSV. Membership uses the existing `train` value for fitting and adds `validation` for base-training examples held out from fitting. The JSON records the base, fit, validation, and test membership hashes. Hand off these directories for integration with Saim's results. The MLP measures classification using supplied labels, whose positive class may include generic spam or fraud.

OpenAI Codex assisted with implementation and synthetic testing. The existing TF-IDF, split, and writer formats in `src/train.py`, `src/splits.py`, and `results/metrics.csv` were used as references.
