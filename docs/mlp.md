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

## Pooled controlled comparison

Run the pooled original command above with the same code and default validation seed as the six commands below. Seed 42 selects one group-disjoint validation cohort from the base training partition. The test split stays fixed. All seven fits exclude conflicting-label clusters from the remaining fit pool. The deduplicated condition keeps one representative per cluster, minimizing the number of missing subject/body fields and breaking ties by email ID. Each control samples without replacement from the eligible pool and matches the deduplicated fit counts separately for every source and supplied label.

On PowerShell with CUDA available:

```powershell
python tests/smoke_test_mlp.py --device cuda
python -m src.train_mlp --split pooled --condition deduplicated --device cuda --output checkpoints/mlp
42..46 | ForEach-Object {
    python -m src.train_mlp --split pooled --condition size-matched --sampling-seed $_ --device cuda --output checkpoints/mlp
    if ($LASTEXITCODE -ne 0) { throw "MLP control failed for seed $_" }
}
```

For Saim's Windows x64 Python 3.11 environment, use the official CUDA 12.8 wheel and verify the driver can run it before the smoke test.

```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

[Official PyTorch wheels](https://pytorch.org/get-started/previous-versions/). The staged folders contain result artifacts. Weights are held in memory for early stopping during the run.

The original snapshot produced 52,789 eligible pooled fit rows, 13,198 validation rows, and 16,497 test rows. Deduplication and each of the five controls use 46,534 fit rows. The classical controls used 58,115 training rows under a separate protocol. Use `--plan-only` with any run command to verify the specific IDs and source/label counts without training. The original base seed, model seed, validation seed, and sampling seed are recorded separately.

For SQL integration, the base split remains train/test. The experiment CSV uses train/validation/test and the JSON carries the validation count and hash. Agree on this convention before combining result files. Keep the baseline results directory intact. To assemble a complete private inventory after all runs return:

```sh
python -m src.stage_mlp_results --original results --runs checkpoints/mlp --output checkpoints/final-results
```

Then ingest with `--results checkpoints/final-results` and verify using its `metrics.csv`. All staged experiments are identified by distinct settings-and-membership-derived IDs.
