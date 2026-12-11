# Analysis

From the repository root (Python 3.12, active virtual environment):

```powershell
python -m pip install -r requirements.txt
python -m analysis.eda
python -m analysis.visualize_results
python -m analysis.statistical_analysis
```

For the final analysis, extract the team's outer results archive into `Downloads/CS210_Final_Results` (keep the classical, MLP and DistilBERT ZIPs intact) and extract `CS210_original_snapshot.zip` into `Downloads/CS210_original_snapshot`. Adjust paths if needed.

```powershell
$results = "$HOME\Downloads\CS210_Final_Results"
$data = "$HOME\Downloads\CS210_original_snapshot\data\processed"
python -m analysis.final_analysis $results --clusters "$data\emails_clustered.parquet" --features "$data\email_features.parquet" --pairs "$data\duplicate_pairs.parquet"
python -m unittest analysis.test_statistical_analysis analysis.test_final_analysis
```

Expected: 179 runs, 294 bootstrap intervals, and 12 passing tests.

Results are saved in `results/figures/`. Keep the data and prediction archives outside the repo.
