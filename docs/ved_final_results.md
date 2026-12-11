# Final EDA and results update — Ved

This supplements `docs/ved_findings.md` and `docs/dataset_provenance.md`. Use the final 179-run results instead of the earlier 42-run inventory.

## Dataset quality

There are 82,486 emails in the six datasets, out of which 39,595 emails have negative supplied labels and 42,891 emails have positive supplied labels. CEAS and Enron are responsible for 83.6% of the total dataset, while two other datasets, namely, Nazario and Nigerian Fraud, consist only of positive labels. In the audit, there were 347 missing subjects, 5 missing bodies, 596 redundant exact records, and 12,436 near-duplicate cluster records. Additionally, there are 426 cross-source clusters, as well as 1 cluster having conflicting labels. Enron and Ling-Spam datasets have zero detected conventional URL matches and zero uppercase ratios, which is consistent with differences in preprocessing. Positive labels include spam and fraud emails and do not necessarily identify verified phishing messages. Feature quartiles by source and label are available in `final_feature_quartiles.csv`.

## Final evaluation

There are 179 experiments in total, consisting of 53 experiments each for Logistic Regression (LR), Naive Bayes (NB), and Random Forest (RF), as well as 10 experiments each for MLP and DistilBERT. The total number of prediction rows that have been verified through saved memberships and evaluation metrics is 3,826,310 (not unique emails). In 69 classical runs, shared split memberships were used; the other 110 runs have experiment memberships. All five models have used identical test records, labels and sources for the four major evaluation settings, even though their training and validation budgets were different.

| Test setting | LR accuracy (%) | NB | RF | MLP | DistilBERT |
|---|---:|---:|---:|---:|---:|
| Pooled near-aware | 98.59 | 95.44 | 97.02 | 98.67 | 99.04 |
| CEAS to Enron | 76.23 | 63.75 | 65.17 | 78.14 | 85.99 |
| Enron to CEAS | 75.63 | 75.10 | 69.42 | 76.10 | 83.27 |
| Five sources to SpamAssassin | 90.11 | 90.85 | 84.85 | 93.42 | 90.32 |

DistilBERT has the highest pooled accuracy of 99.04%; however, it had an accuracy of only 85.99% when it was trained on CEAS and tested on Enron, and 83.27% in the opposite direction. The MLP has shown the highest SpamAssassin holdout accuracy of 93.42%. Thus, the good performance of a model on familiar data is not always accompanied by good performance on unfamiliar data. The variations in preprocessing, vocabulary, class distribution, and label definition might contribute to such deterioration in performance. Accuracy should be considered alongside F1 and false-negative rates. The pooled random, exact-aware and near-aware splits have different test memberships, so their differences do not establish a causal leakage effect.

## Controlled training reduction

In the controlled experiments, there was a comparison of the original training data, deduplicated training data, as well as five randomly selected training subsets, which were matched to the deduplicated training data in size and source-label composition. The test memberships were identical within each group, as were validation memberships for the neural models. As a result of the comparison, it has been found that relative to the matched controls, pooled deduplication has lowered accuracy of Logistic Regression, Random Forest, MLP, and DistilBERT by 5.95, 5.87, 6.04, and 5.34 percentage points, respectively. The accuracy of the Naive Bayes model has increased by 1.65 percentage points. Therefore, the results suggest that the choice of training records has an effect on performance beyond the size and source-label composition of the datasets. Effects vary across models and testing conditions. Sample SD describes variation across the five random training subsets, not a confidence interval.

| Model | Pooled original accuracy (%) | Dedup (%) | Matched mean (%) | Matched sample SD (pp) | Dedup minus mean (pp) |
|---|---:|---:|---:|---:|---:|
| LR | 98.59 | 92.60 | 98.56 | 0.075 | -5.95 |
| NB | 95.44 | 97.01 | 95.35 | 0.055 | +1.65 |
| RF | 97.02 | 90.93 | 96.81 | 0.092 | -5.87 |
| MLP | 98.67 | 92.65 | 98.68 | 0.051 | -6.04 |
| DistilBERT | 99.04 | 93.13 | 98.47 | 0.533 | -5.34 |

## Error analysis and ablations

Furthermore, the additional error analysis showed that, for four models, most of the additional false negatives are found in the single cluster of 987 positively labeled CEAS emails. All emails in the cluster have unique exact hashes, and pairwise Jaccard similarity coefficients ranged from approximately 0.952 to 0.987. All original models, as well as all matched controls, classified these emails correctly. After deduplication, Logistic Regression, MLP, and DistilBERT models misclassified all 987 emails, Random Forest missed 986 emails, and the Naive Bayes model missed none. Such analysis specifies where the performance drop occurred, but it does not explain the reason for this behavior after deduplication. The conflicting-label cluster contains two CEAS emails with opposite supplied labels (Jaccard similarity 0.865403). Error summaries and feature quartiles are in `final_source_errors.csv`, `final_paired_source_errors.csv` and `final_error_feature_quartiles.csv`. No raw messages are reproduced.

Incorporation of the structural features into TF-IDF has changed accuracy across 12 classical model/split comparisons in the range of −0.98 to +2.21 percentage points. Minimal preprocessing changed the accuracy in the range of −3.62 to +0.34 percentage points, while oversampling resulted in changes ranging from −3.38 to +1.76 percentage points. The models using only the structural features had lower accuracy in all 12 comparisons. Such results suggest that the value of the features depends on the particular dataset, preprocessing, and model structure. Oversampling multiplicities were not supplied, so not every repeated training instance could be verified. See `final_ablation_differences.csv`.

## Paired statistics

The paired cluster bootstrapping was performed in 14 controlled experiment groups, resulting in 294 confidence intervals of differences in accuracy, F1-score, and false-negative rate. The comparisons include deduplication versus the original, each of five matched controls, and the mean of the five control metrics. A total of 2,000 resamples with the seed of 42 were used for each comparison. Entire duplicate clusters were sampled with replacement, using the same resample across conditions, to take into account dependence between similar emails. All 2,000 replicates were valid in every comparison.

| Model | Dedup minus matched mean accuracy (pp) | 95% paired cluster-bootstrap interval (pp) |
|---|---:|---:|
| LR | -5.95 | [-16.09, +0.08] |
| NB | +1.65 | [+1.35, +1.96] |
| RF | -5.87 | [-16.06, +0.23] |
| MLP | -6.04 | [-16.18, +0.02] |
| DistilBERT | -5.34 | [-15.55, +0.78] |

While four models showed substantial pooled accuracy reductions after deduplication, the 95% confidence intervals of those reductions included zero. Only the Naive Bayes model showed a pooled accuracy improvement with an interval entirely above zero, ranging from +1.35 to +1.96 percentage points. Such wide intervals for the other models are consistent with the influence of the largest duplicate cluster, which makes up 5.98% of the pooled test set. Such intervals are exploratory, unadjusted for multiple comparisons and conditional on the fitted models and evaluated data. They do not establish universal effects of deduplication or measure training variability. Full results are in `final_cluster_bootstrap.csv`.

## Reproducibility and report figures

The analysis scripts generate reproducible figures and statistical summaries without retraining the models or modifying the existing training pipeline. Six additional automated tests passed; no synthetic results are used as research findings.

Place the three model-result ZIPs outside the repository and extract the original snapshot separately. Run from the repository root (adjust paths as needed):

```powershell
python -m analysis.final_analysis "$HOME\Downloads\CS210_Final_Results" --clusters "$HOME\Downloads\CS210_original_snapshot\data\processed\emails_clustered.parquet" --features "$HOME\Downloads\CS210_original_snapshot\data\processed\email_features.parquet" --pairs "$HOME\Downloads\CS210_original_snapshot\data\processed\duplicate_pairs.parquet"
python -m unittest analysis.test_final_analysis
```

The repository script uses Pandas/PyArrow. PyArrow was unavailable in the analysis environment, so a temporary Snappy/Thrift reader was used to decode the needed Parquet columns. Verify the results locally with the installed PyArrow before committing. Outputs are aggregate summaries and figures under `results/figures/`. Keep private data and prediction archives out of Git.

Suggested report figures: `class_counts.png`, `duplicate_rates.png`, `final_model_accuracy.png`, `final_model_false_negative_rate.png`, `final_bootstrap_accuracy.png`, `final_largest_cluster_errors.png`. Error bars in the pooled control plot show sample SD, not confidence intervals. Include source acknowledgments, supplied-label limitations and an accurate AI-use disclosure in the final group report, as required by the assignment plan.
