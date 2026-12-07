# Experimental Methodology

## 1. Research Objective

This project investigates how dataset quality, duplicate contamination,
preprocessing differences, and source distribution shifts affect
machine learning models for phishing and malicious email detection.

The objective is not simply to maximize classification accuracy on a
randomly partitioned dataset, but to evaluate whether models generalize
across different email collections under controlled evaluation
conditions.

## 2. Research Questions

1. How much does classification performance change when models are
   evaluated on previously unseen dataset sources?

2. How frequently do exact and near-duplicate emails occur within and
   across datasets?

3. Does preventing duplicate leakage between training and testing
   partitions change measured classification performance?

4. Does removing redundant training examples improve or reduce
   classification performance?

5. Are the effects of deduplication attributable to redundancy itself,
   reduced training size, or changes in source and class distributions?

6. How do preprocessing differences and structural email features
   influence cross-source generalization?

7. Do traditional classifiers, neural networks, and transformer-based
   models respond differently to these conditions?

## 3. Dataset Integration

Six email datasets are integrated:

- CEAS 2008
- Enron
- Ling-Spam
- Nazario
- Nigerian Fraud
- SpamAssassin

The integrated collection contains 82,486 email records.

| Dataset | Records | Label 0 | Label 1 |
|---|---:|---:|---:|
| CEAS 2008 | 39,154 | 17,312 | 21,842 |
| Enron | 29,767 | 15,791 | 13,976 |
| Ling-Spam | 2,859 | 2,401 | 458 |
| Nazario | 1,565 | 0 | 1,565 |
| Nigerian Fraud | 3,332 | 0 | 3,332 |
| SpamAssassin | 5,809 | 4,091 | 1,718 |
| Total | 82,486 | 39,595 | 42,891 |

The individual source files are used rather than the additional
combined Parquet distribution to avoid introducing potentially
overlapping records.

Each record receives a unique email identifier and retains its
original dataset source and source row.

Subject and body fields are combined into a text representation for
model training. Original available fields are preserved separately.

The processed dataset is stored in Parquet format.

The preliminary experiments use the supplied binary labels.
These labels may represent legitimate email, spam, phishing, or fraud,
depending on the original dataset.

The distinction between supplied labels and verified phishing labels
is documented separately in `docs/label_policy.md`.

## 4. Data Quality Analysis

The initial data audit measures:

- Dataset sizes.
- Supplied class distributions.
- Missing subjects and bodies.
- Missing labels.
- Empty combined text.
- Exact duplicate groups.
- Cross-source duplicate groups.
- Conflicting labels.

Initial findings:

| Metric | Count |
|---|---:|
| Total records | 82,486 |
| Missing subjects | 347 |
| Missing bodies | 5 |
| Missing binary labels | 0 |
| Empty combined text | 0 |
| Unique normalized text hashes | 81,890 |
| Redundant exact records | 596 |
| Exact duplicate groups | 484 |
| Records in exact duplicate groups | 1,080 |
| Cross-source exact hashes | 2 |
| Conflicting exact label groups | 0 |

Missing subjects and bodies are replaced with empty strings while
separate indicators preserve information about missingness.

Records with completely empty combined text are excluded from
model training.

## 5. Exact Duplicate Detection

Email subjects and bodies are normalized using:

1. Unicode NFKC normalization.
2. Case folding.
3. Whitespace normalization.

The normalized subject and body are combined and hashed using SHA-256.

Records sharing the same hash are treated as exact duplicates under
this normalization policy.

This definition identifies normalized text equality rather than
necessarily byte-for-byte equality of the original email records.

Original records are retained so that duplicate contamination can be
measured rather than removed before analysis.

Exact duplicate groups containing conflicting supplied labels are
excluded from model training.

## 6. Near-Duplicate Detection

Exact hashing cannot identify emails containing small modifications,
different formatting, or slightly altered repeated content.

Near-duplicate detection is therefore performed using token shingles,
MinHash, locality-sensitive hashing, and Jaccard similarity.

### 6.1 Token Shingles

Each email is normalized and tokenized into words.

Consecutive sequences of three tokens are represented as a set of
word shingles.

For example:

"please verify your account immediately"

produces:

- please verify your
- verify your account
- your account immediately

Shingles preserve local word ordering while allowing comparison
between emails containing partially modified content.

### 6.2 MinHash

MinHash signatures approximate the Jaccard similarity between sets
without requiring direct comparison of every element.

The implementation uses:

- 128 MinHash permutations.
- Random seed 42.
- Three-word shingles.

One representative from each exact hash group is used during
near-duplicate candidate retrieval.

This avoids repeatedly comparing records already identified as
exact duplicates.

### 6.3 Locality-Sensitive Hashing

Locality-sensitive hashing identifies candidate email pairs with
similar MinHash signatures.

The candidate retrieval threshold is 0.75.

This reduces the computational cost compared with exhaustive
pairwise comparison of all email records.

The candidate threshold is lower than the final acceptance
threshold to improve retrieval of potentially similar records.

Candidate retrieval remains approximate and does not guarantee
that every qualifying pair will be found.

### 6.4 Jaccard Similarity

Candidate pairs are verified using their actual shingle sets.

Jaccard similarity is defined as:

J(A, B) = |A intersect B| / |A union B|

where A and B represent the shingle sets of two emails.

The numerator represents the number of shared shingles.

The denominator represents the total number of distinct shingles
across both emails.

A candidate pair is accepted when its Jaccard similarity is at
least 0.85.

MinHash and LSH are used for candidate retrieval, while the final
acceptance decision uses exact Jaccard similarity.

### 6.5 Duplicate Clustering

Exact duplicate records and accepted near-duplicate pairs are joined
using a union-find data structure.

Connected components are assigned unique duplicate cluster IDs.

Cluster membership is transitive. Therefore, two records in the same
cluster are not necessarily directly similar above the threshold.

For example, if email A matches email B and email B matches email C,
all three belong to the same cluster even if A and C do not directly
meet the similarity threshold.

This clustering policy is used to prevent related records from
crossing training and testing boundaries.

### 6.6 Initial Near-Duplicate Findings

| Metric | Result |
|---|---:|
| Candidate pairs examined | 1,644,608 |
| Verified near-duplicate pairs | 1,464,277 |
| Cross-source near-duplicate pairs | 659 |
| Total duplicate clusters | 72,624 |
| Multi-record clusters | 3,414 |
| Near-duplicate clusters | 2,996 |
| Records in near-duplicate clusters | 12,436 |
| Cross-source clusters | 426 |
| Conflicting-label clusters | 1 |
| Largest cluster | 987 |

Approximately 15.08% of the integrated records belong to clusters
containing detected near duplicates.

Retaining one representative per cluster across the entire collection
would reduce the dataset from 82,486 to 72,624 records before
additional conflict handling.

This is a potential reduction of approximately 11.96%.

Large clusters require additional inspection to determine whether
they represent redundant emails, shared templates, or transitive
connections between less similar messages.

## 7. Structural Feature Extraction

Eight structural features are extracted from every email.

| Feature | Description |
|---|---|
| character_count | Number of characters in combined text |
| word_count | Number of whitespace-separated words |
| subject_length | Number of characters in the subject |
| url_count | Number of detected URL patterns |
| exclamation_count | Number of exclamation marks |
| digit_ratio | Proportion of characters that are digits |
| uppercase_ratio | Proportion of uppercase characters |
| suspicious_keyword_count | Matches to a predefined keyword list |

These features are stored separately from the original email records.

Per-source and per-source-label feature summaries are generated
for exploratory data analysis.

### 7.1 Preprocessing Artifact Investigation

Initial exploratory analysis identified systematic formatting
differences in the Enron and Ling-Spam datasets.

Both collections contain lowercase text and tokenized punctuation.

Neither dataset contains conventional URL prefixes detected by the
initial URL regular expression.

However, direct inspection identified tokenized HTTP or HTTPS
prefixes in both collections.

| Dataset | Conventional URL matches | Emails with tokenized URL prefixes |
|---|---:|---:|
| Enron | 0 | 5,454 |
| Ling-Spam | 0 | 1,102 |

These observations are consistent with prior preprocessing of the
downloaded dataset versions.

The precise original preprocessing procedures require further
documentation.

Structural features may therefore capture dataset-specific
formatting artifacts rather than transferable characteristics of
malicious emails.

### 7.2 Keyword Distribution Differences

Initial feature analysis also identified differences in suspicious
keyword counts across dataset sources and supplied labels.

In CEAS, negative examples contain more suspicious keyword matches
on average than positive examples.

The opposite relationship is observed in Enron, Ling-Spam, and
SpamAssassin.

These findings motivate further investigation into whether engineered
features improve or reduce cross-source generalization.

Email length and source-specific preprocessing may contribute to
these differences.

### 7.3 Planned Feature Improvements

The original structural features are preserved.

Additional experiments will investigate:

- Tokenization-aware URL detection.
- Keyword frequencies normalized by email length.
- Text-only versus structural-feature-only classification.
- Combined text and structural features.
- Source-specific feature distributions.

These improvements will be evaluated separately rather than
silently replacing the original baseline features.

## 8. Text Representation

Traditional machine learning models use TF-IDF representations of
combined email subjects and bodies.

TF-IDF assigns weights to terms based on their frequency within a
document and their prevalence across the training corpus.

The baseline configuration uses:

- Unigrams and bigrams.
- Maximum vocabulary size of 10,000.
- Minimum document frequency of 2.
- Sublinear term frequency scaling.
- Lowercase normalization.
- Unicode accent normalization.
- Float32 feature representation.

TF-IDF vocabulary and inverse document frequencies are fitted
exclusively on training records.

The fitted vectorizer transforms the testing records without
refitting.

When structural features are included, feature scaling must also
be fitted exclusively on training records.

Any class balancing or oversampling must be performed only on
training records.

These restrictions prevent information from the testing partition
from influencing the fitted preprocessing pipeline.

## 9. Classification Models

### 9.1 Logistic Regression

A linear probabilistic classifier using TF-IDF features.

Baseline configuration:

- Maximum iterations: 1,000.
- Random seed: 42.
- Remaining parameters use scikit-learn defaults.

### 9.2 Multinomial Naive Bayes

A probabilistic classifier commonly used for text classification.

Baseline configuration:

- Additive smoothing parameter: 1.0.

### 9.3 Random Forest

An ensemble of decision trees trained on TF-IDF features.

Baseline configuration:

- Number of trees: 50.
- Maximum tree depth: 40.
- Feature selection: square root.
- Random seed: 42.
- Parallel workers: 4.

These configurations establish reproducible initial baselines rather
than exhaustively optimized models.

### 9.4 Planned Neural Network

A multilayer perceptron will be evaluated using TF-IDF and optionally
engineered structural features.

This will investigate whether nonlinear neural representations
improve performance relative to traditional classifiers.

Model architecture, regularization, optimizer settings, and training
parameters will be documented when implemented.

### 9.5 Planned Transformer

A pretrained DistilBERT model will be fine-tuned for binary email
classification.

Transformer experiments will use leakage-aware partitions and
training-only model fitting.

Validation data will be separated from final testing data for
hyperparameter selection and early stopping.

The implementation will document:

- Pretrained checkpoint.
- Tokenizer configuration.
- Maximum sequence length.
- Truncation policy.
- Batch size.
- Learning rate.
- Number of training epochs.
- Validation strategy.
- Hardware and training time.

Transformer truncation may remove relevant information from long
emails and will be considered when interpreting performance.

## 10. Evaluation Strategies

### 10.1 Random Pooled Split

All eligible sources are combined and randomly divided into
approximately 80% training and 20% testing records.

The split is stratified by supplied label.

Duplicate records may appear in both partitions.

This represents a conventional baseline evaluation.

### 10.2 Exact-Duplicate-Aware Split

Records sharing an exact normalized text hash are assigned to the
same partition.

Stratified group splitting is used to approximately preserve class
distributions while preventing exact duplicate leakage.

Near-duplicate records with different exact hashes may still appear
across partitions.

### 10.3 Near-Duplicate-Aware Split

Records sharing a duplicate cluster ID are assigned to the same
partition.

This prevents detected exact and near-duplicate clusters from
crossing the training and testing boundary.

The random seed is fixed at 42.

For the grouped strategies, a five-fold stratified group splitter is
used.

A fold is selected based on its proximity to the desired test size
and overall class distribution, not model performance.

### 10.4 Within-Source Evaluation

Models are trained and tested using records from the same source.

Initial within-source experiments use CEAS and Enron with
near-duplicate-aware partitioning.

These experiments establish source-specific reference performance
for comparison against cross-source evaluation.

### 10.5 Cross-Source Evaluation

Models are trained on one or more sources and tested on an entirely
different source.

The initial configurations are:

| Training sources | Testing source |
|---|---|
| CEAS | Enron |
| Enron | CEAS |
| CEAS, Enron, Ling-Spam, Nazario, Nigerian Fraud | SpamAssassin |

Testing records whose duplicate groups appear in training are
excluded to prevent detected cross-source duplicate leakage.

This exclusion policy may alter the testing class distribution.

The policy and resulting record counts must be documented when
interpreting cross-source performance.

An alternative policy that removes overlapping training records
while preserving the complete held-out testing source may be
investigated in subsequent experiments.

### 10.6 Initial Experimental Configurations

The preliminary baseline experiments include:

1. Pooled random split.
2. Pooled exact-duplicate-aware split.
3. Pooled near-duplicate-aware split.
4. Within-source CEAS.
5. Within-source Enron.
6. CEAS to Enron transfer.
7. Enron to CEAS transfer.
8. Five-source to SpamAssassin transfer.

Each configuration is evaluated using Logistic Regression,
Multinomial Naive Bayes, and Random Forest.

This produces 24 initial model evaluations.

## 11. Controlled Deduplicated Training

Duplicate-aware splitting prevents duplicate leakage but does not
remove repeated examples within the training partition.

A separate controlled experiment investigates the effect of removing
redundant training records.

The original pooled near-duplicate-aware split is reused.

Shared split identifier:

8857ab2e43f9134dbf93

Original partition sizes:

- Training: 65,989 records.
- Testing: 16,497 records.

The testing partition remains unchanged.

### 11.1 Conflicting-Label Handling

Training records belonging to conflicting-label clusters are
excluded.

One conflicting cluster containing two training records was
identified in this experiment.

The cluster is excluded rather than assigning an arbitrary
representative label.

### 11.2 Representative Selection

One representative is retained from each remaining training cluster.

Representatives are selected deterministically by preferring records
with fewer missing text fields, followed by email identifier ordering.

The representative policy does not use testing labels or model
performance.

### 11.3 Training Reduction

The resulting training set contains 58,115 records.

A total of 7,874 records are removed:

- 7,872 redundant training records.
- 2 records from a conflicting-label cluster.

This corresponds to an 11.93% reduction in training size.

| Source | Original training | Retained training |
|---|---:|---:|
| CEAS | 31,214 | 26,260 |
| Enron | 23,935 | 22,317 |
| Ling-Spam | 2,279 | 2,184 |
| Nazario | 1,246 | 1,142 |
| Nigerian Fraud | 2,662 | 2,142 |
| SpamAssassin | 4,653 | 4,070 |
| Total | 65,989 | 58,115 |

The positive-class proportion changes from approximately 52.00%
to 48.17%.

### 11.4 Controlled Evaluation

TF-IDF is fitted again using only the retained training records.

All three classifiers use the original baseline hyperparameters.

All three classifiers are evaluated on the identical original
16,497 testing records.

The implementation verifies that testing email identifiers and
labels match the original saved predictions.

The original split identifier is preserved, while each new model
experiment receives a separate experiment identifier.

Actual experiment membership is recorded independently from
the original split membership.

## 12. Size-Matched Random Controls

Deduplication changes training size, source composition, and class
distribution.

To control for these changes, a random sampling experiment is
implemented using the original near-duplicate-aware training
partition.

### 12.1 Sampling Procedure

The same conflicting-label training clusters are excluded.

Random training records are sampled without replacement to match
the deduplicated training set's record counts for every combination
of dataset source and supplied label.

The control therefore matches:

- Total training size.
- Source distribution.
- Class distribution.
- Joint source-label distribution.
- Original testing membership.

Unlike the deduplicated training condition, the random control may
retain multiple records from the same duplicate cluster.

### 12.2 Repeated Sampling

Five sampling seeds are used:

42, 43, 44, 45, and 46.

Each sampled training set is evaluated using all three classifiers.

This produces 15 additional model evaluations.

Mean, standard deviation, minimum, and maximum performance are
reported across the five sampling repetitions.

### 12.3 Experimental Conditions

| Condition | Training records | Testing records |
|---|---:|---:|
| Original near-aware baseline | 65,989 | 16,497 |
| Deduplicated training | 58,115 | 16,497 |
| Size-matched random control | 58,115 | 16,497 |

All conditions use the same original testing partition.

The deduplicated and size-matched conditions additionally share
the same conflicting-label exclusion policy.

### 12.4 Validation

The control implementation verifies:

- Matching training set sizes.
- Matching source-label distributions.
- Unique sampled email identifiers.
- Membership within the original training partition.
- Identical testing email identifiers.
- Identical testing labels.
- Zero detected exact hash overlap.
- Zero detected near-duplicate cluster overlap.

### 12.5 Interpretation

The comparison between the original baseline and deduplicated
training measures the combined effects of removing redundant
records, reducing training size, excluding conflicting records,
and changing training composition.

The comparison between deduplicated training and the size-matched
random controls provides a more targeted investigation of
duplicate-aware record selection.

The controls do not eliminate all possible confounding factors.

For example, the representative-selection policy may influence
which text patterns remain in the deduplicated training set.

The five sampling repetitions measure sensitivity to random
training subset selection. They do not independently establish
population-level confidence intervals.

## 13. Evaluation Metrics

The following metrics are recorded:

- Accuracy.
- Precision.
- Recall.
- Positive-class F1 score.
- Macro F1 score.
- ROC-AUC.
- Average precision.
- False-negative rate.
- Confusion matrix.
- Model fitting time.

### 13.1 Confusion Matrix

The binary confusion matrix records:

- True negatives (TN).
- False positives (FP).
- False negatives (FN).
- True positives (TP).

### 13.2 Classification Metrics

Accuracy:

(TP + TN) / (TP + TN + FP + FN)

Precision:

TP / (TP + FP)

Recall:

TP / (TP + FN)

F1 score:

2 * precision * recall / (precision + recall)

False-negative rate:

FN / (FN + TP)

Macro F1 is calculated by averaging the F1 scores of the two
classes with equal weighting.

### 13.3 Security-Relevant Evaluation

False-negative rate is particularly relevant because incorrectly
classifying malicious emails as legitimate may create security risks.

However, the current positive labels include broader spam and fraud
categories, so these results must not be interpreted exclusively
as verified phishing detection rates.

Single-class testing datasets are handled separately, and metrics
requiring both classes are not reported as meaningful.

### 13.4 Runtime Measurement

Model fitting time is recorded separately.

The reported model fitting time excludes:

- Dataset loading.
- Duplicate detection.
- Structural feature extraction.
- TF-IDF fitting and transformation.
- Prediction generation.
- Evaluation and output writing.

Consequently, model fitting time should not be interpreted as
total end-to-end pipeline runtime.

## 14. Database Architecture

A relational PostgreSQL database is designed to store:

- Dataset provenance and label policies.
- Original and standardized email records.
- Exact and near-duplicate relationships.
- Duplicate clusters.
- Extracted structural features.
- Reproducible data splits.
- Experiment configurations.
- Actual experiment membership.
- Individual predictions.
- Evaluation metrics.

Data splits are represented independently of model experiments so
multiple models can reference the same partition.

Experiment membership records the actual training subset used by
each model, including deduplicated and randomly sampled conditions.

Leakage grouping depends on the splitting strategy:

- Random splitting uses individual email identifiers.
- Exact-aware splitting uses normalized text hashes.
- Near-aware splitting uses duplicate cluster identifiers.

The database design must support these different grouping policies
without imposing a universal duplicate restriction on the random
baseline.

Cross-source overlap exclusion policies must also be recorded
to distinguish training-side and testing-side exclusion.

The database design is intended to support reproducibility,
analytical SQL queries, and comparisons across experimental
configurations.

The current Python pipeline uses Parquet and CSV files.

PostgreSQL implementation and ingestion are subsequent development
tasks.

The database will store and query experimental outputs rather than
replace the Python model training pipeline.

## 15. Reproducibility

The project preserves:

- Original dataset identifiers.
- Deterministic email identifiers.
- Original source rows.
- Exact text hashes.
- Duplicate cluster assignments.
- Random seeds.
- Shared split identifiers.
- Experiment identifiers.
- Model configurations.
- Training and testing membership.
- Individual model predictions.
- Evaluation metrics.

Existing experiment results are preserved when additional
experiments are performed.

### 15.1 Processing Scripts

| Script | Purpose |
|---|---|
| src/prepare_data.py | Dataset integration and initial quality audit |
| src/deduplicate.py | Exact and near-duplicate clustering |
| src/features.py | Structural feature extraction |
| src/splits.py | Reproducible evaluation partitions |
| src/train.py | Traditional classifier experiments |
| src/train_deduplicated.py | Controlled deduplicated training |
| src/train_size_matched.py | Repeated size-matched random controls |

### 15.2 Execution Order

The foundational processing pipeline is executed in the
following order:

1. Prepare and integrate the datasets.
2. Identify exact and near-duplicate clusters.
3. Extract structural features.
4. Generate evaluation partitions.
5. Train and evaluate baseline classifiers.
6. Perform controlled deduplicated training.
7. Perform repeated size-matched random controls.

Structural feature extraction can run independently of near-duplicate
clustering after the initial data preparation stage.

### 15.3 Baseline Execution Commands

```bash
python -m src.prepare_data
python -m src.deduplicate
python -m src.features

python -m src.train --mode pooled --strategy random

python -m src.train --mode pooled --strategy exact

python -m src.train --mode pooled --strategy near

python -m src.train --mode within --sources ceas enron --strategy near

python -m src.train --mode cross --train-sources ceas --test-sources enron --strategy near

python -m src.train --mode cross --train-sources enron --test-sources ceas --strategy near

python -m src.train --mode cross --train-sources ceas enron ling nazario nigerian_fraud --test-sources spamassassin --strategy near

python -m src.train_deduplicated

python -m src.train_size_matched
```

Training experiments are executed sequentially to avoid concurrent
writes to the shared metrics file.

### 15.4 Generated Outputs

Processed datasets:

- data/processed/emails.parquet
- data/processed/emails_clustered.parquet
- data/processed/duplicate_pairs.parquet
- data/processed/email_features.parquet

Data quality results:

- results/dataset_audit.csv
- results/audit_summary.csv
- results/exact_duplicates.csv
- results/cross_source_duplicates.csv
- results/label_conflicts.csv
- results/duplicate_clusters.csv
- results/duplicate_summary.csv
- results/duplicate_source_summary.csv
- results/cross_source_near_duplicates.csv

Feature analysis results:

- results/feature_source_summary.csv
- results/feature_label_summary.csv

Machine learning results:

- results/metrics.csv
- results/predictions/
- results/splits/

Controlled deduplication results:

- results/deduplicated_training_summary.csv
- results/deduplicated_training_sources.csv
- results/deduplicated_training_comparison.csv

Size-matched control results:

- results/size_matched_results.csv
- results/size_matched_sampling_summary.csv
- results/controlled_training_comparison.csv

The final three control result files are generated upon successful
completion of the size-matched experiment script.

## 16. Preliminary Experimental Findings

### 16.1 Duplicate Leakage

| Split strategy | Shared exact hashes | Shared near-duplicate clusters |
|---|---:|---:|
| Random | 158 | 1,371 |
| Exact-aware | 0 | 1,195 |
| Near-aware | 0 | 0 |

Exact-aware splitting eliminates detected exact hash overlap but
does not eliminate near-duplicate cluster overlap.

Near-aware splitting eliminates both forms of detected overlap.

### 16.2 Baseline Accuracy

| Experiment | LR | NB | RF |
|---|---:|---:|---:|
| Pooled random | 98.65% | 95.57% | 97.45% |
| Pooled exact-aware | 98.72% | 95.54% | 97.20% |
| Pooled near-aware | 98.59% | 95.44% | 97.02% |
| Within CEAS | 99.32% | 92.80% | 98.70% |
| Within Enron | 98.76% | 98.15% | 97.45% |
| CEAS to Enron | 76.23% | 63.75% | 65.17% |
| Enron to CEAS | 75.63% | 75.10% | 69.42% |
| Five sources to SpamAssassin | 90.11% | 90.85% | 84.85% |

Pooled classification performance remains relatively stable across
the three splitting strategies.

However, substantial performance degradation occurs when models
trained on one source are evaluated on another source.

Logistic Regression accuracy decreases by approximately 23
percentage points when comparing within-source performance
against CEAS-Enron cross-source transfer.

This suggests that source-specific distribution differences are
an important challenge for generalization.

Differences in label semantics, preprocessing, and evaluation
composition may also contribute to the observed degradation.

### 16.3 Controlled Deduplicated Training Results

| Model | Original accuracy | Deduplicated accuracy | Change |
|---|---:|---:|---:|
| Logistic Regression | 98.59% | 92.60% | -5.98 pp |
| Multinomial Naive Bayes | 95.44% | 97.01% | +1.56 pp |
| Random Forest | 97.02% | 90.93% | -6.09 pp |

| Model | Original F1 | Deduplicated F1 | Change |
|---|---:|---:|---:|
| Logistic Regression | 98.65% | 92.47% | -6.18 pp |
| Multinomial Naive Bayes | 95.49% | 97.10% | +1.61 pp |
| Random Forest | 97.15% | 90.79% | -6.36 pp |

Removing redundant training records produces different observed
effects across the three classifiers.

Logistic Regression and Random Forest experience substantial
performance reductions, while Multinomial Naive Bayes improves.

Because training size and source-label composition also change,
these results cannot yet be attributed exclusively to the removal
of redundant examples.

The size-matched random controls are designed to investigate
these alternative explanations.

## 17. Planned Additional Experiments

### 17.1 Cross-Source Controlled Deduplication

The controlled deduplication experiment will be extended to
cross-source evaluation.

The planned configurations are:

- CEAS to Enron.
- Enron to CEAS.
- Five sources to SpamAssassin.

Each configuration will compare:

1. Original training data.
2. Deduplicated training data.
3. Repeated size-matched random training subsets.

The original testing membership will remain unchanged within
each controlled comparison.

This will investigate whether removing redundant training records
affects performance on previously unseen sources differently
from pooled evaluation.

### 17.2 Representative Selection Sensitivity

The deterministic representative-selection policy will be compared
against alternative policies, including random representative
selection within each non-conflicting cluster.

Repeated experiments will investigate whether performance depends
on which particular email is retained.

### 17.3 Duplicate Cluster Validation

Unusually large duplicate clusters will be inspected to evaluate:

- Repeated email templates.
- Quoted or forwarded email content.
- Tokenization artifacts.
- Transitive cluster connections.
- Potentially incorrect near-duplicate associations.
- Conflicting supplied labels.

Alternative Jaccard thresholds may be evaluated to measure
sensitivity to the duplicate definition.

### 17.4 Structural Feature Ablation

The contribution of structural features will be investigated by
comparing:

- TF-IDF only.
- Structural features only.
- TF-IDF combined with structural features.

The same evaluation partitions will be reused across conditions.

### 17.5 Preprocessing Ablation

Alternative preprocessing configurations will investigate:

- Lowercase normalization.
- Accent normalization.
- Tokenized URL handling.
- Source-specific formatting artifacts.
- Alternative text representations.

Preprocessing configurations will be documented and evaluated
using consistent partitions.

### 17.6 Class Balancing

Training-only class balancing will be compared against the
original class distribution.

Any oversampling will be performed after partitioning and will
not modify the testing data.

### 17.7 Neural Network and Transformer Evaluation

A multilayer perceptron and a fine-tuned DistilBERT classifier
will be evaluated against the traditional models.

The experiments will prioritize leakage-aware evaluation and
cross-source generalization rather than random-split accuracy alone.

### 17.8 Statistical Analysis

Paired statistical comparisons will use individual predictions
from models evaluated on identical testing records.

Cluster-aware bootstrap resampling will be investigated to
account for dependence between related emails.

Confidence intervals will be estimated for selected performance
metrics and differences between experimental conditions.

Repeated training subset experiments and test-set bootstrap
experiments will be interpreted separately.

### 17.9 Error Analysis

False positives and false negatives will be examined by:

- Dataset source.
- Supplied class label.
- Duplicate cluster membership.
- Email length.
- Structural features.
- Model architecture.
- Evaluation strategy.

This analysis will investigate recurring model failure patterns
and potential source-specific biases.

### 17.10 Verified Phishing Labels

Where sufficient provenance and annotation are available, a
stricter phishing classification subset will be constructed.

Generic spam will not automatically be assigned a verified
phishing label.

Experiments using verified labels will be distinguished from
the preliminary supplied-label experiments.

## 18. Current Limitations

### 18.1 Label Semantics

The supplied binary labels do not necessarily represent identical
classification tasks across all datasets.

Some positive examples may represent generic spam rather than
confirmed phishing.

Cross-source performance differences may therefore reflect
differences in both data distributions and classification objectives.

### 18.2 Approximate Duplicate Detection

Near-duplicate detection is approximate and may miss similar emails.

MinHash and LSH retrieve candidate pairs probabilistically.

A measured overlap of zero indicates that no detected duplicate
groups cross the partitions under the implemented policy.

It does not establish that every possible form of duplication
has been eliminated.

### 18.3 Transitive Clustering

Connected-component clustering can group emails through transitive
relationships even when individual pairs are not directly similar.

Large clusters may contain meaningful variations rather than
entirely redundant records.

### 18.4 Different Testing Partitions

Random and grouped splitting strategies produce different testing
partitions.

Their performance differences cannot be attributed exclusively
to duplicate leakage.

Controlled deduplicated training and size-matched experiments
address this issue by preserving the original testing membership.

### 18.5 Training Distribution Changes

Deduplicated training may remove useful repeated patterns and
change training distributions.

The size-matched random controls account for training size and
joint source-label composition, but do not eliminate every
difference between the selected training subsets.

### 18.6 Representative Selection

The current representative policy prefers records with fewer
missing fields and then orders by email identifier.

This deterministic policy may systematically favor particular
sources or text variants.

Alternative representative policies require evaluation.

### 18.7 Cross-Source Exclusion Policy

Removing overlapping testing records may change the composition
of a held-out dataset.

In the five-source to SpamAssassin experiment, 509 overlapping
testing records were excluded, all with positive supplied labels.

Consequently, the resulting evaluation does not represent the
complete original SpamAssassin distribution.

### 18.8 Dataset Preprocessing

The downloaded datasets exhibit inconsistent formatting.

Some sources contain lowercased and tokenized text, while others
preserve capitalization and conventional URL formatting.

These differences may create artificial source-specific signals.

### 18.9 Statistical Uncertainty

The preliminary baseline experiments use fixed evaluation
partitions and model seeds.

The size-matched controls introduce repeated sampling but do not
independently establish population-level statistical significance.

Further paired and cluster-aware statistical analysis is needed.

### 18.10 Model Selection

The traditional models use fixed initial hyperparameters.

The current results do not establish that any classifier has
been optimally tuned.

Future hyperparameter selection must use training or validation
data rather than final testing performance.

### 18.11 External Validity

The email collections may not represent contemporary phishing
campaigns or real-world deployment distributions.

High benchmark accuracy does not necessarily imply reliable
performance against modern, evolving malicious email techniques.

## 19. Interim Implementation Status

### Completed

- Integration of six individual datasets.
- Processing of 82,486 email records.
- Missing-value and supplied-label audit.
- Exact duplicate detection.
- Near-duplicate detection and clustering.
- Cross-source duplicate analysis.
- Structural feature extraction.
- Preliminary preprocessing artifact investigation.
- Initial relational database design.
- Logistic Regression implementation.
- Multinomial Naive Bayes implementation.
- Random Forest implementation.
- Random pooled evaluation.
- Exact-duplicate-aware evaluation.
- Near-duplicate-aware evaluation.
- Within-source evaluation.
- Cross-source evaluation.
- Controlled deduplicated training.
- Initial label policy documentation.
- Experimental methodology documentation.

### Implemented, Pending Result Verification

- Five repeated size-matched random controls.
- Source-label distribution matching.
- Controlled comparison summaries.

### Planned or In Development

- PostgreSQL implementation.
- Database ingestion.
- Analytical SQL queries.
- Detailed exploratory visualizations.
- Dataset provenance and strict label verification.
- Cross-source controlled deduplication.
- Cross-source size-matched controls.
- Representative-selection sensitivity analysis.
- Large duplicate cluster inspection.
- Structural feature ablations.
- Preprocessing ablations.
- Training-only class balancing.
- Multilayer perceptron.
- DistilBERT transformer.
- Statistical confidence intervals.
- Detailed error analysis.
- Final report.

The completed baseline and deduplicated experiments account for
27 verified model evaluations.

Successful completion of the five size-matched random control
repetitions will increase this total to 42 model evaluations.

## 20. Conclusion

The experimental methodology is designed to distinguish conventional
classification performance from performance under more realistic
source shifts and duplicate-aware evaluation conditions.

The preliminary results demonstrate that substantial cross-source
performance degradation can occur even when pooled classification
accuracy is high.

The duplicate analysis also demonstrates that exact hashing alone
does not identify all related email records.

Controlled training experiments further indicate that removing
redundant records may affect different classifiers differently.

The remaining experiments will investigate these observations
through matched training controls, alternative preprocessing
strategies, additional model architectures, and statistical analysis.

The final objective is to characterize the reliability and
generalization of email classification models rather than report
a single high benchmark accuracy.