# CS210 PostgreSQL database

The database stores the Python pipeline's saved outputs. It preserves the source and source row and keeps the original label text, the standardized supplied label, and the independently verified canonical label in separate fields. The current evaluation uses supplied labels, whose positive class can include spam, phishing, or fraud.

## Setup and run

Install PostgreSQL server and client tools, then install the project's Python requirements. Use a fresh project database for each authoritative snapshot. Use PostgreSQL authentication or a local `.pgpass` file for credentials.

```sh
python -m pip install -r requirements.txt
createdb cs210
export DATABASE_URL=postgresql:///cs210
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f sql/schema.sql
python sql/ingest.py
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f sql/validate.sql
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f sql/queries.sql
```

The schema runs once per database. The ingestion command can run again with the same files without duplicating rows. It rejects changed rows for existing keys and rolls back the entire import on errors. Create another database if the input snapshot changes. There is no reset command. Run verification before using query outputs in the report.

The import expects these original artifacts:

| Input | What it supplies |
|---|---|
| `data/processed/emails.parquet` | Source, source row, email fields, supplied labels, and normalized exact hash |
| `data/processed/emails_clustered.parquet` | Email-to-cluster assignment |
| `data/processed/duplicate_pairs.parquet` | Verified pair endpoints and Jaccard similarity |
| `data/processed/email_features.parquet` | Eight structural features per email |
| `results/metrics.csv` | Experiment inventory and aggregate evaluation values |
| `results/splits/<split_id>.csv` | Saved base train/test memberships |
| `results/splits/<experiment_id>_membership.csv` | Actual memberships for deduplication, size-matched controls, and neural evaluations when available |
| `results/predictions/<experiment_id>.csv` and `.json` | Test predictions and run configuration |

Use `--processed` and `--results` to point at a copy of Saim's artifacts. If new metrics are staged separately, `--metrics` selects a metrics CSV with its matching split and prediction files accessible under `--results`. The project keeps the descriptive audit CSVs as source evidence. The associated counts and summaries are recomputed using SQL rather than importing a second copy. Balanced runs preserve unique source memberships and the recorded oversampled fitting total. The provided artifacts do not contain per-email oversampling multiplicities.

Load order follows the foreign keys. The importer streams Parquet in batches and predictions one CSV row at a time. Temporary staging tables support PostgreSQL COPY and detect contradictory input. Only IDs and metadata required for cross-checks are held in memory. Blank metrics remain NULL. NUL characters are removed from text. An original date string remains in `date_raw`, and `sent_at` is populated only for a parseable timestamp with an explicit time zone.

## Entity relationships

```mermaid
erDiagram
    datasets ||--o{ emails : supplies
    duplicate_clusters ||--o{ emails : groups
    emails ||--o{ duplicate_pairs : first_endpoint
    emails ||--o{ duplicate_pairs : second_endpoint
    emails ||--o| email_features : has
    splits ||--o{ split_groups : defines
    split_groups ||--o{ split_membership : assigns
    emails ||--o{ split_membership : participates
    splits ||--o{ experiments : evaluated_by
    split_membership ||--o{ experiment_membership : permits
    experiments ||--o{ experiment_membership : uses
    experiment_membership ||--o| predictions : test_only
    experiments ||--o{ metrics : reports
```

Random splits group by email ID, exact-aware splits by normalized text hash, and near-aware splits by duplicate cluster. For cross-source aware splits, the pipeline excludes overlapping test records. Experiment membership points to its own base split, with validation mapped to base training. The `validation` role is supported for the upcoming MLP and should be confirmed with Saim before merging its outputs.

## Synthetic verification

Run `python sql/smoke_test.py` against a PostgreSQL test database using `DATABASE_URL`. The test creates and cleans up a unique schema. It constructs small synthetic Parquet, CSV, and JSON inputs and checks reruns, test-only prediction constraints, missing artifacts, query execution, and NULL handling. Synthetic counts are test evidence. After Saim's files arrive, use `validate.sql` to check real counts and violations and save aggregate query outputs for the report.

The baseline inventory in the current checkout reports 82,486 emails, 81,890 exact hashes, 72,624 clusters, 1,464,277 verified near pairs, eight splits, and 42 experiments. Confirm per-email memberships using the supplied files and writer hashes before comparing model results.

## Sources and AI assistance

Format references are `src/prepare_data.py`, `src/deduplicate.py`, `src/features.py`, `src/splits.py`, the three existing training writers, `docs/label_policy.md`, `docs/methodology.md`, and `results/metrics.csv`. Course references are the relational databases notebook and CS210 lectures 9.1, 9.2, 10.1, and 12.1. The SQL applies the course's table constraints, joins, grouping, sorting, and aggregates. PostgreSQL COPY and psycopg provide the production equivalents of the notebook's batched inserts and Python database connection.

OpenAI Codex assisted with reviewing the writer contracts and course materials and drafting and testing the database implementation. Final project results require the original project artifacts.

## Verify and export the complete run inventory

```sh
python sql/ingest.py --processed "$SNAPSHOT/data/processed" --results "$SNAPSHOT/results"
python sql/verify.py --metrics "$SNAPSHOT/results/metrics.csv" --processed "$SNAPSHOT/data/processed" --output results/sql
```

Set `SNAPSHOT` to the root of the private snapshot with normal nested directories. Some copies extracted on macOS have literal backslashes in file names. Use a separate staging directory with normalized paths for those copies. On Windows use `$env:DATABASE_URL` for the connection and `psql $env:DATABASE_URL -v ON_ERROR_STOP=1 -f sql/schema.sql` to create tables. Use a fresh database for initial import. The verification command exits nonzero for inventory or integrity discrepancies and writes seven aggregate CSVs after passing. Dataset provenance is documented by matching the source keys in `datasets` to the source inventory in `docs/label_policy.md` and `datasets/README.md`. The shared-cluster CSV counts connected components. The overall direct-pair count comes from `duplicate_pairs`.

The final verified inventory has 179 experiments across 11 saved splits and 3,826,310 predictions. The database also contains 82,486 emails, 82,486 feature rows, 72,624 clusters, and 1,464,277 duplicate pairs.

## Final local inventory

The private processed Parquets are staged in `checkpoints/original-processed/`. The private consolidated inventory, split memberships, predictions, configurations, and available training histories are in `checkpoints/final-results/`. Git ignores both directories. Aggregate exports are in `results/sql/`.

From the repository root, with a PostgreSQL connection configured through `DATABASE_URL`:

```sh
python sql/ingest.py --processed checkpoints/original-processed --results checkpoints/final-results
python sql/verify.py --metrics checkpoints/final-results/metrics.csv --processed checkpoints/original-processed --output results/sql
```

Use `sql/schema.sql` once for a new database. To rebuild the private consolidated inventory from the original archives, use a new output directory:

```sh
python -m src.stage_mlp_results \
  --original /path/to/CS210_classical_results_159 \
  --transformer-runs /path/to/CS210_DistilBERT_results \
  --runs /path/to/CS210_MLP_results \
  --output checkpoints/final-results
```

The staging command normalizes Windows-style paths, preserves the classical inventory, and keeps neural validation membership distinct from fit and test. The controlled SQL comparison groups runs by split and cohort. Representative-sensitivity runs remain identifiable in the model metrics export.
