BEGIN;

CREATE TABLE datasets (
    source TEXT PRIMARY KEY
);

CREATE TABLE duplicate_clusters (
    duplicate_cluster_id TEXT PRIMARY KEY
);

CREATE TABLE emails (
    email_id TEXT PRIMARY KEY,
    source TEXT NOT NULL REFERENCES datasets,
    source_row BIGINT NOT NULL CHECK (source_row >= 0),
    sender TEXT,
    receiver TEXT,
    date_raw TEXT,
    sent_at TIMESTAMPTZ,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    text TEXT NOT NULL,
    urls TEXT,
    raw_label TEXT,
    label SMALLINT CHECK (label IN (0, 1)),
    canonical_label SMALLINT CHECK (canonical_label IN (0, 1)),
    missing_subject BOOLEAN NOT NULL,
    missing_body BOOLEAN NOT NULL,
    text_hash TEXT NOT NULL,
    duplicate_cluster_id TEXT NOT NULL REFERENCES duplicate_clusters,
    UNIQUE (source, source_row)
);
CREATE INDEX emails_text_hash_idx ON emails (text_hash);
CREATE INDEX emails_cluster_idx ON emails (duplicate_cluster_id);

CREATE TABLE duplicate_pairs (
    email_id_a TEXT NOT NULL REFERENCES emails,
    email_id_b TEXT NOT NULL REFERENCES emails,
    similarity DOUBLE PRECISION NOT NULL CHECK (similarity BETWEEN 0 AND 1),
    PRIMARY KEY (email_id_a, email_id_b),
    CHECK (email_id_a COLLATE "C" < email_id_b COLLATE "C")
);
CREATE INDEX duplicate_pairs_b_idx ON duplicate_pairs (email_id_b);

CREATE TABLE email_features (
    email_id TEXT PRIMARY KEY REFERENCES emails,
    character_count BIGINT NOT NULL CHECK (character_count >= 0),
    word_count BIGINT NOT NULL CHECK (word_count >= 0),
    subject_length BIGINT NOT NULL CHECK (subject_length >= 0),
    url_count BIGINT NOT NULL CHECK (url_count >= 0),
    exclamation_count BIGINT NOT NULL CHECK (exclamation_count >= 0),
    digit_ratio DOUBLE PRECISION NOT NULL CHECK (digit_ratio BETWEEN 0 AND 1),
    uppercase_ratio DOUBLE PRECISION NOT NULL CHECK (uppercase_ratio BETWEEN 0 AND 1),
    suspicious_keyword_count BIGINT NOT NULL CHECK (suspicious_keyword_count >= 0)
);

CREATE TABLE splits (
    split_id TEXT PRIMARY KEY,
    strategy TEXT NOT NULL CHECK (strategy IN ('random', 'exact', 'near')),
    seed INTEGER NOT NULL,
    label_column TEXT NOT NULL CHECK (label_column IN ('label', 'canonical_label')),
    overlap_policy TEXT NOT NULL CHECK (overlap_policy IN ('allow', 'grouped', 'exclude_test')),
    train_ids_hash TEXT NOT NULL,
    test_ids_hash TEXT NOT NULL
);

CREATE TABLE split_groups (
    split_id TEXT NOT NULL REFERENCES splits,
    leakage_group TEXT NOT NULL,
    partition TEXT NOT NULL CHECK (partition IN ('train', 'test')),
    PRIMARY KEY (split_id, leakage_group),
    UNIQUE (split_id, leakage_group, partition)
);

CREATE TABLE split_membership (
    split_id TEXT NOT NULL REFERENCES splits,
    email_id TEXT NOT NULL REFERENCES emails,
    target SMALLINT NOT NULL CHECK (target IN (0, 1)),
    partition TEXT NOT NULL CHECK (partition IN ('train', 'test')),
    leakage_group TEXT NOT NULL,
    PRIMARY KEY (split_id, email_id),
    UNIQUE (split_id, email_id, partition),
    FOREIGN KEY (split_id, leakage_group, partition) REFERENCES split_groups
        (split_id, leakage_group, partition)
);
CREATE INDEX split_membership_email_idx ON split_membership (email_id);

CREATE TABLE experiments (
    experiment_id TEXT PRIMARY KEY,
    split_id TEXT NOT NULL REFERENCES splits,
    experiment TEXT NOT NULL,
    model TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('pooled', 'within', 'cross')),
    deduplication_method TEXT,
    sampling_method TEXT,
    sampling_seed INTEGER,
    config JSONB NOT NULL,
    UNIQUE (experiment_id, split_id)
);
CREATE INDEX experiments_split_idx ON experiments (split_id);

CREATE TABLE experiment_membership (
    experiment_id TEXT NOT NULL,
    split_id TEXT NOT NULL,
    email_id TEXT NOT NULL,
    partition TEXT NOT NULL CHECK (partition IN ('train', 'validation', 'test')),
    base_partition TEXT GENERATED ALWAYS AS (
        CASE WHEN partition = 'validation' THEN 'train' ELSE partition END
    ) STORED,
    PRIMARY KEY (experiment_id, email_id),
    UNIQUE (experiment_id, email_id, partition),
    FOREIGN KEY (experiment_id, split_id) REFERENCES experiments (experiment_id, split_id),
    FOREIGN KEY (split_id, email_id, base_partition) REFERENCES split_membership
        (split_id, email_id, partition)
);
CREATE INDEX experiment_membership_split_email_idx ON experiment_membership (split_id, email_id);

CREATE TABLE predictions (
    experiment_id TEXT NOT NULL,
    email_id TEXT NOT NULL,
    partition TEXT NOT NULL DEFAULT 'test' CHECK (partition = 'test'),
    actual_label SMALLINT NOT NULL CHECK (actual_label IN (0, 1)),
    predicted_label SMALLINT NOT NULL CHECK (predicted_label IN (0, 1)),
    positive_probability DOUBLE PRECISION NOT NULL CHECK (positive_probability BETWEEN 0 AND 1),
    PRIMARY KEY (experiment_id, email_id),
    FOREIGN KEY (experiment_id, email_id, partition) REFERENCES experiment_membership
        (experiment_id, email_id, partition)
);

CREATE TABLE metrics (
    experiment_id TEXT NOT NULL REFERENCES experiments,
    metric TEXT NOT NULL,
    value DOUBLE PRECISION,
    PRIMARY KEY (experiment_id, metric)
);

COMMIT;
