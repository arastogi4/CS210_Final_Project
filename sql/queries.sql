SELECT d.source, e.label, COUNT(e.email_id) AS emails
FROM datasets AS d
LEFT JOIN emails AS e ON d.source = e.source
GROUP BY d.source, e.label
ORDER BY d.source, e.label;


WITH cluster_sizes AS (
    SELECT duplicate_cluster_id, COUNT(DISTINCT text_hash) AS distinct_hashes
    FROM emails
    GROUP BY duplicate_cluster_id
)
SELECT e.source, COUNT(*) AS emails,
    COUNT(*) FILTER (WHERE missing_subject) AS missing_subjects,
    COUNT(*) FILTER (WHERE missing_body) AS missing_bodies,
    COUNT(*) FILTER (WHERE label IS NULL) AS missing_labels,
    COUNT(*) FILTER (WHERE NULLIF(TRIM(date_raw), '') IS NULL) AS missing_dates,
    COUNT(*) FILTER (WHERE date_raw IS NOT NULL AND sent_at IS NULL) AS dates_without_timestamp,
    COUNT(*) FILTER (WHERE NULLIF(TRIM(sender), '') IS NULL) AS missing_senders,
    COUNT(*) FILTER (WHERE NULLIF(TRIM(receiver), '') IS NULL) AS missing_receivers,
    COUNT(*) - COUNT(DISTINCT text_hash) AS redundant_exact_records,
       ROUND(100.0 * (COUNT(*) - COUNT(DISTINCT text_hash)) / COUNT(*), 2)
        AS redundancy_pct,
    COUNT(*) FILTER (WHERE c.distinct_hashes > 1) AS records_in_near_clusters,
       ROUND(100.0 * COUNT(*) FILTER (WHERE c.distinct_hashes > 1) / COUNT(*), 2)
        AS records_in_near_clusters_pct
FROM emails AS e
JOIN cluster_sizes AS c ON e.duplicate_cluster_id = c.duplicate_cluster_id
GROUP BY e.source
ORDER BY e.source;

WITH cluster_sources AS (
    SELECT DISTINCT duplicate_cluster_id, source
    FROM emails
)
SELECT a.source AS source_a, b.source AS source_b, COUNT(*) AS shared_clusters
FROM cluster_sources AS a
JOIN cluster_sources AS b ON a.duplicate_cluster_id = b.duplicate_cluster_id
AND a.source < b.source
GROUP BY a.source, b.source
ORDER BY shared_clusters DESC, source_a, source_b;

SELECT e.source, e.label, COUNT(*) AS emails,
AVG(f.character_count) AS mean_characters,
AVG(f.word_count) AS mean_words,
AVG(f.subject_length) AS mean_subject_length,
AVG(f.url_count) AS mean_urls,
AVG(f.exclamation_count) AS mean_exclamations,
AVG(f.digit_ratio) AS mean_digit_ratio,
AVG(f.uppercase_ratio) AS mean_uppercase_ratio,
AVG(f.suspicious_keyword_count) AS mean_suspicious_keywords
FROM emails AS e
JOIN email_features AS f ON e.email_id = f.email_id
GROUP BY e.source, e.label
ORDER BY e.source, e.label;

SELECT s.split_id, s.strategy, s.overlap_policy, e.experiment_id, e.experiment, e.model,
    e.config ->> 'feature_mode' AS feature_mode, e.config ->> 'preprocessing' AS preprocessing,
    e.config ->> 'engineered' AS engineered, e.config ->> 'balance' AS balanced,
    e.config ->> 'condition' AS condition, e.sampling_seed,
    e.config ->> 'representative_policy' AS representative_policy,
    MAX(m.value) FILTER (WHERE m.metric = 'accuracy') AS accuracy,
    MAX(m.value) FILTER (WHERE m.metric = 'f1') AS f1
FROM splits AS s
JOIN experiments AS e ON s.split_id = e.split_id
JOIN metrics AS m ON e.experiment_id = m.experiment_id
WHERE m.metric IN ('accuracy', 'f1')
GROUP BY s.split_id, s.strategy, s.overlap_policy, e.experiment, e.model, e.experiment_id
ORDER BY s.split_id, e.model, e.experiment, e.experiment_id;


SELECT x.experiment_id, x.model, e.source,
    COUNT(*) FILTER (WHERE p.actual_label = 1) AS positives,
    COUNT(*) FILTER (WHERE p.actual_label = 1 AND p.predicted_label = 0) AS false_negatives,
    (COUNT(*) FILTER (WHERE p.actual_label = 1 AND p.predicted_label = 0))::NUMERIC
        / NULLIF(COUNT(*) FILTER (WHERE p.actual_label = 1), 0) AS false_negative_rate
FROM predictions AS p
JOIN experiment_membership AS em
    ON p.experiment_id = em.experiment_id AND p.email_id = em.email_id AND em.partition = 'test'
JOIN experiments AS x ON em.experiment_id = x.experiment_id
JOIN emails AS e ON p.email_id = e.email_id
GROUP BY x.experiment_id, x.model, e.source
ORDER BY x.experiment_id, e.source;


WITH cohorts AS (
    SELECT e.*,
           COALESCE(config ->> 'protocol',
               CASE WHEN config ? 'validation_ids_hash' THEN model ELSE 'classical' END) AS protocol,
           COALESCE(config ->> 'validation_ids_hash', '') AS validation_hash,
           CASE WHEN sampling_method IS NOT NULL THEN 'size-matched'
                WHEN experiment = 'pooled_representative_sensitivity' THEN NULL
                WHEN COALESCE(deduplication_method, 'none') <> 'none' THEN 'deduplicated'
                WHEN config ->> 'condition' = 'original' THEN 'original'
                WHEN NOT (config ? 'protocol') AND (experiment = 'pooled' OR mode = 'cross')
                 AND config ->> 'preprocessing' = 'standard'
                 AND COALESCE(config ->> 'feature_mode', 'tfidf') = 'tfidf'
                 AND config ->> 'engineered' = 'false' AND config ->> 'balance' = 'false'
                    THEN 'original' END AS condition
    FROM experiments AS e
), controlled AS (
    SELECT DISTINCT split_id, model, protocol, validation_hash
    FROM cohorts WHERE condition IN ('deduplicated', 'size-matched')
), statistics AS (
    SELECT e.split_id, e.model, e.protocol, e.validation_hash, e.condition, m.metric,
           COUNT(m.value) AS runs, AVG(m.value) AS mean, STDDEV_SAMP(m.value) AS sample_sd,
           MIN(m.value) AS minimum, MAX(m.value) AS maximum
    FROM cohorts AS e
    JOIN controlled USING (split_id, model, protocol, validation_hash)
    JOIN metrics AS m USING (experiment_id)
    WHERE e.condition IS NOT NULL
      AND m.metric IN ('accuracy', 'f1', 'roc_auc', 'false_negative_rate', 'train_records')
    GROUP BY e.split_id, e.model, e.protocol, e.validation_hash, e.condition, m.metric
)
SELECT s.*, d.mean - s.mean AS dedup_minus_control_mean
FROM statistics AS s
LEFT JOIN statistics AS d ON s.condition = 'size-matched' AND d.condition = 'deduplicated'
    AND (s.split_id, s.model, s.protocol, s.validation_hash, s.metric) =
        (d.split_id, d.model, d.protocol, d.validation_hash, d.metric)
ORDER BY s.split_id, s.model, s.protocol, s.metric, s.condition;
