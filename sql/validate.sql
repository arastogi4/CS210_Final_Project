-- Compare these counts with the authoritative snapshot and results inventory.
SELECT (SELECT COUNT(*) FROM datasets) AS datasets,
    (SELECT COUNT(*) FROM emails) AS emails,
    (SELECT COUNT(DISTINCT text_hash) FROM emails) AS exact_hashes,
    (SELECT COUNT(*) FROM duplicate_clusters) AS clusters,
    (SELECT COUNT(*) FROM duplicate_pairs) AS duplicate_pairs,
    (SELECT COUNT(*) FROM email_features) AS features,
    (SELECT COUNT(*) FROM splits) AS splits,
    (SELECT COUNT(*) FROM experiments) AS experiments,
    (SELECT COUNT(*) FROM predictions) AS predictions;

-- All violation queries should return zero.
SELECT COUNT(*) AS emails_without_features
FROM emails AS e
LEFT JOIN email_features AS f ON e.email_id = f.email_id
WHERE f.email_id IS NULL;

SELECT COUNT(*) AS invalid_test_predictions
FROM experiment_membership AS em
JOIN split_membership AS sm ON em.split_id = sm.split_id AND em.email_id = sm.email_id
LEFT JOIN predictions AS p ON em.experiment_id = p.experiment_id AND em.email_id = p.email_id
WHERE em.partition = 'test' AND (p.email_id IS NULL OR p.actual_label <> sm.target);

SELECT COUNT(*) AS near_aware_group_violations
FROM (
    SELECT sm.split_id, e.duplicate_cluster_id
    FROM split_membership AS sm
    JOIN splits AS s ON sm.split_id = s.split_id
    JOIN emails AS e ON sm.email_id = e.email_id
    WHERE s.strategy = 'near'
    GROUP BY sm.split_id, e.duplicate_cluster_id
    HAVING COUNT(DISTINCT sm.partition) > 1
) AS leaking_clusters;

WITH confusion AS (
    SELECT experiment_id,
        COUNT(*) FILTER (WHERE actual_label = 0 AND predicted_label = 0) AS tn,
        COUNT(*) FILTER (WHERE actual_label = 0 AND predicted_label = 1) AS fp,
        COUNT(*) FILTER (WHERE actual_label = 1 AND predicted_label = 0) AS fn,
        COUNT(*) FILTER (WHERE actual_label = 1 AND predicted_label = 1) AS tp
    FROM predictions
    GROUP BY experiment_id
)
SELECT COUNT(*) AS inconsistent_confusion_counts
FROM confusion AS c
JOIN metrics AS m ON c.experiment_id = m.experiment_id
WHERE m.metric IN ('tn', 'fp', 'fn', 'tp')
AND m.value IS DISTINCT FROM CASE m.metric WHEN 'tn' THEN c.tn WHEN 'fp' THEN c.fp WHEN 'fn' THEN c.fn ELSE c.tp END;

SELECT COUNT(*) AS exact_base_group_violations
FROM (
    SELECT sm.split_id, e.text_hash
    FROM split_membership AS sm
    JOIN splits AS s ON s.split_id = sm.split_id
    JOIN emails AS e ON e.email_id = sm.email_id
    WHERE s.strategy = 'exact'
    GROUP BY sm.split_id, e.text_hash
    HAVING COUNT(DISTINCT sm.partition) > 1
) AS exact_groups;

SELECT COUNT(*) AS neural_group_violations
FROM (
    SELECT em.experiment_id, g.kind, g.group_id
    FROM experiment_membership AS em
    JOIN experiments AS x USING (experiment_id)
    JOIN emails AS e USING (email_id)
    CROSS JOIN LATERAL (VALUES ('near', e.duplicate_cluster_id), ('exact', e.text_hash))
        AS g(kind, group_id)
    WHERE x.config ? 'validation_records'
    GROUP BY em.experiment_id, g.kind, g.group_id
    HAVING COUNT(DISTINCT em.partition) > 1
) AS neural_groups;

WITH actual AS (
    SELECT experiment_id, COUNT(*) FILTER (WHERE partition = 'train') AS fit,
           COUNT(*) FILTER (WHERE partition = 'test') AS test,
           COUNT(*) FILTER (WHERE partition = 'validation') AS validation
    FROM experiment_membership
    GROUP BY experiment_id
), expected AS (
    SELECT experiment_id,
           MAX(value) FILTER (WHERE metric = 'train_records') AS fit,
           MAX(value) FILTER (WHERE metric = 'test_records') AS test,
           MAX(value) FILTER (WHERE metric = 'accuracy') AS accuracy
    FROM metrics
    GROUP BY experiment_id
), base AS (
    SELECT split_id, COUNT(*) FILTER (WHERE partition = 'test') AS test
    FROM split_membership GROUP BY split_id
)
SELECT COUNT(*) AS run_count_or_metric_violations
FROM experiments AS x
JOIN base AS b USING (split_id)
LEFT JOIN actual AS a USING (experiment_id)
LEFT JOIN expected AS m USING (experiment_id)
WHERE a.fit IS DISTINCT FROM m.fit OR a.test IS DISTINCT FROM m.test
   OR a.test IS DISTINCT FROM b.test OR m.accuracy IS NULL
   OR a.validation IS DISTINCT FROM COALESCE((x.config ->> 'validation_records')::bigint, 0);

WITH counts AS (
    SELECT em.experiment_id, e.source, sm.target, COUNT(*) AS records
    FROM experiment_membership AS em
    JOIN emails AS e USING (email_id)
    JOIN split_membership AS sm USING (split_id, email_id)
    WHERE em.partition = 'train'
    GROUP BY em.experiment_id, e.source, sm.target
), composition AS (
    SELECT experiment_id, jsonb_object_agg(jsonb_build_array(source, target)::text, records) AS counts
    FROM counts GROUP BY experiment_id
)
SELECT COUNT(*) AS matched_distribution_violations
FROM experiments AS control
JOIN composition AS c ON c.experiment_id = control.experiment_id
WHERE control.sampling_method IS NOT NULL
  AND NOT EXISTS (
    SELECT 1
    FROM experiments AS dedup JOIN composition AS d USING (experiment_id)
    WHERE dedup.split_id = control.split_id AND dedup.model = control.model
      AND dedup.deduplication_method = 'one_representative_per_near_cluster'
      AND (dedup.config ->> 'protocol') IS NOT DISTINCT FROM (control.config ->> 'protocol')
      AND (dedup.config ->> 'validation_ids_hash') IS NOT DISTINCT FROM (control.config ->> 'validation_ids_hash')
      AND d.counts = c.counts
  );
