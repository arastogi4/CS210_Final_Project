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
