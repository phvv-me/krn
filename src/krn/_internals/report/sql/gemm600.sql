-- GEMM 600 on the four machines: the study's canonical JSON per machine (its `.conflicts` copies are never read), joined to
-- the size and complexity record of each language. Paths resolve from the workspace root, where the lake keeps them, and a
-- row counts only when lake.evidence holds its file, so the report never shows a measurement the lake does not keep.
WITH runs AS (
    SELECT *
    FROM read_json(
        [
            'research/backend-study/results/bench/m4pro/600_dense_write_a_tiled_gemm.*.json',
            'research/backend-study/results/bench/rtx3090/600_dense_write_a_tiled_gemm.*.json',
            'research/backend-study/results/bench/rtx4090/600_dense_write_a_tiled_gemm.*.json',
            'research/backend-study/results/bench/rtx5080/600_dense_write_a_tiled_gemm.*.json'
        ],
        columns = {
            'machine': 'VARCHAR', 'language': 'VARCHAR', 'group': 'VARCHAR', 'status': 'VARCHAR',
            'device': 'VARCHAR', 'driver': 'VARCHAR', 'error': 'VARCHAR', 'started': 'VARCHAR',
            'versions': 'JSON', 'correct': 'JSON', 'median_s': 'DOUBLE', 'first_call_s': 'DOUBLE', 'times_s': 'DOUBLE[]'
        },
        filename = true
    ) AS j
    WHERE EXISTS (SELECT 1 FROM lake.evidence AS e WHERE e.path = j.filename)
),
sizes AS (
    SELECT language,
           sqrt(CAST(json_extract_string(kernel, '$.deepseek') AS DOUBLE) * CAST(json_extract_string(kernel, '$.kimi') AS DOUBLE)) AS kernel_size,
           sqrt(CAST(json_extract_string("file", '$.deepseek') AS DOUBLE) * CAST(json_extract_string("file", '$.kimi') AS DOUBLE)) AS file_size,
           CAST(json_extract_string(kernel, '$.halstead_volume') AS DOUBLE) AS halstead_volume,
           CAST(json_extract_string(kernel, '$.halstead_difficulty') AS DOUBLE) AS halstead_difficulty,
           CAST(json_extract_string(kernel, '$.cyclomatic') AS INTEGER) AS cyclomatic,
           CAST(json_extract_string(kernel, '$.concepts') AS INTEGER) AS concepts
    FROM read_json(
        ['research/backend-study/results/bench/metrics/600_dense_write_a_tiled_gemm.*.json'],
        columns = {'language': 'VARCHAR', 'kernel': 'JSON', 'file': 'JSON'},
        filename = true
    ) AS m
    WHERE EXISTS (SELECT 1 FROM lake.evidence AS e WHERE e.path = m.filename)
)
SELECT r.machine, r.language, r."group", r.status, r.device, r.driver, r.started, r.error, r.versions, r.correct,
       CASE WHEN r.status = 'ok' THEN r.median_s END AS median_s,
       CASE WHEN r.status = 'ok' THEN list_median(r.times_s) END AS recomputed_median_s,
       CASE WHEN r.status = 'ok' THEN list_min(r.times_s) END AS min_s,
       CASE WHEN r.status = 'ok' THEN list_max(r.times_s) END AS max_s,
       CASE WHEN r.status = 'ok' THEN len(r.times_s) END AS runs,
       CASE WHEN r.status = 'ok' THEN r.first_call_s END AS first_call_s,
       s.kernel_size, s.file_size, s.halstead_volume, s.halstead_difficulty, s.cyclomatic, s.concepts
FROM runs AS r
LEFT JOIN sizes AS s USING (language)
ORDER BY r.machine, r.median_s, r.language
