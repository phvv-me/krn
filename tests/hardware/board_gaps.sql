-- The cells of the GH200's boards another language ran correctly where krn has no row on that place, by example:
-- how many have no krn row of any status at all (a part that never reached them), and the statuses of krn's rows
-- that name no place (a refusal before a device was chosen). Run from the workspace root, the boards materialized:
-- mb data query "$(cat krn/krn.py/tests/hardware/board_gaps.sql)" --max-bytes 20000
WITH r AS (
    SELECT folder, example, size_class, dtype, language, status,
        CASE WHEN device = 'neon' OR ran_on = 'cpu' THEN 'grace'
             WHEN device IN ('sm_90a', 'NVIDIA GH200 120GB') OR ran_on = 'gpu' THEN 'gpu' END AS place
    FROM read_json_auto('krn/krn.py/evidence/bench/board*/gh200*/*.json', union_by_name = true)
),
others AS (
    SELECT DISTINCT folder, example, size_class, dtype, place FROM r
    WHERE language NOT LIKE 'krn%' AND status = 'correct' AND place IS NOT NULL
),
ours AS (
    SELECT folder, example, size_class, dtype, place, string_agg(DISTINCT status, ',') AS statuses FROM r
    WHERE language LIKE 'krn%' AND place IS NOT NULL GROUP BY ALL
),
unplaced AS (
    SELECT folder, example, size_class, dtype, string_agg(DISTINCT status, ',') AS statuses FROM r
    WHERE language LIKE 'krn%' AND place IS NULL GROUP BY ALL
)
SELECT o.place, o.folder, o.example, count(*) AS cells,
    count(*) FILTER (WHERE u.statuses IS NULL) AS no_row_at_all,
    string_agg(DISTINCT coalesce(u.statuses, 'none'), ' | ') AS unplaced_statuses,
    string_agg(DISTINCT o.size_class, ' ') AS sizes
FROM others o
LEFT JOIN ours k USING (folder, example, size_class, dtype, place)
LEFT JOIN unplaced u USING (folder, example, size_class, dtype)
WHERE k.statuses IS NULL
GROUP BY ALL ORDER BY o.place, o.folder, o.example
