-- The GH200 cells whose float32 row reads well above the same cell's float16 and bfloat16 rows in krn's newest board:
-- the signature of a kept recording or launch that answers the last type of a session from behind newer ones
-- (`hot-first`, `held-lead`). A place is Grace (`cpu`) or the Hopper (`gpu`).
WITH rows AS (
    SELECT regexp_extract(filename, 'board([0-9]+)', 1)::INT AS board, example, size_class, dtype,
        CASE WHEN device = 'neon' OR ran_on = 'cpu' THEN 'cpu' ELSE 'gpu' END AS place,
        coalesce(steady_median_ns, median_ns) AS ns
    FROM read_json_auto('krn/krn.py/evidence/bench/board1[0-7]/gh200-krn/*.json', union_by_name = true, filename = true)
    WHERE status = 'correct' AND language LIKE 'krn%' AND dtype IN ('float32', 'float16', 'bfloat16')
),
newest AS (
    SELECT example, size_class, place, dtype, arg_max(ns, board) AS ns, max(board) AS board
    FROM rows GROUP BY ALL
),
wide AS (
    SELECT example, size_class, place, max(board) AS board,
        max(ns) FILTER (WHERE dtype = 'float32') AS single,
        min(ns) FILTER (WHERE dtype <> 'float32') AS half
    FROM newest GROUP BY ALL
)
SELECT place, example, size_class, board, round(single / 1e3, 1) AS float32_us, round(half / 1e3, 1) AS half_us,
    round(single / half, 2) AS ratio
FROM wide
WHERE single > 1.3 * half AND single - half > 4000 AND single < 200000
ORDER BY place, ratio DESC
