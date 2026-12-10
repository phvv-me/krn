-- Board 9's Hopper krn rows at each cell's largest correct size, as a share of the device's roofline: the larger of
-- the achieved bandwidth over 4.0 TB/s and the achieved arithmetic over 67 TFLOP/s (float32 SIMT) or 989 (the half
-- types' dense tensor cores), lowest first, beside the best other language's share where one ran. Only cells that move
-- at least 64 MiB or do at least 10 GFLOP, so the launch floor does not decide them.
-- Read after `mb data lake materialize krn/krn.py/evidence/bench/board9`.
WITH rows AS (
    SELECT folder, example, language, coalesce(dtype, 'base') AS dtype, size_class, status, median_ns, device,
           flop, bytes, achieved_gb_s, achieved_tflop_s
    FROM read_json_auto('krn/krn.py/evidence/bench/board9/gh200-*/*.json', union_by_name = true)
    QUALIFY row_number() OVER (PARTITION BY example, dtype, size_class, language, device ORDER BY measured_at DESC) = 1
), good AS (
    SELECT *, greatest(coalesce(achieved_gb_s, 0) / 4000,
                       coalesce(achieved_tflop_s, 0) / CASE WHEN dtype IN ('float16', 'bfloat16') THEN 989 ELSE 67 END)
               AS share
    FROM rows WHERE (device ILIKE '%GH200%' OR device LIKE 'sm_9%') AND status IN ('correct', 'loose')
        AND median_ns > 0 AND (bytes >= 64 * 2 ^ 20 OR flop >= 1e10)
), cells AS (
    SELECT folder, example, dtype, size_class, min(median_ns) AS ns, max(share) AS share, max(bytes) + max(flop) AS size
    FROM good WHERE language IN ('krn', 'krn_library') GROUP BY folder, example, dtype, size_class
), krn AS (
    SELECT * FROM cells QUALIFY row_number() OVER (PARTITION BY example, dtype ORDER BY size DESC) = 1
)
SELECT k.folder, k.example, k.dtype, k.size_class, round(k.ns / 1e6, 2) AS krn_ms, round(100 * k.share, 2) AS krn_pct,
       round(100 * max(o.share), 2) AS other_pct, arg_max(o.language, o.share) AS other
FROM krn k LEFT JOIN good o ON o.example = k.example AND o.dtype = k.dtype AND o.size_class = k.size_class
    AND o.language NOT IN ('krn', 'krn_library')
GROUP BY k.folder, k.example, k.dtype, k.size_class, k.ns, k.share ORDER BY krn_pct LIMIT 40;
