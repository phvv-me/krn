-- Board 9's Hopper krn rows with each type side by side at one size, where the slower half type takes more than three
-- times the faster one or float32 beats both half types by that much: a route that one type misses, which a ratio to
-- the other languages hides when they miss it too. Read after `mb data lake materialize krn/krn.py/evidence/bench/board9`.
WITH rows AS (
    SELECT folder, example, language, coalesce(dtype, 'base') AS dtype, size_class, status, median_ns, device
    FROM read_json_auto('krn/krn.py/evidence/bench/board9/gh200-*/*.json', union_by_name = true)
    QUALIFY row_number() OVER (PARTITION BY example, dtype, size_class, language, device ORDER BY measured_at DESC) = 1
), cells AS (
    SELECT folder, example, size_class,
           min(median_ns) FILTER (WHERE dtype IN ('float32', 'base')) / 1e3 AS f32,
           min(median_ns) FILTER (WHERE dtype = 'float16') / 1e3 AS f16,
           min(median_ns) FILTER (WHERE dtype = 'bfloat16') / 1e3 AS bf16
    FROM rows WHERE (device ILIKE '%GH200%' OR device LIKE 'sm_9%') AND status IN ('correct', 'loose') AND median_ns > 0
        AND language IN ('krn', 'krn_library')
    GROUP BY folder, example, size_class
)
SELECT folder, example, size_class, round(f32, 1) AS f32_us, round(f16, 1) AS f16_us, round(bf16, 1) AS bf16_us,
       round(greatest(f16, bf16) / least(f16, bf16), 1) AS half_gap, round(least(f16, bf16) / f32, 1) AS over_f32
FROM cells
WHERE (greatest(f16, bf16) > 3 * least(f16, bf16) OR least(f16, bf16) > 3 * f32) AND greatest(f32, f16, bf16) > 50
ORDER BY greatest(half_gap, over_f32) DESC NULLS LAST LIMIT 60;
