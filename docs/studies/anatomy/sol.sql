-- Each machine's krn cells at their largest correct size as a share of the speed of light: the floor time (the bytes
-- over the measured copy bandwidth, or the work over the measured product rate of the cell's type, the larger) over
-- the measured time, lowest first, beside the best other language's share at the same size. The peaks are
-- tests/hardware/peaks_probe.py's rows in evidence/peaks, matched by machine name. bfloat16 takes its own rate and
-- every other type float16's, so a narrow type's share is an upper bound. Only cells that move 64 MiB or do 10 GFLOP.
-- Read after materializing the board parts and evidence/peaks.
WITH peaks AS (
    SELECT machine, quantity, dtype, max(value) AS value
    FROM read_json_auto('krn/krn.py/evidence/peaks/*/peaks.json', union_by_name = true) GROUP BY ALL
), rows AS (
    SELECT machine, folder, example, language, coalesce(dtype, 'base') AS dtype, size_class, status, flop, bytes,
           coalesce(steady_median_ns, median_ns) AS ns
    FROM read_json_auto('krn/krn.py/evidence/bench/board*/*/*.json', union_by_name = true)
    WHERE requested_kind = 'gpu' OR requested_kind IS NULL
    QUALIFY row_number() OVER (PARTITION BY machine, example, dtype, size_class, language ORDER BY measured_at DESC) = 1
), good AS (
    SELECT r.*, greatest(coalesce(r.bytes, 0) / (b.value * 1e9), coalesce(r.flop, 0) / (p.value * 1e12))
               / (r.ns / 1e9) AS sol
    FROM rows r JOIN peaks b ON b.machine = r.machine AND b.quantity = 'bandwidth_gbs'
        JOIN peaks p ON p.machine = r.machine AND p.quantity = 'matmul_tflops'
            AND p.dtype = CASE WHEN r.dtype IN ('base', 'float32', 'bfloat16') THEN replace(r.dtype, 'base', 'float32')
                               ELSE 'float16' END
    WHERE r.status IN ('correct', 'loose') AND r.ns > 0 AND (r.bytes >= 64 * 2 ^ 20 OR r.flop >= 1e10)
), cells AS (
    SELECT machine, folder, example, dtype, size_class, min(ns) AS ns, max(sol) AS sol,
           max(coalesce(bytes, 0)) + max(coalesce(flop, 0)) AS size
    FROM good WHERE language IN ('krn', 'krn_library') GROUP BY ALL
), krn AS (
    SELECT * FROM cells QUALIFY row_number() OVER (PARTITION BY machine, example, dtype ORDER BY size DESC) = 1
)
SELECT k.machine, k.folder, k.example, k.dtype, k.size_class, round(k.ns / 1e6, 2) AS krn_ms,
       round(100 * k.sol, 1) AS krn_sol_pct, round(100 * max(o.sol), 1) AS other_sol_pct, arg_max(o.language, o.sol) AS other
FROM krn k LEFT JOIN good o ON o.machine = k.machine AND o.example = k.example AND o.dtype = k.dtype
    AND o.size_class = k.size_class AND o.language NOT IN ('krn', 'krn_library')
GROUP BY ALL ORDER BY k.machine, krn_sol_pct;
