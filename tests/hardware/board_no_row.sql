-- The GH200 cells another language ran correctly with a time and krn never did, on any board: krn's last status
-- there, the board that read it and its error. Run from the workspace root with the boards materialized:
-- mb data query "$(cat krn/krn.py/tests/hardware/board_no_row.sql)" --max-bytes 12000
WITH krn AS (
  SELECT CASE WHEN device = 'neon' OR ran_on = 'cpu' THEN 'grace' ELSE 'gpu' END AS place,
         example, dtype, size_class, status, left(error, 150) AS error, measured_at,
         regexp_extract(filename, 'board([0-9]+)', 1)::INT AS board
  FROM read_json_auto('krn/krn.py/evidence/bench/board*/gh200-krn/*.json', union_by_name=true, filename=true)
), other AS (
  SELECT DISTINCT CASE WHEN device = 'neon' OR ran_on = 'cpu' THEN 'grace' ELSE 'gpu' END AS place,
         example, dtype, size_class
  FROM read_json_auto('krn/krn.py/evidence/bench/board9/gh200-*/*.json', union_by_name=true, filename=true)
  WHERE status = 'correct' AND language NOT IN ('krn', 'krn_library') AND steady_median_ns IS NOT NULL
), missing AS (
  SELECT o.* FROM other o
  WHERE NOT EXISTS (SELECT 1 FROM krn k WHERE k.place = o.place AND k.example = o.example AND k.dtype = o.dtype
                    AND k.size_class = o.size_class AND k.status = 'correct')
)
SELECT m.place, m.example, replace(m.size_class, 'set:', '') AS size, m.dtype,
       arg_max(k.status, (k.board, k.measured_at)) AS last_status, max(k.board) AS board,
       arg_max(k.error, (k.board, k.measured_at)) AS error
FROM missing m LEFT JOIN krn k USING (place, example, dtype, size_class)
GROUP BY ALL ORDER BY m.place, m.example
