"""Set a check's two sides beside each other, one line a cell: each side's best steady time over its rounds.

argv: the check folder, whose sides are subfolders `<side>` or `<side>-<round>`, then the two sides (a and b when
left out). Only krn's rows count (`krn` and `krn_library`). The last lines give each run's geometric mean against each
cell's best over every run, for its correct rows under 60 µs: the spread between rounds that a side's gain at the floor
must beat."""

import logging
import sys

import duckdb

logging.basicConfig(level=logging.INFO, format="%(message)s")
folder, first, second = [*sys.argv[1:], "a", "b"][:3]
duckdb.sql(f"""
CREATE TEMP VIEW runs AS
SELECT regexp_extract(filename, '/(([a-z]+)(-[0-9]+)?)/[^/]+$', 1) AS run,
       regexp_extract(filename, '/([a-z]+)(-[0-9]+)?/[^/]+$', 1) AS side,
       example, dtype, size_class, status, steady_median_ns / 1e3 AS us
FROM read_json_auto('{folder}/*/*.json', filename = true, union_by_name = true)
WHERE language IN ('krn', 'krn_library')
""")
cells = duckdb.sql(f"""
WITH best AS (
    SELECT example, dtype, size_class, side, min(us) AS us, string_agg(DISTINCT status, ',') AS status
    FROM runs GROUP BY ALL
)
SELECT a.example, a.dtype, a.size_class, round(a.us, 1), round(b.us, 1), round(b.us / a.us, 3), a.status, b.status
FROM best a JOIN best b USING (example, dtype, size_class)
WHERE a.side = '{first}' AND b.side = '{second}'
ORDER BY b.us / a.us NULLS LAST, a.example, a.dtype, a.size_class
""")
spread = duckdb.sql("""
WITH floor AS (SELECT * FROM runs WHERE status = 'correct' AND us < 60),
     best AS (SELECT example, dtype, size_class, min(us) AS us FROM floor GROUP BY ALL)
SELECT run, count(*), round(exp(avg(ln(floor.us / best.us))), 4)
FROM floor JOIN best USING (example, dtype, size_class) GROUP BY run ORDER BY run
""")
logging.info("example\tdtype\tsize\t%s µs\t%s µs\t%s/%s\t%s\t%s", first, second, second, first, first, second)
for row in cells.fetchall():
    logging.info("\t".join(map(str, row)))
logging.info("run\tfloor cells\tgeometric mean against each cell's best")
for row in spread.fetchall():
    logging.info("\t".join(map(str, row)))
