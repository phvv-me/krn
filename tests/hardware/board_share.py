"""krn's share of a GH200 node's leaderboard cells, by the 1.43 rule of the krn skill.

A cell is (place, example, type, size class) where another language ran correctly with a time (numpy's reference rows
of the feature problems carry none), and krn holds it when its best correct row (krn or krn_library) is within 1.43
times the fastest other on the steady series. A place is the GPU or
Grace, read from each row's device, since the krn and bench environments name the machine differently (`neoverse_v2`
and `aarch64`). krn's rows come from the newest board that has the cell, so a partial board reads with the one before.
Logs the share by place and type, then the lost cells of each example with the worst ratio and the usual leader.
The share is the GPU's line: krn is SIMT first (CONTRIBUTING rule 56), and Grace is the reference place, read apart.

argv: krn's rows globs, newest first, joined by commas; the competitors' rows glob; then, to see what a saving a call
would reach, its nanoseconds and the types it reaches joined by commas (`5000 float32,mxfp8`): the lost cells krn would
hold that much faster, by place and type and by example. Run with `mb run --env krn`."""

import logging
import sys

import duckdb

HOLD = 1.43
PLACE = """CASE WHEN device = 'neon' OR ran_on = 'cpu' THEN 'grace'
    WHEN device IN ('sm_90a', 'NVIDIA GH200 120GB') OR ran_on = 'gpu' THEN 'gpu' ELSE 'unknown' END"""


def best(glob: str, krn: bool, rank: int = 0) -> str:
    """The fastest correct row of each cell, krn's or every other language's, tagged with its board's rank."""
    side = "IN" if krn else "NOT IN"
    steady = "coalesce(steady_median_ns, median_ns)"
    return f"""SELECT {PLACE} AS place, example, coalesce(dtype, 'float32') AS dtype, size_class, {rank} AS rank,
        min({steady}) AS ns, arg_min(language, {steady}) AS who
        FROM read_json_auto('{glob}', union_by_name = true)
        WHERE status IN ('correct', 'loose') AND language {side} ('krn', 'krn_library')
        GROUP BY ALL"""


logging.basicConfig(level=logging.INFO, format="%(message)s")
ours, theirs, *saving = sys.argv[1:]
krn = " UNION ALL ".join(best(glob, True, rank) for rank, glob in enumerate(ours.split(",")))
duckdb.sql(f"""CREATE TABLE cells AS
    SELECT o.place, o.example, o.dtype, o.size_class, o.ns AS other_ns, o.who, k.ns AS krn_ns, k.rank,
           k.ns IS NOT NULL AND k.ns <= {HOLD} * o.ns AS held
    FROM ({best(theirs, False)}) o LEFT JOIN (
        SELECT * FROM ({krn})
        QUALIFY row_number() OVER (PARTITION BY place, example, dtype, size_class ORDER BY rank) = 1
    ) k USING (place, example, dtype, size_class) WHERE o.place <> 'unknown' AND o.ns IS NOT NULL""")
logging.info("place, type, cells, held, share, without a krn row, from an older board")
for line in duckdb.sql("""SELECT place, dtype, count(*), sum(held::int), round(100 * avg(held::int), 1),
        sum((krn_ns IS NULL)::int), sum((rank > 0)::int) FROM cells GROUP BY place, ROLLUP (dtype)
        ORDER BY ALL""").fetchall():
    logging.info("\t".join(str(x) for x in line))
logging.info("by the fastest other's time: place, its decade in ns, cells, held, share, krn's median ns where lost")
for line in duckdb.sql("""SELECT place, 10 ** floor(log10(other_ns))::int AS decade, count(*), sum(held::int),
        round(100 * avg(held::int), 1), round(median(krn_ns) FILTER (NOT held)) FROM cells GROUP BY ALL
        ORDER BY ALL""").fetchall():
    logging.info("\t".join(str(x) for x in line))
logging.info("lost cells: place, example, lost, of, without a krn row, worst ratio, leader")
for line in duckdb.sql("""SELECT place, example, sum((NOT held)::int) AS lost, count(*), sum((krn_ns IS NULL)::int),
        round(max(krn_ns / other_ns), 1), mode(who) FROM cells GROUP BY ALL HAVING lost > 0
        ORDER BY place, lost DESC""").fetchall():
    logging.info("\t".join(str(x) for x in line))
if saving:
    reached = f"""NOT held AND krn_ns - {int(saving[0])} <= {HOLD} * other_ns
        AND list_contains(string_split('{saving[1]}', ','), dtype)"""
    logging.info("lost cells a call %s ns faster would hold: place, type, cells", saving[0])
    for line in duckdb.sql(
        f"SELECT place, dtype, count(*) FROM cells WHERE {reached} GROUP BY ALL ORDER BY ALL"
    ).fetchall():
        logging.info("\t".join(str(x) for x in line))
    logging.info("the same by example: place, example, cells")
    for line in duckdb.sql(
        f"SELECT place, example, count(*) AS cells FROM cells WHERE {reached} GROUP BY ALL ORDER BY place, cells DESC"
    ).fetchall():
        logging.info("\t".join(str(x) for x in line))
