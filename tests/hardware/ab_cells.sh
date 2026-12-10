# usage: sh ab_cells.sh <folder under krn/krn.py> <side a> <side b> [summary|moved|all]: side b's time over a's
cd /Users/pedro/Developer/projects || exit 9
d=krn/krn.py/$1
r="WITH r AS (SELECT regexp_extract(filename, '/([a-z0-9-]+)/[^/]+[.]json$', 1) AS side, example, size_class, coalesce(dtype, '') AS dtype, language, steady_median_ns/1e3 AS us FROM read_json_auto('$d/*/*.json', union_by_name=true, filename=true) WHERE status = 'correct'), j AS (SELECT a.example, a.size_class, a.dtype, a.language, a.us AS a_us, b.us AS b_us, b.us / a.us AS ratio FROM r a JOIN r b USING (example, size_class, dtype, language) WHERE a.side = '$2' AND b.side = '$3')"
case "${4:-summary}" in
summary) q="$r SELECT count(*) AS cells, round(exp(avg(ln(ratio))), 3) AS geomean, count(*) FILTER (WHERE ratio > 1.05) AS slower, count(*) FILTER (WHERE ratio < 0.95) AS faster, round(min(ratio), 3) AS least, round(max(ratio), 3) AS most FROM j" ;;
moved) q="$r SELECT example, size_class, dtype, language, round(a_us, 1) AS a_us, round(b_us, 1) AS b_us, round(ratio, 3) AS ratio FROM j WHERE ratio > 1.05 OR ratio < 0.95 ORDER BY ratio DESC" ;;
*) q="$r SELECT example, size_class, dtype, language, round(a_us, 1) AS a_us, round(b_us, 1) AS b_us, round(ratio, 3) AS ratio FROM j ORDER BY example, dtype, a_us" ;;
esac
mb data query "$q" --max-bytes 20000
