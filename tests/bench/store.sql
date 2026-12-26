-- The board store's views, in DuckDB. `store` is a local copy or a pinned revision on the Hub:
--   SET VARIABLE store = 'hf://datasets/<owner>/<name>@<tag>';
-- They rank medians, which direct work. Only BEST (`kbench.report best`) decides a cell.
-- The rounds up to December 26, 2026 call the structure `sparsity` and its operand `sparse_input`.
CREATE OR REPLACE VIEW rows AS
SELECT COLUMNS(lambda name: name NOT IN ('structure', 'sparsity', 'structured_input', 'sparse_input')),
       coalesce(*COLUMNS('^(structure|sparsity)$')) AS structure,
       coalesce(*COLUMNS('^(structured_input|sparse_input)$')) AS structured_input
FROM read_parquet(getvariable('store') || '/rows/**/*.parquet', hive_partitioning = true, union_by_name = true);

-- A checked version of a cell, at the median of its processes.
CREATE OR REPLACE VIEW versions AS
SELECT campaign, place, family, folder, example, structure, size_class, dtype, language, count(*) AS processes,
       median(coalesce(steady_median_ns, median_ns)) AS ns
FROM rows
WHERE status = 'correct'
GROUP BY ALL;

-- A cell that krn and a rival both pass, with the fastest rival.
CREATE OR REPLACE VIEW cells AS
SELECT * EXCLUDE (language, processes, ns), min(ns) FILTER (language = 'krn') AS krn_ns,
       min(ns) FILTER (language <> 'krn') AS rival_ns, arg_min(language, ns) FILTER (language <> 'krn') AS rival,
       rival_ns / krn_ns AS speedup
FROM versions
GROUP BY ALL
HAVING krn_ns > 0 AND rival_ns > 0;

-- Structured operands stand apart: a problem has up to seven structures of them and would outweigh the dense ones.
CREATE OR REPLACE VIEW standings AS
SELECT campaign, place, family, structure <> 'dense' AS structured, count(*) AS cells,
       count(*) FILTER (speedup > 1) AS fastest, geomean(speedup) AS speedup
FROM cells
GROUP BY ALL;

CREATE OR REPLACE VIEW losses AS
SELECT * FROM cells WHERE speedup <= 1;

-- What became of every row of a version, so that a missing cell is never read as a win.
CREATE OR REPLACE VIEW coverage AS
SELECT campaign, place, language, status, count(*) AS cells FROM rows GROUP BY ALL;
