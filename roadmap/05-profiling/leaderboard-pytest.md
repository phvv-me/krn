# [~] The leaderboard as plain pytest {#leaderboard-pytest}

**From the owner, 2026-11-28.** "The goal of the leaderboard is to keep a bunch of examples, grouped by topic or by
problem, in a way that we compare several competitors, including ours, so that we're clear exactly where we are. It
should be running similar to pytest. We don't need its own CLIs. It should be just a matter of calling pytest, and then
with mainboard we can dispatch things very easily to the hosts that we want to measure. Using the lake or some
specific Parquet format, we keep the data that we retrieve, so that we use it on the website later: for each example,
let's say softmax, how it varies for input size, for data type, and for device or vendor architecture, for each of the
competitors."

This page is the design. It replaces the campaign and report layers of [kernelbench.md](kernelbench.md) and
[board-campaigns.md](board-campaigns.md); the timing protocol, the checked inputs and the per-language hosts stay.

## What stays, what goes {#leaderboard-scope}
The harness under `tests/bench/harness` is about 121k tokens. Its core is already a pytest plugin.

| Part | Tokens | Fate |
|---|---|---|
| `plugin`, `protocol`, `data`, `harness`, `callee`, `host*`, `timers`, `placement`, `languages`, `tensors`, `memory`, `records`, `common` | about 45k | stays: the plugin, the timing protocol, the inputs and their check, one host a language |
| `run`, `campaign`, `project`, `__main__` | about 10k | goes: `pytest` is the command, `mb job submit` the dispatch |
| `report/*` (pages, BEST, board, grid, model, export) | about 45k | goes: the lake's SQL and the site draw the tables and plots |
| `minimize`, `scaling`, `reference/*`, `tokens`, `profile`, `foreign` | about 20k | each reviewed: kept only where a pytest option needs it |

## The folders {#leaderboard-folders}
`tests/bench/<topic>/<problem>/`, where a topic is one of the families of the 171 folders (map, reduce, scan,
normalize, loss, product, conv, pool, attention, formats, concurrency, text, sparse). In a problem folder:
`problem.toml` (title, sizes, types, inputs, tolerance, provenance), `reference.py` (the float64 reference), and one
file a competitor named by its language (`krn.py`, `torch.py`, `triton.py`, `mlx.py`, `julia.jl`, `mojo.mojo`).
`pytest tests/bench/reduce` runs a topic and `pytest tests/bench -k softmax` a problem.

## Running it {#leaderboard-run}
- Here: `mb run --env krn pytest tests/bench/normalize/softmax --bench-languages krn,torch --bench-size small,mid,kb`.
  A language whose packages the environment lacks is skipped by name, so each environment (`krn`, `bench`,
  `bench-metal`) times what it holds.
- On a host: `mb job submit --on silo --env bench --fetch krn/krn.py/evidence/bench -- pytest ...`; a batch spec lists
  the host and environment pairs of a round. Collection brings the rows home into the lake.
- Replicates and drawn orders are options of the plugin (`--bench-replicates`, `--bench-seed`), each replicate a
  fresh process, as the campaign did.

## The rows {#leaderboard-rows}
One file a session under `evidence/bench/` (`--bench-json`, the plugin's rows as they are), ingested by `mb data lake
ingest`; the lake's SQL reads every session at once and writes the Parquet the site loads (`mb data query "SELECT ...
FROM read_json('krn/krn.py/evidence/bench/*.json')" --out bench.parquet`), so the harness carries no Parquet writer and
no dependency for one. One row is one measurement:

| Column | Meaning |
|---|---|
| `topic`, `problem`, `language`, `kind` | what ran (`kind` is kernel or library) |
| `vendor`, `arch`, `device`, `machine` | where |
| `dtype`, `size_class`, `sizes` (a map), `bytes`, `flop` | the point on the size and type axes |
| `status`, `error`, `max_error`, `max_ulp` | correct, loose, failed, timeout, unsupported, skipped |
| `first_call_ns`, `median_ns`, `p10_ns`, `p90_ns`, `steady_median_ns`, `samples` | the timing |
| `tokens`, `source_sha256` | the size and identity of the version file |
| `session`, `replicate`, `order`, `seed`, `measured_at`, `krn_version`, `harness_sha` | provenance |

The site reads an export of `SELECT ... FROM read_parquet(...)` per problem: time against size for each type, device
and competitor, as a plot or a table.

## Order {#leaderboard-order}
0. By pytest's own means (owner, 2026-11-28: "we can use proper pytest fixtures, plugins and marks to organize the
   benchmark correctly"). Done: every item carries marks for its language, size, type (`native` for the inputs' own),
   topics, `gpu` or `cpu` and its arch, so `pytest tests/bench -m "krn and softmax and small"` selects (6 items of
   5,075 on the M4 Pro); a session that names no CPU runs the accelerators alone. Done too: the items are pytest's
   own. `@setup` is the mark `bench` on a plain function, `pytest_generate_tests` gives each test one parameter, the
   fixture `cell` (a `Cell` of language, size class, number type and `Place`), and `size_class`, `case`, `data`,
   `bench` and `device` are fixtures over it; a version in another language or one this environment refuses is a
   module whose one function takes the same parameter. The hand-made `pytest.Function` objects, the `Refused` class,
   4 stash keys and `setup(sizes=...)`, which no version used, are gone; the same 5,075 items collect. Open:
   `--bench-languages` and `--bench-size` give way to `-m`, and the session's sizes become a fixture a test can ask for.
1. Done 2026-11-28 (`1612a86`): the CLI, campaign and report layers deleted, 121k tokens to 54k; vector add and
   softmax run by plain pytest on the M4 Pro with the slimmed harness first on the path.
2. The environments install the harness from `tests/bench/harness` (the workspace's `mb.toml`, a re-lock, each host's
   setup), and `packages/kbench` goes.
3. The folders moved under topics, by script, with every reference to a folder name updated.
4. One round on every owned device into the lake, and the site's first dynamic page from it.
