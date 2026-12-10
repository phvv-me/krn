# [~] The leaderboard as plain pytest {#leaderboard-pytest}

**From the owner, 2026-11-28.** "The goal of the leaderboard is to keep a bunch of examples, grouped by topic or by
problem, in a way that we compare several competitors, including ours, so that we're clear exactly where we are. It
should be running similar to pytest. We don't need its own CLIs. It should be just a matter of calling pytest, and then
with mainboard we can dispatch things very easily to the hosts that we want to measure. Using the lake or some
specific Parquet format, we keep the data that we retrieve, so that we use it on the website later: for each example,
let's say softmax, how it varies for input size, for data type, and for device or vendor architecture, for each of the
competitors."

The current leaderboard groups human-readable operations, their shape and axis cases, and the target devices within each system. From the workspace, `mb run pytest krn/krn.py/tests/bench --bench-operation=Softmax` selects the applicable local cases. Each case keeps its existing receipt ID across hosts and reruns. The sections below record the earlier harness and file-migration proposal. The working case contracts, system registry and outstanding runs are in the [operation roadmap](board-campaigns.md#leaderboard-cases).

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
| `workload_sha256`, `source_changed` | the checked source of the workload and whether a file changed between collection and the receipt |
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

### Apple and GH200 coverage

Both the default decimal grid and explicit size presets include every detected KRN execution target.
Use `-m cpu`, `-m gpu` or `--bench-places=<arch>` to narrow a run.
The overview counts each current case, format, size and execution target once. It reports pending
cells, prior-only receipts, unsupported implementations, numerical failures and capacity separately.
The unsupported-case table groups current refusals by example and target and links to their recorded reasons.
Historical attempt totals include repeats. Use the current-cell table when deciding what
to fix. Fixed-code conformance problems retain their exhaustive input space.

The activation family and both GELU cases decode packed inputs inside the timed elementwise kernel.
All 13 cases passed the seven formats at sizes 10 and 100 on M4 CPU/Metal and Grace/whole Hopper.
Five axis reductions, transpose and valid 1D convolution now share the timed on-device unpack path.
The 33 KernelBench convolution cases use the same input placement. Their small presets exercise
forward, transposed, strided and grouped shapes. Check the decimal sizes separately because they
retain the original spatial dimensions while increasing batch size.

The valid seven-tap correlation includes signals shorter than its filter. The complete empty output shape
appears in the receipt at size one. A resumed pytest run can reuse that check on the same target.
Replay the size-one check and nonempty sizes on Grace, whole Hopper and each available MIG profile.

Continue the full sweep across cases at small sizes before the remaining extents. Collect Grace,
whole Hopper and each MIG profile separately. Replay failed numerical checks before fitting BEST.
[Leaderboard](../../evidence/bench/leaderboard/README.md) · [Bug register](../../docs/leaderboard-bugs.md)

An earlier whole-Hopper grid-ordering run covered all seven sizes. Of those measurements, 28 use
formats eligible under the current precision policy. The updated example passed all 56 M4 CPU and Metal
cells, and a separate Linux ARM CPU check matched all 28 expected outputs. Replay the current source
on Grace and whole Hopper when the Miyabi connection resumes.
[M4 measurements](../../evidence/bench/leaderboard/apple-grid-ordering/) · [Linux ARM results and Hopper compilation](../../evidence/bench/leaderboard/grid-ordering-checks/)

Both systems have verified
six loss functions at two batch sizes across all seven formats on CPU and GPU. Long scalar
sum replays on Grace and M4 CPU meet the eight-ULP bound through one million elements.
Whole Hopper passed FP16 and BF16 at the small preset for all 33 convolution shapes.
The small preset also passed on M4 CPU and Metal for seven KernelBench normalizations
and row-wise cumulative sum in all seven configured formats. Row scans also passed
at 100 and 1,000 rows of matching width in all seven formats on both M4 targets. The fixed-shape presets
complement the seven measured sizes on each case page.

The four row scans, the staged tile-copy example and the repeatable reduction passed all 48 size-one
cells across M4 CPU and Metal at the four eligible formats. Reciprocal square root and sine passed
all 112 eligible cells at the seven configured lengths through one million. Grace and Hopper replays are pending.
The distributed shared memory and bulk-copy transaction-barrier examples require separate
Hopper measurements. The seven-tap valid convolution also has no output window at input length one.

Pytest records the entry, manifest, oracle, imported benchmark helpers and files named by
`[sources]` when it collects each implementation. Paths are relative to the checkout. For
example, `flash_attention/common.toml` names the shared attention implementation once for prefill and decode.
Changes to source during a run leave the workload unverified. An older receipt without this fingerprint keeps its
status and timing on the case page. Such receipts cannot supply a matched whole-Hopper/MIG ratio.
The fingerprint covers the benchmark's declared source. Installed vendor binaries, drivers and the complete
compiler build need separate environment provenance.

Outstanding work includes the rest of the decimal grid, prefill and decoding comparisons, and paired
whole-Hopper/MIG timings. The locked ARM64 CUDA compiler linked and disassembled 31 SM90a configurations
for prefill, split-KV decoding, sparse products, grid ordering, cluster exchange, barrier phases and bulk copies.
Replay the native binaries on whole Hopper and MIG for numerical checks and latency. [Native builds](../../evidence/bench/leaderboard/gh-cooperation-codegen/sm90a-cubins.log)
Pass `--bench-resume` to pytest or the Mainboard sweep task to reuse completed
KRN cells from the selected output directory. This covers the decimal grid, named presets and explicit dimensions.
The sweep accepts a single case such as `--bench-problem=flash_decode` and launches one pytest process for it.
A resumed shard uses the most recent receipt per case in the same campaign session, including the Mainboard
checkpoint on a fresh checkout. It runs unseen cases first, then least recently attempted cases. Each pytest
process also runs unseen cells before the oldest outstanding retries. The existing source, environment, device
and oracle checks still decide which exact cells may be reused. This lets short MIG allocations reach later cases.
Pytest and the case driver use the same manifest lookup for an operation, a case name, explicit dimensions
and named presets. The driver applies these filters before dividing cases into shards. For example,
`--bench-operation=Attention --bench-set=keys=65` selects prefill and decoding. Asking for a shard
that contains no case reports an error. The full M4 CPU and GPU collection matched all 15,558 expected
pytest node IDs across 189 cases. Its 32 disjoint shards cover 8,964 native-eligible cells across the
two targets. Miyabi still needs physical runs across Grace, whole Hopper and MIG.
[Inventory check](../../evidence/bench/leaderboard/leaderboard-driver-checks/full-grid-collection.log)

Receipt reuse runs after acquiring the host timing lock. It requires
the same implementation, inputs, target, compiler sources, device toolchain, harness, installed package versions,
settings and replicate. A rejected timing, failed check or legacy receipt remains eligible. Sub-byte capability
errors stay visible. Explicit profiling requests and self-placed competitors run again. A named Mainboard job
saves incremental receipts in its persistent checkpoint. On `mb job submit --on miyabi-g --resume <handle>`,
pytest restores them into the fetch directory and checks which cells qualify for reuse. This also works when
the scheduler starts the retry in a fresh source tree. Recover historical hardware results when their producing job and source files can both
be verified. The local lake has a dispatch digest for the earlier whole-Hopper grid run but no file listing for it.

The [Miyabi batch](../../tests/hardware/miyabi.toml) runs the same case shard on Grace and the
whole Hopper through `short-g`, and on the scheduler's actual MIG profile through `debug-mig`.
Both jobs use the same seed and replicate. Mainboard fetches their receipts into separate directories.
The default sweep divides 189 cases in 66 folders into 32 shards. Start one pair from the workspace:

```sh
mb job submit --batch krn/krn.py/tests/hardware/miyabi.toml --set shard=1 --yes
```

Use `--only mig` or `--only whole` for a single allocation. Increase `shard` after checking the
fetched results. For smaller allocations, use `--set shards=189` to assign one current case per
shard. Retry an interrupted job by its Mainboard handle to retain its checkpoint.

On December 2, PBS accepted a submission at 21:54 JST. The next submission at 21:58 failed to
resolve the login hostname. The SSH control socket was gone. A subsequent fresh SSH connection
reached Miyabi's interactive authentication prompt. The Mac's 120-hour `ControlPersist` setting
allows reuse while the SSH master lives. A new connection needs a fresh interactive login with
`ssh miyabi-g`. The cause of the original disconnect remains unknown. PBS tracks previously
accepted jobs independently. [OpenSSH manual](https://man.openbsd.org/ssh_config#ControlPersist)

For slow cases, a timeout during the timing series now preserves the completed oracle verdict in
`oracle_status`. The case page shows both outcomes. Ranking still requires the full timing protocol.
An abrupt external process kill can still lose an in-flight row before the harness writes a receipt.
KRN CPU receipts include the process's affinity when the OS exposes it, its detected cgroup
quota and its effective CPU count. The resume key and timing harness digest both use the
allocation. On Gold and Purple, graph replay matched its oracle on CPU 0, CPU 1 and both
together. The two single-CPU pins produced distinct identities on each host. Earlier receipts
can establish correctness. A comparison between shared-server allocations needs these new fields.
[CPU allocation checks](../../docs/leaderboard-bugs.md#cpu-allocation-in-restarted-and-ranked-runs)

Purple produced two full drift-rejected timings for the same FP32 graph-replay cell when its
allocation recurred. BEST now retains the first complete timing, including its drift verdict,
and counts later attempts separately. It accepts a retry chain only when the exact resume
identity, source fingerprints and seed agree, timestamps establish an order, and every prior
timing was eligible for retry. Ambiguous duplicates still raise an error.
[Raw retries](../../evidence/bench/leaderboard/cpu-allocation/purple/) ·
[Ranked observations and retry counts](../../evidence/bench/leaderboard/cpu-allocation/retry-after.log)

A capacity result records the requested shape and the allocation limit. An unavailable
hardware primitive records a named capability refusal. Both stay visible alongside the
tested and pending cells.

All 14 matrix-product recipes passed the small preset on M4 CPU and GPU at all seven formats.
K panels preserve the contraction axis, including transposed operands and each matrix of a batch.
The symmetric recipe reflects a quantized coefficient across the diagonal. Replay the complete
product family on Grace and Hopper and continue the decimal grid on both systems.


Sub-byte benchmark cells require both native hardware and a native kernel for the operation.
Any other sub-byte cell is a named refusal in pytest setup, an `unsupported` row that names what is
missing, so a session that sweeps every type still exits 0 (it was an error until December 4, which
made every GH200 job with float4 exit 1). Use `-m native_dtype` for a sweep of eligible formats only,
or combine it with a size or device marker. An implementation that decodes packed
operands into FP32 is ineligible at four and six bits. The report preserves the configured cells,
labels ineligible ones and excludes their old timings from coverage and comparisons.
The Linux `bench` lock includes QuACK 0.6.5 for row softmax on Hopper. Run the comparison with
`mb run --env bench pytest krn/krn.py/tests/bench/L1_023_softmax/_quack.py -m 'size_10 and (float16 or bfloat16 or float32)'`.


To qualify a sub-byte implementation, verify the operand encoding and the native instruction with
the requested target, then measure and check the result on the device. Record the architecture and
format under `types.native.<language>` on that case. The existing product benchmark decodes its
panels into wider scratch buffers. A Blackwell target alone therefore cannot qualify those timings.
For MXFP6, reconcile the target's scaled-format table with the `mxf8f6f4` instruction before
qualifying the first case. NVIDIA specifies E2M3 and an E8M0 scale for that form.
[NVIDIA PTX matrix multiply](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma)

For the 2:4 structured product, measure the padded FP16 and BF16 sparse tensor-core kernels on
whole Hopper and compare them with PyTorch's sparse product on the same inputs. The three smallest
grid sizes now have independent oracle checks, SM90a instruction evidence, 24 KRN measurements on
the M4 CPU and GPU, and nine MLX GPU measurements of the dense product after pruning. The
case table labels the algorithms and links to the timing protocol for each run.
[Structured product](../../evidence/bench/leaderboard/examples/S3_matmul_2_4/S3_matmul_2_4.md)
