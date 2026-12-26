# Data and history

Keep runs in the private Mainboard lake. Publish reviewed campaigns as versioned
Parquet with SHA-256 in the Hugging Face dataset. Reserve the bucket for approved
temporary objects. Check each raw krn schedule against the oracle launch before export.
A whole campaign goes to the [board store](campaigns.md#the-board-store). This page is about one screen.

From the Mainboard workspace, materialize the receipts and export one named campaign to
an empty directory. These commands perform no upload.

```sh
mb data lake materialize krn/krn.py/evidence/bench/softmax-abba
mb run --env krn python krn/krn.py/tests/bench/snapshot.py krn/krn.py/evidence/bench/softmax-abba krn/krn.py/evidence/exports/softmax-abba --train T0
```

The exporter writes one row per case, version and process, omits paths, raw error messages and host names,
refuses duplicate keys and retains actual batch durations. The compact latest.json omits
samples. Review identifiers, checksums, missing rows, correctness and code licenses before
sharing. The screen schema does not certify a win. A future scored schema must include
frozen eligibility, code and environment digests, BEST intervals, device exclusions and
paired train verdicts. Keep older protocols in their own partitions.

## Check before sharing

On December 12 the public pair visible to this workspace was `pvalois/krn.dev`.
Anonymous reads of `pvalois/krn` returned 401. Confirm the intended owner and name before
publishing. From the projects workspace, check an export against a named pair.

```sh
mb data lake materialize krn/krn.py/evidence/exports/t1-matched
mb run --timeout 45 --env krn sh -ec 'cd krn/krn.py && python -m tests.bench.check_archive evidence/exports/t1-matched pvalois/krn.dev'
mb data lake evict krn/krn.py/evidence/exports/t1-matched
```

This read-only check compares the checksum, schema and snapshot, reports visibility
and refuses an occupied campaign directory. It does not test write access. For an approved
screen, put the Parquet and checksum together under `screens/v<schema>/<train>/<campaign>/`.
Use the checked dataset revision as the expected parent and pin the resulting revision
after publication. Leave the bucket empty unless a transfer needs staging.

Recall an existing export with `mb data lake materialize krn/krn.py/evidence/exports/softmax-abba`.
From the site checkout, import a reviewed file with `mb run board-snapshot --snapshot
/path/to/latest.json`. Build from the site alone. Expose the method, snapshot and download.
Publish only after approval. Pin both repositories to the same public dataset revision in
the release record. No upload credentials in the app.

## Local memory

Use the repository for current decisions and the lake for evidence. Start with a rebuildable
local index of text, document IDs, source revision, scope and supersession. Evaluate SQLite
FTS before adding embeddings. Test offline retrieval, stale decisions, removal, privacy
and export against real questions. A future Mainboard memory command can share that index
across projects. Evaluate Mem0 or another engine behind the same tests before migration.

## Paired screens

For revision comparisons supply `--package baseline=/path/to/baseline/src/krn` and
`--package candidate=/path/to/candidate/src/krn` to the exporter. Use the actual frozen
trees used by the runs. The digest covers each sorted relative Python path, a zero
byte and the binary SHA-256 of that file. The benchmark source has its own digest.
The exporter rejects mixed harnesses. A screen still needs review of the dependencies,
paired seeds, eligibility, clocks and preparation.

The December 12 site snapshot came from `evidence/exports/t1-matched`. The follow-up and
the Thor run have their own exports under `t1-transpose` and `t1-thor`. Recall any
of those paths with Mainboard. The measured candidate precedes a documentation export
fix to the imports in la and nn. No release revision is implied.

## 7777 history

The December 13 site uses v3 screens under evidence/exports in the lake.
Import krn-packed-m4, krn-packed-amd and krn-packed-nv together with one
--snapshot per latest.json. All 1,186 Python files in src/krn matched by SHA-256.
Keep the v2 dense screens krn-m4-d1213, krn-amd-d1213 and krn-nv-d1213 in
history. Verify v1–v5. Import v3–v5 with storage, metadata,
packing time and route. V4 preserves isolated drift, rejection and stability,
error, effective samples, compressed code size and optional profile counters. V5 adds checked S4/S5 schedule IDs.
The exporter recomputes throughput, elapsed time, samples and the median from the
measured batches. Use --recount with the bundled harness on PYTHONPATH when a worker
lacks tokenizers. Check entry and workload hashes for krn and Triton.
Label recounts. Preserve receipts.
