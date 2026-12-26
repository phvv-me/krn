# Campaigns and the board store

December 21, 2026. Replaces one-problem screens as the way krn improves.

## Why

From November 30 to December 18 the lake gained 3,115 board campaigns: about 164 a day, most of
them one problem on one or two devices. They left hundreds of local tallies, and there is still no
verified 7777 score. Each fix answered the last screen, and nothing showed what it cost elsewhere.
Rows before December 22 do not name the krn revision that compiled them, so those campaigns
cannot be compared by version.

## The loop

1. **Freeze.** One krn revision and one lock. The dispatcher writes the campaign manifest
   before any host starts: revision, tree digest, lock digest, kbench digest, places,
   families, sizes, types and the expected cells.
2. **Dispatch everything at once.** One `mb job submit --batch` covers every place that
   answers: ymir, odin, loki and thor, and a GH200 while the Miyabi login is open. Nobody
   edits the tree while it runs. January's screen (nine families, three sizes, two types, one
   process) took 1.5 to 2.5 hours a card. All seven sizes in f16, bf16 and f32 with two processes
   is about seven times that, so the nine families come first and the other 41 after them.
   Torch's masked attention took Thor's whole memory and restarted it, so the harness now holds
   torch to half of a memory the GPU shares with the host.
3. **Stream rows.** Each session writes its own rows to the board store (below).
4. **Settle.** The campaign is complete when every expected cell has a row, a refusal or a
   timeout. BEST runs over the replicates.
5. **Analyze before fixing.** SQL views give the losses per family, device, size and type.
   At most three analysts each take a slice and must attach measured evidence for every
   cause they name: counters, kept IL, or an A/B. The result is a cause map: cause, cells
   it explains, candidate fixes, and the cells each fix should win.
6. **Decide.** Rank the fixes by cells regained and by how many families share the
   mechanism. A fix with no measured cause waits.
7. **Fix in one batch**, run the local gates, then start the next campaign. A regression is
   an SQL difference between two campaign tags.

A narrow screen is still allowed, to reproduce one cause from the map. It never decides a
cell.

## The board store

Every host writes its own rows. No center collects them.

- One Hugging Face dataset, `pvalois/krn-leaderboard`, private until the owner decides.
- Rows are Parquet under `rows/place=<place>/campaign=<campaign>/<time>-<hash>.parquet`.
  A session writes only its own files and a commit only adds files, so hosts committing at
  once never conflict. [`store.py`](../tests/bench/store.py) writes them from a session's
  JSON.
- `campaigns/<campaign>.toml` is the manifest from step 1. Completeness is a query.
- [`upload.py`](../tests/bench/upload.py) writes that manifest (`settle`), then sends what
  the dataset lacks (`upload <root> <repo> --send`). It refuses a public dataset and any
  file that could tell a host, a path, an address or an e-mail. January's 14,434 rows pass.
- Each row records the krn tree digest, the lock digest, the driver and the OS.
- A settled campaign gets a tag. Pages and comparisons pin a tag: DuckDB reads
  `hf://datasets/<repo>@<tag>/rows/**/*.parquet` directly, and the Hub's SQL Console runs
  the same SQL in a browser and can embed a saved query.
- The views (`cells`, `standings`, `losses`, `coverage`) are in
  [`store.sql`](../tests/bench/store.sql) and read a local copy or a tag. The krn.dev build is
  to run them against the tag and write the page data, replacing the export from the center.
- The lake keeps the raw evidence: profiles, kept IL, logs. It also mirrors each settled tag.
- A host that cannot reach the Hub sends its rows home with `--fetch`, and the center
  commits them.
- The existing 100,076 JSON files go in once as `campaign=history`, marked as having no
  tree digest.

The first write waits for the owner: the token in `.env` has the role `read`, and creating
the dataset needs `write` (tried December 23, refused with 403).

## Structure checks

Each campaign also reruns the [structure map](structure.md) and the rules gate, and records
the trend: the largest import cycle, unbounded caches, `Held` coverage, functions repeated
across vendors, and rule findings. Before editing a subsystem, read its row in the map and the
whole subsystem, not only the function at hand.
