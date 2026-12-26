# Data and history

Keep raw receipts in the private Mainboard lake. A campaign is published in one way, through the
[board store](campaigns.md#the-board-store): Parquet files that a session adds and nobody changes, in one Hugging Face
dataset that stays private until the owner decides. [`store.py`](../tests/bench/store.py) writes them, their manifest and
the upload, and [`store.sql`](../tests/bench/store.sql) reads them.

```sh
mb data lake materialize krn/krn.py/evidence/bench/<campaign>
mb run --env krn sh -ec 'cd krn/krn.py && python -m tests.bench.store store evidence/bench/<campaign> evidence/store --train <train>'
mb run --env krn sh -ec 'cd krn/krn.py && python -m tests.bench.store settle evidence/store <campaign>'
mb run --env krn sh -ec 'cd krn/krn.py && python -m tests.bench.store upload evidence/store <owner>/<name> --send'
```

A row holds every number of its receipt and the text that names no host, path or raw error. The store refuses a cell twice,
a source that changed under its row and a right value that no oracle judged. The views rank medians, which direct
work and prove nothing. Only BEST decides a cell.

Before anything is public, review identifiers, missing rows, correctness and code licenses, and take the owner's yes. Pin
the site and the dataset to one tag. No upload credentials in the app.

The site still shows the screens of December 12 and 13, whose exports are kept in the lake under `evidence/exports`. The exporter
that wrote them is in git at `be4c8909`.

## Local memory

Use the repository for current decisions and the lake for evidence. A local index of text, source revision and
supersession must be rebuildable. Evaluate SQLite FTS before embeddings, and test retrieval, stale decisions, removal and
privacy against real questions first.
