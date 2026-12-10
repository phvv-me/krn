"""A pytest plugin that has krn keep compilation artifacts of a kbench session, to read why a first call is slow.

`-p keep_plugin` with this folder on `PYTHONPATH`, `KEEP_DIR` naming the dump folder and `KEEP_ARTIFACTS` the
artifacts (`steps,ir` by default, which every backend makes: each pass's milliseconds in
`<kernel>.steps/steps.txt` and the printed IR). kbench loads no conftest, so the setting is made as the plugin is
imported."""

import os

import krn

krn.configure(
    **{
        "debug.keep": frozenset(os.environ.get("KEEP_ARTIFACTS", "steps,ir").split(",")),
        "debug.dump_dir": os.environ["KEEP_DIR"],
    }
)
