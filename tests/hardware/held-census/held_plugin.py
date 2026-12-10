"""A pytest plugin for a kbench session (`-p held_plugin`, this folder on `PYTHONPATH`) that records how each call of a
krn kernel is queued. A held call (`Hot.take`) is one driver call with no error buffer; a replayed one re-encodes a
prepared launch, and builds and settles an error buffer every call where the kernel keeps raise sites; a cold one binds
and submits the whole launch. As each test ends it writes one row a (test, kernel, path) to `held.jsonl` in
`--held-out`: the calls, why a prepared launch was not held, and each raise site of a kernel with an error buffer."""

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pytest

from krn.backends._cuda_python import PreparedLaunch
from krn.backends.prepared import Prepared
from krn.frontend.kernel import Keyword
from krn.runtime.api import Event, HostArgument, Launch
from krn.runtime.launcher import Bound, Call, Hot, Launcher, Replay


class Census:
    def __init__(self, out: Path) -> None:
        self.out, self.calls, self.sites = out, Counter[tuple[str, str]](), dict[str, list[str]]()
        self.take, self.hot, self.replay, self.dispatch = Hot.take, Launcher.hot, Launcher.replay, Launcher._dispatch
        out.mkdir(parents=True, exist_ok=True)

    def held(self, hot: Hot, args: tuple[HostArgument, ...], launch: Launch | None, kw: Mapping[str, Keyword]) -> bool:
        taken = self.take(hot, args, launch, kw)
        if taken:
            self.calls[hot._name, "held"] += 1
        return taken

    def pinned(self, launcher: Launcher, replay: Replay, call: Call) -> Hot | None:
        found = self.hot(launcher, replay, call)
        if found is None:
            self.calls[launcher.kernel.name, f"not held: {self._refusal(launcher.kernel.name, replay.prepared)}"] += 1
        return found

    def replayed(self, launcher: Launcher, replay: Replay, operands: tuple[HostArgument, ...]) -> bool:
        done = self.replay(launcher, replay, operands)
        if done:
            self.calls[launcher.kernel.name, "replayed"] += 1
        return done

    def cold(self, launcher: Launcher, bound: Bound) -> Event:
        self.calls[launcher.kernel.name, "cold"] += 1
        return self.dispatch(launcher, bound)

    def _refusal(self, kernel: str, prepared: Prepared) -> str:
        if not isinstance(prepared, PreparedLaunch):
            return type(prepared).__name__
        encoded = prepared._encoded
        if encoded.errors is not None:
            classes = [name for _, name in json.loads(encoded.errors.classes.dumps())]
            table = encoded.errors.sites
            self.sites[kernel] = [
                f"{classes[site.class_id]} {Path(site.file).name}:{site.line}"
                for site in (table[index] for index in range(len(table)))
            ]
            return "error buffer"
        if encoded.cluster is not None:
            return "cluster"
        if encoded.grid is None:
            return "grid at launch"
        return "arguments"

    def flush(self, test: str) -> None:
        with (self.out / "held.jsonl").open("a") as rows:
            if not self.calls:
                rows.write(json.dumps({"test": test, "kernel": "", "path": "no krn launch", "calls": 0}) + "\n")
            for (kernel, path), count in sorted(self.calls.items()):
                row = {"test": test, "kernel": kernel, "path": path, "calls": count}
                rows.write(json.dumps(row | {"sites": self.sites.get(kernel, [])}) + "\n")
        self.calls.clear()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--held-out", default="held-census", help="the folder held.jsonl is written in")


def pytest_configure(config: pytest.Config) -> None:
    census = config.stash[KEY] = Census(Path(config.getoption("--held-out")))
    Hot.take = lambda hot, args, launch, kwargs: census.held(hot, args, launch, kwargs)
    Launcher.hot = lambda launcher, replay, call: census.pinned(launcher, replay, call)
    Launcher.replay = lambda launcher, replay, operands: census.replayed(launcher, replay, operands)
    Launcher._dispatch = lambda launcher, bound: census.cold(launcher, bound)


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    item.config.stash[KEY].flush(item.nodeid)


KEY = pytest.StashKey[Census]()
