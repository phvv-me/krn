"""The SASS anatomy of every kernel a bench session launches, whichever language launched it: a pytest plugin for the
session process, loaded with `-p anatomy_plugin` and the directory on PYTHONPATH. CUPTI's resource callback keeps the
cubin of each module the process loads and its kernel records name each launch with its registers, shared and local
memory, so no profiling privilege and no help from the language is needed. As each test ends, its launches are
written as rows, each kernel's SASS read out of its cubin with cuobjdump and counted by instruction class.

ANATOMY_DIR: where `kernels.jsonl` and each kernel's `.sass` are written.
CUOBJDUMP: the cuobjdump to use, else the first on PATH.

Languages timed in a child process (Julia, Mojo) launch outside this process and are not seen."""

import ctypes
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from cupti import cupti
from sass_table import counted, instructions, mean_width

BUFFER_BYTES = 8 * 1024 * 1024
LAUNCH_FIELDS = ("grid", "block", "registers", "static_shared", "dynamic_shared", "local")
RESOURCES = re.compile(r"REG:(\d+) STACK:\d+ SHARED:(\d+) LOCAL:(\d+)")
# A block's system reserve from compute capability 8.0 on: cuobjdump counts it in SHARED once a function uses shared
# memory, and CUPTI leaves it out of the static bytes.
RESERVED_SHARED = (0, 1024)
ANATOMY = pytest.StashKey["Anatomy"]()
# A launched kernel: its name, registers a thread, static shared bytes and local bytes a thread.
type Kernel = tuple[str, int, int, int]


class ModuleData(ctypes.Structure):
    """CUPTI's CUpti_ModuleResourceData, read by hand: the binding types its cubin pointer as text."""

    _fields_ = (("module_id", ctypes.c_uint32), ("cubin_size", ctypes.c_size_t), ("cubin", ctypes.c_void_p))


class Anatomy:
    """The cubins this process loaded and the launches since the last test ended.

    Each test's rows are appended to `kernels.jsonl` as it ends, so a session cut short keeps every test it
    finished."""

    @staticmethod
    def _by_kernel(launches: Sequence[dict[str, int | str]]) -> Iterator[tuple[Kernel, list[dict[str, int | str]]]]:
        """The launches grouped by name and resources, since one name can be two kernels.

        A type's specialization often keeps its function's name."""
        grouped: dict[Kernel, list[dict[str, int | str]]] = defaultdict(list)
        for launch in launches:
            key = (str(launch["name"]), int(launch["registers"]), int(launch["static_shared"]), int(launch["local"]))
            grouped[key].append(launch)
        yield from grouped.items()

    @staticmethod
    def _requested() -> tuple[int, int]:
        return BUFFER_BYTES, 0

    def __init__(self, root: Path, cuobjdump: str | None) -> None:
        self.root = root
        self.cuobjdump = cuobjdump
        self.modules: dict[int, bytes] = {}
        self.pending: list[dict[str, int | str]] = []
        self.disassembled: dict[Kernel, dict[str, str | int | float | dict[str, int] | None]] = {}
        root.mkdir(parents=True, exist_ok=True)
        self.subscriber = cupti.subscribe(self._loaded, None)
        cupti.enable_callback(1, self.subscriber, cupti.CallbackDomain.RESOURCE, cupti.CallbackIdResource.MODULE_LOADED)
        cupti.activity_register_callbacks(self._requested, self._completed)
        cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)

    def _anatomy(self, kernel: Kernel) -> dict[str, str | int | float | dict[str, int] | None]:
        """The row fields of the kernel launched as `kernel`: its SASS file, cubin and counts.

        They are empty where no kept cubin holds a function of its name and resources."""
        sass, cubin, candidates = self._sass(kernel)
        stem = re.sub(r"[^A-Za-z0-9_]+", "_", kernel[0])[:100]
        path = self.root / "sass" / f"{stem}-{hashlib.sha256(repr((kernel, cubin)).encode()).hexdigest()[:10]}.sass"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sass)
        classes, memory = counted(sass)
        return {
            "instructions": sum(classes.values()), "classes": dict(classes), "memory": dict(memory),
            "bytes_per_global_load": mean_width(memory, "LDG"), "sass": path.name, "cubin": cubin,
            "candidates": candidates,
        }  # fmt: skip

    def _completed(self, activities) -> None:
        for act in activities:
            if act.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
                self.pending.append({
                    "name": act.name, "ns": act.end - act.start, "registers": act.registers_per_thread,
                    "static_shared": act.static_shared_memory, "dynamic_shared": act.dynamic_shared_memory,
                    "local": act.local_memory_per_thread, "grid": f"{act.grid_x}x{act.grid_y}x{act.grid_z}",
                    "block": f"{act.block_x}x{act.block_y}x{act.block_z}",
                })  # fmt: skip

    def _kept(self, name: str) -> list[Path]:
        """Every loaded cubin whose symbols hold `name`, written under `cubins/` and named by its digest.

        A host without cuobjdump still brings the kernel home to be read."""
        cubins = self.root / "cubins"
        cubins.mkdir(parents=True, exist_ok=True)
        kept = {
            cubins / f"{hashlib.sha256(cubin).hexdigest()[:16]}.cubin": cubin
            for cubin in self.modules.values()
            if name.encode() in cubin
        }
        for path, cubin in kept.items():
            path.write_bytes(cubin)
        return list(kept)

    def _listing(self, kernel: Kernel, path: Path) -> str:
        """The SASS of the function of the cubin at `path` named and sized as `kernel`, empty if it has none."""
        if self.cuobjdump is None:
            return ""
        listing = subprocess.run(
            [self.cuobjdump, "-res-usage", "-sass", "-fun", kernel[0], str(path)], capture_output=True, text=True
        )
        usage = RESOURCES.search(listing.stdout)
        if usage is None:
            return ""
        registers, shared, local = map(int, usage.groups())
        same = (registers, local) == (kernel[1], kernel[3]) and shared - kernel[2] in RESERVED_SHARED
        return listing.stdout if listing.returncode == 0 and same and instructions(listing.stdout) else ""

    def _loaded(self, userdata, domain, callback_id, data) -> None:
        if domain == cupti.CallbackDomain.RESOURCE and callback_id == cupti.CallbackIdResource.MODULE_LOADED:
            module = ModuleData.from_address(data.resource_descriptor)
            self.modules[module.module_id] = ctypes.string_at(module.cubin, module.cubin_size)

    def _sass(self, kernel: Kernel) -> tuple[str, str, int]:
        """The kernel's SASS, its cubin's file, and how many kept cubins hold a function like it.

        A function is like it with the same name and resources; the SASS comes from the first."""
        matches = [(listing, path.name) for path in self._kept(kernel[0]) if (listing := self._listing(kernel, path))]
        return (*matches[0], len(matches)) if matches else ("", "", 0)

    def record(self, nodeid: str, language: str) -> None:
        """Append one row for each kernel launched since the last call, given to the test `nodeid`.

        Each row carries the kernel's launches, device times, launch fields and instruction classes."""
        cupti.activity_flush_all(1)
        launches, self.pending = self.pending, []
        with (self.root / "kernels.jsonl").open("a") as rows:
            for kernel, runs in self._by_kernel(launches):
                if kernel not in self.disassembled:
                    self.disassembled[kernel] = self._anatomy(kernel)
                row = {
                    "nodeid": nodeid, "language": language, "kernel": kernel[0], "launches": len(runs),
                    "min_ns": min(int(run["ns"]) for run in runs),
                    "median_ns": statistics.median(int(run["ns"]) for run in runs),
                    **{key: runs[0][key] for key in LAUNCH_FIELDS}, **self.disassembled[kernel],
                }  # fmt: skip
                rows.write(json.dumps(row) + "\n")


def pytest_configure(config: pytest.Config) -> None:
    root = Path(os.environ.get("ANATOMY_DIR", "anatomy"))
    config.stash[ANATOMY] = Anatomy(root, os.environ.get("CUOBJDUMP") or shutil.which("cuobjdump"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    anatomy = item.config.stash[ANATOMY]
    anatomy.record("<between tests>", "")
    result = yield
    cell = getattr(getattr(item, "callspec", None), "params", {}).get("cell")
    anatomy.record(item.nodeid, str(getattr(cell, "language", "")))
    return result
