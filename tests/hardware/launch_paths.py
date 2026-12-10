"""A pytest plugin that counts, test by test, the path each kernel launch took: `-p launch_paths` with this folder on
the path, and `LAUNCH_PATHS` naming the file the counts go to.

A call is taken by a hot launch (`Hot.take`), served again by a recent one (`Recent.again`), or built by its launcher.
Each line is a test, a kernel, a path and its calls. A hot launch that took a call names how it knew the call: by the
same objects (`Hot._same`), or by comparing each value, which costs microseconds a call. One that refused names why:
the call's shape, no match of its values, or the parts of its context that changed (`Hot.current`). The wrappers cost
time, so read the counts here and the times from a run without the plugin.
"""

import os
from collections import Counter
from collections.abc import Generator, Mapping
from pathlib import Path

import pytest

from krn.frontend.kernel import Keyword, Placed, Recent, Rest
from krn.runtime import launcher
from krn.runtime.api import HostArgument, Launch
from krn.runtime.launcher import Call, Hot, Launcher

COUNTS: Counter[tuple[str, str]] = Counter()
TAKE, AGAIN, WARM, BUILT = Hot.take, Recent.again, Placed._warm, Launcher.__call__


def refusal(hot: Hot, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]) -> str:
    """Why a hot launch refused a call, by the checks of `Hot.take` in their order."""
    values = (*args, *kwargs.values()) if kwargs else args
    if not hot._shaped(values, launch, kwargs):
        return "shape"
    if (match := hot._match(values)) is None:
        return "no match"
    stream, scope, settings = hot._context
    changed = {
        "stream": launcher.current_stream.get() is not stream,
        "device": launcher.current_device.get() is not scope,
        "settings": launcher.current_settings() is not settings,
        "recorder": launcher._recorder.get() is not None,
        "generation": launcher.current_generation() != hot._generation,
        "operations": launcher.operation.generation() != hot._operations,
    }
    return f"{match.name.lower()}, changed " + "+".join(name for name, is_changed in changed.items() if is_changed)


def take(hot: Hot, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]) -> bool:
    values = (*args, *kwargs.values()) if kwargs else args
    same = hot._shaped(values, launch, kwargs) and hot._same(values)
    why = None if (taken := TAKE(hot, args, launch, kwargs)) else refusal(hot, args, launch, kwargs)
    how = "the same objects" if same else "compared"
    COUNTS[hot._name, f"hot taken ({how})" if taken else f"hot refused ({why})"] += 1
    return taken


def again(recent: Recent, values: tuple[Keyword, ...], rest: Rest) -> bool:
    if served := AGAIN(recent, values, rest):
        COUNTS[recent.launcher.kernel.name, "recent again"] += 1
    return served


def warm[**P, R](placed: Placed[P, R], recent: Recent, call: Call) -> None:
    hots, cold = placed.hots, placed._cold
    WARM(placed, recent, call)
    made = "hot made" if placed.hots is not hots else "hot declined" if placed._cold is not cold else "hot not asked"
    COUNTS[placed.kernel.name, made] += 1


def built[**P](runner: Launcher[P], *args: P.args, **kwargs: P.kwargs) -> None:
    COUNTS[runner.kernel.name, "launcher called"] += 1
    return BUILT(runner, *args, **kwargs)


Hot.take, Recent.again, Placed._warm, Launcher.__call__ = take, again, warm, built


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None]:
    """Count over the whole of a test: kbench times a version after its check returned."""
    COUNTS.clear()
    try:
        return (yield)
    finally:
        with Path(os.environ["LAUNCH_PATHS"]).open("a") as out:
            out.writelines(
                f"{item.name}\t{kernel}\t{path}\t{calls}\n" for (kernel, path), calls in sorted(COUNTS.items())
            )
