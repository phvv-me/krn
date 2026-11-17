"""Resolve the precision ladder per target: the narrowest rung a target stores natively, and the route it takes

The ladder is a named list of rungs for one role, here the weights of a layer. Resolving it asks the target which rung
it stores natively, and whether it multiplies in that rung or converts first. The example resolves the ladder on the
machine's own target and stores a vector of weights in that rung on the device, checked bit for bit against NumPy. It
then resolves the ladder on an Apple target, on a Blackwell target under a memory-bound policy, and on a target with
the graphs setting turned off, pins the weights to fp16, and shows a pin outside the ladder refused by name. Only the
machine's own rung launches; the other targets are resolved, not run.

Milestone: 6
Topics: precision ladder, targets, policies, pins, stored weights
Needs: 015_baseline_read_and_change_settings
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Precision, Run, Settings, Vector, config, configure, host, items, kernel, quantization, targets
from krn import types as T

log = logging.getLogger("630_dense_resolve_the_precision_ladder")
LADDER = host.Ladder("weights", (quantization.Plain16(), quantization.PlainBF16(), quantization.Plain32()))
RUNGS = {"fp16": np.float16, "bf16": ml_dtypes.bfloat16, "fp32": np.float32}


@kernel
def store[A: T.fp](x: Vector[T.f32], out: Vector[A]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(out.dtype)


def show(settings: Settings) -> host.Resolution:
    """Resolve the ladder on the target `settings` names, or on the machine's own target when it names none."""
    target = targets.Target.of(settings.run.target) if settings.run.target else host.System.detect().target
    resolution = LADDER.resolve(target, settings)
    log.info("[inspect] target %s, ladder %s", target.arch, resolution)
    log.info(
        "[inspect] policy %s, graphs %s, device pin %s",
        settings.precision.policy,
        settings.run.graphs,
        settings.run.device,
    )
    return resolution


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    default = show(Settings())
    assert default.storage.name in RUNGS, default
    dtype = RUNGS[default.storage.name]
    x = np.linspace(-3.0, 3.0, 1001, dtype=np.float32)
    stored = np.zeros(x.size, dtype)
    store(x, stored)
    np.testing.assert_array_equal(stored.astype(np.float32), x.astype(dtype).astype(np.float32))
    log.info("%s stores %d weights in %s, the narrowest rung this target keeps", level, x.size, default.storage.name)

    with configure(run=Run(target="apple_m4")) as settings:
        apple = show(settings)
    assert (apple.storage.name, apple.route) == ("fp16", host.Route.NATIVE), apple

    before = config.run.target
    with configure(run=Run(target="sm_100a"), precision=Precision(policy=host.Policy.MEMORY_BOUND)) as settings:
        assert config.run.target == "sm_100a"
        blackwell = show(settings)
    assert config.run.target == before, (config.run.target, before)
    assert (blackwell.storage.name, blackwell.route) == ("fp16", host.Route.NATIVE), blackwell

    with configure(run=Run(target="gfx942", graphs=False), precision=Precision(pins={"weights": "fp16"})) as settings:
        pinned = show(settings)
    assert pinned.storage.name == "fp16" and "pinned to fp16" in pinned.reason, pinned

    try:
        with configure(precision=Precision(pins={"weights": "nvfp4"})) as settings:
            show(settings)
    except LookupError as error:
        assert "ladder 'weights' has no rung 'nvfp4'; rungs: ['fp16', 'bf16', 'fp32']" in str(error), str(error)
        log.info("[inspect] pin outside the ladder refused: %s", error)
    else:
        raise AssertionError("expected LookupError for a pin outside the ladder")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
