"""Settings and devices: read what the machine is, change a settings group for one block, and pin a card for one block

`host.System.detect()` finds the machine, and `Settings` is an immutable snapshot of every group (run, precision,
compile, numerics, debug). `with configure(...) as settings:` applies a change for its block and restores the previous
snapshot after it. `run.device` pins the card that `krn.device()` returns, so a launch inside the block lands on that
card, and the default comes back when the block ends. When the session holds a second NVIDIA card, the pin names it
and the launch shows the choice. With one card the pin can only name the default, so the example then checks the pin
and its restore and makes no claim that another card was chosen.

Milestone: 0
Topics: settings, device pins, restore
Needs: 010_baseline_discover_targets_in_four_levels
"""

import logging
from dataclasses import FrozenInstanceError

import numpy as np

import krn
from krn import Run, Settings, configure, host, items, kernel
from krn import types as T

log = logging.getLogger("015_baseline_read_and_change_settings")


@kernel
def scale(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * 3


def main() -> None:
    settings = Settings()
    machine = host.System.detect()
    log.info(
        "[inspect] machine target %s; run.device %s, graphs %s",
        machine.target.arch,
        settings.run.device,
        settings.run.graphs,
    )
    try:
        settings.run.__setattr__("target", "x")
    except FrozenInstanceError:
        log.info("[inspect] a settings group is immutable: run.target = 'x' raises FrozenInstanceError")
    else:
        raise AssertionError("expected FrozenInstanceError for a write to a settings group")

    default = krn.device()
    cards = tuple(krn.devices())
    index = next((i for i, card in enumerate(cards) if card.token != default.token), 0)
    if len(cards) == 1:
        log.info("[inspect] one card: the pin can only name the default, so this checks the pin and its restore")
    with configure(run=Run(device=index)):
        pinned = krn.device()
        assert pinned.token == cards[index].token, pinned.token
        source = np.arange(300, dtype=np.float32)
        out = np.zeros_like(source)
        scale[pinned](source, out)
        np.testing.assert_array_equal(out, source * 3)
        log.info("[device %s] run.device pins %s; scale agrees with numpy", pinned.target.arch, pinned.token)
    assert krn.device().token == default.token, "the pin leaked out of its block"
    log.info("[inspect] the pin ends with its block: krn.device() is the default card again")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
