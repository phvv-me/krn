"""Nsight Compute's counters of every launch `counters_child.py` makes, one line a launch: the kernel, its device time,
the warp instructions it executed, its registers a thread, its achieved occupancy and its three largest stalls."""

import logging
import sys
from pathlib import Path

from krn.profile.providers.nv.nsight import counters

logging.basicConfig(level=logging.INFO, format="%(message)s")
for launch in counters(sys.executable, str(Path(__file__).with_name("counters_child.py"))):
    stalls = ", ".join(f"{reason} {ratio:.2f}" for reason, ratio in list(launch.stalls.items())[:3])
    logging.info(
        "%s\t%.0f ns\t%.0f warp instructions\t%.0f registers\t%.1f%% occupancy\t%s",
        launch.kernel,
        launch.nanoseconds,
        launch.instructions,
        launch.registers,
        launch.occupancy,
        stalls,
    )
