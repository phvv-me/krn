"""List a card's compute processes while other processes come and go."""

import logging
import subprocess
import sys
import time

from cuda.bindings import nvml

GUEST = "import time; from cuda.core import Device; Device(0).set_current(); time.sleep(0.2)"

LOG = logging.getLogger("repro")

logging.basicConfig(level=logging.INFO, format="%(message)s")
nvml.init_v2()
card = nvml.device_get_handle_by_index_v2(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
guests = [subprocess.Popen([sys.executable, "-c", GUEST]) for _ in range(4)]
calls = failed = 0
end = time.monotonic() + 40
while time.monotonic() < end:
    calls += 1
    try:
        nvml.device_get_compute_running_processes_v3(card)
    except nvml.InsufficientSizeError as error:
        failed += 1
        LOG.info("call %d: %s: %s", calls, type(error).__name__, error)
    for at, guest in enumerate(guests):
        if guest.poll() is not None:
            guests[at] = subprocess.Popen([sys.executable, "-c", GUEST])
LOG.info("%d calls, %d failed", calls, failed)
for guest in guests:
    guest.wait()
