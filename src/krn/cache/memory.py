import gc

from ..runtime.api import device_session
from ..runtime.held import clear_held


def clear() -> None:
    """Give back the memory krn keeps on every device for later calls, as `torch.cuda.empty_cache` does.

    It waits for the queued work, then empties every library cache, workspace, compiled graph and device table and the
    idle buffers of each device's pools. A device then holds the memory of live tensors alone, as its `resident_bytes`
    reads; anything more is leaked, which `tests/integration/test_retention.py` checks. The compiled kernels on disk
    stay: `usage()` lists every cache and its tier."""
    usable = device_session().devices
    for device in usable:
        device.sync()
    gc.collect()
    clear_held()
    for device in usable:
        device.release_idle()
