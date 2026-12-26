"""gputime.py: the GPU time of one call, us, from its own records repeated through two long command buffers"""
try:
    from krn._internals.apple.encoder import encoder
except ImportError:
    encoder = None

LONG = 14e-3
OWNERS = []


def records(device, call):
    """What the launches of one call are encoded from."""
    batch, seen, OWNERS[:] = device.commands, [], []
    append = batch.append

    def spy(record, owner=None):
        seen.append(record)
        OWNERS.append(owner)
        append(record, owner)

    batch.append = spy
    try:
        call()
    finally:
        del batch.append
    return seen


def gpu_us(device, call, windows=3):
    """The first buffer brings the clock up, the second is timed; the least of `windows` such pairs."""
    for _ in range(4):
        call()
    device.sync()
    found = records(device, call)
    device.sync()

    def run(count):
        command = device.queue.commandBuffer()
        opened = command.computeCommandEncoder()
        encoder()(opened, found * count)
        opened.endEncoding()
        command.commit()
        return command

    def took(command, count):
        command.waitUntilCompleted()
        return (command.GPUEndTime() - command.GPUStartTime()) / count

    each = took(run(100), 100)
    count = min(max(100, int(LONG / each)), 30000)
    best = 1e9
    for _ in range(windows):
        run(count)
        best = min(best, took(run(count), count))
    return best * 1e6


def wall_us(device, call, windows=3):
    """us a call of a pipelined series takes, the least of `windows` series of about 60 ms, for a call Metal encodes itself"""
    from time import perf_counter

    for _ in range(4):
        call()
    device.sync()

    def series(count):
        start = perf_counter()
        for _ in range(count):
            call()
        device.sync()
        return (perf_counter() - start) / count

    count = min(max(8, int(60e-3 / series(8))), 4000)
    return min(series(count) for _ in range(windows)) * 1e6
