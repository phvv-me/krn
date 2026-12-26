"""keeper.py [device] [MB]: how little a CPU thread must read beside the GPU to hold the memory at full speed"""
import sys
import threading
import time

import numpy as np

import krn
from krn import Matrix, T, Vector, empty, items, kernel
from krn.facts.targets import CPU
from gputime import gpu_us


@kernel
def rows[E: T.fp](x: Matrix[E]) -> Vector[E]:
    out = empty(x.shape[0], dtype=x.dtype)
    for i in items(out):
        out[i] = x[i, :].sum()
    return out


device = [d for d in krn.devices() if not isinstance(d.target, CPU)][int(sys.argv[1]) if len(sys.argv) > 1 else 0]
size = int(sys.argv[2]) if len(sys.argv) > 2 else 400
cols = 10_000
x = krn.full((size * 1_000_000 // 4 // cols, cols), 0.5, dtype=T.f32, device=device)


def rate(turns=4):
    return " ".join(f"{size * 1e3 / gpu_us(device, lambda: rows(x), 1):.0f}" for _ in range(turns))


def beside(label, work):
    stop = threading.Event()
    busy = [0.0, time.perf_counter()]

    def go():
        while not stop.is_set():
            start = time.thread_time()
            work()
            busy[0] += time.thread_time() - start

    thread = threading.Thread(target=go)
    thread.start()
    time.sleep(0.4)
    got = rate()
    stop.set()
    thread.join()
    print(f"{label}: {got}  (CPU {100 * busy[0] / (time.perf_counter() - busy[1]):.0f}% of a core)", flush=True)
    time.sleep(0.6)


print("alone:", rate(), flush=True)
for megabytes in (0.03, 1, 8, 32, 256):
    block = np.ones(int(megabytes * 250_000), np.float32)
    beside(f"reads {megabytes} MB over and over", lambda: block.sum())
block = np.ones(64_000_000, np.float32)
view = np.ones(16_000_000, np.float32)
for pause in (0.0005, 0.002, 0.01, 0.05):
    piece = view[:1_000_000]
    spot = [0]

    def work():
        spot[0] = (spot[0] + 1) % 60
        block[spot[0] * 1_000_000 : (spot[0] + 1) * 1_000_000].sum()
        time.sleep(pause)

    beside(f"reads 4 MB, sleeps {pause * 1e3:g} ms", work)
beside("spins without memory", lambda: sum(range(20000)))
print("alone again:", rate(), flush=True)
