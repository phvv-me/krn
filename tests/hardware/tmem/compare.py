"""Design A against design B on attention, timed in interleaved rounds (the Thor's clock drifts between runs), with
each compiled kernel's registers, spills and tcgen05 forms; `python compare.py`."""

import statistics
from collections.abc import Mapping
from functools import partial

import implicit
import placed
import torch
from census import census, log, seconds

ROUNDS = 7


def contenders(tensors: tuple[torch.Tensor, ...]) -> dict[str, partial]:
    """Bind each attention to `tensors` (q, k, v, out) of shape (heads, seq, head) and dtype float16."""
    runs = {}
    for block_n in (64, 128):
        for specialize in (False, True):
            runs[f"A bn{block_n} ws={specialize}"] = implicit.attention_launch(tensors, block_n, specialize=specialize)
        for variant in placed.VARIANTS:
            runs[f"B bn{block_n} {variant}"] = placed.attention_launch(tensors, block_n, variant)
    return runs


def check(head: int, runs: Mapping[str, partial], out: torch.Tensor, want: torch.Tensor) -> None:
    """Run each attention once and log whether `out` matches `want`.

    Both have shape (1, heads, seq, head) and dtype float16.
    """
    for name, run in runs.items():
        compiled = run()
        correct = torch.allclose(out, want, atol=2e-2, rtol=2e-2)
        forms = census(compiled.asm["ptx"])
        log.info(
            "d%d %s correct=%s regs=%s spills=%s tcgen05 %s",
            head,
            name,
            correct,
            compiled.n_regs,
            compiled.n_spills,
            forms,
        )


def timed(head: int, runs: Mapping[str, partial]) -> None:
    times = {name: [] for name in runs}
    for _ in range(ROUNDS):
        for name, run in runs.items():
            times[name].append(seconds(run))
    flops = 4 * 16 * 4096 * 4096 * head
    for name, samples in times.items():
        middle = statistics.median(samples)
        log.info(
            "d%d %-20s median %.1f us %.1f TFLOP/s (range %.1f to %.1f us)",
            head,
            name,
            middle * 1e6,
            flops / middle / 1e12,
            min(samples) * 1e6,
            max(samples) * 1e6,
        )


def main() -> None:
    for head in (64, 128):
        q, k, v = (torch.randn(1, 16, 4096, head, device="cuda", dtype=torch.float16) for _ in range(3))
        out = torch.empty_like(q)
        runs = contenders((q[0], k[0], v[0], out[0]))
        check(head, runs, out, torch.nn.functional.scaled_dot_product_attention(q, k, v))
        runs["vendor"] = partial(torch.nn.functional.scaled_dot_product_attention, q, k, v)
        timed(head, runs)


if __name__ == "__main__":
    main()
