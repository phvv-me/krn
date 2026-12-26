"""Check grouped SDPA backends against the S5 oracle before timing them."""

import argparse
import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum, auto
from importlib import import_module
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kbench.common import Common
from kbench.data import Data, input_sets
from kbench.tensors import hold, to_numpy
from packed_rows import check_output
from torch.nn.attention import SDPBackend, sdpa_kernel

FOLDER = Path(__file__).resolve().parent
EXAMPLES = Common.load(FOLDER).problems
LAYOUTS = Common.load(FOLDER).structures
BACKENDS = (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH)


class Standalone(Enum):
    FLASH_ATTN4 = auto()


def verdict(data, output):
    """Keep the usual oracle and count individual values outside its tolerance."""
    if data.expected is None:
        raise ValueError("Missing S5 reference")
    sample = output[data.rows].astype(np.float64)
    close = np.isclose(sample, data.expected, rtol=data.tolerance.rtol, atol=data.tolerance.atol)
    counts = dict(checked=close.size, failed=int(np.count_nonzero(~close)))
    try:
        check_output(data, output)
    except (AssertionError, ValueError) as error:
        return dict(status="incorrect", reason=str(error), **counts)
    if not data.checked:
        raise ValueError("Unchecked S5 result")
    return dict(status="correct", error=data.last_error, **counts)


@dataclass(frozen=True)
class Probe:
    pack: Callable
    attend: Callable
    grouped: Callable
    align: bool = False

    def compute(self, inputs, plan, backend):
        """Keep the original dot-product scale when padding for native SDPA."""
        q, k, v = inputs
        if backend is Standalone.FLASH_ATTN4:
            from ._flash_attn4 import attend

            return to_numpy(attend(q, k, v, plan, import_module("flash_attn.cute").flash_attn_func))
        with sdpa_kernel(backend):
            if backend == SDPBackend.EFFICIENT_ATTENTION:
                return to_numpy(self.attend(q, k, v, plan))
            width = q.shape[-1]
            if self.align and (padding := -width % 8):
                q, k, v = (F.pad(x, (0, padding)) for x in inputs)
            output = self.grouped(q, k, v, plan, width**-0.5)
            return to_numpy(output[:, :width])

    def trial(self, data, plan, inputs, backend):
        try:
            result = self.compute(inputs, plan, backend)
        except RuntimeError as error:
            return dict(status="error", reason=str(error))
        return verdict(data, result)

    def check(self, data, seed, backends=BACKENDS):
        support, *arrays = data.inputs
        inputs = [hold(x, "cuda") for x in arrays]
        plan = self.pack(data, support)
        for backend in backends:
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter("always")
                result = self.trial(data, plan, inputs, backend)
            standalone = backend is Standalone.FLASH_ATTN4
            alignment = 8 if self.align or standalone else 1
            if backend == SDPBackend.EFFICIENT_ATTENTION:
                alignment = 4
            yield dict(
                padding=-arrays[0].shape[-1] % alignment,
                warnings=[str(note.message) for note in notices],
                seed=seed,
                index=data.index,
                dtype=support.dtype.name,
                size=data.size_class,
                structure=data.structure,
                storage_bytes=data.storage_bytes,
                metadata_bytes=data.metadata_bytes,
                height=plan[1],
                lengths=plan[2],
                backend=backend.name,
                version=version("flash-attn-4") if standalone else torch.__version__,
                input_sha256=data.checked_input_hash(),
                atol=data.tolerance.atol,
                rtol=data.tolerance.rtol,
                **result,
            )

    def records(self, args):
        memory = torch.cuda.get_device_properties(0).total_memory
        backends = tuple(b for b in (*BACKENDS, *Standalone) if b.name in args.backend)
        for example, seed, size, dtype in product(args.problem, args.seed, args.size, ("float16", "bfloat16")):
            common = replace(Common.load(FOLDER, example), seed=seed)
            if "FLASH_ATTN4" in args.backend:
                if "window" in example or common.at(size)["n"] > 128:
                    raise ValueError("Choose unmodified attention with head widths up to 128 for FlashAttention 4")
                if common.check:
                    common = replace(common, check=replace(common.check, max_whole_ops=None))
            count = input_sets(common, common.at(size), memory)
            for index in range(count):
                data = Data(common, size, dtype, index)
                for mode in args.layout:
                    data.structure = mode
                    for row in self.check(data, seed, backends):
                        yield dict(example=example, input_sets=count, **row)

    def run(self):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--seed", type=int, nargs="+", default=[141221, 141223])
        parser.add_argument("--size", nargs="+", default=["set:n=10"])
        parser.add_argument("--problem", choices=EXAMPLES, nargs="+", default=EXAMPLES)
        parser.add_argument("--layout", choices=LAYOUTS, nargs="+", default=LAYOUTS)
        names = tuple(b.name for b in BACKENDS)
        parser.add_argument("--backend", choices=(*names, "FLASH_ATTN4"), nargs="+", default=names)
        parser.add_argument("--align", action="store_true", help="Zero-pad native SDPA head widths to multiples of 8")
        parser.add_argument("output", type=Path)
        args = parser.parse_args()
        device = torch.cuda.get_device_name(0)
        with args.output.open("x", buffering=1) as output:
            for row in replace(self, align=args.align).records(args):
                output.write(json.dumps(dict(device=device, torch=torch.__version__, **row)) + "\n")
