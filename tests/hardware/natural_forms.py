"""The bodies a newcomer writes for common work, each as a kernel: how many krn takes, refuses and computes wrong.

A body is the Python that NumPy or torch would take, and its reference is NumPy's own answer."""

import logging
from collections.abc import Callable, Iterator, Mapping
from textwrap import indent

import numpy as np
from cyclopts import App

import krn
from krn.errors import CaptureError
from krn.facts.targets import CPU

type Array = np.ndarray

RNG = np.random.default_rng(0)
OPERANDS: Mapping[str, Array | float] = {
    "a": RNG.standard_normal((12, 20)).astype(np.float32),
    "b": RNG.standard_normal((20, 7)).astype(np.float32),
    "row": RNG.standard_normal(20).astype(np.float32),
    "x": RNG.standard_normal(37).astype(np.float32),
    "y": RNG.standard_normal(37).astype(np.float32),
    "number": 2.0,
}
EACH_ROW = "out = empty(a.shape[0], dtype=a.dtype)\nfor i in items(out):\n    out[i] = {}\nreturn out"
EACH_PAIR = "c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)\nfor i, j in items(c):\n    c[i, j] = {}\nreturn c"
EACH = "out = empty_like(x)\nfor i in items(x):\n    {}\nreturn out"
CENTS = 0.01


def softmax(a: Array) -> Array:
    """The softmax of each row."""
    weights = np.exp(a - a.max(-1, keepdims=True))
    return weights / weights.sum(-1, keepdims=True)


FORMS: Mapping[str, tuple[str, str, Callable[..., Array]]] = {
    "a product": ("a, b", "return a @ b", lambda a, b: a @ b),
    "a product as a sum": (
        "a, b",
        EACH_PAIR.format("sum(a[i, k] * b[k, j] for k in range(a.shape[1]))"),
        lambda a, b: a @ b,
    ),
    "a product by rows and columns": ("a, b", EACH_PAIR.format("a[i] @ b[:, j]"), lambda a, b: a @ b),
    "a product by einsum": ("a, b", "return einsum('ij,jk->ik', a, b)", lambda a, b: a @ b),
    "a matrix times a vector": ("a, row", "return a @ row", lambda a, row: a @ row),
    "an outer product": (
        "x, y",
        "c = empty((len(x), len(y)), dtype=x.dtype)\nfor i, j in items(c):\n    c[i, j] = x[i] * y[j]\nreturn c",
        np.outer,
    ),
    "the sum of a row": ("a", EACH_ROW.format("a[i].sum()"), lambda a: a.sum(1)),
    "the largest of a row": ("a", EACH_ROW.format("max(a[i, j] for j in range(a.shape[1]))"), lambda a: a.max(1)),
    "a sum over the values of a row": (
        "a",
        EACH_ROW.format("sum(value * value for value in a[i])"),
        lambda a: (a * a).sum(1),
    ),
    "a sum along an axis": ("a", "return a.sum(1)", lambda a: a.sum(1)),
    "a sum along the last axis": ("a", "return a.sum(axis=-1)", lambda a: a.sum(-1)),
    "a sum of everything": ("a", "return a.sum()", np.sum),
    "the place of the largest": ("a", "return a.argmax(1)", lambda a: a.argmax(1)),
    "a running sum": ("x", "return x.cumsum(0)", np.cumsum),
    "the distance to the mean": ("x", "return x - x.mean()", lambda x: x - x.mean()),
    "a softmax": (
        "a",
        "weights = (a - a.max(-1, keepdims=True)).exp()\nreturn weights / weights.sum(-1, keepdims=True)",
        softmax,
    ),
    "a sum with a row": ("a, row", "return a + row", np.add),
    "a scale and a shift": ("x, number", "return number * x + 1", lambda x, number: number * x + 1),
    "a root of a sum": ("x, y", "return (x * x + y * y).sqrt()", np.hypot),
    "a power": ("x", "return x ** 2", np.square),
    "a method": ("x", "return x.relu()", lambda x: x.clip(0)),
    "where": ("x", "return math.where(x > 0, x, 0.0)", lambda x: x.clip(0)),
    "min and max": ("x", "return min(max(x, 0.0), 1.0)", lambda x: x.clip(0, 1)),
    "a type": ("x", "return x.to(T.f16)", lambda x: x.astype(np.float16)),
    "a comprehension": ("x", "return [value * 2 for value in x]", lambda x: x * 2),
    "enumerate": (
        "x",
        "out = empty_like(x)\nfor i, value in enumerate(x):\n    out[i] = value * i\nreturn out",
        lambda x: x * np.arange(x.size),
    ),
    "a store of everything": ("x", "out = empty_like(x)\nout[:] = x * 2\nreturn out", lambda x: x * 2),
    "zeros_like": ("x", "out = zeros_like(x)\nfor i in items(x):\n    out[i] += x[i]\nreturn out", np.copy),
    "zeros of a shape": (
        "x",
        "out = zeros(x.shape, dtype=x.dtype)\nfor i in items(x):\n    out[i] = x[i]\nreturn out",
        np.copy,
    ),
    "in place by element": ("x", "for i in items(x):\n    x[i] *= 2\nreturn x", lambda x: x * 2),
    "in place": ("x", "x *= 2\nreturn x", lambda x: x * 2),
    "a branch": (
        "x",
        EACH.format("if x[i] > 0:\n        out[i] = x[i]\n    else:\n        out[i] = 0.0"),
        lambda x: x.clip(0),
    ),
    "neighbours": (
        "x",
        EACH.format("out[i] = x[max(i - 1, 0)] + x[min(i + 1, len(x) - 1)]"),
        lambda x: x[np.maximum(np.arange(x.size) - 1, 0)] + x[np.minimum(np.arange(x.size) + 1, x.size - 1)],
    ),
    "len": ("x", EACH.format("out[i] = x[len(x) - 1 - i]"), np.flip),
    "the last element": ("x", EACH.format("out[i] = x[i] - x[-1]"), lambda x: x - x[-1]),
    "a loop in a loop": (
        "a",
        "c = empty_like(a)\nfor i in items(len(a)):\n    for j in items(a.shape[1]):\n        c[i, j] = 1\nreturn c",
        np.ones_like,
    ),
    "a transpose": ("a", "return a.T", np.transpose),
    "a reverse": ("x", "return x[::-1]", np.flip),
    "a step": ("x", "return x[::2]", lambda x: x[::2]),
    "the first rows": ("a", "return a[:3]", lambda a: a[:3]),
    "a column": ("a", "return a[:, 2]", lambda a: a[:, 2]),
}

app = App(help=__doc__)
logger = logging.getLogger(__name__)


def outcomes(device: krn.Device) -> Iterator[tuple[str, str]]:
    """Each form's name and what krn made of it: `taken`, `wrong`, or the reason of its refusal."""
    for name, (operands, body, reference) in FORMS.items():
        values = [OPERANDS[each] for each in operands.split(", ")]
        source = f"from krn import *\nfrom krn import T\n\n@kernel\ndef form({operands}):\n{indent(body, '    ')}\n"
        given = [krn.tensor(each.copy(), device=device) if isinstance(each, np.ndarray) else each for each in values]
        try:
            answer = krn.debug.from_text(source, name.replace(" ", "_")).form(*given).numpy()
        except (CaptureError, ValueError) as refusal:
            yield name, str(refusal).splitlines()[0].partition("error: ")[2] or str(refusal)
        else:
            yield name, "taken" if np.allclose(answer, reference(*values), rtol=CENTS, atol=CENTS) else "wrong"


@app.default
def main(index: int = 0) -> None:
    """Log every form that a device's kernels refuse or compute wrong, and how many they take."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = [each for each in krn.devices() if not isinstance(each.target, CPU)][index]
    found = dict(outcomes(device))
    for name, outcome in found.items():
        if outcome != "taken":
            logger.info("%s: %s", name, outcome)
    logger.info("%s takes %d of %d", device.target.arch, list(found.values()).count("taken"), len(found))


if __name__ == "__main__":
    app()
