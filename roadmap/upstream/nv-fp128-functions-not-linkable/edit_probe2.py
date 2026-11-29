from pathlib import Path

path = Path("/tmp/krn/study/f128/probe.py")
text = path.read_text()
EDITS = [
    ("        out[i] = x[i] * x[i] + x[i] / 3.0\n", "        out[i] = x[i] * x[i] + x[i] / x[i]\n"),
    ("        out[i] = math.sqrt(x[i]) + math.sin(x[i])\n", "        out[i] = math.sqrt(x[i])\n"),
]
for old, new in EDITS:
    assert text.count(old) == 1
    text = text.replace(old, new)
text = text.replace(
    "for fn in (arithmetic, rooted):",
    '''@kernel
def summed(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + x[i]


for fn in (summed, arithmetic, rooted):''',
)
text = text.replace('        sys.stdout.write(f"fp128 text refused:', '        sys.stdout.write(f"{[l for l in text.splitlines() if \'fp128\' in l and (\'call\' in l or \'declare\' in l or \'fadd\' in l or \'fmul\' in l or \'fdiv\' in l)][:6]}\\n")\n        sys.stdout.write(f"fp128 text refused:')
path.write_text(text)
