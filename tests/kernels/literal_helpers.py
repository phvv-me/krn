"""A plain helper of its own module, which a kernel calls with Python float literals beside a typed argument."""


def fused_plus(a, b, c):
    return a * b + c + 100.0
