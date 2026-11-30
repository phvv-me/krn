"""The opcode histogram of the main loop of a kernel's SASS: the instructions between a backward branch and its
target that hold the matrix instructions, counted by opcode, and the share of each kind."""

import re
import sys
from collections import Counter

LINE = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
TARGET = re.compile(r"`\(\.L_x_(\d+)\)|\(\.L_(\w+)\)|`\((\.L\w+)\)")


def instructions(path: str):
    found = []
    labels: dict[str, int] = {}
    pending = None
    for line in open(path):
        if match := re.match(r"^\.L_x_(\d+):|^(\.L_\w+):", line.strip()):
            pending = match.group(1) or match.group(2)
            continue
        if match := LINE.match(line):
            address = int(match.group(1), 16)
            if pending is not None:
                labels[pending] = address
                labels[f".L_x_{pending}"] = address
                pending = None
            found.append((address, match.group(3), match.group(4), match.group(2)))
    return found, labels


def main() -> None:
    found, labels = instructions(sys.argv[1])
    mma = [a for a, op, *_ in found if op.startswith(("HMMA", "QMMA", "IMMA"))]
    low, high = min(mma), max(mma)
    # the loop: the smallest backward branch interval that holds every matrix instruction of the first body
    best = None
    for address, op, operands, _ in found:
        if op.startswith("BRA") and (target := re.search(r"\.L_x_\d+|\.L_\w+", operands)):
            start = labels.get(target.group(0))
            if start is not None and start < address and start <= low + 0 and address >= low:
                if best is None or address - start < best[1] - best[0]:
                    best = (start, address)
    start, end = best if best else (low, high)
    body = [(op, p) for a, op, o, p in found if start <= a <= end]
    ops = Counter(op.split(".")[0] for op, _ in body)
    total = len(body)
    print(f"{sys.argv[1].split('/')[-1]}: {len(found)} instructions, loop 0x{start:x}..0x{end:x} = {total} instructions, "
          f"{sum(v for k, v in ops.items() if k.endswith('MMA'))} matrix")
    for op, count in ops.most_common(16):
        print(f"   {op:10s} {count:5d}  {100 * count / total:5.1f}%")
    predicated = sum(1 for _, p in body if p)
    print(f"   predicated {predicated} ({100 * predicated / total:.1f}%)")


main()
