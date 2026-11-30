"""The dynamic instruction mix of a kernel from Nsight Compute's source page: executed warp instructions by opcode,
the share of each, and the shared-memory wavefronts above the ideal count."""

import csv
import sys
from collections import Counter

rows = list(csv.reader(open(sys.argv[1])))
header = next(row for row in rows if row and row[0] == "Address")
column = {name: i for i, name in enumerate(header)}
executed, excess, ideal, requests = Counter(), Counter(), Counter(), Counter()
total = 0
for row in rows[rows.index(header) + 1 :]:
    if len(row) < len(header):
        continue
    text = row[column["Source"]].strip()
    if text.startswith("@"):
        text = text.split(None, 1)[1]
    opcode = text.split()[0].split(".")[0] if text else "?"
    count = float(row[column["Instructions Executed"]] or 0)
    executed[opcode] += count
    total += count
    for name, bucket in (("L1 Wavefronts Shared Excessive", excess), ("L1 Wavefronts Shared Ideal", ideal)):
        value = row[column[name]]
        if value:
            bucket[opcode] += float(value)
print(f"{sys.argv[1].split('/')[-1]}: {total / 1e6:,.1f} M warp instructions executed")
mma = sum(v for k, v in executed.items() if k.endswith("MMA"))
for opcode, count in executed.most_common(14):
    extra = ""
    if excess[opcode] or ideal[opcode]:
        extra = f"  shared wavefronts ideal {ideal[opcode] / 1e6:6.2f} M, excess {excess[opcode] / 1e6:6.2f} M"
    print(f"   {opcode:10s} {count / 1e6:8.2f} M {100 * count / total:5.1f}%  per matrix instruction {count / mma:5.2f}{extra}")
