"""Where the warps of a kernel wait, from Nsight Compute's source page: the instructions with the most stall samples, each with its
stall reasons, and the samples by opcode: python stall_lines.py <sass.csv> [lines]"""

import csv
import sys
from collections import Counter

rows = list(csv.reader(open(sys.argv[1])))
header = next(row for row in rows if row and row[0] == "Address")
column = {name: i for i, name in enumerate(header)}
reasons = [name for name in header if name.startswith("stall_")]
shown = int(sys.argv[2]) if len(sys.argv) > 2 else 25
lines, by_opcode, by_reason = [], Counter(), Counter()
total = 0.0
for row in rows[rows.index(header) + 1 :]:
    if len(row) < len(header):
        continue
    samples = float(row[column["Warp Stall Sampling (All Samples)"]] or 0)
    if not samples:
        continue
    text = row[column["Source"]].strip()
    opcode = (text.split(None, 1)[1] if text.startswith("@") else text).split()[0].split(".")[0]
    total += samples
    by_opcode[opcode] += samples
    detail = {name[len("stall_") :]: float(row[column[name]] or 0) for name in reasons}
    for name, value in detail.items():
        by_reason[name] += value
    lines.append((samples, text, detail))
print(f"{sys.argv[1].split('/')[-1]}: {total:,.0f} stall samples")
print("by reason:", {k: f"{100 * v / total:.1f}%" for k, v in by_reason.most_common(8)})
print("by opcode:", {k: f"{100 * v / total:.1f}%" for k, v in by_opcode.most_common(10)})
for samples, text, detail in sorted(lines, key=lambda row: -row[0])[:shown]:
    top = ", ".join(f"{k} {100 * v / samples:.0f}%" for k, v in sorted(detail.items(), key=lambda kv: -kv[1])[:3] if v)
    print(f"{100 * samples / total:5.1f}%  {text[:70]:70s}  {top}")
