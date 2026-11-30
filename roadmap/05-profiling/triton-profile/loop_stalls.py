"""The main loop of a kernel in program order with each instruction's share of the stall samples and its top stall reason: python loop_stalls.py <sass.csv> <warp steps>"""

import csv
import sys

rows = list(csv.reader(open(sys.argv[1])))
header = next(row for row in rows if row and row[0] == "Address")
column = {name: i for i, name in enumerate(header)}
steps = float(sys.argv[2])
reasons = [name for name in header if name.startswith("stall_") and "(Not Issued)" not in name]
total = sum(float(r[column["Warp Stall Sampling (All Samples)"]] or 0) for r in rows[rows.index(header) + 1 :] if len(r) >= len(header))
for row in rows[rows.index(header) + 1 :]:
    if len(row) < len(header):
        continue
    count = float(row[column["Instructions Executed"]] or 0)
    if count < steps * 0.9:
        continue
    samples = float(row[column["Warp Stall Sampling (All Samples)"]] or 0)
    top = max(reasons, key=lambda name: float(row[column[name]] or 0))
    why = f"{top[6:]} {100 * float(row[column[top]] or 0) / samples:.0f}%" if samples else ""
    print(f"{100 * samples / total:5.1f}%  {row[column['Source']].strip()[:78]:78s} {why}")
