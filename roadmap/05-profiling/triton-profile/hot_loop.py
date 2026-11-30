"""The instructions of a kernel's main loop that run once per step by Nsight Compute's counts, in address order, with the
counts of a step: python hot_loop.py <sass.csv> <steps_per_warp_total>"""

import csv
import sys

rows = list(csv.reader(open(sys.argv[1])))
header = next(row for row in rows if row and row[0] == "Address")
column = {name: i for i, name in enumerate(header)}
steps = float(sys.argv[2])
shown = 0
for row in rows[rows.index(header) + 1 :]:
    if len(row) < len(header):
        continue
    count = float(row[column["Instructions Executed"]] or 0)
    if count >= steps * 0.9:
        print(f"{count / steps:5.2f}  {row[column['Source']].strip()}")
        shown += 1
print(shown, "instructions at least once a step")
