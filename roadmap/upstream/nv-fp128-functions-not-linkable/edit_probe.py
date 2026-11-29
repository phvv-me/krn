from pathlib import Path

path = Path("/tmp/krn/study/f128/probe.py")
text = path.read_text()
old = '    wide = dataclasses.replace(lowered, text=text, key=f"{lowered.key}-fp128")\n'
assert text.count(old) == 1
path.write_text(text.replace(old, "    wide = dataclasses.replace(lowered, text=text)\n"))
