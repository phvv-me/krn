## [ ] String manipulation {#string-helpers}
Gate: Python-like code-point semantics; encoded operations remain explicit.

### [ ] Search strings {#text-search}
Depends: #text-indexing
Refs: 312

Implement find, rfind, index, rindex, count, startswith and endswith over code-point positions, preserving Python start/end and empty-pattern semantics with independent reference cases.

### [ ] Split strings {#text-split}
Depends: #text-offsets #text-indexing
Refs: 312

Implement split, rsplit and splitlines with distinct explicit-separator and whitespace rules, preserving maxsplit, empty fields and line-boundary behavior.

### [ ] Join strings {#text-join}
Depends: #text-offsets
Refs: 312

Implement separator joins over valid string collections with checked output sizing, stable order and explicit null rejection unless a separate null policy is requested.

### [ ] Replace strings {#text-replace}
Depends: #text-search
Refs: 312

Implement replace with Python count and empty-pattern semantics using checked output sizing and a fresh result without mutating the input.

### [ ] Trim strings {#text-trim}
Depends: #text-indexing
Refs: 312

Implement strip, lstrip, rstrip, removeprefix and removesuffix while preserving the difference between a character set and an exact substring.
