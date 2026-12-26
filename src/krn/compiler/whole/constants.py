NARROW = 32
ONE = "1"
REFUSED_VIEW = (
    "a view of a whole array keeps an axis (`:`), takes one place of it or keeps a window `lower:upper:step` spelled "
    "in integer literals, not `{}`: write the loop with `items` and store each element"
)
SAME = frozenset({"abs", "clip", "max", "min", "neg", "where"})
SCANS = frozenset({"cumprod", "cumsum"})
