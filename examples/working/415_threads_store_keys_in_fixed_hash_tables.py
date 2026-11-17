"""Fixed integer hash tables on the card: a set and a map, batched, with counts and a refusal when full

`Set` and `Map` hold integer keys in a table whose capacity the caller fixes, so nothing grows during a launch. A
batch reports how many keys were inserted, found already present, or did not fit, and `check()` turns the last case
into a `CapacityError`. A repeated key in one batch counts as present after its first insert, and a repeated key in
one update takes its last value, as `dict.update` does. Lookups return device arrays, and the iteration order of
`keys()` and `items()` is unspecified, so the example compares them as sets. A table of capacity 1 is 2 slots, so of
three distinct keys one does not fit.

Milestone: 4
Topics: hash tables, batched updates, capacity errors, unordered snapshots
Needs: 410_threads_hash_keys_with_hashlib
"""

import logging

import numpy as np

import krn
from krn.collections import CapacityError, Inserted, Map, Set

log = logging.getLogger("415_threads_store_keys_in_fixed_hash_tables")


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    keys = krn.tensor(np.array([5, 9, 5, 2], np.uint32), device=device)
    table = Set(8)
    report = table.add(keys)
    assert report == Inserted(inserted=3, existing=1, failed=0), report
    assert len(table) == 3
    probe = table.contains(krn.tensor(np.array([9, 3], np.uint32), device=device))
    assert set(table.keys().numpy().tolist()) == {2, 5, 9}
    assert probe.numpy().tolist() == [True, False]
    members = sorted(table.keys().numpy().tolist())
    log.info("%s set holds %s; contains [9, 3] is %s", level, members, probe.numpy().tolist())

    mapping = Map(8)
    values = krn.tensor(np.array([50, 90, 51, 20], np.uint32), device=device)
    assert mapping.update(keys, values) == report
    found = mapping.get(krn.tensor(np.array([9, 3], np.uint32), device=device), 7)
    map_keys, map_values = mapping.items()
    assert found.numpy().tolist() == [90, 7], found.numpy()
    pairs = sorted(zip(map_keys.numpy().tolist(), map_values.numpy().tolist(), strict=True))
    assert pairs == [(2, 20), (5, 51), (9, 90)], pairs
    log.info("%s map: get [9, 3] with default 7 gives %s; key 5 keeps 51", level, found.numpy().tolist())

    rng = np.random.default_rng(0)
    batch = rng.integers(0, 200, 300, dtype=np.uint32)
    wide = Set(512)
    bulk = wide.add(krn.tensor(batch, device=device))
    unique = len(set(batch.tolist()))
    assert bulk == Inserted(inserted=unique, existing=300 - unique, failed=0), bulk
    assert set(wide.keys().numpy().tolist()) == set(batch.tolist())
    log.info("%s 300 keys in one batch: %d inserted, the other %d were repeats", level, unique, 300 - unique)

    small = Set(1)
    overflow = small.add(krn.tensor(np.array([5, 9, 2], np.uint32), device=device))
    assert overflow.failed == 1, overflow
    try:
        overflow.check()
    except CapacityError as error:
        assert "did not fit" in str(error), str(error)
        log.info("%s a table of capacity 1 is 2 slots: of three distinct keys one did not fit: %s", level, error)
    else:
        raise AssertionError("expected CapacityError")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
