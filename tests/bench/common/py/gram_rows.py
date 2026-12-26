"""Exact compressed products when each 64-column band holds one aligned interval per row."""


def bands(packed):
    """Return band-major rows and interval IDs without expanding zero regions."""
    _, columns, values, rows, count, _, side = packed
    width = count // rows
    if side == -1:
        values = values.reshape(width, rows).T
        columns = columns.reshape(width, rows).T
    elif side > 1:
        values = values.reshape(rows // side, -1, side, side).swapaxes(1, 2)
    unit = max(1, side)
    ids = columns.reshape(rows // unit, width // 16, 16 // unit)[:, :, 0].T
    return values.reshape(rows, width // 16, 16).swapaxes(0, 1), ids, unit


def merge(grams, ids, unit):
    """Disjoint intervals contribute exactly zero."""
    batches, rows, _ = grams.shape
    groups = rows // unit
    keep = ids[:, :, None] == ids[:, None, :]
    blocks = grams.reshape(batches, groups, unit, groups, unit)
    return (blocks * keep[:, :, None, :, None]).sum(axis=0).reshape(rows, rows)
