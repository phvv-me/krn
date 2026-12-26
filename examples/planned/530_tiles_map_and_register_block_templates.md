# Map blocks and register a template

`x.map_[2, 2](f)` applies a device function to each 2 by 2 block of a tile and writes the result over the block it read. `@block_op` registers a function of a block as a template of your own, so `x.range_[2, 2]()` reads as `x.max[2, 2]()` does.

:::caution[Planned reference]
This desired API is not runnable yet. Both forms ran until the first printer left in December, and the compiler's one form has no operation for them.
:::

```python
from krn import Matrix, block, block_op, kernel
from krn import types as T


@kernel
def center_blocks(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(8, 256)
    x[rows, cols].map_[2, 2](lambda b: b - b.mean(axis=1, keepdims=True).mean(axis=0, keepdims=True))


@block_op(kind="reduce")
def range_(b):
    high = b.max(axis=0, keepdims=True).max(axis=1, keepdims=True)
    return high - b.min(axis=0, keepdims=True).min(axis=1, keepdims=True)


@kernel
def ranges(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(2, 2)
    in_rows, in_cols = block.tile(4, 4)
    out[rows, cols] = x[in_rows, in_cols].range_[2, 2]()
```

## Expected result

- Input: the values 0 to 15 as a 4 by 4 matrix. Output of `center_blocks`: the top left block is [[-2.5, -1.5], [1.5, 2.5]].
- `ranges` equals `x.max[2, 2]() - x.min[2, 2]()` bit for bit, blocks that hold an infinity included.
- A name that a built-in template holds is refused at registration, and the error names both functions.
