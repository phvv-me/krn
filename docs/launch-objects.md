# The objects behind a launch

A call of a kernel is kept at four levels, so that the next call skips work. A call asks them in this order, and the
first that takes it queues the launch.

| Level | Class | Where | Takes a call of |
| --- | --- | --- | --- |
| A library call's record | `HeldCall` | `ops/held.py` | the same operation over tensors of the same views |
| The pinned launch | `Hot` | `runtime/launcher.py` | the same views in the same context, by one driver call |
| The kernel's last launchers | `Recent` | `frontend/kernel.py` | the same views, by a prepared launch |
| The launcher's encoded launches | `Encoded` | `runtime/launcher.py` | the same layouts (`layout_key`), encoded again |

A call that none takes is captured, lowered and compiled once a specialization key (`Launcher.planned`).

`Hold` (`krn/enums.py`) is the one reading of an argument: `TENSOR`, `STRUCT`, `BOUND`, `VALUE` or `HOST`, from
`hold_of(value)` in `frontend/kernel.py`. Every level reads it, so a kind of argument is added in one place. A call
that passes a host array (`HOST`) is never kept, since its launch copies the array.

`Context` is what a kept launch asks of a later call besides its arguments: the launch stream, the device scope, the
settings and the generation of the operation tables.

`Hot` matches by hand-written loops. They were measured: 0.63 us down to 0.2 for five values on a Zen 2 host. Time a
change of them before it stays.

What the levels hold of an argument is still written three times (`Hot`, `Recent` and the records of `ops/held.py`).
One class for a held argument, with a subclass a role, would join them.
