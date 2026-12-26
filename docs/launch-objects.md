# The objects behind a launch

December 19, 2026. This page answers one question from the owner: which abstractions keep the launch path, and what
is built next on it, from growing into functions that call each other. It states what was measured, what is built,
and what is proposed. Nothing proposed is built.

## What the code showed

A call of a kernel is kept at five levels so the next call skips work. Each level read a call's arguments with its
own `isinstance` ladder and kept them in its own tuple shape.

| Level | Class | Where | Reads arguments in |
| --- | --- | --- | --- |
| The pinned launch | `Hot` | `runtime/launcher.py` | `Hot.__init__`, `_match`, `_near` |
| The kernel's last launchers | `Recent` | `frontend/kernel.py` | `held_of`, `_matched`, `_is_held`, `_comparable` |
| The launcher's encoded launches | `Repeat` | `_internals/launch/repeat.py` | `_kept`, `_is_same`, `matches_kept` |
| Encoded launches by layout | `Launcher._shaped` | the same two files | `layout_key` |
| A library call's record | `Recording`, `HeldCall` | `ops/held.py` | `_read_values`, `_read_told` |

Before this change the four files held 114 `isinstance` calls and 56 module functions beside 33 classes. The ladders
had drifted apart, and two defects came from that alone:

- An operand left as `None` had to be added in four places before a launch with one was replayed. The first three
  were not enough: seven scaled SYRK tests failed on the RTX 5080 until the fourth was found.
- A call with a krn scalar (`T.f32(2.0)`) or a NumPy scalar was never replayed, where a call with a float was. The
  launcher kept such a launch encoded and the kernel did not hold it. Measured on the M4 Pro, both places: 0 of 7
  calls replayed, 7 of 7 with a float.

## What is built

`Hold` (`krn/enums.py`) is the one reading of an argument: `TENSOR`, `STRUCT`, `BOUND`, `VALUE` or `HOST`,
from `hold_of(value)` (`frontend/kernel.py`). `Recent.held_of`, `layout_key` and the launcher's test of a launch it may keep encoded read
it, and the launcher's own ladder (`_read_the_same`) is gone. A kind of argument is now added in one place. With it
a scalar of any spelling is replayed, 7 of 7.

`Hot` keeps its hand-written loops. They were measured (0.63 us down to 0.2 for five values) and are not touched
without the same measurement.

## What is proposed, in the order to build it

Each step replaces free functions by one object, and each is timed before it stays: the host time of a replayed call
on the RTX 5080 alone (2,513 ns today), before and after. A step that adds time is not kept.

1. **`Held`, a class for one held argument.** Today it is a tuple alias of four shapes, read by `_is_held`,
   `_matched`, `_is_same`, `matches_kept` and `_comparable`. As a small class with one subclass a role
   (`HeldTensor`, `HeldStruct`, `Binding`, `HeldValue`), made by `Held.of(value)`, each knows `holds(value)`,
   `matched(value)` and its `layout`. Replace conditional with polymorphism. `Recent` and `Repeat` then hold the
   same objects, and the two rules for comparing a number (by text in one, by bits in the other) become one.
2. **`Operands`, a call's arguments as held.** One value type built once a call: `match(values)`, `layout`,
   `sharing`, `operands(values)`. `Recent`, `Repeat`, `Hot` and `Recording` each keep one, in place of four
   partitions of the same values into tensors, structs, bindings and others.
3. **One chain of holders.** A call asks the pinned launches, then the kernel's recent launchers, then the
   launcher's encoded launches, then the layouts, then compiles. That order is spread over `Kernel.__call__`,
   `Placed.run`, `Launcher.__call__`, `Launcher.submit` and `Launcher.replay_of`. As a chain of responsibility,
   each level is a `Holder` with `take(call)`, and the level that took a call is a fact that `krn.trace()` and
   `explain()` report from one place. This is the part of "every scheduling decision exposed through reflection"
   that the launch path still owes: the `replay` event names two levels today (`pinned` and `encoded`) from two
   call sites, and does not tell a launch taken by layout from one taken by identity.

## The same rule for what comes next

- **Tensors from other libraries** (the torch plan in [kernel form](kernel-form.md#pytorch-tensors-as-arguments)).
  Not a `from_torch`, a `from_jax` and a `from_cupy`. One `Producer` contract with a subclass a protocol
  (`__dlpack__`, `__cuda_array_interface__`, a Metal buffer), each answering `admits(value)`, `view(value)`,
  `stream(value)` and `synchronize(value)`, found through a registry, and one new `Hold` beside `TENSOR`. A TorchAO
  tensor subclass is an adapter in the same registry that binds its fields to a krn `Format`. Adapter and registry.
- **Routes of one operation.** `General` with `@name.on(condition)` is already a strategy with a registry. A new
  route is a new body, never a branch at a call site.
- **Refusals.** A refusal is matched by its text today (`NamedRefusal.on(NoCandidate, phrase="lacks bf16 storage")`
  in the leaderboard). The error should carry its reason as a field, so a caller matches a value, not a sentence.
- **Rules of thumb for a change.** A classification written twice becomes an enum or a class with `of`. A tuple
  read in two modules becomes a value type. An `isinstance` ladder that picks behavior becomes subclasses. A module
  function used by one class becomes its method, which the rules gate already asks. New behavior enters through a
  registry.
