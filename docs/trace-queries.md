# Querying traces and debug results

December 19, 2026. A proposal, in answer to the owner's question: how could the tracing and debugging tools be
organized so that asking them a question reads naturally, as SQLAlchemy and other Python libraries do. Nothing here
is built. The counts and the spike below were measured.

## What a query looks like today

```python
replays = run.select(krn.Watch(kind="replay", name="scaled")).events
slow = run.select(krn.Watch.slower_than(2_000, stage="launch")).events
picked = run.decision("la.syrk", kind="selection")
```

Counted over `src`, `tests`, `examples` and the docs:

| Form | Uses |
| --- | --- |
| `.select(...)` | 225 |
| `Watch(field=value, ...)`, equality on one to three fields, `kind=` in most | 132 |
| A named constructor: `Watch.caller`, `within`, `under`, `compiler`, `slower_than`, `constraint`, `parameter` | 84 |
| A lambda or `predicate=` where `Watch` has no field for the question | 25 |
| A list comprehension over `.events` | 31 |
| `Trace` verbs that each answer one question: `decision`, `decisions`, `executions`, `invocations`, `calls`, `children`, `for_invocation`, `for_schedule` | 8 verbs |

Four things make it a set of functions and not a system:

1. **One event class for eleven kinds.** `TraceEvent` has 20 fields, most of them `None` for a given kind, and the
   kind is a string. Nothing tells a reader or a checker that `branch` is set only on a `branch` event.
2. **`Watch` grows a field or a constructor a question.** It has 14 fields and seven constructors, and still 25
   call sites fall back to a lambda. A condition other than equality needs a new constructor.
3. **A verb a question on `Trace`.** Ordering, grouping and "exactly one" are written again in each verb, or by
   hand at the call site.
4. **Each tool has its own verbs.** `SourceMap` has `count`, `ranked` and `diff`. `Explanation`, `Inspection`, the
   profile's spans, the compiler's steps and the Nsight counters each answer in another shape.

## What other libraries do

- **SQLAlchemy 2.0.** A mapped class has typed attributes that are values on an instance and column expressions on
  the class (`Mapped[T]`, a descriptor). `select(User).where(User.age > 30).order_by(User.name)` is a value that
  prints as its SQL. Related rows are attributes (`user.addresses`), not lookups by id.
- **Polars and PyArrow.** Expressions over named columns, lazy, with `filter`, `group_by` and `agg`.
- **Django.** Equality as keywords (`filter(kind="replay")`), which is what `Watch(kind=...)` already is.
- **Python itself.** A comprehension over typed objects is a query that every checker already understands.
- **DuckDB**, the engine this workspace already uses. It reads any object that exports an Arrow stream, so a trace
  can be asked in SQL with no API of ours in between.

## A spike of the descriptor form

A 67-line file made a field a value on a row and an expression on the row's class, as `Mapped[T]` is:

```python
slow = (Replay.name == "scaled") & (Replay.host_ns > 1000)
assert repr(slow) == "(Replay.name == 'scaled') & (Replay.host_ns > 1000)"
```

It runs. pyrefly reports no error. ty reports one: `__eq__` returning a condition is an invalid override of
`object.__eq__`. SQLAlchemy and Polars carry an ignore on that line, and krn allows none. `>`, `<` and the other
ordering operators have no such limit, and ty catches `Replay.host_ns > "a"`, which pyrefly does not. So equality
needs another spelling than `==` (a keyword, or a method), and ordering can be an operator.

## Proposal

**1. One class a kind.** `Launch`, `Replay`, `Selection`, `Candidate`, `Dispatch`, `Plan`, `Capture`,
`Specialization`, `Verification`, `Branch`, each a `@value` subclass of `Event` with its own fields and no
optional ones that another kind owns. The kind is the class. `run[Replay]` returns `Rows[Replay]`.

**2. Plain Python is the first query language.** With rows typed by kind, the common questions need no API:

```python
replays = [event for event in run[Replay] if event.name == "scaled"]
slowest = max(run[Launch], key=lambda launch: launch.host_ns)
```

**3. `Rows[E]`, one result type** for what a comprehension does badly, the same on every tool:

```python
run[Replay].where(name="scaled", level="pinned")        # equality, as Watch is today
run[Launch].where(Launch.host_ns > 2_000)               # a condition as a value: it prints, combines and is kept
run[Selection].one(operation="la.syrk")                 # exactly one, or an error that prints the query
run[Launch].order_by(Launch.host_ns).last()
run[Launch].group_by(Launch.name).sum(Launch.host_ns)
before[Selection].diff(after[Selection], on=Selection.operation)
```

A condition is a value, so the same object serves `where`, `krn.trace(break_when=...)`, a breakpoint and a failing
assertion's message. This is the specification pattern, and it replaces `Watch` and its constructors.

**4. Related rows are attributes.** `launch.invocation`, `invocation.launches`, `selection.candidates`,
`event.callers`. They replace `for_invocation`, `for_schedule`, `calls` and `children`.

**5. Every tool returns `Rows`.** `explain()`, `SourceMap`, the compiler's steps, the profile's spans and the
Nsight counters each return rows of their own class. A user learns `where`, `one`, `order_by`, `group_by` and
`diff` once.

**6. SQL for the questions that are SQL.** `Rows` exports an Arrow stream (the open protocol), so
`duckdb.sql("select kind, name, sum(host_ns) from events group by all")` reads it directly. Arrow stays an
optional import, as torch is.

## Order and cost

1. Split `TraceEvent` by kind and add `run[Kind]`. `Watch(kind=...)` keeps working over the new classes while the
   call sites move. This is the step that pays first: 132 `Watch` calls and 31 comprehensions get typed rows.
2. `Rows` with `where`, `one`, `order_by`, `group_by`, `diff`. Then move the 84 named constructors and the eight
   `Trace` verbs onto it and delete `Watch`.
3. The other tools return `Rows`.
4. The Arrow export.

Open choices for the owner: the spelling of equality (`where(name="scaled")` is the proposal, since 132 of today's
queries are equality), and whether conditions as values are worth a descriptor on every event field or a plain
lambda is enough for the 25 cases that need more than equality.
