import ast
import threading
from collections import Counter
from collections.abc import Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from types import FunctionType
from typing import TYPE_CHECKING

import numpy as np

from .._internals import operation
from .._internals.dataclass import value
from .._internals.launch.callables import operands
from .._internals.launch.staging import DEVICE_SPACE, STORAGE_RANGE
from ..backends.phased import Phased, taking
from ..compiler.allocation import GlobalAllocation, OutputPlan
from ..compiler.capture import own_returns
from ..compiler.constants import LOAD
from ..compiler.dtypes import F32, from_sketch, to_sketch
from ..compiler.program.constants import EMPTY
from ..compiler.program.errors import StepError
from ..compiler.program.parts import Program, Step, declared
from ..compiler.program.syntax import placed
from ..compiler.returns import plan_output
from ..compiler.source import Module
from ..debug import Explanation
from ..enums import Hold
from ..errors import CaptureError
from ..frontend.kernel import Kernel, hold_of
from ..frontend.memory import Tensor
from ..types.numbers.scalar import Scalar
from .api import Event, HostArgument, Returned, Stream
from .arguments import host_bounds
from .budget import BoundedMap
from .validate import Extent, check_aliases

if TYPE_CHECKING:
    from ..backends.lowered import Lowered
    from ..backends.staged import Staged
    from ..compiler.ir import Kernel as IrKernel
    from .launcher import Launcher

KEPT = 64

type Found = HostArgument | tuple[HostArgument, ...] | range | BaseException


def _is_among(content: HostArgument, others: Collection[HostArgument]) -> bool:
    """Whether the very object `content` is one of `others`."""
    return any(content is each for each in others)


def _length(counted: np.ndarray | Tensor | Sequence[int]) -> int:
    """`len(x)`, for an array of a device too."""
    return counted.shape[0] if isinstance(counted, np.ndarray | Tensor) else len(counted)


class Held:
    """What a name of a running program stands for.

    number: whether it is a number that the device holds, as an array of one element.
    place: its position among the arguments of the call, None for what the program made."""

    __slots__ = ("content", "number", "place")

    def __init__(self, content: HostArgument, *, number: bool = False, place: int | None = None) -> None:
        self.content, self.number, self.place = content, number, place


@value
class Launch:
    """One planned launch: its kernel, the values it takes and the arrays it fills."""

    built: tuple[IrKernel, Lowered]
    launcher: Launcher
    outputs: Mapping[str, Tensor]
    taken: Mapping[str, Held]

    @property
    def arguments(self) -> dict[str, HostArgument]:
        """What the launch takes, each number in the type of its parameter."""
        return self.launcher.adopt(self.built[0], {name: each.content for name, each in self.taken.items()})

    def places(self, count: int, kept: Sequence[HostArgument]) -> list[int] | None:
        """Where the values of the launch stand among the `count` arguments of a call and `kept` behind them."""
        found = [self.taken.get(name) for name in operands(self.built[0], self.arguments)]
        if None in found:
            return None
        return [
            count + next(at for at, own in enumerate(kept) if own is each.content) if each.place is None else each.place
            for each in (*found, *map(Held, self.outputs.values()))
            if each
        ]


class Run:
    """One call of a program, planned step by step: the names it holds and the launches they need, none of them queued.

    Python runs what no device value decides, so the launches of a call follow from its arguments alone."""

    @staticmethod
    def _shared(held: Mapping[str, Held]) -> dict[str, str]:
        """The first name of the same array for each other name of one."""
        arrays = {
            name: id(each.content)
            for name, each in held.items()
            if isinstance(each.content, np.ndarray | Tensor) and not each.number
        }
        first = {array: name for name, array in reversed(arrays.items())}
        return {name: first[array] for name, array in arrays.items() if first[array] != name}

    def __init__(self, steps: Steps, arguments: Mapping[str, HostArgument]) -> None:
        self.steps, self.stream = steps, steps.launcher.device.launch_stream()
        self.held = {name: Held(content=each, place=at) for at, (name, each) in enumerate(arguments.items())}
        self.given: list[np.ndarray | Tensor] = []
        self.launches: list[Launch] = []

    def _assign(self, target: ast.expr, node: ast.expr) -> None:
        """Give each name of `target` its value of `node`: another name stands for the very same array."""
        pairs = [(target, node)]
        if isinstance(target, ast.Tuple) and isinstance(node, ast.Tuple):
            pairs = [*zip(target.elts, node.elts, strict=True)]
        same = {
            name.id: self.held[own.id]
            for name, own in pairs
            if isinstance(name, ast.Name) and isinstance(own, ast.Name) and own.id in self.held
        }
        if len(same) == len(pairs):
            self.held |= same
        else:
            self._bind(target, self._evaluate(node))

    def _bind(self, target: ast.expr, content: Found) -> None:
        """Give the names of `target` a value of Python's."""
        if isinstance(target, ast.Tuple):
            assert isinstance(content, tuple)
            for each, own in zip(target.elts, content, strict=True):
                self._bind(each, own)
        elif isinstance(target, ast.Name):
            assert not isinstance(content, tuple | range | BaseException)
            self.held[target.id] = Held(content=content)

    def _empty(self, shape: int | tuple[int, ...] | Tensor, dtype: type[Scalar] | None = None) -> Tensor:
        """An array that the program allocates, of the shape and the type of another where it names that."""
        if isinstance(shape, np.ndarray | Tensor):
            shape, dtype = tuple(shape.shape), dtype or shape.dtype
        extents, kind = (shape,) if isinstance(shape, int) else tuple(shape), from_sketch(dtype) if dtype else F32
        allocation = GlobalAllocation(shape=extents, dtype=kind, capacity=None, target="")
        return self._home(allocation, [each.content for each in self.held.values()])

    def _evaluate(self, node: ast.expr) -> Found:
        """What Python computes for an expression between two launches."""
        read = {each.id for each in ast.walk(node) if isinstance(each, ast.Name)} & self.held.keys()
        if decided := next((name for name in sorted(read) if self.held[name].number), None):
            raise StepError(
                self.steps.module.span(node),
                f"`{decided}` is computed on the device alone, and it decides which steps run. Instead: choose each "
                "element with `math.where`, or compute the number on the host and pass it to the kernel",
            )
        scope = {**self.steps.namespace, EMPTY: self._empty}
        code = compile(ast.Expression(node), self.steps.module.file, "eval")
        return eval(code, scope | {name: self.held[name].content for name in read})

    def _execute(self, statement: ast.stmt) -> None:
        """Run a statement between two launches."""
        match statement:
            case ast.Return(value=ast.Tuple(elts=names)):
                held = (self.held[ast.unparse(each)].content for each in names)
                self.given = [each for each in held if isinstance(each, np.ndarray | Tensor)]
            case ast.Assign(targets=[target], value=node):
                self._assign(target, node)
            case ast.AnnAssign(target=target, value=ast.expr() as node):
                self._assign(target, node)
            case ast.AugAssign(target=ast.Name(id=name) as target, op=op, value=change):
                self._bind(target, self._evaluate(placed(ast.BinOp(ast.Name(name, LOAD), op, change), statement)))
            case ast.Raise(exc=ast.expr() as raised):
                error = self._evaluate(raised)
                assert isinstance(error, BaseException)
                raise error
            case _:
                raise StepError(
                    self.steps.module.span(statement),
                    f"`{ast.unparse(statement)}` stands between two steps of the kernel, where Python runs "
                    "assignments and branches alone",
                )

    def _home(self, allocation: GlobalAllocation, busy: Collection[HostArgument]) -> Tensor:
        """An array for what the call makes, one that is not among `busy`."""
        return self.steps.home(self.stream, to_sketch(allocation.dtype), allocation.shape, busy)

    def _loop(self, loop: ast.For | ast.While) -> ast.stmt | None:
        """Run a loop whose passes may launch steps, and give the `return` that ended it."""
        for _ in self._passes(loop):
            match self.run(loop.body):
                case ast.Break():
                    return None
                case ast.Return() as ended:
                    return ended
        return self.run(loop.orelse)

    def _outputs(self, step: Step, planned: Iterable[OutputPlan]) -> dict[str, Tensor]:
        """The arrays that a step fills, none of them one that it reads or that a later step may need."""
        busy = [each.content for name, each in self.held.items() if name not in step.makes or name in step.takes]
        found: dict[str, Tensor] = {}
        for each in planned:
            found[each.name] = self._home(each.allocation, [*busy, *found.values()])
        return found

    def _passes(self, loop: ast.For | ast.While) -> Iterator[None]:
        """Stop once for each pass of a loop, with its name bound."""
        if isinstance(loop, ast.While):
            while self._evaluate(loop.test):
                yield
            return
        counted = self._evaluate(loop.iter)
        assert isinstance(counted, range)
        for each in counted:
            self._bind(loop.target, each)
            yield

    def _ran(self, statement: ast.stmt) -> ast.stmt | None:
        """Run one statement, and give the `break`, `continue` or `return` that ends those around it."""
        match statement:
            case Step():
                return self._step(statement)
            case ast.For() | ast.While():
                return self._loop(statement)
            case ast.If(test=test, body=body, orelse=orelse):
                return self.run(body if self._evaluate(test) else orelse)
            case ast.Break() | ast.Continue():
                return statement
        self._execute(statement)
        return statement if isinstance(statement, ast.Return) else None

    def _step(self, step: Step) -> ast.stmt | None:
        """Plan one step, or its parts where one launch does not hold it."""
        held = {name: self.held[name] for name in step.takes if name in self.held}
        numbers, shared = tuple(name for name, each in held.items() if each.number), self._shared(held)
        taken = {step.parameter(name, numbers): each for name, each in held.items() if name not in shared}
        arguments = {name: each.content for name, each in taken.items()}
        if (found := self.steps.plan(step, numbers, shared, arguments)) is None:
            return self.run(step.parts)
        launcher, built = found
        plans = [plan_output(handle, arguments, target=launcher.device.target.arch) for handle in built[0].outputs]
        outputs = self._outputs(step, plans)
        self.held |= {
            name: Held(content=each, number=step.once) for name, each in zip(step.makes, outputs.values(), strict=True)
        }
        if not plans or not all(each.zero_work for each in plans):
            self.launches.append(Launch(built=built, launcher=launcher, outputs=outputs, taken=taken))
        return None

    def run(self, statements: Iterable[ast.stmt]) -> ast.stmt | None:
        """Run `statements` as Python does, each step a launch to plan, and give the one that ends them."""
        return next(filter(None, map(self._ran, statements)), None)


class Steps:
    """A kernel that runs as several launches, each an ordinary kernel with a plan of its own.

    What a step makes for the next ones stands in arrays that this object keeps for the calls that follow. Two calls
    that queue at once take turns, and every stream has arrays of its own."""

    @staticmethod
    def _function(definition: ast.FunctionDef, key: str, function: FunctionType) -> FunctionType:
        """A Python function with the signature of a step, which the launcher and the capture know it by."""
        bare = ast.FunctionDef(
            definition.name, definition.args, [ast.Pass()], [], None, None, type_params=definition.type_params
        )
        tree = ast.fix_missing_locations(ast.Module([ast.copy_location(bare, definition)], []))
        made: dict[str, FunctionType] = {}
        exec(compile(tree, function.__code__.co_filename, "exec"), function.__globals__, made)
        made[definition.name].__qualname__ = key
        return made[definition.name]

    def __init__(self, launcher: Launcher, program: Program, module: Module, function: FunctionType) -> None:
        self.launcher, self.module, self.program = launcher, module, program
        self.function, self.namespace = function, {**function.__globals__, "len": _length}
        self.returns = any(isinstance(each.value, ast.expr) for each in own_returns(program.fn))
        self.turn = threading.RLock()
        self._homes: BoundedMap[tuple[Stream, type[Scalar], tuple[int, ...]], list[Tensor]] = BoundedMap(KEPT)
        self._declared: dict[tuple[int, ...], Launcher] = {}
        self._launchers: dict[Hashable, Launcher | None] = {}

    def _keep(
        self, run: Run, staged: Sequence[Staged], arguments: Mapping[str, HostArgument], stamp: operation.Stamp
    ) -> None:
        """Keep the encoded launches of a call, so that the same call queues them again."""
        kept: list[HostArgument] = []
        for launch in run.launches:
            made = (each.content for each in launch.taken.values() if each.place is None)
            for each in (*made, *launch.outputs.values()):
                if not _is_among(each, kept):
                    kept.append(each)
        places = [found for launch in run.launches if (found := launch.places(len(arguments), kept)) is not None]
        if len(places) < len(staged) or Hold.HOST in map(hold_of, arguments.values()):
            return
        phases = tuple(zip(staged, map(taking, places), strict=True))
        first, values = run.stream, tuple(kept)

        def buffers(stream: Stream) -> tuple[HostArgument, ...]:
            return values if stream is first else self._moved(stream, values)

        self.launcher.keep(arguments, Phased(phases, buffers, first, self.turn), tuple(range(len(arguments))), stamp)

    def _moved(self, stream: Stream, values: Sequence[HostArgument]) -> tuple[HostArgument, ...]:
        """Arrays of `stream` in place of those of another among `values`."""
        moved: list[HostArgument] = []
        for each in values:
            moved.append(self.home(stream, each.dtype, tuple(each.shape), moved) if isinstance(each, Tensor) else each)
        return tuple(moved)

    def _planned(self, arguments: Mapping[str, HostArgument]) -> tuple[Run, operation.Stamp]:
        """The launches of a call and the operations that their captures consulted."""
        self.launcher.check(arguments)
        with operation.recording() as consulted:
            run = Run(self, arguments)
            run.run(self.program.parts)
            self._refuse_undeclared(run, arguments)
        self._refuse_aliases(run, arguments)
        return run, operation.stamp_of(consulted)

    def _refuse_aliases(self, run: Run, arguments: Mapping[str, HostArgument]) -> None:
        """Refuse two arrays of a call that share elements where a step stores into one of them.

        A step that takes only one of the two would not see that the other changes."""
        stored = ((launch.taken, path[0]) for launch in run.launches for path in launch.built[0].written)
        written = {taken[name].place for taken, name in stored if name in taken}
        storages: dict[int, int] = {}
        extents = []
        for place, (name, each) in enumerate(arguments.items()):
            if isinstance(each, np.ndarray):
                extents.append((name, Extent(*host_bounds(each), write=place in written)))
            elif isinstance(each, Tensor):
                base = DEVICE_SPACE + storages.setdefault(each._storage_id, len(storages)) * STORAGE_RANGE
                extents.append((name, Extent(base + each.view.start, base + each.view.end, write=place in written)))
        check_aliases(extents)

    def _refuse_undeclared(self, run: Run, arguments: Mapping[str, HostArgument]) -> None:
        """Refuse arguments and results that the signature of the kernel does not admit, read or not."""
        given = {f"_given{place}": each for place, each in enumerate(run.given)}
        ranks = tuple(len(each.shape) for each in run.given)
        if ranks not in self._declared:
            written = declared(self.program.fn, self.program.fn.name, dict(zip(given, ranks, strict=True)))
            self._declared[ranks] = self._written(*written)
        self._declared[ranks].plan({**arguments, **given})

    def _written(self, key: str, definition: ast.FunctionDef) -> Launcher:
        """A launcher of a kernel that the compiler wrote."""
        own, kernel = self.launcher, Kernel(self._function(definition, key, self.function))
        return own.backend.launcher(own.device, kernel, None, own.type_arguments)

    def explain(self, arguments: Mapping[str, HostArgument]) -> Explanation:
        """The explanation of a call: that of each step in turn, none of them launched."""
        launches = self._planned(arguments)[0].launches
        if not launches:
            none = Explanation.refused(self.launcher.kernel.name, ())
            return replace(none, basis="no step of this call has anything to launch")
        distinct, counts = {each.launcher: each for each in launches}, Counter(each.launcher for each in launches)
        given = ({name: held.content for name, held in each.taken.items()} for each in distinct.values())
        found = [own.explain(**each) for own, each in zip(distinct, given, strict=True)]
        steps = tuple(
            (f"step {number}", each.kernel, f"{counts[own]} of {len(launches)} launches, {each.geometry['launch']}")
            for number, (own, each) in enumerate(zip(distinct, found, strict=True), 1)
        )
        return replace(
            found[0],
            bodies=tuple(body for each in found for body in each.bodies),
            decisions=tuple(row for each in found for row in each.decisions),
            grids=tuple(grid for each in found for grid in each.grids),
            kernel=self.launcher.kernel.name,
            planned="\n".join(each.planned for each in found),
            regions=tuple(row for each in found for row in each.regions),
            shared_bytes=tuple(size for each in found for size in each.shared_bytes),
            space=tuple(row for each in found for row in each.space),
            steps=steps,
            threads=max(each.threads for each in found),
            workspace_bytes=sum(each.workspace_bytes for each in found),
        )

    def holds(self, arguments: Mapping[str, HostArgument]) -> bool:
        """Whether every step of the call is a kernel that this device takes."""
        try:
            self._planned(arguments)
        except StepError:
            raise
        except CaptureError:
            return False
        return True

    def home(
        self, stream: Stream, dtype: type[Scalar], shape: tuple[int, ...], busy: Collection[HostArgument]
    ) -> Tensor:
        """An array that is not among `busy`, a new one where the caller of the kernel may get it."""
        homes = [] if self.returns else self._homes.setdefault((stream, dtype, shape), [])
        found = next((each for each in homes if not _is_among(each, busy)), None)
        if found is None:
            homes.append(found := self.launcher.device._empty(dtype, *shape))
        return found

    def plan(
        self, step: Step, numbers: tuple[str, ...], shared: Mapping[str, str], arguments: Mapping[str, HostArgument]
    ) -> tuple[Launcher, tuple[IrKernel, Lowered]] | None:
        """The launcher of a step and its plan, None where the parts of the step run in its place.

        numbers: the names that the step takes of numbers that the device holds.
        shared: the names that it takes of an array that it takes by another name too, by which that array goes."""
        if (key := (step, numbers, tuple(shared.items()))) not in self._launchers:
            name = f"{self.program.fn.name}_step{len(self._launchers)}"
            self._launchers[key] = self._written(*step.written(self.program.fn, name, numbers, shared))
        if (launcher := self._launchers[key]) is None:
            return None
        try:
            return launcher, launcher.plan(arguments)
        except CaptureError:
            if not step.parts:
                raise
        self._launchers[key] = None
        return None

    def submit(self, arguments: Mapping[str, HostArgument]) -> tuple[Event, Returned]:
        """Queue the launches of a call, and give the last one's event and what the kernel returns."""
        with self.turn:
            run, stamp = self._planned(arguments)
            launched = [each.launcher.into(*each.built, each.arguments, each.outputs) for each in run.launches]
            event = launched[-1][0] if launched else run.stream.record()
            staged = [each for _, each in launched if each is not None]
            if launched and not run.given and len(staged) == len(launched):
                self._keep(run, staged, arguments, stamp)
        given = tuple(run.given)
        return event, given[0] if len(given) == 1 else given or None
