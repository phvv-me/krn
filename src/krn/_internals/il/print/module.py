"""The module of a printed legal kernel: today's `Module`, whose kernel function is an `SsaFunction`. The backends take
the same `Module` the old printer returns, so nothing after the printer changes."""

from ....errors import Span
from ....facts.targets import Feature
from ...nvvm.argument_block import ArgumentBlock
from ...nvvm.module import THREAD, Module
from ...nvvm.parameter import Parameter
from .function import SsaFunction


class IlModule(Module):
    """A `Module` whose functions keep loop-carried values as phis and can call helpers."""

    def function(
        self,
        name: str,
        parameters: tuple[Parameter, ...] = (),
        span: Span | None = None,
        block: ArgumentBlock | None = None,
    ) -> SsaFunction:
        """The kernel `name`, as `Module.function` makes it, with its phis."""
        kernel = SsaFunction(
            f"{name}{THREAD}" if self.dialect.grid_loops else name,
            parameters,
            self._lines,
            span,
            dialect=self.dialect,
            block=block,
            asynchronous=self.target.has(Feature.ASYNC_COPY),
        )
        self._kernels.append(kernel)
        return kernel

    def helper(
        self, kernel: SsaFunction, name: str, parameters: tuple[Parameter, ...], returns: str, inline: str
    ) -> SsaFunction:
        """The internal function `name` of `kernel`, which returns `returns` and carries the attribute `inline`."""
        helper = SsaFunction(name, parameters, dialect=self.dialect, asynchronous=False, returns=returns, inline=inline)
        kernel.helpers[name] = helper
        return helper
