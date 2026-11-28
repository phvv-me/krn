"""The chunk form of `math.log_softmax`."""

from ... import kernel, struct
from .partials import exponentials_about


@struct
class LogSoftmax:
    """x - max - log(sum of exp(x - max)), from the same partials as the softmax."""

    @kernel
    def chunks(self, parts, row, middle, plan):
        return exponentials_about(parts, row, middle, plan)
