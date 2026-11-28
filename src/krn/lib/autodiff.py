from collections.abc import Callable


class Differentiable[A, R]:
    def __init__(self, forward: Callable[[A], R]) -> None:
        self.forward = forward
        self.adjoint: Callable[[A, R, R], A] | None = None

    def __call__(self, a: A) -> R:
        return self.forward(a)

    def backward(self, adjoint: Callable[[A, R, R], A]) -> Callable[[A, R, R], A]:
        """Register the adjoint: `(input, output, grad_output) -> grad_input`."""
        self.adjoint = adjoint
        return adjoint


def differentiable[A, R](forward: Callable[[A], R]) -> Differentiable[A, R]:
    return Differentiable(forward)
