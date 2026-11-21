def _checked_order(name: str, n: int) -> None:
    if n < 0:
        raise ValueError(f"{name} needs an order n >= 0, got n = {n}")
