def logger_name(logger: str) -> str:
    """The `logging` name of a krn logger, the one `krn.log.get` returns a logger for."""
    return f"krn.{logger}"
