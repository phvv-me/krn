type Json = str | int | float | bool | list[Json] | dict[str, Json] | None
type TraceEvent = dict[str, Json]
