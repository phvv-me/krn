# The JSON values and trace-event shape the Chrome/Perfetto writer takes. The CUPTI record types are stubs in src/stubs.

# JSON values accepted by the Chrome/Perfetto trace-event writer.
type Json = str | int | float | bool | list[Json] | dict[str, Json] | None
type TraceEvent = dict[str, Json]
