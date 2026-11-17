"""The vendor provider packages. `Tracer.detect` imports each tracer, so they register without this package loading
them: a tracer imports `collector`, which imports the profiler, and the profiler imports its providers' own modules.
"""

VENDORS = ("amd", "apple", "cpu", "nv")
