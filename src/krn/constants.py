"""What modules of more than one of krn's packages read by name.

AS_WRITTEN: the key of a specialization that keeps its loops over rows as written.
KERNELS: kernels, struct classes and launchers a program keeps a lookup for.
PARSED_MODULES: source modules whose syntax trees the parse cache keeps.
PROGRAMS: compiled programs a backend keeps before it drops the least recently used.
RECORDED: launches one held library call may replay, each of which stays encoded while the call is recorded.
SHAPES: lengths a map kernel keeps its launch for.
SOURCE_FILES: source files a program names by path.
SPECIALIZATIONS: specializations, and the ABI and expression keys each lookup keeps.
SYNTAX: syntax trees of the functions and loops a program captures.
TILE_SIDE: rows and columns of a tile that the matrix unit of an Apple M5 multiplies whole."""

AS_WRITTEN = "loops as written"
KERNELS = 1024
PARSED_MODULES = 1024
PROGRAMS = 1024
RECORDED = 1024
SHAPES = 4096
SOURCE_FILES = 1024
SPECIALIZATIONS = 128
SYNTAX = 512
TILE_SIDE = 32
