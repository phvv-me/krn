# krn IR grammar

Version: 25

This is the textual form of the typed IR in `src/krn/compiler/ir.py`, `IR_GRAMMAR_VERSION` in that module names the same version. The round-trip printer and parser read and write this form, and the validation passes in `src/krn/compiler/wellformed.py` and `src/krn/compiler/async_order.py` check the IR it describes. A change to any production bumps the version and the constant together.

## Notation

EBNF: `::=` defines, `|` alternates, `[ ]` is optional, `{ }` repeats, `" "` is a terminal. Each IR class has one production with its class name, so coverage can be checked by name. Every expression ends with `: Type` and a span, and every statement ends with a span; the productions show only the payload. A span is `@file:line:col`, with the file as written by the user and a 1-based column. A span that a call site expanded inline also lists the call sites that reached it.

## Lexical

```
Name   ::= letter { letter | digit | "_" }
Int    ::= digit { digit }
Number ::= Int | Decimal | "inf" | "nan"
Decimal ::= Int ( "." Int [ Exponent ] | Exponent )
Exponent ::= "e" [ "+" | "-" ] Int
Bool   ::= "true" | "false"
String ::= '"' { character } '"'
File   ::= { character other than ":" and whitespace }
Span   ::= "@" File ":" Int ":" Int [ "via" "(" Span { "," Span } ")" ]
```

A `Decimal` is a float literal; an `Int` is an integer. The printer writes a float with its decimal point or exponent, so the two never read back as one another.

## Types

Every value has one of these types. Numbers spell their dtype (`u32`, `f32`, `bf16`, `i8x4`, and so on). `int` and `float` are Python numbers that adopt the type of the other operand before a value is lowered.

```
Dtype       ::= ScalarDtype [ "x" Int ]
ScalarDtype ::= "u1" | "int" | "float" | "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" | "i64"
              | "f16" | "bf16" | "f32" | "f64" | "f8e4m3fn" | "f8e5m2" | "f8e4m3fnuz" | "f8e5m2fnuz"
              | "f6e2m3" | "f6e3m2" | "f4e2m1"
ValueType   ::= Dtype | TileType | SliceType
TileType    ::= "tile" "<" Dtype "," "[" [ Int { "," Int } ] "]" [ "," ( "blocked" | "cyclic" ) ] ">"
SliceType   ::= "slice" "<" Int ">"
ParamType   ::= Dtype | TensorType | StructType
TensorType  ::= "tensor" "<" Dtype "," Int ">"
StructType  ::= "struct" Name "{" [ Field { "," Field } ] "}"
Field       ::= Name ":" ( Dtype | TensorType )
```

A `tile` has a fixed shape whose extents are capture-time constants. A `tensor` has its rank in the type; its layout is not in the type but in the launch ABI, which carries its shape, one element stride per axis and an element offset, so row-major is the contiguous case and every other strided view is admitted by the same references. A `slice` is one half-open axis range of a known extent. A bounded `slice` also has a runtime `stop`: its lanes at or past the stop are invalid, so its valid extent is `stop - start`, capped at the extent.

## Address spaces and references

```
Space     ::= "global" | "registers" | "shared" | "local" | "cluster_shared" | "tensor_memory"
TensorRef ::= Space [ "[" Int "]" ] "." Path
Path      ::= Name { "." Name }
```

`global` is the memory of launch tensors, inputs and outputs alike, and a reference without brackets. `shared` with brackets is a block-shared array whose element count is the bracketed `Int`; the count sits before the path so that the brackets of a load index are never mistaken for it. `registers` is the space of tile values and has no reference form. `local`, `cluster_shared` and `tensor_memory` are named so the grammar stays complete; version 2 lowerings admit only `global` and `shared`, and the others are refused with a `TargetError`. The model of each space (scope, alignment, aliasing, and whether an asynchronous copy fences) is in `src/krn/compiler/memory_model.py`. The `Space` token must agree with the reference's extent: a nonzero extent is `shared`, and zero is `global`.

## Numerical requirements

Each reduction and accumulation names the types it computes in. The defaults are the accumulation the lowerings already perform, and a printer writes them explicitly.

```
Requirements ::= "[" "acc" "=" Dtype "," "dtype" "=" Dtype [ "," "serves" "=" "mean" ] "]"
Accumulation ::= "[" "acc" "=" Dtype "]"
```

`count` is the `int32` number of valid lanes of a row, which capture writes as the denominator of a mean: `mean` of a tile is `sum` divided by the `count` converted to the mean's type, and the empty check of a mean reads that same `count` for its row. The defaults of an arithmetic reduction are an `acc` of f32 for a float of at most 32 bits, f64 for f64 and the operand's type for an integer, and a `dtype` of the operand's type; `acc=f32` is the default of `Accumulate`. A reduction's `acc` is the type its fold runs in, which its operand has, and its `dtype` is the type of its result, to which the fold is rounded once; the printer writes both and the parser reads both, refusing a `dtype` that differs from the type the expression is annotated with. A mean's `count` prints `acc=i32,dtype=i32,serves=mean`, and its empty check says "mean over an empty axis"; a reduction other than `count` takes no `serves`. The conversions into and out of `acc` are made as `.to(...)` makes them: an integer keeps its low bits, and a float that is NaN or out of range of an integer raises. A lowering that cannot honour a named type refuses it with an explanation and does not substitute another.

## Numeric contract

Each kernel carries the contract frozen at capture (`NumericContract` in `contract.py`): what its bits promise, and the permissions and order that keep the promise.

```
Contract     ::= "contract" "(" "reproducibility" "=" Name "," "invariance" "=" Flags ","
                 "contraction" "=" Name "," "order" "=" Name ")"
Flags        ::= "none" | Name { "|" Name }
```

`Reproducibility` is `native`, `repeatable` or `portable`; `Invariance` flags are `batch`, `layout`, `tiling`, `partition` and `software`; `Contraction` is `none`, `fused` or `unspecified`; `order` is `routine`, `pinned` or `canonical`. Each name is the lowercase name of its member.

## Kernels and declarations

```
Kernel      ::= "kernel" Name "(" [ Parameter { "," Parameter } ] ")" [ "tiled" ] [ "cooperative" ]
                [ "writes" "{" [ Path { "," Path } ] "}" ] [ "space" "(" [ Axis { "," Axis } ] ")" ] "arch" Name
                Contract [ Failures ] "{" { Declaration } Block "}" Span
Failures    ::= "errors" "slots" Int "classes" String "sites" String
Parameter   ::= Name ":" ParamType
Declaration ::= "var" Var ":" ValueType Span | "tile" Var ":" ValueType Span
              | "shared" Path "[" Int "]" ":" TensorType
Axis        ::= "axis" Name "tile" Int "extents" "(" [ Expr { "," Expr } ] ")" [ "strided" ]
Block       ::= { Statement }
```

`tiled` means the body needs a block to cooperate, and `cooperative` means it calls a grid-wide synchronization. `arch` names the architecture the kernel was captured for, such as `sm_90a`, and its printed module is compiled for that architecture. `writes` lists the references the kernel stores into, and it may name more than the stores: an intrinsic writes through an output argument. Each `Axis` names a grid axis, its tile size, and the extents that a launcher evaluates. A `shared` declaration names a block-shared array by its path and its element count; its `TensorType` is the element type and rank.

`Failures` is the failure transport of a kernel that can fail: `slots` is the record width, and the two strings are the JSON that the class table and the raise site table each dump, so the parser rebuilds the same ids. A kernel with no raise site has no `Failures`. The kernel's name and `tiled` flag are the transport's too, so the text does not spell them twice.

## Statements

```
Statement    ::= Assign | Store | TileAssign | TileStore | Accumulate | For | While | If | Sync | Effect
               | CopyIssue | CopyComplete | Consume | Release
               | Breakpoint | Print | Raise | Try | Reraise
Assign       ::= Var "=" Expr Span
Store        ::= TensorRef "[" Expr { "," Expr } "]" "=" Expr Span
TileAssign   ::= Var "=" Expr Span
TileStore    ::= TensorRef "[" SliceExpr { "," SliceExpr } "]" "=" Expr Span
Accumulate   ::= Var "+=" Expr "@" Expr Accumulation Span
For          ::= "for" Var ":" Dtype Span "in" "range" "(" Expr "," Expr "," Int ")"
                 [ "pipelined" "(" "stages" "=" Int ")" ] "{" Block "}" Span
While        ::= "while" Expr [ "items" Name ] "{" Block "}" Span
If           ::= "if" Expr "{" Block "}" [ "else" "{" Block "}" ] Span
Sync         ::= "sync" Span
Effect       ::= "effect" Expr Span
CopyIssue    ::= "copy_issue" TensorRef "from" TileLoad Stage Span
CopyComplete ::= "copy_complete" TensorRef Stage Span
Consume      ::= "consume" TensorRef Stage Span
Release      ::= "release" TensorRef Stage Span
Stage        ::= "at" "(" "stage" "=" Int "," "gen" "=" Expr "," "scope" "=" Scope ")"
Scope        ::= "thread" | "block" | "cluster" | "device"
Breakpoint   ::= "breakpoint" "(" ")" Span
Print        ::= "print" "(" ( String | Expr ) { "," ( String | Expr ) } ")" Span
Raise        ::= "raise" String [ "when" Expr ] "(" [ Expr { "," Expr } ] ")" [ "from" ( "none" | "handler" Int ) ] [ "generated" ] Span
Try          ::= "try" "{" Block "}" { Handler } [ "else" "{" Block "}" ] [ "finally" "{" Block "}" ] Span
Handler      ::= "except" ( Class | "(" Class { "," Class } ")" ) [ "as" Var ] "{" Block "}" Span
Reraise      ::= "reraise" ( "none" | Int ) [ "empty" String ] Span
Class        ::= Path
```

`For` steps through a signed constant range, and its bounds are evaluated once before the first pass. `While` tests its condition before each pass and is admitted only with a proven execution bound; the proof rules belong to the iteration-bounds task and are not encoded in the text. `Sync` is the block barrier that source spells `block.sync()`, and `Effect` runs an intrinsic or atomic for its side effect alone. `Try` runs its body, then `else` when the body raised nothing, and `finally` on every path out; a `Handler` matches the classes it names, a `Class` being a builtin exception class, the only kind the text names (the printer refuses a class the module defines, since the text cannot resolve it), and an unmatched error goes on outward. `Reraise` re-raises, unchanged, the error of the handler `depth` levels out, where `depth` is the `Int`. A `Raise` without `from` takes the handled error as its context, `from none` takes none, and `from handler d` names the handled error of the handler at depth `d` as its cause. A `Raise` with `when` is masked: its condition is a bool tile, and each element where it holds fails with its own values (a scalar value applies to every element). Each lane records the failing elements it owns, one record each, and keeps running in the failed state; a masked raise is always generated, and no handler catches it.

The four copy statements are the typed effects of an asynchronous copy. `copy_issue` starts the copy of the tile load `source` into stage `stage` of the ring `buffer`, as generation `gen`; `copy_complete` waits for that copy; `consume` is a consumer's declared read of the completed stage; `release` gives the stage back to the ring. Each carries its `scope`, the participants that complete and use it. `async_order` states the order these must keep. A copy does not complete any other memory, and `Sync` does not complete a copy. A `ring_read` is the tile of a load that a staged loop reads from the ring: it names the copy by its buffer, stage and generation, and its elements and validity are those of the load it replaces, recomputed from its coordinates. It reads a stage only after that copy completes.

## Expressions

```
Expr       ::= Const | Var | Param | Dim | Load | Intrinsic | Atomic | Unary | Math | Binary | Cast | Truncate
             | Select | Transpose | Arange | TileLoad | RingRead | Fill | Reduce | SliceExpr | Local
             | Blocked | Pad | Reshape | Unfold | Repeat | Conv | FragmentRead | FromFragment | Relayout
Const      ::= [ "-" ] Number | Bool
Var        ::= Name
Param      ::= "param" Path
Dim        ::= "dim" "(" TensorRef "," Int ")"
Load       ::= TensorRef "[" Expr { "," Expr } "]"
Intrinsic  ::= Path "(" [ Expr { "," Expr } ] ")"
Atomic     ::= "atomic." AtomicOp "(" TensorRef "[" Expr { "," Expr } "]" "," Expr [ "," Expr ] ")"
                 "[" MemoryOrder [ "," "failure" "=" MemoryOrder ] "," "scope" "=" MemoryScope "]"
Unary      ::= UnaryOp Expr
Math       ::= "math" "." Fn "(" Expr { "," Expr } ")"
Binary     ::= "(" Expr BinaryOp Expr ")" | CallOp "(" Expr "," Expr ")"
Cast       ::= Dtype "(" Expr ")"
Truncate   ::= "wrapping_cast" "(" Dtype "," Expr ")"
Select     ::= "select" "(" Expr "," Expr "," Expr ")"
Transpose  ::= "transpose" "(" Expr ")"
Local      ::= "local" "(" Name "," Expr "," Expr ")"
Arange     ::= "arange" "(" "axis" "=" Int "," "start" "=" Expr ")"
SliceExpr  ::= "slice" "(" "start" "=" Expr [ "," "stop" "=" Expr ] [ "," "squeeze" ] ")"
TileLoad   ::= TensorRef "[" SliceExpr { "," SliceExpr } "]"
RingRead   ::= "ring_read" TensorRef "at" "(" "stage" "=" Int "," "gen" "=" Expr ")" TensorRef "[" SliceExpr { "," SliceExpr } "]"
Fill       ::= "zeros" "(" [ Space ] ")" | "full" "(" Const [ "," Space ] ")"
Reduce     ::= "reduce." Reduction Requirements "(" Expr "," "axis" "=" Int "," "keepdims" "=" Bool ")"
Blocked    ::= "blocked." Name "[" "block" "=" Ints "," "step" "=" Ints "," "dilation" "=" Ints "]" "(" Expr ")"
Pad        ::= "pad" "[" "before" "=" Int "," "after" "=" Int "," "fill" "=" Number "]" "(" Expr ")"
Reshape    ::= "reshape" "(" Expr ")"
Unfold     ::= "unfold" "[" "size" "=" Int "," "step" "=" Int "]" "(" Expr ")"
Repeat     ::= "repeat" "[" "factors" "=" Ints "]" "(" Expr ")"
Conv       ::= "conv" "[" "block" "=" Ints "]" "(" Expr "," Expr ")"
FragmentRead ::= "fragment" "(" Expr "," "register" "=" Int "," Layout ")"
FromFragment ::= "from_fragment" "(" Layout { "," Expr } ")"
Relayout   ::= "relayout" "(" Expr "," "from" "=" Layout "," "to" "=" Layout ")"
Layout     ::= "layout" "(" "shape" "=" Ints "," "lanes" "=" Int "," "registers" "=" Int "," ( "blocked" | "cyclic" ) ")"
Ints       ::= "[" [ Int { "," Int } ] "]"
```

Every `Expr` ends with its `: Type` and its span, so a nested expression carries its own annotation before the enclosing one. An `Atomic` yields the element before the update, and its optional second value is the expected value of a compare-and-swap. Its bracketed suffix is the memory order, the failure order of a compare-and-swap, and the scope; `Atomic` checks that combination when it is built, and the failure order appears only for a compare-and-swap. A `TileLoad` reads elements outside its tensor as zero and marks them invalid lanes, as the `validity` module describes. A `Local` binds a helper's tile argument for its `body`, which reads it as `Var(name)`: the `value` is computed once per element where the body reads it, and its reads are elementwise, so no buffer stages it. An `Intrinsic` name is its catalog name, dotted where the catalog has a dot (`warp.shfl`, `block.sync`, and `fma` for the half-precision fused multiply-add, which is not the `Math` node `math.fma`). A `Math` function is always spelled `math.` and its `Fn` name, so no intrinsic can read back as one. The printer refuses an intrinsic whose call the grammar would read as another node: a name starting `math`, `atomic`, `reduce` or `blocked` with a dot, a dtype, or a call word (`arange`, `dim`, `from_fragment`, `fragment`, `full`, `layout`, `neg`, `param`, `relayout`, `reshape`, `select`, `slice`, `transpose`, `zeros`). A `Blocked` names its template by the registry name in `frontend/blocks.py`, and its `block`, `step` and `dilation` hold one integer per axis of the operand. `Pad` grows every axis by `before` and `after` lanes, all holding `fill`; `Reshape` reads the operand's elements in row-major order under the shape its `: Type` gives; `Unfold` cuts the last axis into windows of `size` lanes, `step` apart, as a new trailing axis; `Repeat` holds `factors` lanes for each element of each axis; `Conv` sums each valid window of `block` lanes against its `weight`. The `Ints` lists print with a space after each comma. The reserved words are `true`, `false`, `inf` and `nan`; any other name can be a variable, parameter or tensor, and `zeros()` is the zero tile whatever a variable is called. `zeros(shared)` is the zero tile in block shared memory: the block fills its buffer before a uniform barrier, and the printer writes it so; a bare `zeros()` is the register tile. `full(v)` is the tile of the constant `v` (a number, `true` or `false`), and `full(v, shared)` is that tile in block shared memory; the printer writes positive zero as `zeros`, so `zeros` is the `full` tile of zero. `mul_overflows(a, b)` is a `bool` that holds when the product of the two integers of one type leaves that type, which a checked 64-bit multiplication tests.
A `Layout` names which lane of its group holds each element of a tile of `shape`, and in which register: `lanes` lanes with `registers` each, dealt out `blocked` (a lane holds a run of consecutive elements) or `cyclic` (round-robin), where `registers` is the element count divided by `lanes`, rounded up; the slots past the last element hold padding. A `TileType` whose layout is `blocked` prints it after the shape, and a `cyclic` one, the default, prints nothing. `FragmentRead` reads register `register` of `tile` as each lane sees it, and `FromFragment` builds a tile of the layout's shape from one value per register, each lane supplying its own; `Relayout` moves a tile from its `source` layout to `layout`, and the statements before it must order any exchange between lanes with a barrier. A `Relayout` whose elements never change lane needs no barrier.

## Operators and functions

```
UnaryOp  ::= "neg" | "!" | "~"
BinaryOp ::= "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>" | "<" | "<=" | ">" | ">="
           | "==" | "!=" | "&&" | "||"
CallOp    ::= WrappingOp | "mul_overflows"
WrappingOp ::= "wrapping_add" | "wrapping_sub" | "wrapping_mul"
Fn       ::= the lowercase member names of `Fn` in ir.py (for example "exp", "exp2", "clip", "fma")
Reduction ::= "max" | "min" | "sum" | "prod" | "count"
AtomicOp ::= the values of the members of `AtomicOp` in `krn.frontend.atomic`
MemoryOrder ::= the values of the members of `MemoryOrder` in `krn.frontend.atomic`
MemoryScope ::= the values of the members of `MemoryScope` in `krn.frontend.atomic`
```

## Program

```
Program ::= "krn-ir" "grammar" Int { Kernel }
```

A program is the header followed by its kernels, and each kernel carries its own span. The header's `Int` is the version, which the reader refuses unless it equals `IR_GRAMMAR_VERSION`.

## Coverage

Every concrete expression and statement class of `ir.py` has a production above under its class name: `Const`, `Var`, `Param`, `Dim`, `Load`, `Intrinsic`, `Atomic`, `Unary`, `Math`, `Binary`, `Cast`, `Select`, `Transpose`, `Arange`, `SliceExpr`, `TileLoad`, `RingRead`, `Fill`, `Reduce`, `Local`, `Blocked`, `Pad`, `Reshape`, `Unfold`, `Repeat`, `Conv`, `FragmentRead`, `FromFragment`, `Relayout`, `Assign`, `Store`, `TileAssign`, `TileStore`, `Accumulate`, `For`, `While`, `If`, `Sync`, `Effect`, `CopyIssue`, `CopyComplete`, `Consume`, `Release`, `Breakpoint`, `Print`, `Raise`, `Try`, `Handler`, `Reraise`. `Kernel`, `TensorRef` and `Axis` have productions too. `tests/compiler/test_ir_grammar.py` checks both the version and this coverage.
