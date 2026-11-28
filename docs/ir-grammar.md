# krn IL text

Version: 1

This is the textual form of the IL in `src/krn/_internals/il/`, the language every kernel passes through between the user's krn source and the printer that spells LLVM IR. `format_kernel(kernel)` in `il/text.py` prints a kernel, a `Dispatches` plan included, with no dependency beyond krn, and `explain()` shows the planned text this way. `parse_kernel(text)` in `il/parse.py` reads it back through the Lark grammar `il/parse.lark`; Lark is a development dependency, so only round-trip tools and tests import `il.parse`. Its version is its own and moves with the productions below, apart from the grammar version of the capture IR in part two (`IR_GRAMMAR_VERSION`, grammar 27), which describes the language that came before the IL and stays until the IL replaces it.

A kernel in this form reads as one program run by many threads. Each constant names the reason it holds, each loop names who runs its iterations, and a barrier stands where it is meant to stand. The text is verbose on purpose: the user's source stays short, and this is what it means.

```
stage planned target apple_m4
kernel gelu(x: ptr<global, f32>, y: ptr<global, f32>, n: i32) grid(x = %blocks) block(x = threads) {
  const tile: i32 = 1024  # literal
  const threads: i32 = 128  # literal
  const per_thread: i32 = 8  # derived: tile / threads
  const %0: i32 = 1  # literal
  %1: i32 = sub(tile, %0)
  %2: i32 = add(n, %1)
  %blocks: i32 = div(%2, tile)
  const %3: i32 = 0  # literal
  const %4: i32 = 1  # literal
  for e: i32 in elements(%3, per_thread, %4) {
    %5: i32 = block.id.x
    %6: i32 = thread.id.x
    %7: i32 = mul(%5, tile)
    %8: i32 = mul(%6, per_thread)
    %9: i32 = add(%8, e)
    %i: i32 = add(%7, %9)
    %10: u1 = lt(%i, n)
    if %10 {
      %11: vec<4, f32> = load global x[%i] vec 4
      %12: vec<4, f32> = math<exp>(%11)
      store global y[%i] = %12 vec 4
    }
  }
}
```

## Notation

EBNF: `::=` defines, `|` alternates, `[ ]` is optional, `{ }` repeats, `" "` is a terminal. Each production below is the rule of the same name in `parse.lark`.

## Lexical

```
Name      ::= ( letter | "_" ) { letter | digit | "_" } [ "." Int ]
Path      ::= Name { "." Name }
ValueName ::= "%" ( letter | digit | "_" ) { letter | digit | "_" } [ "." Int ]
Int       ::= [ "-" ] digit { digit }
Float     ::= [ "-" ] digit { digit } ( "." digit { digit } [ Exponent ] | Exponent ) | "-inf"
Exponent  ::= "e" [ "+" | "-" ] digit { digit }
String    ::= '"' { character } '"'
Span      ::= "@" ( File | String ) ":" Int ":" Int
Comment   ::= "#" { character other than a newline }
```

An `Int` is an integer and a `Float` has its decimal point or an exponent, so the two never read as one another. `true`, `false`, `none`, `inf` and `nan` are `Name`s that the reader gives a meaning wherever a value is expected: a truth value, an absent operand or attribute, or a float. A `Name` takes a `.` and a number after it (`acc.1`): that is how the printer tells two values of one hint apart, and the reader strips it again. Whitespace separates tokens and nothing else; the printer indents a region by two spaces.

A comment runs to the end of its line and means nothing, except two kinds that the reader needs:

- The comment after a constant states its provenance (see Constants), and
- a note, `#! name = value, ...`, after an operation, which carries the operation's open `attrs`. Each value is `true`, `false`, an integer or a quoted string, and a note after `}` belongs to the region operation that `}` closes.

## Types

```
Type    ::= Path [ "<" TypeArg { "," TypeArg } ">" ]
TypeArg ::= Type | Int | Ints
Ints    ::= "[" [ Int { "," Int } ] "]"
```

A type is the spelling that `str(type)` gives in `il/types.py`, so a pass that prints a type for a message prints what the text reads. A bare `Path` is a krn dtype by its printed name (`f32`, `bf16`, `i32`, `u8`, `u1`, `i8x4`, ...). The generic types are:

| Text | Type | Stages |
|---|---|---|
| `vec<4, f32>` | `VecType(n, dtype)`, `n` consecutive elements as one value | all |
| `ptr<global, f32>` | `PtrType(space, dtype)`, space `global`, `shared`, `local` or `constant` | all |
| `tile<f32, [64, 64]>`, `tile<f32, [64], blocked>` | `TileType(dtype, shape, layout)` | portable |
| `view<global, f32, 2>` | `ViewType(space, dtype, rank)`, a strided view | portable |
| `frag<a, 16, 8, f32>` | `FragType(role, rows, cols, dtype)`, a block of a matrix product, role `a`, `b` or `c` | portable, planned |
| `nv.mma_a<f16, [16, 16]>`, `apple.simdgroup_matrix<f32, [8, 8]>` | `VendorType(name, dtype, shape)`: any dotted head with a dtype and an optional shape | legal |
| `fact<MatrixUnit>` | `FactType(name)`, a compile-time enum such as the matrix unit | portable, planned |

## Unit

```
Text       ::= Unit | Dispatches
Dispatches ::= "dispatches" Name "{" Unit { Unit } "}"
Unit       ::= Stage { Function } Kernel
Stage      ::= "stage" Name [ "target" Name ]
Function   ::= "func" Path "(" [ Param { "," Param } ] ")" [ "->" ( Type | "(" Type { "," Type } ")" ) ]
               [ "inline" Name ] "{" Body "}"
Kernel     ::= "kernel" Name "(" [ Param { "," Param } ] ")" [ "grid" "(" Launch ")" ] [ "block" "(" Launch ")" ]
               [ "dynamic_shared" "(" Int ")" ] [ Contract ] "{" Body "}"
Param      ::= Binder ":" Type
Binder     ::= Name | ValueName
Ref        ::= Name | ValueName
Launch     ::= Name "=" Ref { "," Name "=" Ref }
Contract   ::= "contract" "(" "reproducibility" "=" Name "," "invariance" "=" Flags ","
               "contraction" "=" Name "," "order" "=" Name ")"
Flags      ::= Name { "|" Name }
```

A `Unit` is one `il.Kernel` and the IL functions its `call`s name, and `Dispatches` is `il.Dispatches`: the launches that a grid barrier split, each a complete unit with its own stage line, in the order they run. `stage` is `portable`, `planned` or `legal`, which names the verifier the kernel passes, and `target` is the kernel's target name. A `Function` is an operation body: its parameters, the types it returns, and the inline request (`always` or `never`; `auto` is not written). The parameters of a `Kernel` are its launch parameters in ABI order, as the kernel holds them.

`grid` and `block` list the launch extents `x`, `y` and `z` in that order, each a value defined in the top level of the body, so they name values that the body defines further down, and the reader accepts that forward reference. The text writes `grid(x = %blocks)` and defines `%blocks` in the body where the IL defines it. It does not write an expression in the header, as the sketch of the design does (`grid(blocks = ceil(n, 1024))`): the sketch shows what a launch means, and this grammar is what the printer writes. `dynamic_shared(n)` is the extern shared memory in bytes that a launch asks for beyond the `alloc_shared` arrays, and is left out when 0. `contract` is the numeric contract of the kernel, which `Invariance` flags join with `|` (`none` when empty).

## Values and names

A value is defined once, has a type, and is visible after its definition in its region and the regions nested in it. A value is named by its spelling in the text:

- `%name` and `%0` are results of operations. A value with a name hint is `%hint`; a value without one is `%0`, `%1` and so on, numbered in text order. `%0` reads back as no hint.
- a bare `name` is a parameter, a constant, a loop variable or a region argument. A bare value without a hint is `%0` as well.
- two values never share a spelling. The printer spells a hint as a name (every character outside letters, digits and `_` becomes `_`, and a leading digit gets a `_` before it), gives the second value of one hint `hint.1`, the third `hint.2`, and always gives `true`, `false`, `none`, `inf` and `nan` a suffix. The reader takes the hint from the spelling without the suffix, and refuses a spelling that is defined twice.

A hint is only a hint: it never decides what a value is. A kernel whose hints are names prints and parses back to an equal kernel (`canonicalize(parse_kernel(format_kernel(k))) == canonicalize(k)`), and any kernel prints text that is a fixed point of print, parse and print.

## Body

```
Body      ::= { Statement }
Statement ::= Decision | Workspace | Const | Definition | Effect | RegionOp
Decision  ::= "decision" String String String [ "value" String ] [ Span ]
Workspace ::= "workspace" Binder ":" Type "[" Ref "]"
```

`decision` says what a pass chose and why (`pass`, `what`, `why`, the choice itself as `value` where the decision has one, and where), and `workspace` is global scratch the launcher allocates and every launch shares, its element count a value of the body. Both stand at the top of the kernel body. A source span of a decision prints as its position only.

### Constants

```
Const      ::= "const" Binder ":" Type "=" ( Int | Float | String | Name ) Provenance [ Note ]
Provenance ::= "# literal" | "# argument:" Text | "# derived:" Text | "# target:" Text
```

A constant is a value with one definition that never changes, and the comment after it says why it is a constant:

- `literal`: the number was written in the source.
- `argument`: an entry argument that nothing stores to, whose value the specialization keys; the text after the colon is its name.
- `derived`: computed from other constants; the text after the colon is the expression, such as `tile / threads`.
- `target`: a fact of the target, such as `group_width`, `shared_bytes` or `matrix_unit`.

The reader needs the comment to rebuild the constant, and refuses a constant without one. A value stored in a loop is never a constant: it is a region argument of that loop. `Const[...]` in the user's source is an optional pin and has no form here. A constant keeps the Python type it is written with: `1` is an integer and `1.0` a float, `true` a truth value; a float prints with `repr`, so `inf`, `-inf`, `nan` and `-0.0` come back as they went. The value of a fact constant is a member name such as `SIMDGROUP_8X8`.

### Definitions and effects

```
Definition ::= Result { "," Result } "=" Expr [ Note ]
Result     ::= ValueName ":" Type
Effect     ::= ( Store | Call | Op ) [ Note ]
Expr       ::= Load | Call | Op | Bare | ForOp | IfOp | WhileOp
Load       ::= "load" Space Ref "[" Ref "]" [ "vec" Int ]
Store      ::= "store" Space Ref "[" Ref "]" "=" Ref [ "vec" Int ]
Call       ::= "call" Path "(" [ Ref { "," Ref } ] ")"
Op         ::= Path [ "<" Attr { "," Attr } ">" ] "(" [ Operand { "," Operand } ] ")"
Bare       ::= Path
Operand    ::= Ref | "[" [ Operand { "," Operand } ] "]"
Attr       ::= AttrValue | Name "=" AttrValue
AttrValue  ::= Int | Float | String | List | Type
List       ::= "[" [ AttrValue { "," AttrValue } ] "]"
Note       ::= "#!" NoteItem { "," NoteItem }
NoteItem   ::= Name "=" ( "true" | "false" | Int | String )
```

One operation is one line, and an operation that defines values starts with the type of each: `%i: i32 = add(%a, %b)`. The reader takes the stated types as they are, and the verifier checks them. Operations with several results write `%a: f32, %b: i32 = ...`.

`load` and `store` name the address space and the pointer, then the one linear element index, and `vec n` states the width of a vector result or value. The space and the width must agree with the types of the pointer and the value. `call` calls an IL function by its path, and its results are the function's.

Every other operation is `head<attributes>(operands)`, and the head, attributes and operands come from the operation's class:

- The head is `op.head`: the mnemonic (`barrier`, `reduce`, `tile.load`, `nv.mma_sync`), `add`, `lt`, `neg` and the other arithmetic names for `Binary` and `Unary`, and `block.id.x`, `thread.id.y`, `lane.id` and the other index values for `Index`.
- The attributes are the fields that are not values, in the order the class declares them: enums by their value, integers, truth values, names and quoted strings, types, and lists of these. `none` is an absent optional attribute. A trailing attribute that holds its default is left out, so `reduce<add, group>(%v)` stands for a reduction with no width. An attribute may also be written by name (`reduce<add, group, width = 32>(%v)`) after the positional ones.
- The operands are the fields that are values, in the order the class declares them, and the reader finds each by position. A field of a tuple of operands is a bracketed list, `view(x, [n0, n1], [s0, s1], off)`, except when it is the only tuple and comes last, where its values stand flat, as in `call f(a, b, c)`, `yield(a, b)` and `math<exp>(x)`. `none` is an absent optional operand, and a trailing absent optional operand is left out.
- An operation with no attributes and no operands, and a result, has no parentheses: `%5: i32 = block.id.x`.

The terminators are operations like the others: `yield(%a, %b)` ends a region with the next carried values or the results of an `if`, `condition(%pred, %a, %b)` ends the `cond` region of a `while`, `return(%r)` ends a function, and `raise<site>(%a)` fails the lane at a failure site, with `deferred` as its second attribute.

### Regions

```
RegionOp ::= ( ForOp | IfOp | WhileOp ) [ Note ]
ForOp    ::= "for" Binder ":" Type "in" Level "(" Ref "," Ref "," Ref ")" [ Carry ] "{" Body "}"
IfOp     ::= "if" Ref "{" Body "}" [ "else" "{" Body "}" ]
WhileOp  ::= "while" Carry "{" Body "}" "do" "(" [ Binder { "," Binder } ] ")" "{" Body "}"
Carry    ::= "carry" "(" Binder "=" Ref { "," Binder "=" Ref } ")"
Level    ::= "grid" | "block" | "group" | "elements" | "serial"
```

Regions stay in braces, since a barrier means what the threads that reach it make it mean, and a region has one entry and one end.

- `for index: type in level(start, stop, step)` runs `body` for each index from `start` to `stop` by `step`. The level says who runs the iterations: `grid` (the blocks), `block` (the threads of a block), `group` (the lanes of a simdgroup or a warp), `elements` (one thread's own elements) or `serial` (every thread alike). `carry(a = init, ...)` names the region arguments that hold values from one iteration to the next, each starting at its `init` and each given its type by it; the body ends in `yield` of the next values, and the results of the loop, written before the `for`, are the final ones. A distributed level carries nothing.
- `if` yields the results written before it from its `yield`, and `else` is left out when its region is empty.
- `while carry(a = init, ...) { cond } do(b, ...) { body }`: the region before `do` takes the carried values and ends in `condition`, and the region after takes the values `condition` passes, named in `do(...)`, and ends in `yield`. The results are what `condition` passes when it stops.

An operation with a region other than these three has no textual form, and the printer refuses it by name.

## What the text does not hold

A source span of an operation is not printed: it is outside the equality of the IL, and a diagnostic names the span through the kernel itself. `Kernel.origin`, the captured kernel kept for the launch ABI and the failure sites, is not printed either. A hint that is not a name prints in its sanitized spelling.

## Refusals

The reader names the line and column where it stopped. A syntax error says what it met (`unexpected token`); a meaning error says what is wrong and what instead: an unknown operation head lists the nearest heads, an undefined name lists the names defined so far, a spelling defined twice asks for another name, a constant without a provenance shows the four forms, an operand count that does not match the class says which fields the class has. The printer refuses a value that is read where nothing defines it (a pass left it undefined), a region on an operation other than `for`, `if` and `while`, and a `load` or `store` through something that is not a pointer.

# Part two: the capture IR text, grammar 27

Version: 27


This is the textual form of the typed IR (the capture IR, which the IL's bridge reads) in `src/krn/compiler/ir.py`, `IR_GRAMMAR_VERSION` in that module names the same version. The round-trip printer and parser read and write this form, and the validation passes in `src/krn/compiler/wellformed.py` and `src/krn/compiler/async_order.py` check the IR it describes. A change to any production bumps the version and the constant together.

### Notation

EBNF: `::=` defines, `|` alternates, `[ ]` is optional, `{ }` repeats, `" "` is a terminal. Each IR class has one production with its class name, so coverage can be checked by name. Every expression ends with `: Type` and a span, and every statement ends with a span; the productions show only the payload. A span is `@file:line:col`, with the file as written by the user and a 1-based column. A span that a call site expanded inline also lists the call sites that reached it.

### Lexical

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

### Types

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

### Address spaces and references

```
Space     ::= "global" | "registers" | "shared" | "local" | "cluster_shared" | "tensor_memory"
TensorRef ::= Space [ "[" Int "]" ] "." Path
Path      ::= Name { "." Name }
```

`global` is the memory of launch tensors, inputs and outputs alike, and a reference without brackets. `shared` with brackets is a block-shared array whose element count is the bracketed `Int`; the count sits before the path so that the brackets of a load index are never mistaken for it. `registers` is the space of tile values and has no reference form. `local`, `cluster_shared` and `tensor_memory` are named so the grammar stays complete; version 2 lowerings admit only `global` and `shared`, and the others are refused with a `TargetError`. The model of each space (scope, alignment, aliasing, and whether an asynchronous copy fences) is in `src/krn/compiler/memory_model.py`. The `Space` token must agree with the reference's extent: a nonzero extent is `shared`, and zero is `global`.

### Numerical requirements

Each reduction and accumulation names the types it computes in. The defaults are the accumulation the lowerings already perform, and a printer writes them explicitly.

```
Requirements ::= "[" "acc" "=" Dtype "," "dtype" "=" Dtype [ "," "serves" "=" "mean" ] "]"
Accumulation ::= "[" "acc" "=" Dtype "]"
```

`count` is the `int32` number of valid lanes of a row, which capture writes as the denominator of a mean: `mean` of a tile is `sum` divided by the `count` converted to the mean's type, and the empty check of a mean reads that same `count` for its row. The defaults of an arithmetic reduction are an `acc` of f32 for a float of at most 32 bits, f64 for f64 and the operand's type for an integer, and a `dtype` of the operand's type; `acc=f32` is the default of `Accumulate`. A reduction's `acc` is the type its fold runs in, which its operand has, and its `dtype` is the type of its result, to which the fold is rounded once; the printer writes both and the parser reads both, refusing a `dtype` that differs from the type the expression is annotated with. A mean's `count` prints `acc=i32,dtype=i32,serves=mean`, and its empty check says "mean over an empty axis"; a reduction other than `count` takes no `serves`. The conversions into and out of `acc` are made as `.to(...)` makes them: an integer keeps its low bits, and a float that is NaN or out of range of an integer raises. A lowering that cannot honour a named type refuses it with an explanation and does not substitute another.

### Numeric contract

Each kernel carries the contract frozen at capture (`NumericContract` in `contract.py`): what its bits promise, and the permissions and order that keep the promise.

```
Contract     ::= "contract" "(" "reproducibility" "=" Name "," "invariance" "=" Flags ","
                 "contraction" "=" Name "," "order" "=" Name ")"
Flags        ::= "none" | Name { "|" Name }
```

`Reproducibility` is `native`, `repeatable` or `portable`; `Invariance` flags are `batch`, `layout`, `tiling`, `partition` and `software`; `Contraction` is `none`, `fused` or `unspecified`; `order` is `routine`, `pinned` or `canonical`. Each name is the lowercase name of its member.

### Kernels and declarations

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

### Statements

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

### Expressions

```
Expr       ::= Const | Var | Param | Dim | Load | Intrinsic | Atomic | Unary | Math | Binary | Cast | Truncate
             | Select | Transpose | Scan | Reverse | Arange | TileLoad | RingRead | Fill | Reduce | SliceExpr | Local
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
Scan       ::= "scan" "[" "op" "=" ScanOp "," "axis" "=" Int "," "exclusive" "=" Bool "]" "(" Expr ")"
Reverse    ::= "reverse" "[" "axis" "=" Int "]" "(" Expr ")"
Local      ::= "local" "(" Name "," Expr "," Expr ")"
Arange     ::= "arange" "(" "axis" "=" Int "," "start" "=" Expr ")"
SliceExpr  ::= "slice" "(" "start" "=" Expr [ "," "stop" "=" Expr ] [ "," "squeeze" ] [ "," "inside" ] ")"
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

Every `Expr` ends with its `: Type` and its span, so a nested expression carries its own annotation before the enclosing one. An `Atomic` yields the element before the update, and its optional second value is the expected value of a compare-and-swap. Its bracketed suffix is the memory order, the failure order of a compare-and-swap, and the scope; `Atomic` checks that combination when it is built, and the failure order appears only for a compare-and-swap. A `TileLoad` reads elements outside its tensor as zero and marks them invalid lanes, as the `validity` module describes. A `Local` binds a helper's tile argument for its `body`, which reads it as `Var(name)`: the `value` is computed once per element where the body reads it, and its reads are elementwise, so no buffer stages it. An `Intrinsic` name is its catalog name, dotted where the catalog has a dot (`warp.shfl`, `block.sync`, and `fma` for the half-precision fused multiply-add, which is not the `Math` node `math.fma`). A `Math` function is always spelled `math.` and its `Fn` name, so no intrinsic can read back as one. The printer refuses an intrinsic whose call the grammar would read as another node: a name starting `math`, `atomic`, `reduce` or `blocked` with a dot, a dtype, or a call word (`arange`, `dim`, `from_fragment`, `fragment`, `full`, `layout`, `neg`, `param`, `relayout`, `reshape`, `reverse`, `scan`, `select`, `slice`, `transpose`, `zeros`). A `Blocked` names its template by the registry name in `frontend/blocks.py`, and its `block`, `step` and `dilation` hold one integer per axis of the operand. `Pad` grows every axis by `before` and `after` lanes, all holding `fill`; `Reshape` reads the operand's elements in row-major order under the shape its `: Type` gives; `Unfold` cuts the last axis into windows of `size` lanes, `step` apart, as a new trailing axis; `Repeat` holds `factors` lanes for each element of each axis; `Conv` sums each valid window of `block` lanes against its `weight`. The `Ints` lists print with a space after each comma. The reserved words are `true`, `false`, `inf` and `nan`; any other name can be a variable, parameter or tensor, and `zeros()` is the zero tile whatever a variable is called. `zeros(shared)` is the zero tile in block shared memory: the block fills its buffer before a uniform barrier, and the printer writes it so; a bare `zeros()` is the register tile. `full(v)` is the tile of the constant `v` (a number, `true` or `false`), and `full(v, shared)` is that tile in block shared memory; the printer writes positive zero as `zeros`, so `zeros` is the `full` tile of zero. `mul_overflows(a, b)` is a `bool` that holds when the product of the two integers of one type leaves that type, which a checked 64-bit multiplication tests. `Scan` is the running combination `op` of a rank-2 tile along `axis`: element i of the result combines elements 0 to i of the operand, or 0 to i-1 with `exclusive`, starting from the identity of `op` (0 for `add`, 1 for `mul`); a float `add` or `mul` of 32 bits or fewer accumulates in float32 and the result keeps the operand's dtype. `Reverse` reverses the order of a rank-2 tile's elements along `axis` and keeps the other axis. A `SliceExpr` marked `inside` never leaves its axis: it is the whole axis (`:`, whose extent the launch keyed, so it is positive) or a scalar index that is an item of the loop over that axis, so all its lanes are valid, and a reduction over the load can skip the empty-row check.
A `Layout` names which lane of its group holds each element of a tile of `shape`, and in which register: `lanes` lanes with `registers` each, dealt out `blocked` (a lane holds a run of consecutive elements) or `cyclic` (round-robin), where `registers` is the element count divided by `lanes`, rounded up; the slots past the last element hold padding. A `TileType` whose layout is `blocked` prints it after the shape, and a `cyclic` one, the default, prints nothing. `FragmentRead` reads register `register` of `tile` as each lane sees it, and `FromFragment` builds a tile of the layout's shape from one value per register, each lane supplying its own; `Relayout` moves a tile from its `source` layout to `layout`, and the statements before it must order any exchange between lanes with a barrier. A `Relayout` whose elements never change lane needs no barrier.

### Operators and functions

```
UnaryOp  ::= "neg" | "!" | "~"
BinaryOp ::= "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>" | "<" | "<=" | ">" | ">="
           | "==" | "!=" | "&&" | "||"
CallOp    ::= WrappingOp | "mul_overflows"
WrappingOp ::= "wrapping_add" | "wrapping_sub" | "wrapping_mul"
Fn       ::= the lowercase member names of `Fn` in ir.py (for example "exp", "exp2", "clip", "fma")
Reduction ::= "max" | "min" | "sum" | "prod" | "count"
ScanOp   ::= "add" | "mul"
AtomicOp ::= the values of the members of `AtomicOp` in `krn.frontend.atomic`
MemoryOrder ::= the values of the members of `MemoryOrder` in `krn.frontend.atomic`
MemoryScope ::= the values of the members of `MemoryScope` in `krn.frontend.atomic`
```

### Program

```
Program ::= "krn-ir" "grammar" Int { Kernel }
```

A program is the header followed by its kernels, and each kernel carries its own span. The header's `Int` is the version, which the reader refuses unless it equals `IR_GRAMMAR_VERSION`.

### Coverage

Every concrete expression and statement class of `ir.py` has a production above under its class name: `Const`, `Var`, `Param`, `Dim`, `Load`, `Intrinsic`, `Atomic`, `Unary`, `Math`, `Binary`, `Cast`, `Select`, `Transpose`, `Scan`, `Reverse`, `Arange`, `SliceExpr`, `TileLoad`, `RingRead`, `Fill`, `Reduce`, `Local`, `Blocked`, `Pad`, `Reshape`, `Unfold`, `Repeat`, `Conv`, `FragmentRead`, `FromFragment`, `Relayout`, `Assign`, `Store`, `TileAssign`, `TileStore`, `Accumulate`, `For`, `While`, `If`, `Sync`, `Effect`, `CopyIssue`, `CopyComplete`, `Consume`, `Release`, `Breakpoint`, `Print`, `Raise`, `Try`, `Handler`, `Reraise`. `Kernel`, `TensorRef` and `Axis` have productions too. `tests/compiler/test_ir_grammar.py` checks both the version and this coverage.
