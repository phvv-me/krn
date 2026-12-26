# krn IL text

Version: 1

This is the textual form of the IL in `src/krn/_internals/il/`, the language every kernel passes through between the user's krn source and the printer that spells LLVM IR. `format_kernel(kernel)` in `il/text.py` prints a kernel, a `Dispatches` plan included, with no dependency beyond krn, and `explain()` shows the planned text this way. Nothing reads the text back: the Lark reader (`il/parse.py`, `il/parse.lark`) had no caller and was removed on December 21, 2026, and is in git at `ab82e944`. Its version is its own and moves with the productions below, apart from the grammar version of the capture IR in part two (`IR_GRAMMAR_VERSION`, grammar 28), which describes the language that came before the IL and stays until the IL replaces it.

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

EBNF: `::=` defines, `|` alternates, `[ ]` is optional, `{ }` repeats, `" "` is a terminal. Each production below describes what `format_kernel` prints.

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
Unit       ::= Stage Kernel
Stage      ::= "stage" Name [ "target" Name ]
Kernel     ::= "kernel" Name "(" [ Param { "," Param } ] ")" [ "grid" "(" Launch ")" ] [ "block" "(" Launch ")" ]
               [ Contract ] "{" Body "}"
Param      ::= Binder ":" Type
Binder     ::= Name | ValueName
Ref        ::= Name | ValueName
Launch     ::= Name "=" Ref { "," Name "=" Ref }
Contract   ::= "contract" "(" "reproducibility" "=" Name "," "invariance" "=" Flags ","
               "contraction" "=" Name "," "order" "=" Name ")"
Flags      ::= Name { "|" Name }
```

A `Unit` is one `il.Kernel`, and `Dispatches` is `il.Dispatches`: the launches that a grid barrier split, each a complete unit with its own stage line, in the order they run. `stage` is `portable`, `planned` or `legal`, which names the verifier the kernel passes, and `target` is the kernel's target name. The parameters of a `Kernel` are its launch parameters in ABI order, as the kernel holds them.

`grid` and `block` list the launch extents `x`, `y` and `z` in that order, each a value defined in the top level of the body, so they name values that the body defines further down, and the reader accepts that forward reference. The text writes `grid(x = %blocks)` and defines `%blocks` in the body where the IL defines it. It does not write an expression in the header, as the sketch of the design does (`grid(blocks = ceil(n, 1024))`): the sketch shows what a launch means, and this grammar is what the printer writes. `contract` is the numeric contract of the kernel, which `Invariance` flags join with `|` (`none` when empty).

## Values and names

A value is defined once, has a type, and is visible after its definition in its region and the regions nested in it. A value is named by its spelling in the text:

- `%name` and `%0` are results of operations. A value with a name hint is `%hint`; a value without one is `%0`, `%1` and so on, numbered in text order. `%0` reads back as no hint.
- a bare `name` is a parameter, a constant, a loop variable or a region argument. A bare value without a hint is `%0` as well.
- two values never share a spelling. The printer spells a hint as a name (every character outside letters, digits and `_` becomes `_`, and a leading digit gets a `_` before it), gives the second value of one hint `hint.1`, the third `hint.2`, and always gives `true`, `false`, `none`, `inf` and `nan` a suffix. The reader takes the hint from the spelling without the suffix, and refuses a spelling that is defined twice.

A hint is only a hint: it never decides what a value is.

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
Effect     ::= ( Store | Op ) [ Note ]
Expr       ::= Load | Op | Bare | ForOp | IfOp | WhileOp
Load       ::= "load" Space Ref "[" Ref "]" [ "vec" Int ]
Store      ::= "store" Space Ref "[" Ref "]" "=" Ref [ "vec" Int ]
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

`load` and `store` name the address space and the pointer, then the one linear element index, and `vec n` states the width of a vector result or value. The space and the width must agree with the types of the pointer and the value.

Every other operation is `head<attributes>(operands)`, and the head, attributes and operands come from the operation's class:

- The head is `op.head`: the mnemonic (`barrier`, `reduce`, `tile.load`, `nv.mma_sync`), `add`, `lt`, `neg` and the other arithmetic names for `Binary` and `Unary`, and `block.id.x`, `thread.id.y`, `lane.id` and the other index values for `Index`.
- The attributes are the fields that are not values, in the order the class declares them: enums by their value, integers, truth values, names and quoted strings, types, and lists of these. `none` is an absent optional attribute. A trailing attribute that holds its default is left out, so `reduce<add, group>(%v)` stands for a reduction with no width. An attribute may also be written by name (`reduce<add, group, width = 32>(%v)`) after the positional ones.
- The operands are the fields that are values, in the order the class declares them, and the reader finds each by position. A field of a tuple of operands is a bracketed list, `view(x, [n0, n1], [s0, s1], off)`, except when it is the only tuple and comes last, where its values stand flat, as in `yield(a, b)` and `math<exp>(x)`. `none` is an absent optional operand, and a trailing absent optional operand is left out.
- An operation with no attributes and no operands, and a result, has no parentheses: `%5: i32 = block.id.x`.

The two debug statements are effects. `print<[lane, none, "50% done", none]>(%i, %x)` prints one line of the calling lane: the list holds the pieces in order, a text as written and `none` where the next operand goes, and each operand is a scalar number or bool. `breakpoint` stops the calling lane under the device's debugger. No pass removes, repeats or reorders either one.

The terminators are operations like the others: `yield(%a, %b)` ends a region with the next carried values or the results of an `if`, `condition(%pred, %a, %b)` ends the `cond` region of a `while`, and `raise<site>(%a)` fails the lane at a failure site, with `deferred` as its second attribute.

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
