# `import tilus` fails on Python 3.14: a name only an annotation uses is not a free variable

On Python 3.14 the import itself fails, before any kernel is written or a GPU is touched:

```sh
python -c "import tilus"
```

```
tilus/hidet/ir/primitives/cuda/cvta.py:50: in register_cvta_instructions
    @script
tilus/hidet/lang/transpiler.py:696: in visit_Name
    raise HidetProgramError(self, expr, "Trying to access variable without definition.")
E   tilus.hidet.lang.transpiler.HidetProgramError:
E     File .../site-packages/tilus/hidet/ir/primitives/cuda/cvta.py:54:21:
E                   ret: u32 = 0
E                        ^
E                        Trying to access variable without definition.
```

Seen 2026-12-04 on a GH200 node of Miyabi-G (job 4391431): tilus 0.2.0 from PyPI, Python 3.14, linux-aarch64.

## Cause

`register_cvta_instructions` imports `u32` inside the function, and the nested `@script` function `cvta` names it
only in annotations (`-> u32` and `ret: u32 = 0`). `script` builds the names a script may use from
`func.__globals__` and `func.__code__.co_freevars` (`python/tilus/hidet/lang/script.py`, lines 86 to 91, the same on
main at d8e6cc69). Python 3.14 evaluates annotations lazily (PEP 649, PEP 749): the return annotation lives in
`cvta.__annotate__`, and a local variable's annotation is never compiled, so neither makes `u32` a free variable of
`cvta`. [`freevars.py`](freevars.py) shows it with the standard library alone:

```
3.14.10 free variables of inner: ()
```

The comparison on Python 3.13 is not run here (the workspace holds no 3.13 environment); before 3.14 the compiler
gave a name in a local annotation a cell, which is what the transpiler relies on.

## Report

To NVIDIA/tilus: on 3.14, also take the closure of `func.__annotate__` when building the environment, and import the
dtype names a script annotates with at module level (`cvta.py` and its neighbors), since a local annotation leaves no
trace at all. And a request in the same report: 0.2.0 passes `-m64` to the host compiler, which GCC on aarch64 rejects,
so every kernel fails to build on Grace whatever the Python; main fixed it on 2026-11-04 (commit 4630c953, #167), and a
release carrying it is what a GH200 needs.

## In this workspace

The `bench` environment no longer installs Tilus, and `tests/bench/GM_01_vector_add/common.toml` refuses the Tilus
version by this reason, an `unsupported` row on every machine. The version file stays, ready for a fixed release.
