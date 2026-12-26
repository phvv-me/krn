"""Write kernel.ll with a branch form and a value form of every 8-bit and 16-bit overflow intrinsic, to see which
flags a branch reads wrong on the Apple GPU."""

import pathlib

HERE = pathlib.Path(__file__).parent
BASE = (HERE.parent / "kernel.ll").read_text()
HEAD = BASE[: BASE.index("declare")]
SIGNATURE = "void (i16 addrspace(1)*, i16 addrspace(1)*, i32 addrspace(1)*, <3 x i32>)*"
OPEN = """define void @NAME(i16 addrspace(1)* readonly nocapture %a, i16 addrspace(1)* readonly nocapture %b, i32 addrspace(1)* %count, <3 x i32> %position) {
entry:
  %x = extractelement <3 x i32> %position, i64 0
  %i = zext i32 %x to i64
  %ap = getelementptr i16, i16 addrspace(1)* %a, i64 %i
  %a16 = load i16, i16 addrspace(1)* %ap, align 2
  %bp = getelementptr i16, i16 addrspace(1)* %b, i64 %i
  %b16 = load i16, i16 addrspace(1)* %bp, align 2
  %next = add i64 %i, 1
  %cp = getelementptr i32, i32 addrspace(1)* %count, i64 %next
"""
NARROW = "  %av = trunc i16 %a16 to i8\n  %bv = trunc i16 %b16 to i8\n"
SAME = "  %av = add i16 %a16, 0\n  %bv = add i16 %b16, 0\n"
BRANCH = "  br i1 %over, label %yes, label %no\nyes:\n  store i32 1, i32 addrspace(1)* %cp, align 4\n  ret void\nno:\n  ret void\n}\n"
VALUE = "  %wide = zext i1 %over to i32\n  store i32 %wide, i32 addrspace(1)* %cp, align 4\n  ret void\n}\n"

if __name__ == "__main__":
    declares, bodies, names = [], [], []
    for bits in (8, 16):
        for operation in ("umul", "smul", "uadd", "sadd", "usub", "ssub"):
            symbol = f"llvm.{operation}.with.overflow.i{bits}"
            declares.append(f"declare {{ i{bits}, i1 }} @{symbol}(i{bits}, i{bits})")
            flag = (
                f"  %pair = call {{ i{bits}, i1 }} @{symbol}(i{bits} %av, i{bits} %bv)\n"
                f"  %over = extractvalue {{ i{bits}, i1 }} %pair, 1\n"
            )
            for form, tail in (("branch", BRANCH), ("value", VALUE)):
                name = f"{operation}{bits}_{form}"
                names.append(name)
                bodies.append(OPEN.replace("NAME", name) + (NARROW if bits == 8 else SAME) + flag + tail)
    numbers = range(100, 100 + len(names))
    kernels = "".join(
        f"!{number} = !{{{SIGNATURE} @{name}, !0, !5}}\n" for number, name in zip(numbers, names, strict=True)
    )
    meta = "\n".join(line for line in BASE[BASE.index("!air.version") :].splitlines() if "@" not in line) + "\n"
    listed = ", ".join(f"!{number}" for number in numbers)
    text = HEAD + "\n".join(declares) + "\n\n" + "\n".join(bodies) + f"\n!air.kernel = !{{{listed}}}\n{meta}{kernels}"
    (HERE / "kernel.ll").write_text(text)
    (HERE / "names.txt").write_text("\n".join(names))
