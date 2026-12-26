# Intel's IGC reads the second of two narrowed doubles from the wrong register

IGC 2.43.9, compute runtime 26.44.40734.8, Arc Pro B70 (`bmg`, xe2_hpg) on loki, sub-group size 16. Where two doubles
become one pair of floats, the conversion of the second reads one register past the first double's start instead of two, so
the pair holds a value of another lane and nothing reports it. Two loads, for a kernel over `a` and `b`:

```
send.ugm (16|M0)  r5  r18 ...            the 16 doubles of a, in r5 and r6
send.ugm (16|M0)  r7  r20 ...            the 16 doubles of b, in r7 and r8
mov (16|M0)  r29.0<2>:f  r5.0<1;1,0>:df
mov (16|M0)  r31.0<2>:f  r6.0<1;1,0>:df  should read r7
```

It needs no krn: an OpenCL kernel with `intel_reqd_sub_group_size(16)` that stores `convert_float2` of a `double2`, or a
`float2` of two converted doubles, compiled by `ocloc compile -device bmg` and read with `ocloc disasm`, shows it. At size
32 the registers are right, and so are two separate stores of floats, a pair of two converted 64-bit integers and a pair
with one converted double. `narrow.spv` is the same kernel as krn wrote it:
`ocloc compile -file narrow.spv -spirv_input -device bmg`.

Found 2026-12-23 by `test_complex_forms.py`, where a complex128 value converted to complex64 lost its imaginary part. krn
writes the double's own sign bit over the float's (`_float_of_double`), an integer operation the two conversions cannot
be joined across.

## State

Not filed. Next: the same kernel on the newest IGC release, then an issue at intel/intel-graphics-compiler.
