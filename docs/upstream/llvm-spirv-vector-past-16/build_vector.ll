; A vector of 32 bytes put together from its elements, in an OpenCL kernel. 16 elements compile, 32 end the process.
target triple = "spirv64v1.5-unknown-unknown"

define spir_kernel void @fill(ptr addrspace(1) %out, i8 %low, i8 %high) {
  %first = insertelement <32 x i8> poison, i8 %low, i32 0
  %pair = insertelement <32 x i8> %first, i8 %high, i32 1
  %all = shufflevector <32 x i8> %pair, <32 x i8> poison, <32 x i32> <i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1>
  store <32 x i8> %all, ptr addrspace(1) %out, align 1
  ret void
}
