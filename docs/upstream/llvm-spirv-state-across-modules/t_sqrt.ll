target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64v1.5-unknown-unknown"

declare float @llvm.sqrt.f32(float)

define spir_kernel void @k(ptr addrspace(1) %x, ptr addrspace(1) %out) {
entry:
  %v = load float, ptr addrspace(1) %x, align 4
  %r = call float @llvm.sqrt.f32(float %v)
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}
