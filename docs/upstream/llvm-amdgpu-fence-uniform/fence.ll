target triple = "amdgcn-amd-amdhsa"

declare float @llvm.arithmetic.fence.f32(float)

define amdgpu_kernel void @narrow(ptr addrspace(1) %out, float %a) {
  %value = fadd float %a, 0.0
  %kept = call float @llvm.arithmetic.fence.f32(float %value)
  %half = fptrunc float %kept to half
  store half %half, ptr addrspace(1) %out, align 2
  ret void
}
