
declare i64 @llvm.spv.thread.id.i64(i32)
declare i64 @llvm.spv.thread.id.in.group.i64(i32)
declare i64 @llvm.spv.group.id.i64(i32)
declare spir_func void @_Z22__spirv_ControlBarrieriii(i32, i32, i32)

define spir_kernel void @unary(ptr addrspace(1) noalias %x, ptr addrspace(1) noalias %y) {
entry:
  %g = call i64 @llvm.spv.thread.id.i64(i32 0)
  %px = getelementptr inbounds bfloat, ptr addrspace(1) %x, i64 %g
  %v = load bfloat, ptr addrspace(1) %px
  %r = fadd bfloat %v, %v
  %py = getelementptr inbounds bfloat, ptr addrspace(1) %y, i64 %g
  store bfloat %r, ptr addrspace(1) %py
  ret void
}
