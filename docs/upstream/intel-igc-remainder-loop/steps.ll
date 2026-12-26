target triple = "spirv64-unknown-unknown"

declare spir_func i64 @_Z13get_global_idj(i32)

define spir_kernel void @steps(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out) {
entry:
  %id = call i64 @_Z13get_global_idj(i32 0)
  %pa0 = getelementptr i32, ptr addrspace(1) %a, i64 %id
  %pb0 = getelementptr i32, ptr addrspace(1) %b, i64 %id
  %a0 = load i32, ptr addrspace(1) %pa0, align 4
  %b0 = load i32, ptr addrspace(1) %pb0, align 4
  br label %loop0
loop0:
  %i0 = phi i32 [ 0, %entry ], [ %n0, %loop0 ]
  %x0 = phi i32 [ %a0, %entry ], [ %u0, %loop0 ]
  %y0 = phi i32 [ %b0, %entry ], [ %v0, %loop0 ]
  %z0 = icmp eq i32 %y0, 0
  %d0 = select i1 %z0, i32 1, i32 %y0
  %r0 = urem i32 %x0, %d0
  %u0 = select i1 %z0, i32 %x0, i32 %y0
  %v0 = select i1 %z0, i32 0, i32 %r0
  %n0 = add i32 %i0, 1
  %c0 = icmp ult i32 %n0, 96
  br i1 %c0, label %loop0, label %after0
after0:
  %po0 = getelementptr i32, ptr addrspace(1) %out, i64 %id
  store i32 %u0, ptr addrspace(1) %po0, align 4
  ret void
}
