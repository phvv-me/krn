target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64v1.5-unknown-unknown"
@shared.35 = internal addrspace(3) global [2112 x float] undef, align 16
declare i64 @llvm.spv.thread.id.in.group.i64(i32)
declare i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32)
declare i64 @llvm.spv.group.id.i64(i32)
declare void @_Z22__spirv_ControlBarrieriii(i32, i32, i32) convergent nounwind

define spir_kernel void @copy_matrix(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0, i64 %x_s1, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_s0.arg, i64 %out_s1.arg, i64 %out_off, i64 %height, i64 %width) !intel_reqd_sub_group_size !{i32 16} !dbg !5 {
krn.entry:
  %out_s1 = add i64 0, 1
  %out_s0 = mul i64 %out_s1, %out_n1
  %t.1 = call i64 @llvm.spv.thread.id.in.group.i64(i32 0), !dbg !6
  %t.2 = trunc i64 %t.1 to i32, !dbg !6
  %t.3 = call i64 @llvm.spv.thread.id.in.group.i64(i32 1), !dbg !6
  %t.4 = trunc i64 %t.3 to i32, !dbg !6
  %t.5 = call i64 @llvm.spv.thread.id.in.group.i64(i32 2), !dbg !6
  %t.6 = trunc i64 %t.5 to i32, !dbg !6
  %t.7 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 0), !dbg !6
  %t.8 = trunc i64 %t.7 to i32, !dbg !6
  %t.9 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 1), !dbg !6
  %t.10 = trunc i64 %t.9 to i32, !dbg !6
  %t.11 = mul i32 %t.4, %t.8, !dbg !6
  %t.12 = mul i32 %t.6, %t.8, !dbg !6
  %t.13 = mul i32 %t.12, %t.10, !dbg !6
  %t.14 = add i32 %t.2, %t.11, !dbg !6
  %t.15 = add i32 %t.14, %t.13, !dbg !6
  %t.16 = call i64 @llvm.spv.group.id.i64(i32 1), !dbg !7
  %t.17 = trunc i64 %t.16 to i32, !dbg !7
  %t.18 = zext i32 %t.17 to i64, !dbg !7
  %t.19 = mul i64 %t.18, 32, !dbg !7
  %t.20 = call i64 @llvm.spv.group.id.i64(i32 0), !dbg !7
  %t.21 = trunc i64 %t.20 to i32, !dbg !7
  %t.22 = zext i32 %t.21 to i64, !dbg !7
  %t.23 = mul i64 %t.22, 64, !dbg !7
  call void @_Z22__spirv_ControlBarrieriii(i32 2, i32 2, i32 776), !dbg !8
  br label %for.head.24, !dbg !8
for.head.24:
  %t.28 = phi i64 [ 0, %krn.entry ], [ %t.62, %if.end.53 ], !dbg !8
  %t.29 = icmp slt i64 %t.28, 16, !dbg !8
  br i1 %t.29, label %for.body.25, label %for.end.26, !dbg !8
for.body.25:
  %t.30 = trunc i64 %t.28 to i32, !dbg !8
  %t.31 = mul nsw i32 %t.30, 4, !dbg !8
  %t.32 = and i32 %t.15, 31, !dbg !8
  %t.33 = ashr i32 %t.15, 5, !dbg !8
  %t.34 = add nsw i32 %t.31, %t.33, !dbg !8
  %t.35 = trunc i64 %x_off to i32, !dbg !8
  %t.36 = trunc i64 %t.19 to i32, !dbg !8
  %t.37 = add nsw i32 %t.36, %t.32, !dbg !8
  %t.38 = trunc i64 %x_n0 to i32, !dbg !8
  %t.39 = icmp slt i32 %t.37, %t.38, !dbg !8
  %t.40 = trunc i64 %x_s0 to i32, !dbg !8
  %t.41 = mul nsw i32 %t.37, %t.40, !dbg !8
  %t.42 = add nsw i32 %t.35, %t.41, !dbg !8
  %t.43 = trunc i64 %t.23 to i32, !dbg !8
  %t.44 = add nsw i32 %t.43, %t.34, !dbg !8
  %t.45 = trunc i64 %x_n1 to i32, !dbg !8
  %t.46 = icmp slt i32 %t.44, %t.45, !dbg !8
  %t.47 = trunc i64 %x_s1 to i32, !dbg !8
  %t.48 = mul nsw i32 %t.44, %t.47, !dbg !8
  %t.49 = add nsw i32 %t.42, %t.48, !dbg !8
  %t.50 = and i1 %t.39, %t.46, !dbg !8
  br i1 %t.50, label %if.then.51, label %if.else.52, !dbg !8
if.then.51:
  %t.54 = sext i32 %t.49 to i64, !dbg !8
  %t.55 = getelementptr float, ptr addrspace(1) %x, i64 %t.54, !dbg !8
  %t.56 = load float, ptr addrspace(1) %t.55, align 4, !dbg !8
  br label %if.end.53, !dbg !8
if.else.52:
  br label %if.end.53, !dbg !8
if.end.53:
  %t.57 = phi float [ %t.56, %if.then.51 ], [ 0x0000000000000000, %if.else.52 ], !dbg !8
  %t.58 = mul i32 %t.34, 33, !dbg !8
  %t.59 = add i32 %t.58, %t.32, !dbg !8
  %t.60 = sext i32 %t.59 to i64, !dbg !8
  %t.61 = getelementptr float, ptr addrspace(3) @shared.35, i64 %t.60, !dbg !8
  store float %t.57, ptr addrspace(3) %t.61, align 4, !dbg !8
  %t.62 = add i64 %t.28, 1, !dbg !8
  br label %for.head.24, !llvm.loop !10, !dbg !8
for.end.26:
  call void @_Z22__spirv_ControlBarrieriii(i32 2, i32 2, i32 776), !dbg !8
  br label %for.head.63, !dbg !11
for.head.63:
  %t.67 = phi i64 [ 0, %for.end.26 ], [ %t.106, %if.end.103 ], !dbg !11
  %t.68 = icmp slt i64 %t.67, 16, !dbg !11
  br i1 %t.68, label %for.body.64, label %for.end.65, !dbg !11
for.body.64:
  %t.69 = trunc i64 %t.67 to i32, !dbg !11
  %t.70 = mul nsw i32 %t.69, 2, !dbg !11
  %t.71 = and i32 %t.15, 63, !dbg !11
  %t.72 = ashr i32 %t.15, 6, !dbg !11
  %t.73 = add nsw i32 %t.70, %t.72, !dbg !11
  %t.74 = mul i32 %t.71, 33, !dbg !11
  %t.75 = add i32 %t.74, %t.73, !dbg !11
  %t.76 = sext i32 %t.75 to i64, !dbg !11
  %t.77 = getelementptr float, ptr addrspace(3) @shared.35, i64 %t.76, !dbg !11
  %t.78 = load float, ptr addrspace(3) %t.77, align 4, !dbg !11
  %t.79 = trunc i64 %t.19 to i32, !dbg !8
  %t.80 = add nsw i32 %t.79, %t.73, !dbg !8
  %t.81 = trunc i64 %x_n0 to i32, !dbg !8
  %t.82 = icmp slt i32 %t.80, %t.81, !dbg !8
  %t.83 = trunc i64 %t.23 to i32, !dbg !8
  %t.84 = add nsw i32 %t.83, %t.71, !dbg !8
  %t.85 = trunc i64 %x_n1 to i32, !dbg !8
  %t.86 = icmp slt i32 %t.84, %t.85, !dbg !8
  %t.87 = and i1 %t.82, %t.86, !dbg !8
  %t.88 = trunc i64 %out_off to i32, !dbg !11
  %t.89 = trunc i64 %out_n0 to i32, !dbg !11
  %t.90 = icmp slt i32 %t.80, %t.89, !dbg !11
  %t.91 = trunc i64 %out_s0 to i32, !dbg !11
  %t.92 = mul nsw i32 %t.80, %t.91, !dbg !11
  %t.93 = add nsw i32 %t.88, %t.92, !dbg !11
  %t.94 = trunc i64 %out_n1 to i32, !dbg !11
  %t.95 = icmp slt i32 %t.84, %t.94, !dbg !11
  %t.96 = trunc i64 %out_s1 to i32, !dbg !11
  %t.97 = mul nsw i32 %t.84, %t.96, !dbg !11
  %t.98 = add nsw i32 %t.93, %t.97, !dbg !11
  %t.99 = and i1 %t.87, %t.90, !dbg !11
  %t.100 = and i1 %t.99, %t.95, !dbg !11
  br i1 %t.100, label %if.then.101, label %if.else.102, !dbg !11
if.then.101:
  %t.104 = sext i32 %t.98 to i64, !dbg !11
  %t.105 = getelementptr float, ptr addrspace(1) %out, i64 %t.104, !dbg !11
  store float %t.78, ptr addrspace(1) %t.105, align 4, !dbg !11
  br label %if.end.103, !dbg !11
if.else.102:
  br label %if.end.103, !dbg !11
if.end.103:
  %t.106 = add i64 %t.67, 1, !dbg !11
  br label %for.head.63, !llvm.loop !13, !dbg !11
for.end.65:
  ret void, !dbg !6
}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!1 = !DIFile(filename: "/home/pedro/krn-1210-f/src/krn/lib/tensor_copy.py", directory: "/home/pedro/krn-1210-f/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "copy_matrix", scope: !1, file: !1, line: 15, type: !4, scopeLine: 15, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 15, column: 1, scope: !5)
!7 = !DILocation(line: 16, column: 18, scope: !5)
!8 = !DILocation(line: 17, column: 23, scope: !5)
!9 = !{!"llvm.loop.unroll.full"}
!10 = distinct !{!10, !9}
!11 = !DILocation(line: 17, column: 5, scope: !5)
!12 = !{!"llvm.loop.unroll.full"}
!13 = distinct !{!13, !12}
