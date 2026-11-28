; krn 0.0.1, kernel total, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

define void @total(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 2
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 3
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 5
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s0 = add i64 0, 1
  %x_s0 = add i64 0, 1
  %i.slot = alloca i64, !dbg !6
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !7
  %t.2 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !7
  %t.3 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !7
  %t.4 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.5 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.6 = mul i32 %t.2, %t.4, !dbg !7
  %t.7 = mul i32 %t.3, %t.4, !dbg !7
  %t.8 = mul i32 %t.7, %t.5, !dbg !7
  %t.9 = add i32 %t.1, %t.6, !dbg !7
  %t.10 = add i32 %t.9, %t.8, !dbg !7
  %t.11 = zext i32 %t.10 to i64, !dbg !7
  %t.12 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.13 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.14 = mul i32 %t.12, %t.13, !dbg !7
  %t.15 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.16 = mul i32 %t.14, %t.15, !dbg !7
  %t.17 = zext i32 %t.16 to i64, !dbg !7
  %t.18 = mul i64 %t.11, %t.17, !dbg !7
  %t.19 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !7
  %t.20 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !7
  %t.21 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !7
  %t.22 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.23 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.24 = mul i32 %t.20, %t.22, !dbg !7
  %t.25 = mul i32 %t.21, %t.22, !dbg !7
  %t.26 = mul i32 %t.25, %t.23, !dbg !7
  %t.27 = add i32 %t.19, %t.24, !dbg !7
  %t.28 = add i32 %t.27, %t.26, !dbg !7
  %t.29 = zext i32 %t.28 to i64, !dbg !7
  %t.30 = add i64 %t.18, %t.29, !dbg !7
  store i64 %t.30, i64* %i.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.head.31:
  %t.34 = load i64, i64* %i.slot, !dbg !7
  %t.35 = icmp slt i64 %t.34, %x_n0, !dbg !7
  br i1 %t.35, label %while.body.32, label %while.end.33, !dbg !7
while.body.32:
  %t.36 = mul i64 0, %out_s0, !dbg !8
  %t.37 = add i64 %out_off, %t.36, !dbg !8
  %t.38 = mul i64 %t.37, 4, !dbg !8
  %t.39 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.38, !dbg !8
  %t.40 = bitcast i8 addrspace(1)* %t.39 to float addrspace(1)*, !dbg !8
  %t.41 = load i64, i64* %i.slot, !dbg !8
  %t.42 = mul i64 %t.41, %x_s0, !dbg !8
  %t.43 = add i64 %x_off, %t.42, !dbg !8
  %t.44 = mul i64 %t.43, 4, !dbg !8
  %t.45 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.44, !dbg !8
  %t.46 = bitcast i8 addrspace(1)* %t.45 to float addrspace(1)*, !dbg !8
  %t.47 = load float, float addrspace(1)* %t.46, align 4, !dbg !8
  %t.48 = bitcast float addrspace(1)* %t.40 to i32 addrspace(1)*, !dbg !8
  br label %cas.retry.49, !dbg !8
cas.retry.49:
  %t.52 = phi i32 [ 0, %while.body.32 ], [ %t.51, %cas.retry.49 ], !dbg !8
  %t.53 = bitcast i32 %t.52 to float, !dbg !8
  %t.54 = fadd float %t.53, %t.47, !dbg !8
  %t.55 = bitcast float %t.54 to i32, !dbg !8
  %t.56 = cmpxchg i32 addrspace(1)* %t.48, i32 %t.52, i32 %t.55 monotonic monotonic, !dbg !8
  %t.51 = extractvalue { i32, i1 } %t.56, 0, !dbg !8
  %t.57 = extractvalue { i32, i1 } %t.56, 1, !dbg !8
  br i1 %t.57, label %cas.done.50, label %cas.retry.49, !dbg !8
cas.done.50:
  %t.58 = load i64, i64* %i.slot, !dbg !7
  %t.59 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.60 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.61 = mul i32 %t.59, %t.60, !dbg !7
  %t.62 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !7
  %t.63 = mul i32 %t.61, %t.62, !dbg !7
  %t.64 = zext i32 %t.63 to i64, !dbg !7
  %t.65 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.66 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.67 = mul i32 %t.65, %t.66, !dbg !7
  %t.68 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.69 = mul i32 %t.67, %t.68, !dbg !7
  %t.70 = zext i32 %t.69 to i64, !dbg !7
  %t.71 = mul i64 %t.64, %t.70, !dbg !7
  %t.72 = add i64 %t.58, %t.71, !dbg !7
  store i64 %t.72, i64* %i.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!air.kernel = !{!18}
!air.version = !{!19}
!air.language_version = !{!20}
!air.compile_options = !{!21, !22}
!llvm.module.flags = !{!23, !24, !25, !26, !27, !28, !29}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/GM_05_reduction/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/GM_05_reduction")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "total", scope: !1, file: !1, line: 10, type: !4, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 10, column: 1, scope: !5)
!7 = !DILocation(line: 11, column: 5, scope: !5)
!8 = !DILocation(line: 12, column: 9, scope: !5)
!9 = !{}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!11 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!12 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 48, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!13 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!14 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!15 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!16 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!17 = !{!10, !11, !12, !13, !14, !15, !16}
!18 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @total, !9, !17}
!19 = !{i32 2, i32 9, i32 0}
!20 = !{!"Metal", i32 4, i32 1, i32 0}
!21 = !{!"air.compile.denorms_disable"}
!22 = !{!"air.compile.fast_math_disable"}
!23 = !{i32 1, !"wchar_size", i32 4}
!24 = !{i32 7, !"air.max_device_buffers", i32 31}
!25 = !{i32 7, !"air.max_constant_buffers", i32 31}
!26 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!27 = !{i32 7, !"air.max_textures", i32 128}
!28 = !{i32 7, !"air.max_read_write_textures", i32 8}
!29 = !{i32 7, !"air.max_samplers", i32 16}
