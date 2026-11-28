; krn 0.0.1, kernel cumsum_rows-309a696e, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

define void @cumsum_rows(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n1.slot = getelementptr i64, i64 addrspace(2)* %x_n1.base, i64 1
  %x_n1 = load i64, i64 addrspace(2)* %x_n1.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 4
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 5
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n1.slot = getelementptr i64, i64 addrspace(2)* %out_n1.base, i64 6
  %out_n1 = load i64, i64 addrspace(2)* %out_n1.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 9
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s1 = add i64 0, 1
  %out_s0 = mul i64 %out_s1, %out_n1
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %r.slot = alloca i64, !dbg !6
  %total.slot = alloca float, !dbg !6
  %_stop_2.slot = alloca i64, !dbg !6
  %c.slot = alloca i64, !dbg !6
  %krn.count.36.slot = alloca i64, !dbg !6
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
  store i64 %t.30, i64* %r.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.head.31:
  %t.34 = load i64, i64* %r.slot, !dbg !7
  %t.35 = icmp slt i64 %t.34, %x_n0, !dbg !7
  br i1 %t.35, label %while.body.32, label %while.end.33, !dbg !7
while.body.32:
  store float 0x0000000000000000, float* %total.slot, !dbg !8
  store i64 %x_n1, i64* %_stop_2.slot, !dbg !9
  store i64 0, i64* %krn.count.36.slot, !dbg !9
  %t.37 = load i64, i64* %_stop_2.slot, !dbg !9
  br label %for.head.38, !dbg !9
for.head.38:
  %t.41 = load i64, i64* %krn.count.36.slot, !dbg !9
  %t.42 = icmp slt i64 %t.41, %t.37, !dbg !9
  br i1 %t.42, label %for.body.39, label %for.end.40, !dbg !9
for.body.39:
  %t.43 = load i64, i64* %krn.count.36.slot, !dbg !9
  store i64 %t.43, i64* %c.slot, !dbg !9
  %t.44 = load float, float* %total.slot, !dbg !10
  %t.45 = load i64, i64* %r.slot, !dbg !10
  %t.46 = load i64, i64* %c.slot, !dbg !10
  %t.47 = mul i64 %t.45, %x_s0, !dbg !10
  %t.48 = add i64 %x_off, %t.47, !dbg !10
  %t.49 = mul i64 %t.46, %x_s1, !dbg !10
  %t.50 = add i64 %t.48, %t.49, !dbg !10
  %t.51 = mul i64 %t.50, 4, !dbg !10
  %t.52 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.51, !dbg !10
  %t.53 = bitcast i8 addrspace(1)* %t.52 to float addrspace(1)*, !dbg !10
  %t.54 = load float, float addrspace(1)* %t.53, align 4, !dbg !10
  %t.55 = fadd float %t.44, %t.54, !dbg !10
  store float %t.55, float* %total.slot, !dbg !10
  %t.56 = load i64, i64* %r.slot, !dbg !11
  %t.57 = load i64, i64* %c.slot, !dbg !11
  %t.58 = load float, float* %total.slot, !dbg !11
  %t.59 = mul i64 %t.56, %out_s0, !dbg !11
  %t.60 = add i64 %out_off, %t.59, !dbg !11
  %t.61 = mul i64 %t.57, %out_s1, !dbg !11
  %t.62 = add i64 %t.60, %t.61, !dbg !11
  %t.63 = mul i64 %t.62, 4, !dbg !11
  %t.64 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.63, !dbg !11
  %t.65 = bitcast i8 addrspace(1)* %t.64 to float addrspace(1)*, !dbg !11
  store float %t.58, float addrspace(1)* %t.65, align 4, !dbg !11
  %t.66 = load i64, i64* %krn.count.36.slot, !dbg !11
  %t.67 = add i64 %t.66, 1, !dbg !11
  store i64 %t.67, i64* %krn.count.36.slot, !dbg !11
  br label %for.head.38, !dbg !11
for.end.40:
  %t.68 = load i64, i64* %r.slot, !dbg !7
  %t.69 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.70 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.71 = mul i32 %t.69, %t.70, !dbg !7
  %t.72 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !7
  %t.73 = mul i32 %t.71, %t.72, !dbg !7
  %t.74 = zext i32 %t.73 to i64, !dbg !7
  %t.75 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.76 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.77 = mul i32 %t.75, %t.76, !dbg !7
  %t.78 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.79 = mul i32 %t.77, %t.78, !dbg !7
  %t.80 = zext i32 %t.79 to i64, !dbg !7
  %t.81 = mul i64 %t.74, %t.80, !dbg !7
  %t.82 = add i64 %t.68, %t.81, !dbg !7
  store i64 %t.82, i64* %r.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!air.kernel = !{!21}
!air.version = !{!22}
!air.language_version = !{!23}
!air.compile_options = !{!24, !25}
!llvm.module.flags = !{!26, !27, !28, !29, !30, !31, !32}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_089_cumsum/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_089_cumsum")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "cumsum_rows", scope: !1, file: !1, line: 13, type: !4, scopeLine: 13, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 13, column: 1, scope: !5)
!7 = !DILocation(line: 14, column: 5, scope: !5)
!8 = !DILocation(line: 15, column: 9, scope: !5)
!9 = !DILocation(line: 16, column: 9, scope: !5)
!10 = !DILocation(line: 17, column: 13, scope: !5)
!11 = !DILocation(line: 18, column: 13, scope: !5)
!12 = !{}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!15 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!16 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!17 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!18 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!19 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!20 = !{!13, !14, !15, !16, !17, !18, !19}
!21 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @cumsum_rows, !12, !20}
!22 = !{i32 2, i32 9, i32 0}
!23 = !{!"Metal", i32 4, i32 1, i32 0}
!24 = !{!"air.compile.denorms_disable"}
!25 = !{!"air.compile.fast_math_disable"}
!26 = !{i32 1, !"wchar_size", i32 4}
!27 = !{i32 7, !"air.max_device_buffers", i32 31}
!28 = !{i32 7, !"air.max_constant_buffers", i32 31}
!29 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!30 = !{i32 7, !"air.max_textures", i32 128}
!31 = !{i32 7, !"air.max_read_write_textures", i32 8}
!32 = !{i32 7, !"air.max_samplers", i32 16}
