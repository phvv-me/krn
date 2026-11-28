; krn 0.0.1, kernel log_softmax_rows, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
declare float @air.exp.f32(float)
declare float @air.log.f32(float)

define void @log_softmax_rows(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %y, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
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
  %y_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_n0.slot = getelementptr i64, i64 addrspace(2)* %y_n0.base, i64 5
  %y_n0 = load i64, i64 addrspace(2)* %y_n0.slot, align 8
  %y_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_n1.slot = getelementptr i64, i64 addrspace(2)* %y_n1.base, i64 6
  %y_n1 = load i64, i64 addrspace(2)* %y_n1.slot, align 8
  %y_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_off.slot = getelementptr i64, i64 addrspace(2)* %y_off.base, i64 9
  %y_off = load i64, i64 addrspace(2)* %y_off.slot, align 8
  %y_s1 = add i64 0, 1
  %y_s0 = mul i64 %y_s1, %y_n1
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %r.slot = alloca i64, !dbg !6
  %peak.slot = alloca float, !dbg !6
  %total.slot = alloca float, !dbg !6
  %_stop_2.slot = alloca i64, !dbg !6
  %c.slot = alloca i64, !dbg !6
  %krn.count.45.slot = alloca i64, !dbg !6
  %new.slot = alloca float, !dbg !6
  %_stop_3_2.slot = alloca i64, !dbg !6
  %c_2.slot = alloca i64, !dbg !6
  %krn.count.91.slot = alloca i64, !dbg !6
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
  %t.36 = load i64, i64* %r.slot, !dbg !8
  %t.37 = mul i64 %t.36, %x_s0, !dbg !8
  %t.38 = add i64 %x_off, %t.37, !dbg !8
  %t.39 = mul i64 0, %x_s1, !dbg !8
  %t.40 = add i64 %t.38, %t.39, !dbg !8
  %t.41 = mul i64 %t.40, 4, !dbg !8
  %t.42 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.41, !dbg !8
  %t.43 = bitcast i8 addrspace(1)* %t.42 to float addrspace(1)*, !dbg !8
  %t.44 = load float, float addrspace(1)* %t.43, align 4, !dbg !8
  store float %t.44, float* %peak.slot, !dbg !8
  store float 0x0000000000000000, float* %total.slot, !dbg !9
  store i64 %x_n1, i64* %_stop_2.slot, !dbg !10
  store i64 0, i64* %krn.count.45.slot, !dbg !10
  %t.46 = load i64, i64* %_stop_2.slot, !dbg !10
  br label %for.head.47, !dbg !10
for.head.47:
  %t.50 = load i64, i64* %krn.count.45.slot, !dbg !10
  %t.51 = icmp slt i64 %t.50, %t.46, !dbg !10
  br i1 %t.51, label %for.body.48, label %for.end.49, !dbg !10
for.body.48:
  %t.52 = load i64, i64* %krn.count.45.slot, !dbg !10
  store i64 %t.52, i64* %c.slot, !dbg !10
  %t.53 = load float, float* %peak.slot, !dbg !11
  %t.54 = load i64, i64* %r.slot, !dbg !11
  %t.55 = load i64, i64* %c.slot, !dbg !11
  %t.56 = mul i64 %t.54, %x_s0, !dbg !11
  %t.57 = add i64 %x_off, %t.56, !dbg !11
  %t.58 = mul i64 %t.55, %x_s1, !dbg !11
  %t.59 = add i64 %t.57, %t.58, !dbg !11
  %t.60 = mul i64 %t.59, 4, !dbg !11
  %t.61 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.60, !dbg !11
  %t.62 = bitcast i8 addrspace(1)* %t.61 to float addrspace(1)*, !dbg !11
  %t.63 = load float, float addrspace(1)* %t.62, align 4, !dbg !11
  %t.64 = fcmp ogt float %t.53, %t.63, !dbg !11
  %t.65 = fcmp une float %t.53, %t.53, !dbg !11
  %t.66 = or i1 %t.64, %t.65, !dbg !11
  %t.67 = select i1 %t.66, float %t.53, float %t.63, !dbg !11
  store float %t.67, float* %new.slot, !dbg !11
  %t.68 = load float, float* %total.slot, !dbg !12
  %t.69 = load float, float* %peak.slot, !dbg !12
  %t.70 = load float, float* %new.slot, !dbg !12
  %t.71 = fsub float %t.69, %t.70, !dbg !12
  %t.72 = call float @air.exp.f32(float %t.71), !dbg !12
  %t.73 = fmul float %t.68, %t.72, !dbg !12
  %t.74 = load i64, i64* %r.slot, !dbg !12
  %t.75 = load i64, i64* %c.slot, !dbg !12
  %t.76 = mul i64 %t.74, %x_s0, !dbg !12
  %t.77 = add i64 %x_off, %t.76, !dbg !12
  %t.78 = mul i64 %t.75, %x_s1, !dbg !12
  %t.79 = add i64 %t.77, %t.78, !dbg !12
  %t.80 = mul i64 %t.79, 4, !dbg !12
  %t.81 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.80, !dbg !12
  %t.82 = bitcast i8 addrspace(1)* %t.81 to float addrspace(1)*, !dbg !12
  %t.83 = load float, float addrspace(1)* %t.82, align 4, !dbg !12
  %t.84 = load float, float* %new.slot, !dbg !12
  %t.85 = fsub float %t.83, %t.84, !dbg !12
  %t.86 = call float @air.exp.f32(float %t.85), !dbg !12
  %t.87 = fadd float %t.73, %t.86, !dbg !12
  store float %t.87, float* %total.slot, !dbg !12
  %t.88 = load float, float* %new.slot, !dbg !13
  store float %t.88, float* %peak.slot, !dbg !13
  %t.89 = load i64, i64* %krn.count.45.slot, !dbg !13
  %t.90 = add i64 %t.89, 1, !dbg !13
  store i64 %t.90, i64* %krn.count.45.slot, !dbg !13
  br label %for.head.47, !dbg !13
for.end.49:
  store i64 %x_n1, i64* %_stop_3_2.slot, !dbg !14
  store i64 0, i64* %krn.count.91.slot, !dbg !14
  %t.92 = load i64, i64* %_stop_3_2.slot, !dbg !14
  br label %for.head.93, !dbg !14
for.head.93:
  %t.96 = load i64, i64* %krn.count.91.slot, !dbg !14
  %t.97 = icmp slt i64 %t.96, %t.92, !dbg !14
  br i1 %t.97, label %for.body.94, label %for.end.95, !dbg !14
for.body.94:
  %t.98 = load i64, i64* %krn.count.91.slot, !dbg !14
  store i64 %t.98, i64* %c_2.slot, !dbg !14
  %t.99 = load i64, i64* %r.slot, !dbg !15
  %t.100 = load i64, i64* %c_2.slot, !dbg !15
  %t.101 = load i64, i64* %r.slot, !dbg !15
  %t.102 = load i64, i64* %c_2.slot, !dbg !15
  %t.103 = mul i64 %t.101, %x_s0, !dbg !15
  %t.104 = add i64 %x_off, %t.103, !dbg !15
  %t.105 = mul i64 %t.102, %x_s1, !dbg !15
  %t.106 = add i64 %t.104, %t.105, !dbg !15
  %t.107 = mul i64 %t.106, 4, !dbg !15
  %t.108 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.107, !dbg !15
  %t.109 = bitcast i8 addrspace(1)* %t.108 to float addrspace(1)*, !dbg !15
  %t.110 = load float, float addrspace(1)* %t.109, align 4, !dbg !15
  %t.111 = load float, float* %peak.slot, !dbg !15
  %t.112 = fsub float %t.110, %t.111, !dbg !15
  %t.113 = load float, float* %total.slot, !dbg !15
  %t.114 = call float @air.log.f32(float %t.113), !dbg !15
  %t.115 = fsub float %t.112, %t.114, !dbg !15
  %t.116 = mul i64 %t.99, %y_s0, !dbg !15
  %t.117 = add i64 %y_off, %t.116, !dbg !15
  %t.118 = mul i64 %t.100, %y_s1, !dbg !15
  %t.119 = add i64 %t.117, %t.118, !dbg !15
  %t.120 = mul i64 %t.119, 4, !dbg !15
  %t.121 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.120, !dbg !15
  %t.122 = bitcast i8 addrspace(1)* %t.121 to float addrspace(1)*, !dbg !15
  store float %t.115, float addrspace(1)* %t.122, align 4, !dbg !15
  %t.123 = load i64, i64* %krn.count.91.slot, !dbg !15
  %t.124 = add i64 %t.123, 1, !dbg !15
  store i64 %t.124, i64* %krn.count.91.slot, !dbg !15
  br label %for.head.93, !dbg !15
for.end.95:
  %t.125 = load i64, i64* %r.slot, !dbg !7
  %t.126 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.127 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.128 = mul i32 %t.126, %t.127, !dbg !7
  %t.129 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !7
  %t.130 = mul i32 %t.128, %t.129, !dbg !7
  %t.131 = zext i32 %t.130 to i64, !dbg !7
  %t.132 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.133 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.134 = mul i32 %t.132, %t.133, !dbg !7
  %t.135 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.136 = mul i32 %t.134, %t.135, !dbg !7
  %t.137 = zext i32 %t.136 to i64, !dbg !7
  %t.138 = mul i64 %t.131, %t.137, !dbg !7
  %t.139 = add i64 %t.125, %t.138, !dbg !7
  store i64 %t.139, i64* %r.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!air.kernel = !{!25}
!air.version = !{!26}
!air.language_version = !{!27}
!air.compile_options = !{!28, !29}
!llvm.module.flags = !{!30, !31, !32, !33, !34, !35, !36}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_024_log_softmax/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_024_log_softmax")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "log_softmax_rows", scope: !1, file: !1, line: 12, type: !4, scopeLine: 12, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 12, column: 1, scope: !5)
!7 = !DILocation(line: 13, column: 5, scope: !5)
!8 = !DILocation(line: 14, column: 9, scope: !5)
!9 = !DILocation(line: 15, column: 9, scope: !5)
!10 = !DILocation(line: 16, column: 9, scope: !5)
!11 = !DILocation(line: 17, column: 13, scope: !5)
!12 = !DILocation(line: 18, column: 13, scope: !5)
!13 = !DILocation(line: 19, column: 13, scope: !5)
!14 = !DILocation(line: 20, column: 9, scope: !5)
!15 = !DILocation(line: 21, column: 13, scope: !5)
!16 = !{}
!17 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!18 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!19 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!20 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!21 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!22 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!23 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!24 = !{!17, !18, !19, !20, !21, !22, !23}
!25 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @log_softmax_rows, !16, !24}
!26 = !{i32 2, i32 9, i32 0}
!27 = !{!"Metal", i32 4, i32 1, i32 0}
!28 = !{!"air.compile.denorms_disable"}
!29 = !{!"air.compile.fast_math_disable"}
!30 = !{i32 1, !"wchar_size", i32 4}
!31 = !{i32 7, !"air.max_device_buffers", i32 31}
!32 = !{i32 7, !"air.max_constant_buffers", i32 31}
!33 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!34 = !{i32 7, !"air.max_textures", i32 128}
!35 = !{i32 7, !"air.max_read_write_textures", i32 8}
!36 = !{i32 7, !"air.max_samplers", i32 16}
