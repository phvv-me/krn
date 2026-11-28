; krn 0.0.1, kernel map_binary-8815b415, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

define void @map_binary(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* readonly nocapture %y, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 2
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %y_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_n0.slot = getelementptr i64, i64 addrspace(2)* %y_n0.base, i64 3
  %y_n0 = load i64, i64 addrspace(2)* %y_n0.slot, align 8
  %y_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_off.slot = getelementptr i64, i64 addrspace(2)* %y_off.base, i64 5
  %y_off = load i64, i64 addrspace(2)* %y_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 6
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 8
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s0 = add i64 0, 1
  %y_s0 = add i64 0, 1
  %x_s0 = add i64 0, 1
  %i.slot = alloca i64, !dbg !6
  %a.slot = alloca float, !dbg !6
  %b.slot = alloca float, !dbg !6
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
  %t.35 = icmp slt i64 %t.34, %out_n0, !dbg !7
  br i1 %t.35, label %while.body.32, label %while.end.33, !dbg !7
while.body.32:
  %t.36 = load i64, i64* %i.slot, !dbg !8
  %t.37 = mul i64 %t.36, %x_s0, !dbg !8
  %t.38 = add i64 %x_off, %t.37, !dbg !8
  %t.39 = mul i64 %t.38, 4, !dbg !8
  %t.40 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.39, !dbg !8
  %t.41 = bitcast i8 addrspace(1)* %t.40 to float addrspace(1)*, !dbg !8
  %t.42 = load float, float addrspace(1)* %t.41, align 4, !dbg !8
  store float %t.42, float* %a.slot, !dbg !8
  %t.43 = load i64, i64* %i.slot, !dbg !9
  %t.44 = mul i64 %t.43, %y_s0, !dbg !9
  %t.45 = add i64 %y_off, %t.44, !dbg !9
  %t.46 = mul i64 %t.45, 4, !dbg !9
  %t.47 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.46, !dbg !9
  %t.48 = bitcast i8 addrspace(1)* %t.47 to float addrspace(1)*, !dbg !9
  %t.49 = load float, float addrspace(1)* %t.48, align 4, !dbg !9
  store float %t.49, float* %b.slot, !dbg !9
  %t.50 = load i64, i64* %i.slot, !dbg !10
  %t.51 = load float, float* %a.slot, !dbg !10
  %t.52 = load float, float* %b.slot, !dbg !10
  %t.53 = fadd float %t.51, %t.52, !dbg !10
  %t.54 = mul i64 %t.50, %out_s0, !dbg !10
  %t.55 = add i64 %out_off, %t.54, !dbg !10
  %t.56 = mul i64 %t.55, 4, !dbg !10
  %t.57 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.56, !dbg !10
  %t.58 = bitcast i8 addrspace(1)* %t.57 to float addrspace(1)*, !dbg !10
  store float %t.53, float addrspace(1)* %t.58, align 4, !dbg !10
  %t.59 = load i64, i64* %i.slot, !dbg !7
  %t.60 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.61 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.62 = mul i32 %t.60, %t.61, !dbg !7
  %t.63 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !7
  %t.64 = mul i32 %t.62, %t.63, !dbg !7
  %t.65 = zext i32 %t.64 to i64, !dbg !7
  %t.66 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.67 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.68 = mul i32 %t.66, %t.67, !dbg !7
  %t.69 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.70 = mul i32 %t.68, %t.69, !dbg !7
  %t.71 = zext i32 %t.70 to i64, !dbg !7
  %t.72 = mul i64 %t.65, %t.71, !dbg !7
  %t.73 = add i64 %t.59, %t.72, !dbg !7
  store i64 %t.73, i64* %i.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!air.kernel = !{!21}
!air.version = !{!22}
!air.language_version = !{!23}
!air.compile_options = !{!24, !25}
!llvm.module.flags = !{!26, !27, !28, !29, !30, !31, !32}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/tensor_elementwise.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "map_binary", scope: !1, file: !1, line: 29, type: !4, scopeLine: 29, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 29, column: 1, scope: !5)
!7 = !DILocation(line: 30, column: 5, scope: !5)
!8 = !DILocation(line: 31, column: 21, scope: !5)
!9 = !DILocation(line: 31, column: 34, scope: !5)
!10 = !DILocation(line: 31, column: 9, scope: !5)
!11 = !{}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!15 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 72, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!16 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!17 = !{i32 5, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!18 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!19 = !{i32 7, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!20 = !{!12, !13, !14, !15, !16, !17, !18, !19}
!21 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @map_binary, !11, !20}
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
