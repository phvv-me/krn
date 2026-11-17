; krn 0.0.1, kernel combine_offsets, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

define void @combine_offsets(i8 addrspace(1)* noalias nocapture %out, i8 addrspace(1)* readonly nocapture %offsets, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
krn.entry:
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 0
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 2
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %offsets_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %offsets_n0.slot = getelementptr i64, i64 addrspace(2)* %offsets_n0.base, i64 3
  %offsets_n0 = load i64, i64 addrspace(2)* %offsets_n0.slot, align 8
  %offsets_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %offsets_off.slot = getelementptr i64, i64 addrspace(2)* %offsets_off.base, i64 5
  %offsets_off = load i64, i64 addrspace(2)* %offsets_off.slot, align 8
  %product.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %product.slot = getelementptr i64, i64 addrspace(2)* %product.base, i64 6
  %product = load i64, i64 addrspace(2)* %product.slot, align 8
  %offsets_s0 = add i64 0, 1
  %out_s0 = add i64 0, 1
  %i.slot = alloca i64, !dbg !6
  %chunk.slot = alloca i32, !dbg !6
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
  %t.31 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !8
  %t.32 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !8
  %t.33 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !8
  %t.34 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !8
  %t.35 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !8
  %t.36 = mul i32 %t.32, %t.34, !dbg !8
  %t.37 = mul i32 %t.33, %t.34, !dbg !8
  %t.38 = mul i32 %t.37, %t.35, !dbg !8
  %t.39 = add i32 %t.31, %t.36, !dbg !8
  %t.40 = add i32 %t.39, %t.38, !dbg !8
  store i32 %t.40, i32* %chunk.slot, !dbg !8
  %t.41 = load i64, i64* %i.slot, !dbg !9
  %t.42 = icmp ult i64 %t.41, %out_n0, !dbg !9
  %t.43 = load i32, i32* %chunk.slot, !dbg !9
  %t.44 = icmp ugt i32 %t.43, 0, !dbg !9
  %t.45 = and i1 %t.42, %t.44, !dbg !9
  br i1 %t.45, label %if.then.46, label %if.else.47, !dbg !9
if.then.46:
  %t.49 = load i64, i64* %i.slot, !dbg !10
  %t.50 = load i64, i64* %i.slot, !dbg !10
  %t.51 = mul i64 %t.50, %out_s0, !dbg !10
  %t.52 = add i64 %out_off, %t.51, !dbg !10
  %t.53 = mul i64 %t.52, 4, !dbg !10
  %t.54 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.53, !dbg !10
  %t.55 = bitcast i8 addrspace(1)* %t.54 to float addrspace(1)*, !dbg !10
  %t.56 = load float, float addrspace(1)* %t.55, align 4, !dbg !10
  %t.57 = load i32, i32* %chunk.slot, !dbg !10
  %t.58 = sub i32 %t.57, 1, !dbg !10
  %t.59 = zext i32 %t.58 to i64, !dbg !10
  %t.60 = mul i64 %t.59, %offsets_s0, !dbg !10
  %t.61 = add i64 %offsets_off, %t.60, !dbg !10
  %t.62 = mul i64 %t.61, 4, !dbg !10
  %t.63 = getelementptr i8, i8 addrspace(1)* %offsets, i64 %t.62, !dbg !10
  %t.64 = bitcast i8 addrspace(1)* %t.63 to float addrspace(1)*, !dbg !10
  %t.65 = load float, float addrspace(1)* %t.64, align 4, !dbg !10
  %t.66 = fadd float %t.56, %t.65, !dbg !10
  %t.67 = mul i64 %t.49, %out_s0, !dbg !10
  %t.68 = add i64 %out_off, %t.67, !dbg !10
  %t.69 = mul i64 %t.68, 4, !dbg !10
  %t.70 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.69, !dbg !10
  %t.71 = bitcast i8 addrspace(1)* %t.70 to float addrspace(1)*, !dbg !10
  store float %t.66, float addrspace(1)* %t.71, align 4, !dbg !10
  br label %if.end.48, !dbg !10
if.else.47:
  br label %if.end.48, !dbg !9
if.end.48:
  ret void, !dbg !6
}
!air.kernel = !{!20}
!air.version = !{!21}
!air.language_version = !{!22}
!air.compile_options = !{!23, !24}
!llvm.module.flags = !{!25, !26, !27, !28, !29, !30, !31}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/tensor_prefix.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "combine_offsets", scope: !1, file: !1, line: 52, type: !4, scopeLine: 52, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 52, column: 1, scope: !5)
!7 = !DILocation(line: 54, column: 5, scope: !5)
!8 = !DILocation(line: 55, column: 5, scope: !5)
!9 = !DILocation(line: 56, column: 5, scope: !5)
!10 = !DILocation(line: 60, column: 13, scope: !5)
!11 = !{}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 56, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!15 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!16 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!17 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!18 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!19 = !{!12, !13, !14, !15, !16, !17, !18}
!20 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @combine_offsets, !11, !19}
!21 = !{i32 2, i32 9, i32 0}
!22 = !{!"Metal", i32 4, i32 1, i32 0}
!23 = !{!"air.compile.denorms_disable"}
!24 = !{!"air.compile.fast_math_disable"}
!25 = !{i32 1, !"wchar_size", i32 4}
!26 = !{i32 7, !"air.max_device_buffers", i32 31}
!27 = !{i32 7, !"air.max_constant_buffers", i32 31}
!28 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!29 = !{i32 7, !"air.max_textures", i32 128}
!30 = !{i32 7, !"air.max_read_write_textures", i32 8}
!31 = !{i32 7, !"air.max_samplers", i32 16}
