; krn 0.0.1, kernel new_gelu-34a3bf58, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
declare float @air.tanh.f32(float)

define void @new_gelu(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %y, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) !dbg !5 {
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
  %y_s0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_s0.slot = getelementptr i64, i64 addrspace(2)* %y_s0.base, i64 7
  %y_s0 = load i64, i64 addrspace(2)* %y_s0.slot, align 8
  %y_s1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_s1.slot = getelementptr i64, i64 addrspace(2)* %y_s1.base, i64 8
  %y_s1 = load i64, i64 addrspace(2)* %y_s1.slot, align 8
  %y_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_off.slot = getelementptr i64, i64 addrspace(2)* %y_off.base, i64 9
  %y_off = load i64, i64 addrspace(2)* %y_off.slot, align 8
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %cs_start.slot = alloca i64, !dbg !6
  %krn.count.1.slot = alloca i64, !dbg !6
  %v.box0.low.slot = alloca i64, !dbg !6
  %v.box0.high.slot = alloca i64, !dbg !6
  %v.box1.low.slot = alloca i64, !dbg !6
  %v.box1.high.slot = alloca i64, !dbg !6
  %krn.count.35.slot = alloca i64, !dbg !6
  %krn.count.84.slot = alloca i64, !dbg !6
  %v.slot = alloca [32 x float], !dbg !6
  %v.valid.slot = alloca [32 x i1], !dbg !6
  %v.local = bitcast [32 x float]* %v.slot to float*, !dbg !6
  %v.valid.local = bitcast [32 x i1]* %v.valid.slot to i1*, !dbg !6
  store i64 0, i64* %krn.count.1.slot, !dbg !7
  br label %for.head.2, !dbg !7
for.head.2:
  %t.5 = load i64, i64* %krn.count.1.slot, !dbg !7
  %t.6 = icmp slt i64 %t.5, %x_n1, !dbg !7
  br i1 %t.6, label %for.body.3, label %for.end.4, !dbg !7
for.body.3:
  %t.7 = load i64, i64* %krn.count.1.slot, !dbg !7
  store i64 %t.7, i64* %cs_start.slot, !dbg !7
  %t.8 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !8
  %t.9 = zext i32 %t.8 to i64, !dbg !8
  %t.10 = mul i64 %t.9, 4, !dbg !8
  %t.11 = icmp slt i64 %t.10, 0, !dbg !8
  %t.12 = sub i64 0, %t.10, !dbg !8
  %t.13 = select i1 %t.11, i64 %t.12, i64 0, !dbg !8
  %t.14 = sub i64 %x_n0, %t.10, !dbg !8
  %t.15 = icmp slt i64 4, %t.14, !dbg !8
  %t.16 = select i1 %t.15, i64 4, i64 %t.14, !dbg !8
  %t.17 = load i64, i64* %cs_start.slot, !dbg !8
  %t.18 = icmp slt i64 %t.17, 0, !dbg !8
  %t.19 = sub i64 0, %t.17, !dbg !8
  %t.20 = select i1 %t.18, i64 %t.19, i64 0, !dbg !8
  %t.21 = sub i64 %x_n1, %t.17, !dbg !8
  %t.22 = icmp slt i64 1024, %t.21, !dbg !8
  %t.23 = select i1 %t.22, i64 1024, i64 %t.21, !dbg !8
  store i64 %t.13, i64* %v.box0.low.slot, !dbg !8
  store i64 %t.16, i64* %v.box0.high.slot, !dbg !8
  store i64 %t.20, i64* %v.box1.low.slot, !dbg !8
  store i64 %t.23, i64* %v.box1.high.slot, !dbg !8
  %t.24 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !8
  %t.25 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !8
  %t.26 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !8
  %t.27 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !8
  %t.28 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !8
  %t.29 = mul i32 %t.25, %t.27, !dbg !8
  %t.30 = mul i32 %t.26, %t.27, !dbg !8
  %t.31 = mul i32 %t.30, %t.28, !dbg !8
  %t.32 = add i32 %t.24, %t.29, !dbg !8
  %t.33 = add i32 %t.32, %t.31, !dbg !8
  %t.34 = zext i32 %t.33 to i64, !dbg !8
  store i64 0, i64* %krn.count.35.slot, !dbg !8
  br label %count.head.36, !dbg !8
count.head.36:
  %t.39 = load i64, i64* %krn.count.35.slot, !dbg !8
  %t.40 = icmp slt i64 %t.39, 32, !dbg !8
  br i1 %t.40, label %count.body.37, label %count.end.38, !dbg !8
count.body.37:
  %t.41 = load i64, i64* %krn.count.35.slot, !dbg !8
  %t.42 = mul i64 %t.41, 128, !dbg !8
  %t.43 = add i64 %t.34, %t.42, !dbg !8
  %t.44 = icmp ult i64 %t.43, 4096, !dbg !8
  %t.45 = select i1 %t.44, i64 %t.43, i64 4095, !dbg !8
  %t.46 = urem i64 %t.45, 1024, !dbg !8
  %t.47 = udiv i64 %t.45, 1024, !dbg !8
  %t.48 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !8
  %t.49 = zext i32 %t.48 to i64, !dbg !8
  %t.50 = mul i64 %t.49, 4, !dbg !8
  %t.51 = add i64 %t.50, %t.47, !dbg !8
  %t.52 = icmp ult i64 %t.51, %x_n0, !dbg !8
  %t.53 = load i64, i64* %cs_start.slot, !dbg !8
  %t.54 = add i64 %t.53, %t.46, !dbg !8
  %t.55 = icmp ult i64 %t.54, %x_n1, !dbg !8
  %t.56 = and i1 %t.52, %t.55, !dbg !8
  br i1 %t.56, label %tile.load.57, label %tile.miss.58, !dbg !8
tile.load.57:
  %t.60 = mul i64 %t.51, %x_s0, !dbg !8
  %t.61 = add i64 %x_off, %t.60, !dbg !8
  %t.62 = mul i64 %t.54, %x_s1, !dbg !8
  %t.63 = add i64 %t.61, %t.62, !dbg !8
  %t.64 = mul i64 %t.63, 4, !dbg !8
  %t.65 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.64, !dbg !8
  %t.66 = bitcast i8 addrspace(1)* %t.65 to float addrspace(1)*, !dbg !8
  %t.67 = load float, float addrspace(1)* %t.66, align 4, !dbg !8
  br label %tile.end.59, !dbg !8
tile.miss.58:
  br label %tile.end.59, !dbg !8
tile.end.59:
  %t.68 = phi float [ %t.67, %tile.load.57 ], [ 0x0000000000000000, %tile.miss.58 ], !dbg !8
  %t.69 = getelementptr float, float* %v.local, i64 %t.41, !dbg !8
  store float %t.68, float* %t.69, align 4, !dbg !8
  %t.70 = getelementptr i1, i1* %v.valid.local, i64 %t.41, !dbg !8
  store i1 %t.56, i1* %t.70, align 1, !dbg !8
  %t.71 = load i64, i64* %krn.count.35.slot, !dbg !8
  %t.72 = add i64 %t.71, 1, !dbg !8
  store i64 %t.72, i64* %krn.count.35.slot, !dbg !8
  br label %count.head.36, !dbg !9
count.end.38:
  %t.73 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.74 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.75 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.76 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.77 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.78 = mul i32 %t.74, %t.76, !dbg !10
  %t.79 = mul i32 %t.75, %t.76, !dbg !10
  %t.80 = mul i32 %t.79, %t.77, !dbg !10
  %t.81 = add i32 %t.73, %t.78, !dbg !10
  %t.82 = add i32 %t.81, %t.80, !dbg !10
  %t.83 = zext i32 %t.82 to i64, !dbg !10
  store i64 0, i64* %krn.count.84.slot, !dbg !10
  br label %count.head.85, !dbg !10
count.head.85:
  %t.88 = load i64, i64* %krn.count.84.slot, !dbg !10
  %t.89 = icmp slt i64 %t.88, 32, !dbg !10
  br i1 %t.89, label %count.body.86, label %count.end.87, !dbg !10
count.body.86:
  %t.90 = load i64, i64* %krn.count.84.slot, !dbg !10
  %t.91 = mul i64 %t.90, 128, !dbg !10
  %t.92 = add i64 %t.83, %t.91, !dbg !10
  %t.93 = icmp ult i64 %t.92, 4096, !dbg !10
  %t.94 = select i1 %t.93, i64 %t.92, i64 4095, !dbg !10
  %t.95 = urem i64 %t.94, 1024, !dbg !10
  %t.96 = udiv i64 %t.94, 1024, !dbg !10
  %t.97 = getelementptr float, float* %v.local, i64 %t.90, !dbg !10
  %t.98 = getelementptr i1, i1* %v.valid.local, i64 %t.90, !dbg !10
  %t.99 = load float, float* %t.97, align 4, !dbg !10
  %t.100 = load i1, i1* %t.98, align 1, !dbg !10
  %t.101 = fmul float 0x3FE0000000000000, %t.99, !dbg !10
  %t.102 = getelementptr float, float* %v.local, i64 %t.90, !dbg !10
  %t.103 = getelementptr i1, i1* %v.valid.local, i64 %t.90, !dbg !10
  %t.104 = load float, float* %t.102, align 4, !dbg !10
  %t.105 = load i1, i1* %t.103, align 1, !dbg !10
  %t.106 = getelementptr float, float* %v.local, i64 %t.90, !dbg !10
  %t.107 = getelementptr i1, i1* %v.valid.local, i64 %t.90, !dbg !10
  %t.108 = load float, float* %t.106, align 4, !dbg !10
  %t.109 = load i1, i1* %t.107, align 1, !dbg !10
  %t.110 = fmul float 0x3FA6E4E260000000, %t.108, !dbg !10
  %t.111 = getelementptr float, float* %v.local, i64 %t.90, !dbg !10
  %t.112 = getelementptr i1, i1* %v.valid.local, i64 %t.90, !dbg !10
  %t.113 = load float, float* %t.111, align 4, !dbg !10
  %t.114 = load i1, i1* %t.112, align 1, !dbg !10
  %t.115 = fmul float %t.110, %t.113, !dbg !10
  %t.116 = and i1 %t.109, %t.114, !dbg !10
  %t.117 = getelementptr float, float* %v.local, i64 %t.90, !dbg !10
  %t.118 = getelementptr i1, i1* %v.valid.local, i64 %t.90, !dbg !10
  %t.119 = load float, float* %t.117, align 4, !dbg !10
  %t.120 = load i1, i1* %t.118, align 1, !dbg !10
  %t.121 = fmul float %t.115, %t.119, !dbg !10
  %t.122 = and i1 %t.116, %t.120, !dbg !10
  %t.123 = fadd float %t.104, %t.121, !dbg !10
  %t.124 = and i1 %t.105, %t.122, !dbg !10
  %t.125 = fmul float 0x3FE9884540000000, %t.123, !dbg !10
  %t.126 = call float @air.tanh.f32(float %t.125), !dbg !10
  %t.127 = fadd float 0x3FF0000000000000, %t.126, !dbg !10
  %t.128 = fmul float %t.101, %t.127, !dbg !10
  %t.129 = and i1 %t.100, %t.124, !dbg !10
  %t.130 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.131 = zext i32 %t.130 to i64, !dbg !10
  %t.132 = mul i64 %t.131, 4, !dbg !10
  %t.133 = add i64 %t.132, %t.96, !dbg !10
  %t.134 = icmp ult i64 %t.133, %y_n0, !dbg !10
  %t.135 = load i64, i64* %cs_start.slot, !dbg !10
  %t.136 = add i64 %t.135, %t.95, !dbg !10
  %t.137 = icmp ult i64 %t.136, %y_n1, !dbg !10
  %t.138 = and i1 %t.129, %t.93, !dbg !10
  %t.139 = and i1 %t.138, %t.134, !dbg !10
  %t.140 = and i1 %t.139, %t.137, !dbg !10
  br i1 %t.140, label %guard.taken.141, label %guard.skip.142, !dbg !10
guard.taken.141:
  %t.143 = mul i64 %t.133, %y_s0, !dbg !10
  %t.144 = add i64 %y_off, %t.143, !dbg !10
  %t.145 = mul i64 %t.136, %y_s1, !dbg !10
  %t.146 = add i64 %t.144, %t.145, !dbg !10
  %t.147 = mul i64 %t.146, 4, !dbg !10
  %t.148 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.147, !dbg !10
  %t.149 = bitcast i8 addrspace(1)* %t.148 to float addrspace(1)*, !dbg !10
  store float %t.128, float addrspace(1)* %t.149, align 4, !dbg !10
  br label %guard.skip.142, !dbg !10
guard.skip.142:
  %t.150 = load i64, i64* %krn.count.84.slot, !dbg !10
  %t.151 = add i64 %t.150, 1, !dbg !10
  store i64 %t.151, i64* %krn.count.84.slot, !dbg !10
  br label %count.head.85, !dbg !9
count.end.87:
  %t.152 = load i64, i64* %krn.count.1.slot, !dbg !10
  %t.153 = add i64 %t.152, 1024, !dbg !10
  store i64 %t.153, i64* %krn.count.1.slot, !dbg !10
  br label %for.head.2, !dbg !10
for.end.4:
  ret void, !dbg !6
}
!air.kernel = !{!19}
!air.version = !{!20}
!air.language_version = !{!21}
!air.compile_options = !{!22, !23}
!llvm.module.flags = !{!24, !25, !26, !27, !28, !29, !30}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_088_mingpt_new_gelu/_krn_fast.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_088_mingpt_new_gelu")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "new_gelu", scope: !1, file: !1, line: 14, type: !4, scopeLine: 14, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 14, column: 1, scope: !5)
!7 = !DILocation(line: 17, column: 5, scope: !5)
!8 = !DILocation(line: 18, column: 9, scope: !5)
!9 = !DILocation(line: 0, scope: !5)
!10 = !DILocation(line: 19, column: 9, scope: !5)
!11 = !{}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!15 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!16 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!17 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!18 = !{!12, !13, !14, !15, !16, !17}
!19 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @new_gelu, !11, !18}
!20 = !{i32 2, i32 9, i32 0}
!21 = !{!"Metal", i32 4, i32 1, i32 0}
!22 = !{!"air.compile.denorms_disable"}
!23 = !{!"air.compile.fast_math_disable"}
!24 = !{i32 1, !"wchar_size", i32 4}
!25 = !{i32 7, !"air.max_device_buffers", i32 31}
!26 = !{i32 7, !"air.max_constant_buffers", i32 31}
!27 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!28 = !{i32 7, !"air.max_textures", i32 128}
!29 = !{i32 7, !"air.max_read_write_textures", i32 8}
!30 = !{i32 7, !"air.max_samplers", i32 16}
