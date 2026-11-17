; krn 0.0.1, kernel cumsum_middle, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

define void @cumsum_middle(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n1.slot = getelementptr i64, i64 addrspace(2)* %x_n1.base, i64 1
  %x_n1 = load i64, i64 addrspace(2)* %x_n1.slot, align 8
  %x_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n2.slot = getelementptr i64, i64 addrspace(2)* %x_n2.base, i64 2
  %x_n2 = load i64, i64 addrspace(2)* %x_n2.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 6
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 7
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n1.slot = getelementptr i64, i64 addrspace(2)* %out_n1.base, i64 8
  %out_n1 = load i64, i64 addrspace(2)* %out_n1.slot, align 8
  %out_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n2.slot = getelementptr i64, i64 addrspace(2)* %out_n2.base, i64 9
  %out_n2 = load i64, i64 addrspace(2)* %out_n2.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 13
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s2 = add i64 0, 1
  %out_s1 = mul i64 %out_s2, %out_n2
  %out_s0 = mul i64 %out_s1, %out_n1
  %x_s2 = add i64 0, 1
  %x_s1 = mul i64 %x_s2, %x_n2
  %x_s0 = mul i64 %x_s1, %x_n1
  %_element_2.slot = alloca i32, !dbg !6
  %b.slot = alloca i32, !dbg !6
  %carry.box0.low.slot = alloca i64, !dbg !6
  %carry.box0.high.slot = alloca i64, !dbg !6
  %carry.box1.low.slot = alloca i64, !dbg !6
  %carry.box1.high.slot = alloca i64, !dbg !6
  %krn.count.14.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.31.slot = alloca i64, !dbg !6
  %krn.count.77.slot = alloca i64, !dbg !6
  %krn.count.138.slot = alloca i64, !dbg !6
  %carry.slot = alloca [1 x float], !dbg !6
  %carry.valid.slot = alloca [1 x i1], !dbg !6
  %carry.local = bitcast [1 x float]* %carry.slot to float*, !dbg !6
  %carry.valid.local = bitcast [1 x i1]* %carry.valid.slot to i1*, !dbg !6
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !7
  store i32 %t.1, i32* %_element_2.slot, !dbg !7
  %t.2 = load i32, i32* %_element_2.slot, !dbg !8
  store i32 %t.2, i32* %b.slot, !dbg !8
  store i64 0, i64* %carry.box0.low.slot, !dbg !9
  store i64 1, i64* %carry.box0.high.slot, !dbg !9
  store i64 0, i64* %carry.box1.low.slot, !dbg !9
  store i64 64, i64* %carry.box1.high.slot, !dbg !9
  %t.3 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.4 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.5 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.6 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.7 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.8 = mul i32 %t.4, %t.6, !dbg !9
  %t.9 = mul i32 %t.5, %t.6, !dbg !9
  %t.10 = mul i32 %t.9, %t.7, !dbg !9
  %t.11 = add i32 %t.3, %t.8, !dbg !9
  %t.12 = add i32 %t.11, %t.10, !dbg !9
  %t.13 = zext i32 %t.12 to i64, !dbg !9
  store i64 0, i64* %krn.count.14.slot, !dbg !9
  br label %count.head.15, !dbg !9
count.head.15:
  %t.18 = load i64, i64* %krn.count.14.slot, !dbg !9
  %t.19 = icmp slt i64 %t.18, 1, !dbg !9
  br i1 %t.19, label %count.body.16, label %count.end.17, !dbg !9
count.body.16:
  %t.20 = load i64, i64* %krn.count.14.slot, !dbg !9
  %t.21 = mul i64 %t.20, 128, !dbg !9
  %t.22 = add i64 %t.13, %t.21, !dbg !9
  %t.23 = icmp ult i64 %t.22, 64, !dbg !9
  %t.24 = select i1 %t.23, i64 %t.22, i64 63, !dbg !9
  %t.25 = urem i64 %t.24, 64, !dbg !9
  %t.26 = udiv i64 %t.24, 64, !dbg !9
  %t.27 = getelementptr float, float* %carry.local, i64 %t.20, !dbg !9
  store float 0x0000000000000000, float* %t.27, align 4, !dbg !9
  %t.28 = getelementptr i1, i1* %carry.valid.local, i64 %t.20, !dbg !9
  store i1 true, i1* %t.28, align 1, !dbg !9
  %t.29 = load i64, i64* %krn.count.14.slot, !dbg !9
  %t.30 = add i64 %t.29, 1, !dbg !9
  store i64 %t.30, i64* %krn.count.14.slot, !dbg !9
  br label %count.head.15, !dbg !10
count.end.17:
  store i64 0, i64* %krn.count.31.slot, !dbg !11
  br label %for.head.32, !dbg !11
for.head.32:
  %t.35 = load i64, i64* %krn.count.31.slot, !dbg !11
  %t.36 = icmp slt i64 %t.35, %x_n1, !dbg !11
  br i1 %t.36, label %for.body.33, label %for.end.34, !dbg !11
for.body.33:
  %t.37 = load i64, i64* %krn.count.31.slot, !dbg !11
  store i64 %t.37, i64* %r_start.slot, !dbg !11
  %t.38 = load i64, i64* %carry.box0.low.slot, !dbg !12
  %t.39 = load i64, i64* %carry.box0.high.slot, !dbg !12
  %t.40 = load i64, i64* %carry.box1.low.slot, !dbg !12
  %t.41 = load i64, i64* %carry.box1.high.slot, !dbg !12
  %t.42 = load i64, i64* %r_start.slot, !dbg !12
  %t.43 = icmp slt i64 %t.42, 0, !dbg !12
  %t.44 = sub i64 0, %t.42, !dbg !12
  %t.45 = select i1 %t.43, i64 %t.44, i64 0, !dbg !12
  %t.46 = sub i64 %x_n1, %t.42, !dbg !12
  %t.47 = icmp slt i64 1, %t.46, !dbg !12
  %t.48 = select i1 %t.47, i64 1, i64 %t.46, !dbg !12
  %t.49 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
  %t.50 = zext i32 %t.49 to i64, !dbg !12
  %t.51 = mul i64 %t.50, 64, !dbg !12
  %t.52 = icmp slt i64 %t.51, 0, !dbg !12
  %t.53 = sub i64 0, %t.51, !dbg !12
  %t.54 = select i1 %t.52, i64 %t.53, i64 0, !dbg !12
  %t.55 = sub i64 %x_n2, %t.51, !dbg !12
  %t.56 = icmp slt i64 64, %t.55, !dbg !12
  %t.57 = select i1 %t.56, i64 64, i64 %t.55, !dbg !12
  %t.58 = icmp sgt i64 %t.38, %t.45, !dbg !12
  %t.59 = select i1 %t.58, i64 %t.38, i64 %t.45, !dbg !12
  %t.60 = icmp slt i64 %t.48, %t.39, !dbg !12
  %t.61 = select i1 %t.60, i64 %t.48, i64 %t.39, !dbg !12
  %t.62 = icmp sgt i64 %t.40, %t.54, !dbg !12
  %t.63 = select i1 %t.62, i64 %t.40, i64 %t.54, !dbg !12
  %t.64 = icmp slt i64 %t.57, %t.41, !dbg !12
  %t.65 = select i1 %t.64, i64 %t.57, i64 %t.41, !dbg !12
  store i64 %t.59, i64* %carry.box0.low.slot, !dbg !12
  store i64 %t.61, i64* %carry.box0.high.slot, !dbg !12
  store i64 %t.63, i64* %carry.box1.low.slot, !dbg !12
  store i64 %t.65, i64* %carry.box1.high.slot, !dbg !12
  %t.66 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.67 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.68 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.69 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.70 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.71 = mul i32 %t.67, %t.69, !dbg !12
  %t.72 = mul i32 %t.68, %t.69, !dbg !12
  %t.73 = mul i32 %t.72, %t.70, !dbg !12
  %t.74 = add i32 %t.66, %t.71, !dbg !12
  %t.75 = add i32 %t.74, %t.73, !dbg !12
  %t.76 = zext i32 %t.75 to i64, !dbg !12
  store i64 0, i64* %krn.count.77.slot, !dbg !12
  br label %count.head.78, !dbg !12
count.head.78:
  %t.81 = load i64, i64* %krn.count.77.slot, !dbg !12
  %t.82 = icmp slt i64 %t.81, 1, !dbg !12
  br i1 %t.82, label %count.body.79, label %count.end.80, !dbg !12
count.body.79:
  %t.83 = load i64, i64* %krn.count.77.slot, !dbg !12
  %t.84 = mul i64 %t.83, 128, !dbg !12
  %t.85 = add i64 %t.76, %t.84, !dbg !12
  %t.86 = icmp ult i64 %t.85, 64, !dbg !12
  %t.87 = select i1 %t.86, i64 %t.85, i64 63, !dbg !12
  %t.88 = urem i64 %t.87, 64, !dbg !12
  %t.89 = udiv i64 %t.87, 64, !dbg !12
  %t.90 = getelementptr float, float* %carry.local, i64 %t.83, !dbg !12
  %t.91 = getelementptr i1, i1* %carry.valid.local, i64 %t.83, !dbg !12
  %t.92 = load float, float* %t.90, align 4, !dbg !12
  %t.93 = load i1, i1* %t.91, align 1, !dbg !12
  %t.94 = load i32, i32* %b.slot, !dbg !12
  %t.95 = zext i32 %t.94 to i64, !dbg !12
  %t.96 = icmp ult i64 %t.95, %x_n0, !dbg !12
  %t.97 = load i64, i64* %r_start.slot, !dbg !12
  %t.98 = add i64 %t.97, 0, !dbg !12
  %t.99 = icmp ult i64 %t.98, %x_n1, !dbg !12
  %t.100 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
  %t.101 = zext i32 %t.100 to i64, !dbg !12
  %t.102 = mul i64 %t.101, 64, !dbg !12
  %t.103 = add i64 %t.102, %t.88, !dbg !12
  %t.104 = icmp ult i64 %t.103, %x_n2, !dbg !12
  %t.105 = and i1 %t.96, %t.99, !dbg !12
  %t.106 = and i1 %t.105, %t.104, !dbg !12
  br i1 %t.106, label %tile.load.107, label %tile.miss.108, !dbg !12
tile.load.107:
  %t.110 = mul i64 %t.95, %x_s0, !dbg !12
  %t.111 = add i64 %x_off, %t.110, !dbg !12
  %t.112 = mul i64 %t.98, %x_s1, !dbg !12
  %t.113 = add i64 %t.111, %t.112, !dbg !12
  %t.114 = mul i64 %t.103, %x_s2, !dbg !12
  %t.115 = add i64 %t.113, %t.114, !dbg !12
  %t.116 = mul i64 %t.115, 4, !dbg !12
  %t.117 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.116, !dbg !12
  %t.118 = bitcast i8 addrspace(1)* %t.117 to float addrspace(1)*, !dbg !12
  %t.119 = load float, float addrspace(1)* %t.118, align 4, !dbg !12
  br label %tile.end.109, !dbg !12
tile.miss.108:
  br label %tile.end.109, !dbg !12
tile.end.109:
  %t.120 = phi float [ %t.119, %tile.load.107 ], [ 0x0000000000000000, %tile.miss.108 ], !dbg !12
  %t.121 = fadd float %t.92, %t.120, !dbg !12
  %t.122 = and i1 %t.93, %t.106, !dbg !12
  %t.123 = getelementptr float, float* %carry.local, i64 %t.83, !dbg !12
  store float %t.121, float* %t.123, align 4, !dbg !12
  %t.124 = getelementptr i1, i1* %carry.valid.local, i64 %t.83, !dbg !12
  store i1 %t.122, i1* %t.124, align 1, !dbg !12
  %t.125 = load i64, i64* %krn.count.77.slot, !dbg !12
  %t.126 = add i64 %t.125, 1, !dbg !12
  store i64 %t.126, i64* %krn.count.77.slot, !dbg !12
  br label %count.head.78, !dbg !10
count.end.80:
  %t.127 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.128 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.129 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.130 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.131 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.132 = mul i32 %t.128, %t.130, !dbg !13
  %t.133 = mul i32 %t.129, %t.130, !dbg !13
  %t.134 = mul i32 %t.133, %t.131, !dbg !13
  %t.135 = add i32 %t.127, %t.132, !dbg !13
  %t.136 = add i32 %t.135, %t.134, !dbg !13
  %t.137 = zext i32 %t.136 to i64, !dbg !13
  store i64 0, i64* %krn.count.138.slot, !dbg !13
  br label %count.head.139, !dbg !13
count.head.139:
  %t.142 = load i64, i64* %krn.count.138.slot, !dbg !13
  %t.143 = icmp slt i64 %t.142, 1, !dbg !13
  br i1 %t.143, label %count.body.140, label %count.end.141, !dbg !13
count.body.140:
  %t.144 = load i64, i64* %krn.count.138.slot, !dbg !13
  %t.145 = mul i64 %t.144, 128, !dbg !13
  %t.146 = add i64 %t.137, %t.145, !dbg !13
  %t.147 = icmp ult i64 %t.146, 64, !dbg !13
  %t.148 = select i1 %t.147, i64 %t.146, i64 63, !dbg !13
  %t.149 = urem i64 %t.148, 64, !dbg !13
  %t.150 = udiv i64 %t.148, 64, !dbg !13
  %t.151 = getelementptr float, float* %carry.local, i64 %t.144, !dbg !13
  %t.152 = getelementptr i1, i1* %carry.valid.local, i64 %t.144, !dbg !13
  %t.153 = load float, float* %t.151, align 4, !dbg !13
  %t.154 = load i1, i1* %t.152, align 1, !dbg !13
  %t.155 = load i32, i32* %b.slot, !dbg !13
  %t.156 = zext i32 %t.155 to i64, !dbg !13
  %t.157 = icmp ult i64 %t.156, %out_n0, !dbg !13
  %t.158 = load i64, i64* %r_start.slot, !dbg !13
  %t.159 = add i64 %t.158, %t.150, !dbg !13
  %t.160 = icmp ult i64 %t.159, %out_n1, !dbg !13
  %t.161 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.162 = zext i32 %t.161 to i64, !dbg !13
  %t.163 = mul i64 %t.162, 64, !dbg !13
  %t.164 = add i64 %t.163, %t.149, !dbg !13
  %t.165 = icmp ult i64 %t.164, %out_n2, !dbg !13
  %t.166 = and i1 %t.154, %t.147, !dbg !13
  %t.167 = and i1 %t.166, %t.157, !dbg !13
  %t.168 = and i1 %t.167, %t.160, !dbg !13
  %t.169 = and i1 %t.168, %t.165, !dbg !13
  br i1 %t.169, label %guard.taken.170, label %guard.skip.171, !dbg !13
guard.taken.170:
  %t.172 = mul i64 %t.156, %out_s0, !dbg !13
  %t.173 = add i64 %out_off, %t.172, !dbg !13
  %t.174 = mul i64 %t.159, %out_s1, !dbg !13
  %t.175 = add i64 %t.173, %t.174, !dbg !13
  %t.176 = mul i64 %t.164, %out_s2, !dbg !13
  %t.177 = add i64 %t.175, %t.176, !dbg !13
  %t.178 = mul i64 %t.177, 4, !dbg !13
  %t.179 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.178, !dbg !13
  %t.180 = bitcast i8 addrspace(1)* %t.179 to float addrspace(1)*, !dbg !13
  store float %t.153, float addrspace(1)* %t.180, align 4, !dbg !13
  br label %guard.skip.171, !dbg !13
guard.skip.171:
  %t.181 = load i64, i64* %krn.count.138.slot, !dbg !13
  %t.182 = add i64 %t.181, 1, !dbg !13
  store i64 %t.182, i64* %krn.count.138.slot, !dbg !13
  br label %count.head.139, !dbg !10
count.end.141:
  %t.183 = load i64, i64* %krn.count.31.slot, !dbg !13
  %t.184 = add i64 %t.183, 1, !dbg !13
  store i64 %t.184, i64* %krn.count.31.slot, !dbg !13
  br label %for.head.32, !dbg !13
for.end.34:
  ret void, !dbg !6
}
!air.kernel = !{!22}
!air.version = !{!23}
!air.language_version = !{!24}
!air.compile_options = !{!25, !26}
!llvm.module.flags = !{!27, !28, !29, !30, !31, !32, !33}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/tensor_scan.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "cumsum_middle", scope: !1, file: !1, line: 59, type: !4, scopeLine: 59, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 59, column: 1, scope: !5)
!7 = !DILocation(line: 60, column: 15, scope: !5)
!8 = !DILocation(line: 60, column: 5, scope: !5)
!9 = !DILocation(line: 61, column: 5, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 62, column: 5, scope: !5)
!12 = !DILocation(line: 63, column: 9, scope: !5)
!13 = !DILocation(line: 64, column: 9, scope: !5)
!14 = !{}
!15 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!16 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!17 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 112, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!18 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!19 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!20 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!21 = !{!15, !16, !17, !18, !19, !20}
!22 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @cumsum_middle, !14, !21}
!23 = !{i32 2, i32 9, i32 0}
!24 = !{!"Metal", i32 4, i32 1, i32 0}
!25 = !{!"air.compile.denorms_disable"}
!26 = !{!"air.compile.fast_math_disable"}
!27 = !{i32 1, !"wchar_size", i32 4}
!28 = !{i32 7, !"air.max_device_buffers", i32 31}
!29 = !{i32 7, !"air.max_constant_buffers", i32 31}
!30 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!31 = !{i32 7, !"air.max_textures", i32 128}
!32 = !{i32 7, !"air.max_read_write_textures", i32 8}
!33 = !{i32 7, !"air.max_samplers", i32 16}
