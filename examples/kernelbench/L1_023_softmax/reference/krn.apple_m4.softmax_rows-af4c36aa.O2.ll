; krn 0.0.1, kernel softmax_rows-af4c36aa, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.lane.partial = internal unnamed_addr addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal unnamed_addr addrspace(3) global [4 x i32] undef, align 16
@krn.stage.830 = internal unnamed_addr addrspace(3) global [64 x i8] undef, align 16
@krn.stage.830.valid = internal unnamed_addr addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1647 = internal unnamed_addr addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1647.valid = internal unnamed_addr addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1698 = internal unnamed_addr addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1698.valid = internal unnamed_addr addrspace(3) global [64 x i8] undef, align 16

declare i32 @air.simd_shuffle_xor.i32(i32, i16) local_unnamed_addr

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

declare float @air.exp.f32(float) local_unnamed_addr

define void @softmax_rows(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %y, i8 addrspace(1)* nocapture %krn.err, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid) local_unnamed_addr {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %1 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %1, align 8
  %y_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %2 = bitcast i8 addrspace(2)* %y_n0.slot to i64 addrspace(2)*
  %y_n0 = load i64, i64 addrspace(2)* %2, align 8
  %y_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %3 = bitcast i8 addrspace(2)* %y_n1.slot to i64 addrspace(2)*
  %y_n1 = load i64, i64 addrspace(2)* %3, align 8
  %y_s0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 56
  %4 = bitcast i8 addrspace(2)* %y_s0.slot to i64 addrspace(2)*
  %y_s0 = load i64, i64 addrspace(2)* %4, align 8
  %y_s1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %5 = bitcast i8 addrspace(2)* %y_s1.slot to i64 addrspace(2)*
  %y_s1 = load i64, i64 addrspace(2)* %5, align 8
  %y_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %6 = bitcast i8 addrspace(2)* %y_off.slot to i64 addrspace(2)*
  %y_off = load i64, i64 addrspace(2)* %6, align 8
  %v.slot101 = alloca [32 x float], align 4
  %v.valid.slot102 = alloca [32 x i1], align 1
  %krn.table.137.slot103 = alloca [4 x i32], align 4
  %krn.table.137.valid.slot104 = alloca [4 x i1], align 1
  %krn.table.384.slot105 = alloca [4 x float], align 4
  %krn.table.384.valid.slot106 = alloca [4 x i1], align 1
  %krn.table.881.slot107 = alloca [4 x float], align 4
  %krn.table.881.valid.slot108 = alloca [4 x i1], align 1
  %t.1 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.2 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.3 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.4 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.5 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.8 = mul i32 %t.5, %t.3
  %reass.add = add i32 %t.8, %t.2
  %reass.mul = mul i32 %reass.add, %t.4
  %t.10 = add i32 %reass.mul, %t.1
  %t.11 = zext i32 %t.10 to i64
  %t.63117 = icmp sgt i64 %x_n1, 0
  br i1 %t.63117, label %for.body.60.lr.ph, label %for.head.1641.preheader

for.body.60.lr.ph:                                ; preds = %krn.entry
  %t.65 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.66 = zext i32 %t.65 to i64
  %t.67 = shl nuw nsw i64 %t.66, 2
  %t.71 = sub i64 %x_n0, %t.67
  %7 = tail call i64 @llvm.smin.i64(i64 %t.71, i64 4)
  %t.258 = and i32 %t.10, 31
  %t.259 = icmp eq i32 %t.258, 0
  %8 = lshr i32 %t.10, 3
  %t.262 = and i32 %8, 536870908
  %9 = zext i32 %t.262 to i64
  %t.263 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %9
  %t.264 = bitcast i8 addrspace(3)* %t.263 to i32 addrspace(3)*
  %t.323 = icmp ult i32 %t.10, 4
  %t.324 = select i1 %t.323, i64 %t.11, i64 3
  %t.329 = getelementptr [4 x i32], [4 x i32]* %krn.table.137.slot103, i64 0, i64 %t.324
  %t.330 = getelementptr [4 x i1], [4 x i1]* %krn.table.137.valid.slot104, i64 0, i64 %t.324
  %t.345 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.346 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2
  %t.347 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0
  %t.348 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1
  %t.351 = mul i32 %t.348, %t.346
  %reass.add135 = add i32 %t.351, %t.345
  %reass.mul136 = mul i32 %reass.add135, %t.347
  %t.353 = add i32 %reass.mul136, %t.65
  %counter.i = bitcast i8 addrspace(1)* %krn.err to i32 addrspace(1)*
  %flags.at.i = getelementptr i8, i8 addrspace(1)* %krn.err, i64 4
  %flags.i = bitcast i8 addrspace(1)* %flags.at.i to i32 addrspace(1)*
  %capacity.at.i = getelementptr i8, i8 addrspace(1)* %krn.err, i64 8
  %capacity.p.i = bitcast i8 addrspace(1)* %capacity.at.i to i32 addrspace(1)*
  %records.i = getelementptr i8, i8 addrspace(1)* %krn.err, i64 16
  %10 = lshr i32 %t.10, 3
  %t.558 = and i32 %10, 536870908
  %11 = zext i32 %t.558 to i64
  %t.559 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i64 %11
  %t.560 = bitcast i8 addrspace(3)* %t.559 to float addrspace(3)*
  %t.700 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %11
  %t.701 = bitcast i8 addrspace(3)* %t.700 to i32 addrspace(3)*
  %12 = tail call i64 @llvm.umin.i64(i64 %t.11, i64 3)
  %t.761 = getelementptr [4 x float], [4 x float]* %krn.table.384.slot105, i64 0, i64 %12
  %t.762 = getelementptr [4 x i1], [4 x i1]* %krn.table.384.valid.slot106, i64 0, i64 %12
  %t.864 = shl nuw nsw i64 %t.11, 4
  %t.877 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.830.valid, i64 0, i64 %t.864
  %t.878 = bitcast i8 addrspace(3)* %t.877 to i1 addrspace(3)*
  %t.868 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.830, i64 0, i64 %t.864
  %t.869 = bitcast i8 addrspace(3)* %t.868 to float addrspace(3)*
  %t.1592 = getelementptr [4 x float], [4 x float]* %krn.table.881.slot107, i64 0, i64 %12
  %t.1593 = getelementptr [4 x i1], [4 x i1]* %krn.table.881.valid.slot108, i64 0, i64 %12
  br label %for.body.60

for.head.1641.preheader:                          ; preds = %count.body.1562, %krn.entry
  %m.slot.0.lcssa = phi float [ 0xFFF0000000000000, %krn.entry ], [ %t.768, %count.body.1562 ]
  %m.valid.slot.0.lcssa = phi i1 [ true, %krn.entry ], [ %t.769, %count.body.1562 ]
  %s.slot.0.lcssa = phi float [ 0.000000e+00, %krn.entry ], [ %t.1596, %count.body.1562 ]
  %s.valid.slot.0.lcssa = phi i1 [ true, %krn.entry ], [ %t.1597, %count.body.1562 ]
  %krn.masked.slot.0.lcssa = phi i1 [ false, %krn.entry ], [ %krn.masked.slot.1.lcssa, %count.body.1562 ]
  br i1 %t.63117, label %for.body.1642.lr.ph, label %done.1876

for.body.1642.lr.ph:                              ; preds = %for.head.1641.preheader
  %t.1668 = icmp ult i32 %t.10, 4
  %t.1681 = shl nuw nsw i64 %t.11, 4
  %t.1694 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1647.valid, i64 0, i64 %t.1681
  %t.1695 = bitcast i8 addrspace(3)* %t.1694 to i1 addrspace(3)*
  %t.1685 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1647, i64 0, i64 %t.1681
  %t.1686 = bitcast i8 addrspace(3)* %t.1685 to float addrspace(3)*
  %t.1745 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1698.valid, i64 0, i64 %t.1681
  %t.1746 = bitcast i8 addrspace(3)* %t.1745 to i1 addrspace(3)*
  %t.1736 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1698, i64 0, i64 %t.1681
  %t.1737 = bitcast i8 addrspace(3)* %t.1736 to float addrspace(3)*
  %t.1773 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.1774 = zext i32 %t.1773 to i64
  %t.1775 = shl nuw nsw i64 %t.1774, 2
  br label %for.body.1642

for.body.60:                                      ; preds = %for.body.60.lr.ph, %count.body.1562
  %krn.masked.slot.0127 = phi i1 [ false, %for.body.60.lr.ph ], [ %krn.masked.slot.1.lcssa, %count.body.1562 ]
  %krn.count.58.slot.0123 = phi i64 [ 0, %for.body.60.lr.ph ], [ %t.1639, %count.body.1562 ]
  %s.valid.slot.0121 = phi i1 [ true, %for.body.60.lr.ph ], [ %t.1597, %count.body.1562 ]
  %s.slot.0120 = phi float [ 0.000000e+00, %for.body.60.lr.ph ], [ %t.1596, %count.body.1562 ]
  %m.valid.slot.0119 = phi i1 [ true, %for.body.60.lr.ph ], [ %t.769, %count.body.1562 ]
  %m.slot.0118 = phi float [ 0xFFF0000000000000, %for.body.60.lr.ph ], [ %t.768, %count.body.1562 ]
  br label %count.body.94

count.body.94:                                    ; preds = %for.body.60, %joined.116
  %krn.count.92.slot.0112 = phi i64 [ 0, %for.body.60 ], [ %t.136, %joined.116 ]
  %t.99 = shl nuw nsw i64 %krn.count.92.slot.0112, 7
  %t.100 = add nuw nsw i64 %t.99, %t.11
  %13 = tail call i64 @llvm.umin.i64(i64 %t.100, i64 4095)
  %t.103 = and i64 %13, 1023
  %t.104110 = lshr i64 %13, 10
  %t.108 = or i64 %t.104110, %t.67
  %t.109 = icmp ult i64 %t.108, %x_n0
  %t.111 = or i64 %t.103, %krn.count.58.slot.0123
  %t.112 = icmp ult i64 %t.111, %x_n1
  %t.113 = and i1 %t.109, %t.112
  %t.113.not.demorgan = and i1 %t.109, %t.112
  %t.113.not = xor i1 %t.113.not.demorgan, true
  %brmerge = select i1 %krn.masked.slot.0127, i1 true, i1 %t.113.not
  br i1 %brmerge, label %joined.116, label %tile.load.120

tile.load.120:                                    ; preds = %count.body.94
  %t.123 = mul i64 %t.108, %x_n1
  %t.124 = add i64 %t.111, %x_off
  %t.126 = add i64 %t.124, %t.123
  %t.127 = shl i64 %t.126, 2
  %t.128 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.127
  %t.129 = bitcast i8 addrspace(1)* %t.128 to float addrspace(1)*
  %t.130 = load float, float addrspace(1)* %t.129, align 4
  br label %joined.116

joined.116:                                       ; preds = %count.body.94, %tile.load.120
  %t.132 = phi float [ %t.130, %tile.load.120 ], [ 0.000000e+00, %count.body.94 ]
  %t.133 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %krn.count.92.slot.0112
  store float %t.132, float* %t.133, align 4
  %t.134 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %krn.count.92.slot.0112
  store i1 %t.113, i1* %t.134, align 1
  %t.136 = add nuw nsw i64 %krn.count.92.slot.0112, 1
  %t.97 = icmp ult i64 %krn.count.92.slot.0112, 31
  br i1 %t.97, label %count.body.94, label %tile.body.147

count.head.315.preheader:                         ; preds = %lane.merged.261
  %t.331 = load i32, i32* %t.329, align 4
  %t.332 = load i1, i1* %t.330, align 1
  %t.333 = icmp eq i32 %t.331, 0
  %t.334 = xor i1 %krn.masked.slot.0127, true
  %t.337 = and i1 %t.323, %t.332
  %t.338 = and i1 %t.333, %t.337
  %t.339 = and i1 %t.338, %t.334
  br i1 %t.339, label %raise.element.335, label %count.end.317

tile.body.147:                                    ; preds = %joined.116, %lane.merged.261
  %krn.tile.axis.138.slot.0113 = phi i64 [ %t.299, %lane.merged.261 ], [ 0, %joined.116 ]
  %t.152 = shl nuw nsw i64 %krn.tile.axis.138.slot.0113, 3
  %t.168 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.152
  %t.170 = load i1, i1* %t.168, align 1
  %t.171 = zext i1 %t.170 to i32
  %t.175 = or i64 %t.152, 1
  %t.177 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.175
  %t.179 = load i1, i1* %t.177, align 1
  %t.180 = zext i1 %t.179 to i32
  %t.182 = add nuw nsw i32 %t.180, %t.171
  %t.184 = or i64 %t.152, 2
  %t.186 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.184
  %t.188 = load i1, i1* %t.186, align 1
  %t.189 = zext i1 %t.188 to i32
  %t.191 = add nuw nsw i32 %t.182, %t.189
  %t.193 = or i64 %t.152, 3
  %t.195 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.193
  %t.197 = load i1, i1* %t.195, align 1
  %t.198 = zext i1 %t.197 to i32
  %t.200 = add nuw nsw i32 %t.191, %t.198
  %t.202 = or i64 %t.152, 4
  %t.204 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.202
  %t.206 = load i1, i1* %t.204, align 1
  %t.207 = zext i1 %t.206 to i32
  %t.209 = add nuw nsw i32 %t.200, %t.207
  %t.211 = or i64 %t.152, 5
  %t.213 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.211
  %t.215 = load i1, i1* %t.213, align 1
  %t.216 = zext i1 %t.215 to i32
  %t.218 = add nuw nsw i32 %t.209, %t.216
  %t.220 = or i64 %t.152, 6
  %t.222 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.220
  %t.224 = load i1, i1* %t.222, align 1
  %t.225 = zext i1 %t.224 to i32
  %t.227 = add nuw nsw i32 %t.218, %t.225
  %t.229 = or i64 %t.152, 7
  %t.231 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.229
  %t.233 = load i1, i1* %t.231, align 1
  %t.234 = zext i1 %t.233 to i32
  %t.236 = add nuw nsw i32 %t.227, %t.234
  %t.239 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.236, i16 16)
  %t.240 = add i32 %t.236, %t.239
  %t.243 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.240, i16 8)
  %t.244 = add i32 %t.240, %t.243
  %t.247 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.244, i16 4)
  %t.248 = add i32 %t.244, %t.247
  %t.251 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.248, i16 2)
  %t.252 = add i32 %t.248, %t.251
  %t.255 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.252, i16 1)
  br i1 %t.259, label %lane.lead.260, label %lane.merged.261

lane.lead.260:                                    ; preds = %tile.body.147
  %t.256 = add i32 %t.252, %t.255
  store i32 %t.256, i32 addrspace(3)* %t.264, align 4
  br label %lane.merged.261

lane.merged.261:                                  ; preds = %lane.lead.260, %tile.body.147
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.269 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.273 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.274 = add i32 %t.273, %t.269
  %t.278 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.279 = add i32 %t.274, %t.278
  %t.283 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  %t.284 = add i32 %t.279, %t.283
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.290 = icmp slt i64 %krn.tile.axis.138.slot.0113, %7
  %t.294 = getelementptr [4 x i32], [4 x i32]* %krn.table.137.slot103, i64 0, i64 %krn.tile.axis.138.slot.0113
  store i32 %t.284, i32* %t.294, align 4
  %t.295 = getelementptr [4 x i1], [4 x i1]* %krn.table.137.valid.slot104, i64 0, i64 %krn.tile.axis.138.slot.0113
  store i1 %t.290, i1* %t.295, align 1
  %t.299 = add nuw nsw i64 %krn.tile.axis.138.slot.0113, 1
  %t.143 = icmp ult i64 %krn.tile.axis.138.slot.0113, 3
  br i1 %t.143, label %tile.body.147, label %count.head.315.preheader

raise.element.335:                                ; preds = %count.head.315.preheader
  %claim.i = atomicrmw add i32 addrspace(1)* %counter.i, i32 1 monotonic, align 4
  %wrapped.i = icmp eq i32 %claim.i, -1
  br i1 %wrapped.i, label %saturate.i, label %room.i

saturate.i:                                       ; preds = %raise.element.335
  %unused.i = atomicrmw or i32 addrspace(1)* %flags.i, i32 1 monotonic, align 4
  br label %room.i

room.i:                                           ; preds = %saturate.i, %raise.element.335
  %capacity.i = load i32, i32 addrspace(1)* %capacity.p.i, align 4
  %fits.i = icmp ult i32 %claim.i, %capacity.i
  br i1 %fits.i, label %write.i, label %count.end.317

write.i:                                          ; preds = %room.i
  %index.i = zext i32 %claim.i to i64
  %offset.i = mul nuw nsw i64 %index.i, 96
  %slot.at.i = getelementptr i8, i8 addrspace(1)* %records.i, i64 %offset.i
  store i8 2, i8 addrspace(1)* %slot.at.i, align 8
  %14 = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 1
  store i8 2, i8 addrspace(1)* %14, align 1
  %15 = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 2
  store i8 1, i8 addrspace(1)* %15, align 2
  %16 = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 3
  store i8 0, i8 addrspace(1)* %16, align 1
  %slot.repack47.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 4
  %17 = bitcast i8 addrspace(1)* %slot.repack47.i to i16 addrspace(1)*
  store i16 9, i16 addrspace(1)* %17, align 4
  %slot.repack49.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 6
  %18 = bitcast i8 addrspace(1)* %slot.repack49.i to i16 addrspace(1)*
  store i16 0, i16 addrspace(1)* %18, align 2
  %slot.repack51.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 8
  %19 = bitcast i8 addrspace(1)* %slot.repack51.i to i16 addrspace(1)*
  store i16 0, i16 addrspace(1)* %19, align 8
  %slot.repack53.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 10
  %20 = bitcast i8 addrspace(1)* %slot.repack53.i to i16 addrspace(1)*
  store i16 0, i16 addrspace(1)* %20, align 2
  %slot.repack55.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 12
  %21 = bitcast i8 addrspace(1)* %slot.repack55.i to i32 addrspace(1)*
  store i32 %claim.i, i32 addrspace(1)* %21, align 4
  %slot.repack57.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 16
  %22 = bitcast i8 addrspace(1)* %slot.repack57.i to i32 addrspace(1)*
  store i32 %t.353, i32 addrspace(1)* %22, align 8
  %slot.repack59.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 20
  %23 = bitcast i8 addrspace(1)* %slot.repack59.i to i32 addrspace(1)*
  store i32 %t.10, i32 addrspace(1)* %23, align 4
  %slot.repack61.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 24
  %24 = bitcast i8 addrspace(1)* %slot.repack61.i to i64 addrspace(1)*
  store i64 -1, i64 addrspace(1)* %24, align 8
  %slot.repack63.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 32
  call void @llvm.memset.p1i8.i64(i8 addrspace(1)* noundef align 8 dereferenceable(64) %slot.repack63.i, i8 0, i64 64, i1 false)
  br label %count.end.317

count.end.317:                                    ; preds = %count.head.315.preheader, %room.i, %write.i
  %krn.masked.slot.1.lcssa = phi i1 [ %krn.masked.slot.0127, %count.head.315.preheader ], [ true, %room.i ], [ true, %write.i ]
  br label %tile.body.394

tile.body.394:                                    ; preds = %count.end.317, %lane.merged.698
  %krn.tile.axis.385.slot.0115 = phi i64 [ 0, %count.end.317 ], [ %t.730, %lane.merged.698 ]
  %t.399 = shl nuw nsw i64 %krn.tile.axis.385.slot.0115, 3
  %t.414 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.399
  %t.415 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.399
  %t.416 = load float, float* %t.414, align 4
  %t.417 = load i1, i1* %t.415, align 1
  %t.423 = select i1 %t.417, float %t.416, float 0xFFF0000000000000
  %t.425 = or i64 %t.399, 1
  %t.426 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.425
  %t.427 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.425
  %t.428 = load float, float* %t.426, align 4
  %t.429 = load i1, i1* %t.427, align 1
  %t.431 = fcmp ogt float %t.423, %t.428
  %t.432 = fcmp uno float %t.423, 0.000000e+00
  %t.433 = or i1 %t.431, %t.432
  %t.434 = select i1 %t.433, float %t.423, float %t.428
  %t.435 = select i1 %t.429, float %t.434, float %t.423
  %t.437 = or i64 %t.399, 2
  %t.438 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.437
  %t.439 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.437
  %t.440 = load float, float* %t.438, align 4
  %t.441 = load i1, i1* %t.439, align 1
  %t.443 = fcmp ogt float %t.435, %t.440
  %t.444 = fcmp uno float %t.435, 0.000000e+00
  %t.445 = or i1 %t.443, %t.444
  %t.446 = select i1 %t.445, float %t.435, float %t.440
  %t.447 = select i1 %t.441, float %t.446, float %t.435
  %t.449 = or i64 %t.399, 3
  %t.450 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.449
  %t.451 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.449
  %t.452 = load float, float* %t.450, align 4
  %t.453 = load i1, i1* %t.451, align 1
  %t.455 = fcmp ogt float %t.447, %t.452
  %t.456 = fcmp uno float %t.447, 0.000000e+00
  %t.457 = or i1 %t.455, %t.456
  %t.458 = select i1 %t.457, float %t.447, float %t.452
  %t.459 = select i1 %t.453, float %t.458, float %t.447
  %t.461 = or i64 %t.399, 4
  %t.462 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.461
  %t.463 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.461
  %t.464 = load float, float* %t.462, align 4
  %t.465 = load i1, i1* %t.463, align 1
  %t.467 = fcmp ogt float %t.459, %t.464
  %t.468 = fcmp uno float %t.459, 0.000000e+00
  %t.469 = or i1 %t.467, %t.468
  %t.470 = select i1 %t.469, float %t.459, float %t.464
  %t.471 = select i1 %t.465, float %t.470, float %t.459
  %t.473 = or i64 %t.399, 5
  %t.474 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.473
  %t.475 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.473
  %t.476 = load float, float* %t.474, align 4
  %t.477 = load i1, i1* %t.475, align 1
  %t.479 = fcmp ogt float %t.471, %t.476
  %t.480 = fcmp uno float %t.471, 0.000000e+00
  %t.481 = or i1 %t.479, %t.480
  %t.482 = select i1 %t.481, float %t.471, float %t.476
  %t.483 = select i1 %t.477, float %t.482, float %t.471
  %t.485 = or i64 %t.399, 6
  %t.486 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.485
  %t.487 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.485
  %t.488 = load float, float* %t.486, align 4
  %t.489 = load i1, i1* %t.487, align 1
  %t.491 = fcmp ogt float %t.483, %t.488
  %t.492 = fcmp uno float %t.483, 0.000000e+00
  %t.493 = or i1 %t.491, %t.492
  %t.494 = select i1 %t.493, float %t.483, float %t.488
  %t.495 = select i1 %t.489, float %t.494, float %t.483
  %t.497 = or i64 %t.399, 7
  %t.498 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.497
  %t.499 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.497
  %t.500 = load float, float* %t.498, align 4
  %t.501 = load i1, i1* %t.499, align 1
  %t.503 = fcmp ogt float %t.495, %t.500
  %t.504 = fcmp uno float %t.495, 0.000000e+00
  %t.505 = or i1 %t.503, %t.504
  %t.506 = select i1 %t.505, float %t.495, float %t.500
  %t.507 = select i1 %t.501, float %t.506, float %t.495
  %t.509 = bitcast float %t.507 to i32
  %t.511 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.509, i16 16)
  %t.512 = bitcast i32 %t.511 to float
  %t.513 = fcmp ogt float %t.507, %t.512
  %t.514 = fcmp uno float %t.507, 0.000000e+00
  %t.515 = or i1 %t.513, %t.514
  %t.516 = select i1 %t.515, float %t.507, float %t.512
  %t.518 = bitcast float %t.516 to i32
  %t.520 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.518, i16 8)
  %t.521 = bitcast i32 %t.520 to float
  %t.522 = fcmp ogt float %t.516, %t.521
  %t.523 = fcmp uno float %t.516, 0.000000e+00
  %t.524 = or i1 %t.522, %t.523
  %t.525 = select i1 %t.524, float %t.516, float %t.521
  %t.527 = bitcast float %t.525 to i32
  %t.529 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.527, i16 4)
  %t.530 = bitcast i32 %t.529 to float
  %t.531 = fcmp ogt float %t.525, %t.530
  %t.532 = fcmp uno float %t.525, 0.000000e+00
  %t.533 = or i1 %t.531, %t.532
  %t.534 = select i1 %t.533, float %t.525, float %t.530
  %t.536 = bitcast float %t.534 to i32
  %t.538 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.536, i16 2)
  %t.539 = bitcast i32 %t.538 to float
  %t.540 = fcmp ogt float %t.534, %t.539
  %t.541 = fcmp uno float %t.534, 0.000000e+00
  %t.542 = or i1 %t.540, %t.541
  %t.543 = select i1 %t.542, float %t.534, float %t.539
  %t.545 = bitcast float %t.543 to i32
  %t.547 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.545, i16 1)
  br i1 %t.259, label %lane.lead.556, label %lane.merged.557

lane.lead.556:                                    ; preds = %tile.body.394
  %t.548 = bitcast i32 %t.547 to float
  %t.549 = fcmp ogt float %t.543, %t.548
  %t.550 = fcmp uno float %t.543, 0.000000e+00
  %t.551 = or i1 %t.549, %t.550
  %t.552 = select i1 %t.551, float %t.543, float %t.548
  store float %t.552, float addrspace(3)* %t.560, align 4
  br label %lane.merged.557

lane.merged.557:                                  ; preds = %lane.lead.556, %tile.body.394
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.565 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 0), align 16
  %t.569 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 1), align 4
  %t.570 = fcmp ogt float %t.565, %t.569
  %t.571 = fcmp uno float %t.565, 0.000000e+00
  %t.572 = or i1 %t.571, %t.570
  %t.573 = select i1 %t.572, float %t.565, float %t.569
  %t.577 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 2), align 8
  %t.578 = fcmp ogt float %t.573, %t.577
  %t.579 = fcmp uno float %t.573, 0.000000e+00
  %t.580 = or i1 %t.578, %t.579
  %t.581 = select i1 %t.580, float %t.573, float %t.577
  %t.585 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 3), align 4
  %t.586 = fcmp ogt float %t.581, %t.585
  %t.587 = fcmp uno float %t.581, 0.000000e+00
  %t.588 = or i1 %t.586, %t.587
  %t.589 = select i1 %t.588, float %t.581, float %t.585
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.608 = zext i1 %t.417 to i32
  %t.617 = zext i1 %t.429 to i32
  %t.619 = add nuw nsw i32 %t.617, %t.608
  %t.626 = zext i1 %t.441 to i32
  %t.628 = add nuw nsw i32 %t.619, %t.626
  %t.635 = zext i1 %t.453 to i32
  %t.637 = add nuw nsw i32 %t.628, %t.635
  %t.644 = zext i1 %t.465 to i32
  %t.646 = add nuw nsw i32 %t.637, %t.644
  %t.653 = zext i1 %t.477 to i32
  %t.655 = add nuw nsw i32 %t.646, %t.653
  %t.662 = zext i1 %t.489 to i32
  %t.664 = add nuw nsw i32 %t.655, %t.662
  %t.671 = zext i1 %t.501 to i32
  %t.673 = add nuw nsw i32 %t.664, %t.671
  %t.676 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.673, i16 16)
  %t.677 = add i32 %t.676, %t.673
  %t.680 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.677, i16 8)
  %t.681 = add i32 %t.677, %t.680
  %t.684 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.681, i16 4)
  %t.685 = add i32 %t.681, %t.684
  %t.688 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.685, i16 2)
  %t.689 = add i32 %t.685, %t.688
  %t.692 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.689, i16 1)
  br i1 %t.259, label %lane.lead.697, label %lane.merged.698

lane.lead.697:                                    ; preds = %lane.merged.557
  %t.693 = add i32 %t.689, %t.692
  store i32 %t.693, i32 addrspace(3)* %t.701, align 4
  br label %lane.merged.698

lane.merged.698:                                  ; preds = %lane.lead.697, %lane.merged.557
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.706 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.710 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.711 = add i32 %t.710, %t.706
  %t.715 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.716 = add i32 %t.711, %t.715
  %t.720 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.721 = sub i32 0, %t.720
  %t.722 = icmp ne i32 %t.716, %t.721
  %t.725 = getelementptr [4 x float], [4 x float]* %krn.table.384.slot105, i64 0, i64 %krn.tile.axis.385.slot.0115
  store float %t.589, float* %t.725, align 4
  %t.726 = getelementptr [4 x i1], [4 x i1]* %krn.table.384.valid.slot106, i64 0, i64 %krn.tile.axis.385.slot.0115
  store i1 %t.722, i1* %t.726, align 1
  %t.730 = add nuw nsw i64 %krn.tile.axis.385.slot.0115, 1
  %t.390 = icmp ult i64 %krn.tile.axis.385.slot.0115, 3
  br i1 %t.390, label %tile.body.394, label %count.body.744

count.body.744:                                   ; preds = %lane.merged.698
  %t.763 = load float, float* %t.761, align 4
  %t.764 = load i1, i1* %t.762, align 1
  %t.765 = fcmp ogt float %m.slot.0118, %t.763
  %t.766 = fcmp uno float %m.slot.0118, 0.000000e+00
  %t.767 = or i1 %t.766, %t.765
  %t.768 = select i1 %t.767, float %m.slot.0118, float %t.763
  %t.769 = and i1 %m.valid.slot.0119, %t.764
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.323, label %stage.store.859, label %count.end.845

stage.store.859:                                  ; preds = %count.body.744
  store float %t.768, float addrspace(3)* %t.869, align 16
  store i1 %t.769, i1 addrspace(3)* %t.878, align 16
  br label %count.end.845

count.end.845:                                    ; preds = %stage.store.859, %count.body.744
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %tile.body.891

tile.body.891:                                    ; preds = %count.end.845, %lane.merged.1515
  %krn.tile.axis.882.slot.0116 = phi i64 [ 0, %count.end.845 ], [ %t.1548, %lane.merged.1515 ]
  %t.896 = shl nuw nsw i64 %krn.tile.axis.882.slot.0116, 3
  %t.911 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.896
  %t.912 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.896
  %t.913 = load float, float* %t.911, align 4
  %t.914 = load i1, i1* %t.912, align 1
  %t.915 = shl nuw nsw i64 %krn.tile.axis.882.slot.0116, 4
  %t.922 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.830, i64 0, i64 %t.915
  %t.923 = bitcast i8 addrspace(3)* %t.922 to float addrspace(3)*
  %t.924 = load float, float addrspace(3)* %t.923, align 16
  %t.932 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.830.valid, i64 0, i64 %t.915
  %t.933 = bitcast i8 addrspace(3)* %t.932 to i1 addrspace(3)*
  %t.934 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.935 = fsub float %t.913, %t.924
  %t.936 = and i1 %t.914, %t.934
  %t.937 = tail call float @air.exp.f32(float %t.935)
  %t.940 = select i1 %t.936, float %t.937, float -0.000000e+00
  %t.942 = or i64 %t.896, 1
  %t.943 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.942
  %t.944 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.942
  %t.945 = load float, float* %t.943, align 4
  %t.946 = load i1, i1* %t.944, align 1
  %t.956 = load float, float addrspace(3)* %t.923, align 16
  %t.966 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.967 = fsub float %t.945, %t.956
  %t.968 = and i1 %t.946, %t.966
  %t.969 = tail call float @air.exp.f32(float %t.967)
  %t.971 = fadd float %t.940, %t.969
  %t.972 = select i1 %t.968, float %t.971, float %t.940
  %t.974 = or i64 %t.896, 2
  %t.975 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.974
  %t.976 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.974
  %t.977 = load float, float* %t.975, align 4
  %t.978 = load i1, i1* %t.976, align 1
  %t.988 = load float, float addrspace(3)* %t.923, align 16
  %t.998 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.999 = fsub float %t.977, %t.988
  %t.1000 = and i1 %t.978, %t.998
  %t.1001 = tail call float @air.exp.f32(float %t.999)
  %t.1003 = fadd float %t.972, %t.1001
  %t.1004 = select i1 %t.1000, float %t.1003, float %t.972
  %t.1006 = or i64 %t.896, 3
  %t.1007 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.1006
  %t.1008 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.1006
  %t.1009 = load float, float* %t.1007, align 4
  %t.1010 = load i1, i1* %t.1008, align 1
  %t.1020 = load float, float addrspace(3)* %t.923, align 16
  %t.1030 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1031 = fsub float %t.1009, %t.1020
  %t.1032 = and i1 %t.1010, %t.1030
  %t.1033 = tail call float @air.exp.f32(float %t.1031)
  %t.1035 = fadd float %t.1004, %t.1033
  %t.1036 = select i1 %t.1032, float %t.1035, float %t.1004
  %t.1038 = or i64 %t.896, 4
  %t.1039 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.1038
  %t.1040 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.1038
  %t.1041 = load float, float* %t.1039, align 4
  %t.1042 = load i1, i1* %t.1040, align 1
  %t.1052 = load float, float addrspace(3)* %t.923, align 16
  %t.1062 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1063 = fsub float %t.1041, %t.1052
  %t.1064 = and i1 %t.1042, %t.1062
  %t.1065 = tail call float @air.exp.f32(float %t.1063)
  %t.1067 = fadd float %t.1036, %t.1065
  %t.1068 = select i1 %t.1064, float %t.1067, float %t.1036
  %t.1070 = or i64 %t.896, 5
  %t.1071 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.1070
  %t.1072 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.1070
  %t.1073 = load float, float* %t.1071, align 4
  %t.1074 = load i1, i1* %t.1072, align 1
  %t.1084 = load float, float addrspace(3)* %t.923, align 16
  %t.1094 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1095 = fsub float %t.1073, %t.1084
  %t.1096 = and i1 %t.1074, %t.1094
  %t.1097 = tail call float @air.exp.f32(float %t.1095)
  %t.1099 = fadd float %t.1068, %t.1097
  %t.1100 = select i1 %t.1096, float %t.1099, float %t.1068
  %t.1102 = or i64 %t.896, 6
  %t.1103 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.1102
  %t.1104 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.1102
  %t.1105 = load float, float* %t.1103, align 4
  %t.1106 = load i1, i1* %t.1104, align 1
  %t.1116 = load float, float addrspace(3)* %t.923, align 16
  %t.1126 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1127 = fsub float %t.1105, %t.1116
  %t.1128 = and i1 %t.1106, %t.1126
  %t.1129 = tail call float @air.exp.f32(float %t.1127)
  %t.1131 = fadd float %t.1100, %t.1129
  %t.1132 = select i1 %t.1128, float %t.1131, float %t.1100
  %t.1134 = or i64 %t.896, 7
  %t.1135 = getelementptr [32 x float], [32 x float]* %v.slot101, i64 0, i64 %t.1134
  %t.1136 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot102, i64 0, i64 %t.1134
  %t.1137 = load float, float* %t.1135, align 4
  %t.1138 = load i1, i1* %t.1136, align 1
  %t.1148 = load float, float addrspace(3)* %t.923, align 16
  %t.1158 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1159 = fsub float %t.1137, %t.1148
  %t.1160 = and i1 %t.1138, %t.1158
  %t.1161 = tail call float @air.exp.f32(float %t.1159)
  %t.1163 = fadd float %t.1132, %t.1161
  %t.1164 = select i1 %t.1160, float %t.1163, float %t.1132
  %t.1166 = bitcast float %t.1164 to i32
  %t.1168 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1166, i16 16)
  %t.1169 = bitcast i32 %t.1168 to float
  %t.1170 = fadd float %t.1164, %t.1169
  %t.1172 = bitcast float %t.1170 to i32
  %t.1174 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1172, i16 8)
  %t.1175 = bitcast i32 %t.1174 to float
  %t.1176 = fadd float %t.1170, %t.1175
  %t.1178 = bitcast float %t.1176 to i32
  %t.1180 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1178, i16 4)
  %t.1181 = bitcast i32 %t.1180 to float
  %t.1182 = fadd float %t.1176, %t.1181
  %t.1184 = bitcast float %t.1182 to i32
  %t.1186 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1184, i16 2)
  %t.1187 = bitcast i32 %t.1186 to float
  %t.1188 = fadd float %t.1182, %t.1187
  %t.1190 = bitcast float %t.1188 to i32
  %t.1192 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1190, i16 1)
  br i1 %t.259, label %lane.lead.1198, label %lane.merged.1199

lane.lead.1198:                                   ; preds = %tile.body.891
  %t.1193 = bitcast i32 %t.1192 to float
  %t.1194 = fadd float %t.1188, %t.1193
  store float %t.1194, float addrspace(3)* %t.560, align 4
  br label %lane.merged.1199

lane.merged.1199:                                 ; preds = %lane.lead.1198, %tile.body.891
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1207 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 0), align 16
  %t.1211 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 1), align 4
  %t.1212 = fadd float %t.1207, %t.1211
  %t.1216 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 2), align 8
  %t.1217 = fadd float %t.1212, %t.1216
  %t.1221 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 3), align 4
  %t.1222 = fadd float %t.1217, %t.1221
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1250 = load float, float addrspace(3)* %t.923, align 16
  %t.1260 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1261 = fsub float %t.913, %t.1250
  %t.1262 = and i1 %t.914, %t.1260
  %t.1263 = tail call float @air.exp.f32(float %t.1261)
  %t.1264 = zext i1 %t.1262 to i32
  %t.1282 = load float, float addrspace(3)* %t.923, align 16
  %t.1292 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1293 = fsub float %t.945, %t.1282
  %t.1294 = and i1 %t.946, %t.1292
  %t.1295 = tail call float @air.exp.f32(float %t.1293)
  %t.1296 = zext i1 %t.1294 to i32
  %t.1298 = add nuw nsw i32 %t.1296, %t.1264
  %t.1314 = load float, float addrspace(3)* %t.923, align 16
  %t.1324 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1325 = fsub float %t.977, %t.1314
  %t.1326 = and i1 %t.978, %t.1324
  %t.1327 = tail call float @air.exp.f32(float %t.1325)
  %t.1328 = zext i1 %t.1326 to i32
  %t.1330 = add nuw nsw i32 %t.1298, %t.1328
  %t.1346 = load float, float addrspace(3)* %t.923, align 16
  %t.1356 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1357 = fsub float %t.1009, %t.1346
  %t.1358 = and i1 %t.1010, %t.1356
  %t.1359 = tail call float @air.exp.f32(float %t.1357)
  %t.1360 = zext i1 %t.1358 to i32
  %t.1362 = add nuw nsw i32 %t.1330, %t.1360
  %t.1378 = load float, float addrspace(3)* %t.923, align 16
  %t.1388 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1389 = fsub float %t.1041, %t.1378
  %t.1390 = and i1 %t.1042, %t.1388
  %t.1391 = tail call float @air.exp.f32(float %t.1389)
  %t.1392 = zext i1 %t.1390 to i32
  %t.1394 = add nuw nsw i32 %t.1362, %t.1392
  %t.1410 = load float, float addrspace(3)* %t.923, align 16
  %t.1420 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1421 = fsub float %t.1073, %t.1410
  %t.1422 = and i1 %t.1074, %t.1420
  %t.1423 = tail call float @air.exp.f32(float %t.1421)
  %t.1424 = zext i1 %t.1422 to i32
  %t.1426 = add nuw nsw i32 %t.1394, %t.1424
  %t.1442 = load float, float addrspace(3)* %t.923, align 16
  %t.1452 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1453 = fsub float %t.1105, %t.1442
  %t.1454 = and i1 %t.1106, %t.1452
  %t.1455 = tail call float @air.exp.f32(float %t.1453)
  %t.1456 = zext i1 %t.1454 to i32
  %t.1458 = add nuw nsw i32 %t.1426, %t.1456
  %t.1474 = load float, float addrspace(3)* %t.923, align 16
  %t.1484 = load i1, i1 addrspace(3)* %t.933, align 16
  %t.1485 = fsub float %t.1137, %t.1474
  %t.1486 = and i1 %t.1138, %t.1484
  %t.1487 = tail call float @air.exp.f32(float %t.1485)
  %t.1488 = zext i1 %t.1486 to i32
  %t.1490 = add nuw nsw i32 %t.1458, %t.1488
  %t.1493 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1490, i16 16)
  %t.1494 = add i32 %t.1490, %t.1493
  %t.1497 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1494, i16 8)
  %t.1498 = add i32 %t.1494, %t.1497
  %t.1501 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1498, i16 4)
  %t.1502 = add i32 %t.1498, %t.1501
  %t.1505 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1502, i16 2)
  %t.1506 = add i32 %t.1502, %t.1505
  %t.1509 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1506, i16 1)
  br i1 %t.259, label %lane.lead.1514, label %lane.merged.1515

lane.lead.1514:                                   ; preds = %lane.merged.1199
  %t.1510 = add i32 %t.1506, %t.1509
  store i32 %t.1510, i32 addrspace(3)* %t.701, align 4
  br label %lane.merged.1515

lane.merged.1515:                                 ; preds = %lane.lead.1514, %lane.merged.1199
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1523 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.1527 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.1528 = add i32 %t.1527, %t.1523
  %t.1532 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.1533 = add i32 %t.1528, %t.1532
  %t.1537 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1538 = sub i32 0, %t.1537
  %t.1539 = icmp ne i32 %t.1533, %t.1538
  %t.1540 = select i1 %t.1539, float %t.1222, float 0.000000e+00
  %t.1543 = getelementptr [4 x float], [4 x float]* %krn.table.881.slot107, i64 0, i64 %krn.tile.axis.882.slot.0116
  store float %t.1540, float* %t.1543, align 4
  %t.1544 = getelementptr [4 x i1], [4 x i1]* %krn.table.881.valid.slot108, i64 0, i64 %krn.tile.axis.882.slot.0116
  store i1 %t.1539, i1* %t.1544, align 1
  %t.1548 = add nuw nsw i64 %krn.tile.axis.882.slot.0116, 1
  %t.887 = icmp ult i64 %krn.tile.axis.882.slot.0116, 3
  br i1 %t.887, label %tile.body.891, label %count.body.1562

count.body.1562:                                  ; preds = %lane.merged.1515
  %t.1585 = fsub float %m.slot.0118, %t.768
  %t.1587 = tail call float @air.exp.f32(float %t.1585)
  %t.1588 = fmul float %s.slot.0120, %t.1587
  %t.1589 = and i1 %s.valid.slot.0121, %t.769
  %t.1594 = load float, float* %t.1592, align 4
  %t.1595 = load i1, i1* %t.1593, align 1
  %t.1596 = fadd float %t.1588, %t.1594
  %t.1597 = and i1 %t.1589, %t.1595
  %t.1639 = add i64 %krn.count.58.slot.0123, 1024
  %t.63 = icmp sgt i64 %x_n1, %t.1639
  br i1 %t.63, label %for.body.60, label %for.head.1641.preheader

for.body.1642:                                    ; preds = %for.body.1642.lr.ph, %count.end.1763
  %krn.count.1640.slot.0134 = phi i64 [ 0, %for.body.1642.lr.ph ], [ %t.1874, %count.end.1763 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.1668, label %stage.store.1676, label %count.end.1713.critedge

stage.store.1676:                                 ; preds = %for.body.1642
  store float %m.slot.0.lcssa, float addrspace(3)* %t.1686, align 16
  store i1 %m.valid.slot.0.lcssa, i1 addrspace(3)* %t.1695, align 16
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  store float %s.slot.0.lcssa, float addrspace(3)* %t.1737, align 16
  store i1 %s.valid.slot.0.lcssa, i1 addrspace(3)* %t.1746, align 16
  br label %count.end.1713

count.end.1713.critedge:                          ; preds = %for.body.1642
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %count.end.1713

count.end.1713:                                   ; preds = %count.end.1713.critedge, %stage.store.1676
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %count.body.1762

count.body.1762:                                  ; preds = %count.end.1713, %guard.skip.1858
  %krn.count.1760.slot.0132 = phi i64 [ 0, %count.end.1713 ], [ %t.1872, %guard.skip.1858 ]
  %t.1767 = shl nuw nsw i64 %krn.count.1760.slot.0132, 7
  %t.1768 = add nuw nsw i64 %t.1767, %t.11
  %t.1769 = icmp ult i64 %t.1768, 4096
  %t.1770 = select i1 %t.1769, i64 %t.1768, i64 4095
  %t.1771 = and i64 %t.1770, 1023
  %t.1772109 = lshr i64 %t.1770, 10
  %t.1776 = add nuw nsw i64 %t.1772109, %t.1775
  %t.1777 = icmp ult i64 %t.1776, %x_n0
  %t.1779 = or i64 %t.1771, %krn.count.1640.slot.0134
  %t.1780 = icmp ult i64 %t.1779, %x_n1
  %t.1781 = and i1 %t.1777, %t.1780
  %t.1781.not.demorgan = and i1 %t.1777, %t.1780
  %t.1781.not = xor i1 %t.1781.not.demorgan, true
  %brmerge1 = select i1 %krn.masked.slot.0.lcssa, i1 true, i1 %t.1781.not
  br i1 %brmerge1, label %joined.1784, label %tile.load.1788

tile.load.1788:                                   ; preds = %count.body.1762
  %t.1791 = mul i64 %t.1776, %x_n1
  %t.1792 = add i64 %t.1779, %x_off
  %t.1794 = add i64 %t.1792, %t.1791
  %t.1795 = shl i64 %t.1794, 2
  %t.1796 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.1795
  %t.1797 = bitcast i8 addrspace(1)* %t.1796 to float addrspace(1)*
  %t.1798 = load float, float addrspace(1)* %t.1797, align 4
  br label %joined.1784

joined.1784:                                      ; preds = %count.body.1762, %tile.load.1788
  %t.1800 = phi float [ %t.1798, %tile.load.1788 ], [ 0.000000e+00, %count.body.1762 ]
  %t.1804 = shl nuw nsw i64 %t.1772109, 4
  %t.1808 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1647, i64 0, i64 %t.1804
  %t.1809 = bitcast i8 addrspace(3)* %t.1808 to float addrspace(3)*
  %t.1810 = load float, float addrspace(3)* %t.1809, align 16
  %t.1818 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1647.valid, i64 0, i64 %t.1804
  %t.1819 = bitcast i8 addrspace(3)* %t.1818 to i1 addrspace(3)*
  %t.1820 = load i1, i1 addrspace(3)* %t.1819, align 16
  %t.1821 = fsub float %t.1800, %t.1810
  %t.1822 = and i1 %t.1781, %t.1820
  %t.1823 = tail call float @air.exp.f32(float %t.1821)
  %t.1841 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1698.valid, i64 0, i64 %t.1804
  %t.1842 = bitcast i8 addrspace(3)* %t.1841 to i1 addrspace(3)*
  %t.1843 = load i1, i1 addrspace(3)* %t.1842, align 16
  %t.1845 = and i1 %t.1822, %t.1843
  %t.1850 = icmp ult i64 %t.1776, %y_n0
  %t.1853 = icmp ult i64 %t.1779, %y_n1
  %t.1854 = and i1 %t.1769, %t.1845
  %t.1855 = and i1 %t.1850, %t.1854
  %t.1856 = and i1 %t.1853, %t.1855
  %t.1856.not = xor i1 %t.1856, true
  %brmerge111 = select i1 %t.1856.not, i1 true, i1 %krn.masked.slot.0.lcssa
  br i1 %brmerge111, label %guard.skip.1858, label %unfailed.1859

unfailed.1859:                                    ; preds = %joined.1784
  %t.1864 = mul i64 %t.1776, %y_s0
  %t.1865 = add i64 %t.1864, %y_off
  %t.1866 = mul i64 %t.1779, %y_s1
  %t.1867 = add i64 %t.1865, %t.1866
  %t.1868 = shl i64 %t.1867, 2
  %t.1869 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.1868
  %t.1870 = bitcast i8 addrspace(1)* %t.1869 to float addrspace(1)*
  %t.1831 = getelementptr [64 x i8], [64 x i8] addrspace(3)* @krn.stage.1698, i64 0, i64 %t.1804
  %t.1832 = bitcast i8 addrspace(3)* %t.1831 to float addrspace(3)*
  %t.1833 = load float, float addrspace(3)* %t.1832, align 16
  %t.1844 = fdiv float %t.1823, %t.1833
  store float %t.1844, float addrspace(1)* %t.1870, align 4
  br label %guard.skip.1858

guard.skip.1858:                                  ; preds = %joined.1784, %unfailed.1859
  %t.1872 = add nuw nsw i64 %krn.count.1760.slot.0132, 1
  %t.1765 = icmp ult i64 %krn.count.1760.slot.0132, 31
  br i1 %t.1765, label %count.body.1762, label %count.end.1763

count.end.1763:                                   ; preds = %guard.skip.1858
  %t.1874 = add i64 %krn.count.1640.slot.0134, 1024
  %t.1645 = icmp slt i64 %t.1874, %x_n1
  br i1 %t.1645, label %for.body.1642, label %done.1876

done.1876:                                        ; preds = %count.end.1763, %for.head.1641.preheader
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.smin.i64(i64, i64) #0

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.umin.i64(i64, i64) #0

; Function Attrs: argmemonly nofree nounwind willreturn writeonly
declare void @llvm.memset.p1i8.i64(i8 addrspace(1)* nocapture writeonly, i8, i64, i1 immarg) #1

attributes #0 = { nocallback nofree nosync nounwind readnone speculatable willreturn }
attributes #1 = { argmemonly nofree nounwind willreturn writeonly }

!air.kernel = !{!0}
!air.version = !{!11}
!air.language_version = !{!12}
!air.compile_options = !{!13, !14, !15}
!llvm.module.flags = !{!16, !17, !18, !19, !20, !21, !22}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @softmax_rows, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar"}
!6 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!7 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!8 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!9 = !{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!10 = !{i32 7, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!11 = !{i32 2, i32 9, i32 0}
!12 = !{!"Metal", i32 4, i32 1, i32 0}
!13 = !{!"air.compile.denorms_disable"}
!14 = !{!"air.compile.fast_math_disable"}
!15 = !{!"air.compile.framebuffer_fetch_disable"}
!16 = !{i32 1, !"wchar_size", i32 4}
!17 = !{i32 7, !"air.max_device_buffers", i32 31}
!18 = !{i32 7, !"air.max_constant_buffers", i32 31}
!19 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!20 = !{i32 7, !"air.max_textures", i32 128}
!21 = !{i32 7, !"air.max_read_write_textures", i32 8}
!22 = !{i32 7, !"air.max_samplers", i32 16}
