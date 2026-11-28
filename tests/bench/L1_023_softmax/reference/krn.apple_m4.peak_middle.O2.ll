; krn 0.0.1, kernel peak_middle, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.lane.partial = internal unnamed_addr addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal unnamed_addr addrspace(3) global [4 x i32] undef, align 16

declare i32 @air.simd_shuffle_xor.i32(i32, i16) local_unnamed_addr

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

define void @peak_middle(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %peak, i8 addrspace(1)* nocapture %krn.err, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroups_per_grid) local_unnamed_addr {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %1 = bitcast i8 addrspace(2)* %x_n2.slot to i64 addrspace(2)*
  %x_n2 = load i64, i64 addrspace(2)* %1, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %2 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %2, align 8
  %peak_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 56
  %3 = bitcast i8 addrspace(2)* %peak_n0.slot to i64 addrspace(2)*
  %peak_n0 = load i64, i64 addrspace(2)* %3, align 8
  %peak_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %4 = bitcast i8 addrspace(2)* %peak_n1.slot to i64 addrspace(2)*
  %peak_n1 = load i64, i64 addrspace(2)* %4, align 8
  %peak_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %5 = bitcast i8 addrspace(2)* %peak_n2.slot to i64 addrspace(2)*
  %peak_n2 = load i64, i64 addrspace(2)* %5, align 8
  %peak_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 104
  %6 = bitcast i8 addrspace(2)* %peak_off.slot to i64 addrspace(2)*
  %peak_off = load i64, i64 addrspace(2)* %6, align 8
  %x_s0 = mul i64 %x_n2, %x_n1
  %krn.table.86.slot42 = alloca [64 x i32], align 4
  %krn.table.86.valid.slot43 = alloca [64 x i1], align 1
  %krn.table.326.slot44 = alloca [64 x float], align 4
  %krn.table.326.valid.slot45 = alloca [64 x i1], align 1
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.9 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.10 = zext i32 %t.9 to i64
  %t.11 = shl nuw nsw i64 %t.10, 6
  %t.15 = sub i64 %x_n2, %t.11
  %7 = tail call i64 @llvm.smin.i64(i64 %t.15, i64 64)
  %t.18 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.19 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.20 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.21 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.22 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.25 = mul i32 %t.22, %t.20
  %reass.add = add i32 %t.25, %t.19
  %reass.mul = mul i32 %reass.add, %t.21
  %t.27 = add i32 %reass.mul, %t.18
  %t.28 = zext i32 %t.27 to i64
  %8 = tail call i64 @llvm.umin.i64(i64 %t.28, i64 63)
  %t.43 = zext i32 %t.1 to i64
  %t.44 = icmp ugt i64 %x_n0, %t.43
  %t.46 = icmp ne i64 %x_n1, 0
  %t.50 = or i64 %8, %t.11
  %t.51 = icmp ult i64 %t.50, %x_n2
  %t.52 = and i1 %t.44, %t.46
  %t.53 = and i1 %t.52, %t.51
  br i1 %t.53, label %tile.load.60, label %joined.56

tile.load.60:                                     ; preds = %krn.entry
  %t.63 = mul i64 %x_s0, %t.43
  %t.64 = add i64 %x_off, %t.50
  %t.68 = add i64 %t.64, %t.63
  %t.69 = shl i64 %t.68, 2
  %t.70 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.69
  %t.71 = bitcast i8 addrspace(1)* %t.70 to float addrspace(1)*
  %t.72 = load float, float addrspace(1)* %t.71, align 4
  br label %joined.56

joined.56:                                        ; preds = %krn.entry, %tile.load.60
  %t.74 = phi float [ %t.72, %tile.load.60 ], [ 0.000000e+00, %krn.entry ]
  %t.8450 = icmp sgt i64 %x_n1, 0
  br i1 %t.8450, label %tile.head.95.preheader.lr.ph, label %count.body.649

tile.head.95.preheader.lr.ph:                     ; preds = %joined.56
  %t.114 = icmp ult i32 %t.27, 64
  %t.115 = select i1 %t.114, i64 %t.28, i64 0
  %t.176 = and i32 %t.27, 31
  %t.177 = icmp eq i32 %t.176, 0
  %9 = lshr i32 %t.27, 3
  %t.180 = and i32 %9, 536870908
  %10 = zext i32 %t.180 to i64
  %t.181 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %10
  %t.182 = bitcast i8 addrspace(3)* %t.181 to i32 addrspace(3)*
  %t.254 = select i1 %t.114, i64 %t.28, i64 63
  %t.259 = getelementptr [64 x i32], [64 x i32]* %krn.table.86.slot42, i64 0, i64 %t.254
  %t.260 = getelementptr [64 x i1], [64 x i1]* %krn.table.86.valid.slot43, i64 0, i64 %t.254
  %t.276 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2
  %t.277 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0
  %t.278 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1
  %t.281 = mul i32 %t.278, %t.276
  %reass.add58 = add i32 %t.281, %t.1
  %reass.mul59 = mul i32 %reass.add58, %t.277
  %t.283 = add i32 %reass.mul59, %t.9
  %counter.i = bitcast i8 addrspace(1)* %krn.err to i32 addrspace(1)*
  %flags.at.i = getelementptr i8, i8 addrspace(1)* %krn.err, i64 4
  %flags.i = bitcast i8 addrspace(1)* %flags.at.i to i32 addrspace(1)*
  %capacity.at.i = getelementptr i8, i8 addrspace(1)* %krn.err, i64 8
  %capacity.p.i = bitcast i8 addrspace(1)* %capacity.at.i to i32 addrspace(1)*
  %records.i = getelementptr i8, i8 addrspace(1)* %krn.err, i64 16
  %t.378 = mul i64 %x_s0, %t.43
  %t.379 = add i64 %t.378, %x_off
  %11 = lshr i32 %t.27, 3
  %t.448 = and i32 %11, 536870908
  %12 = zext i32 %t.448 to i64
  %t.449 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i64 %12
  %t.450 = bitcast i8 addrspace(3)* %t.449 to float addrspace(3)*
  %t.560 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %12
  %t.561 = bitcast i8 addrspace(3)* %t.560 to i32 addrspace(3)*
  %t.621 = getelementptr [64 x float], [64 x float]* %krn.table.326.slot44, i64 0, i64 %8
  %t.622 = getelementptr [64 x i1], [64 x i1]* %krn.table.326.valid.slot45, i64 0, i64 %8
  br label %tile.head.95.preheader

tile.head.95.preheader:                           ; preds = %tile.head.95.preheader.lr.ph, %count.body.604
  %krn.count.79.slot.055 = phi i64 [ 0, %tile.head.95.preheader.lr.ph ], [ %t.635, %count.body.604 ]
  %krn.masked.slot.054 = phi i1 [ false, %tile.head.95.preheader.lr.ph ], [ %krn.masked.slot.1.lcssa, %count.body.604 ]
  %total.valid.slot.052 = phi i1 [ %t.53, %tile.head.95.preheader.lr.ph ], [ %t.629, %count.body.604 ]
  %total.slot.051 = phi float [ %t.74, %tile.head.95.preheader.lr.ph ], [ %t.628, %count.body.604 ]
  %t.120 = add i64 %krn.count.79.slot.055, %t.115
  %t.121 = icmp ult i64 %t.120, %x_n1
  %t.127 = and i1 %t.44, %t.121
  br label %tile.body.96

count.head.245.preheader:                         ; preds = %lane.merged.179
  %t.261 = load i32, i32* %t.259, align 4
  %t.262 = load i1, i1* %t.260, align 1
  %t.263 = icmp eq i32 %t.261, 0
  %t.264 = xor i1 %krn.masked.slot.054, true
  %t.267 = and i1 %t.114, %t.262
  %t.268 = and i1 %t.263, %t.267
  %t.269 = and i1 %t.268, %t.264
  br i1 %t.269, label %raise.element.265, label %count.end.247

tile.body.96:                                     ; preds = %tile.head.95.preheader, %lane.merged.179
  %krn.tile.axis.94.slot.047 = phi i64 [ 0, %tile.head.95.preheader ], [ %t.227, %lane.merged.179 ]
  %t.125 = add nuw nsw i64 %krn.tile.axis.94.slot.047, %t.11
  %t.126 = icmp ult i64 %t.125, %x_n2
  %t.128 = and i1 %t.127, %t.126
  %narrow46 = select i1 %t.114, i1 %t.128, i1 false
  %t.154 = zext i1 %narrow46 to i32
  %t.157 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.154, i16 16)
  %t.158 = add i32 %t.157, %t.154
  %t.161 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.158, i16 8)
  %t.162 = add i32 %t.158, %t.161
  %t.165 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.162, i16 4)
  %t.166 = add i32 %t.162, %t.165
  %t.169 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.166, i16 2)
  %t.170 = add i32 %t.166, %t.169
  %t.173 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.170, i16 1)
  br i1 %t.177, label %lane.lead.178, label %lane.merged.179

lane.lead.178:                                    ; preds = %tile.body.96
  %t.174 = add i32 %t.170, %t.173
  store i32 %t.174, i32 addrspace(3)* %t.182, align 4
  br label %lane.merged.179

lane.merged.179:                                  ; preds = %lane.lead.178, %tile.body.96
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.187 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.191 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.192 = add i32 %t.191, %t.187
  %t.196 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.197 = add i32 %t.192, %t.196
  %t.201 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  %t.202 = add i32 %t.197, %t.201
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.220 = icmp slt i64 %krn.tile.axis.94.slot.047, %7
  %t.224 = getelementptr [64 x i32], [64 x i32]* %krn.table.86.slot42, i64 0, i64 %krn.tile.axis.94.slot.047
  store i32 %t.202, i32* %t.224, align 4
  %t.225 = getelementptr [64 x i1], [64 x i1]* %krn.table.86.valid.slot43, i64 0, i64 %krn.tile.axis.94.slot.047
  store i1 %t.220, i1* %t.225, align 1
  %t.227 = add nuw nsw i64 %krn.tile.axis.94.slot.047, 1
  %t.99 = icmp ult i64 %krn.tile.axis.94.slot.047, 63
  br i1 %t.99, label %tile.body.96, label %count.head.245.preheader

raise.element.265:                                ; preds = %count.head.245.preheader
  %claim.i = atomicrmw add i32 addrspace(1)* %counter.i, i32 1 monotonic, align 4
  %wrapped.i = icmp eq i32 %claim.i, -1
  br i1 %wrapped.i, label %saturate.i, label %room.i

saturate.i:                                       ; preds = %raise.element.265
  %unused.i = atomicrmw or i32 addrspace(1)* %flags.i, i32 1 monotonic, align 4
  br label %room.i

room.i:                                           ; preds = %saturate.i, %raise.element.265
  %capacity.i = load i32, i32 addrspace(1)* %capacity.p.i, align 4
  %fits.i = icmp ult i32 %claim.i, %capacity.i
  br i1 %fits.i, label %write.i, label %count.end.247

write.i:                                          ; preds = %room.i
  %index.i = zext i32 %claim.i to i64
  %offset.i = mul nuw nsw i64 %index.i, 96
  %slot.at.i = getelementptr i8, i8 addrspace(1)* %records.i, i64 %offset.i
  store i8 2, i8 addrspace(1)* %slot.at.i, align 8
  %13 = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 1
  store i8 2, i8 addrspace(1)* %13, align 1
  %14 = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 2
  store i8 1, i8 addrspace(1)* %14, align 2
  %15 = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 3
  store i8 0, i8 addrspace(1)* %15, align 1
  %slot.repack47.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 4
  %16 = bitcast i8 addrspace(1)* %slot.repack47.i to i16 addrspace(1)*
  store i16 9, i16 addrspace(1)* %16, align 4
  %slot.repack49.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 6
  %17 = bitcast i8 addrspace(1)* %slot.repack49.i to i16 addrspace(1)*
  store i16 0, i16 addrspace(1)* %17, align 2
  %slot.repack51.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 8
  %18 = bitcast i8 addrspace(1)* %slot.repack51.i to i16 addrspace(1)*
  store i16 0, i16 addrspace(1)* %18, align 8
  %slot.repack53.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 10
  %19 = bitcast i8 addrspace(1)* %slot.repack53.i to i16 addrspace(1)*
  store i16 0, i16 addrspace(1)* %19, align 2
  %slot.repack55.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 12
  %20 = bitcast i8 addrspace(1)* %slot.repack55.i to i32 addrspace(1)*
  store i32 %claim.i, i32 addrspace(1)* %20, align 4
  %slot.repack57.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 16
  %21 = bitcast i8 addrspace(1)* %slot.repack57.i to i32 addrspace(1)*
  store i32 %t.283, i32 addrspace(1)* %21, align 8
  %slot.repack59.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 20
  %22 = bitcast i8 addrspace(1)* %slot.repack59.i to i32 addrspace(1)*
  store i32 %t.27, i32 addrspace(1)* %22, align 4
  %slot.repack61.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 24
  %23 = bitcast i8 addrspace(1)* %slot.repack61.i to i64 addrspace(1)*
  store i64 -1, i64 addrspace(1)* %23, align 8
  %slot.repack63.i = getelementptr inbounds i8, i8 addrspace(1)* %slot.at.i, i64 32
  call void @llvm.memset.p1i8.i64(i8 addrspace(1)* noundef align 8 dereferenceable(64) %slot.repack63.i, i8 0, i64 64, i1 false)
  br label %count.end.247

count.end.247:                                    ; preds = %count.head.245.preheader, %room.i, %write.i
  %krn.masked.slot.1.lcssa = phi i1 [ %krn.masked.slot.054, %count.head.245.preheader ], [ true, %room.i ], [ true, %write.i ]
  %t.380 = mul i64 %t.120, %x_n2
  %t.381 = add i64 %t.379, %t.380
  br label %tile.body.336

tile.body.336:                                    ; preds = %count.end.247, %lane.merged.558
  %krn.tile.axis.334.slot.049 = phi i64 [ 0, %count.end.247 ], [ %t.588, %lane.merged.558 ]
  %t.365 = add nuw nsw i64 %krn.tile.axis.334.slot.049, %t.11
  %t.366 = icmp ult i64 %t.365, %x_n2
  %t.368 = and i1 %t.127, %t.366
  %t.368.not = xor i1 %t.368, true
  %brmerge2 = select i1 %krn.masked.slot.1.lcssa, i1 true, i1 %t.368.not
  br i1 %brmerge2, label %joined.371, label %tile.load.375

tile.load.375:                                    ; preds = %tile.body.336
  %t.383 = add i64 %t.381, %t.365
  %t.384 = shl i64 %t.383, 2
  %t.385 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.384
  %t.386 = bitcast i8 addrspace(1)* %t.385 to float addrspace(1)*
  %t.387 = load float, float addrspace(1)* %t.386, align 4
  br label %joined.371

joined.371:                                       ; preds = %tile.body.336, %tile.load.375
  %t.389 = phi float [ %t.387, %tile.load.375 ], [ 0.000000e+00, %tile.body.336 ]
  %t.390 = and i1 %t.114, %t.368
  %t.397 = select i1 %t.390, float %t.389, float 0xFFF0000000000000
  %t.399 = bitcast float %t.397 to i32
  %t.401 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.399, i16 16)
  %t.402 = bitcast i32 %t.401 to float
  %t.403 = fcmp ogt float %t.397, %t.402
  %t.404 = fcmp uno float %t.397, 0.000000e+00
  %t.405 = or i1 %t.404, %t.403
  %t.406 = select i1 %t.405, float %t.397, float %t.402
  %t.408 = bitcast float %t.406 to i32
  %t.410 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.408, i16 8)
  %t.411 = bitcast i32 %t.410 to float
  %t.412 = fcmp ogt float %t.406, %t.411
  %t.413 = fcmp uno float %t.406, 0.000000e+00
  %t.414 = or i1 %t.412, %t.413
  %t.415 = select i1 %t.414, float %t.406, float %t.411
  %t.417 = bitcast float %t.415 to i32
  %t.419 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.417, i16 4)
  %t.420 = bitcast i32 %t.419 to float
  %t.421 = fcmp ogt float %t.415, %t.420
  %t.422 = fcmp uno float %t.415, 0.000000e+00
  %t.423 = or i1 %t.421, %t.422
  %t.424 = select i1 %t.423, float %t.415, float %t.420
  %t.426 = bitcast float %t.424 to i32
  %t.428 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.426, i16 2)
  %t.429 = bitcast i32 %t.428 to float
  %t.430 = fcmp ogt float %t.424, %t.429
  %t.431 = fcmp uno float %t.424, 0.000000e+00
  %t.432 = or i1 %t.430, %t.431
  %t.433 = select i1 %t.432, float %t.424, float %t.429
  %t.435 = bitcast float %t.433 to i32
  %t.437 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.435, i16 1)
  br i1 %t.177, label %lane.lead.446, label %lane.merged.447

lane.lead.446:                                    ; preds = %joined.371
  %t.438 = bitcast i32 %t.437 to float
  %t.439 = fcmp ogt float %t.433, %t.438
  %t.440 = fcmp uno float %t.433, 0.000000e+00
  %t.441 = or i1 %t.439, %t.440
  %t.442 = select i1 %t.441, float %t.433, float %t.438
  store float %t.442, float addrspace(3)* %t.450, align 4
  br label %lane.merged.447

lane.merged.447:                                  ; preds = %lane.lead.446, %joined.371
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.455 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 0), align 16
  %t.459 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 1), align 4
  %t.460 = fcmp ogt float %t.455, %t.459
  %t.461 = fcmp uno float %t.455, 0.000000e+00
  %t.462 = or i1 %t.461, %t.460
  %t.463 = select i1 %t.462, float %t.455, float %t.459
  %t.467 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 2), align 8
  %t.468 = fcmp ogt float %t.463, %t.467
  %t.469 = fcmp uno float %t.463, 0.000000e+00
  %t.470 = or i1 %t.468, %t.469
  %t.471 = select i1 %t.470, float %t.463, float %t.467
  %t.475 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 3), align 4
  %t.476 = fcmp ogt float %t.471, %t.475
  %t.477 = fcmp uno float %t.471, 0.000000e+00
  %t.478 = or i1 %t.476, %t.477
  %t.479 = select i1 %t.478, float %t.471, float %t.475
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %narrow = select i1 %t.114, i1 %t.368, i1 false
  %t.533 = zext i1 %narrow to i32
  %t.536 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.533, i16 16)
  %t.537 = add i32 %t.536, %t.533
  %t.540 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.537, i16 8)
  %t.541 = add i32 %t.537, %t.540
  %t.544 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.541, i16 4)
  %t.545 = add i32 %t.541, %t.544
  %t.548 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.545, i16 2)
  %t.549 = add i32 %t.545, %t.548
  %t.552 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.549, i16 1)
  br i1 %t.177, label %lane.lead.557, label %lane.merged.558

lane.lead.557:                                    ; preds = %lane.merged.447
  %t.553 = add i32 %t.549, %t.552
  store i32 %t.553, i32 addrspace(3)* %t.561, align 4
  br label %lane.merged.558

lane.merged.558:                                  ; preds = %lane.lead.557, %lane.merged.447
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.566 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.570 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.571 = add i32 %t.570, %t.566
  %t.575 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.576 = add i32 %t.571, %t.575
  %t.580 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.581 = sub i32 0, %t.580
  %t.582 = icmp ne i32 %t.576, %t.581
  %t.585 = getelementptr [64 x float], [64 x float]* %krn.table.326.slot44, i64 0, i64 %krn.tile.axis.334.slot.049
  store float %t.479, float* %t.585, align 4
  %t.586 = getelementptr [64 x i1], [64 x i1]* %krn.table.326.valid.slot45, i64 0, i64 %krn.tile.axis.334.slot.049
  store i1 %t.582, i1* %t.586, align 1
  %t.588 = add nuw nsw i64 %krn.tile.axis.334.slot.049, 1
  %t.339 = icmp ult i64 %krn.tile.axis.334.slot.049, 63
  br i1 %t.339, label %tile.body.336, label %count.body.604

count.body.604:                                   ; preds = %lane.merged.558
  %t.623 = load float, float* %t.621, align 4
  %t.624 = load i1, i1* %t.622, align 1
  %t.625 = fcmp ogt float %total.slot.051, %t.623
  %t.626 = fcmp uno float %total.slot.051, 0.000000e+00
  %t.627 = or i1 %t.626, %t.625
  %t.628 = select i1 %t.627, float %total.slot.051, float %t.623
  %t.629 = and i1 %total.valid.slot.052, %t.624
  %t.635 = add i64 %krn.count.79.slot.055, 64
  %t.84 = icmp sgt i64 %x_n1, %t.635
  br i1 %t.84, label %tile.head.95.preheader, label %count.body.649

count.body.649:                                   ; preds = %count.body.604, %joined.56
  %total.slot.0.lcssa = phi float [ %t.74, %joined.56 ], [ %t.628, %count.body.604 ]
  %total.valid.slot.0.lcssa = phi i1 [ %t.53, %joined.56 ], [ %t.629, %count.body.604 ]
  %krn.masked.slot.0.lcssa = phi i1 [ false, %joined.56 ], [ %krn.masked.slot.1.lcssa, %count.body.604 ]
  %t.656 = icmp ult i32 %t.27, 64
  %t.657 = select i1 %t.656, i64 %t.28, i64 63
  %t.666 = icmp ugt i64 %peak_n0, %t.43
  %t.668 = icmp ne i64 %peak_n1, 0
  %t.672 = add nuw nsw i64 %t.657, %t.11
  %t.673 = icmp ult i64 %t.672, %peak_n2
  %t.674 = and i1 %t.656, %total.valid.slot.0.lcssa
  %t.675 = and i1 %t.666, %t.674
  %t.676 = and i1 %t.668, %t.675
  %t.677 = and i1 %t.673, %t.676
  %t.677.not = xor i1 %t.677, true
  %brmerge = select i1 %t.677.not, i1 true, i1 %krn.masked.slot.0.lcssa
  br i1 %brmerge, label %done.697, label %unfailed.680

unfailed.680:                                     ; preds = %count.body.649
  %peak_s0 = mul i64 %peak_n1, %t.43
  %t.685 = mul i64 %peak_s0, %peak_n2
  %t.686 = add i64 %peak_off, %t.672
  %t.690 = add i64 %t.686, %t.685
  %t.691 = shl i64 %t.690, 2
  %t.692 = getelementptr i8, i8 addrspace(1)* %peak, i64 %t.691
  %t.693 = bitcast i8 addrspace(1)* %t.692 to float addrspace(1)*
  store float %total.slot.0.lcssa, float addrspace(1)* %t.693, align 4
  br label %done.697

done.697:                                         ; preds = %unfailed.680, %count.body.649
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

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @peak_middle, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar"}
!6 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 112, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!7 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!8 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!9 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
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
