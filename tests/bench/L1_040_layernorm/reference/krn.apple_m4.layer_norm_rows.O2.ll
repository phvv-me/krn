; krn 0.0.1, kernel layer_norm_rows, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.lane.partial = internal unnamed_addr addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal unnamed_addr addrspace(3) global [4 x i32] undef, align 16
@krn.stage.766.0 = internal unnamed_addr addrspace(3) global float undef, align 16
@krn.stage.766.valid.0 = internal unnamed_addr addrspace(3) global i1 undef, align 16
@krn.stage.1404.0 = internal unnamed_addr addrspace(3) global float undef, align 16
@krn.stage.1404.valid.0 = internal unnamed_addr addrspace(3) global i1 undef, align 16
@krn.stage.1455.0 = internal unnamed_addr addrspace(3) global float undef, align 16
@krn.stage.1455.valid.0 = internal unnamed_addr addrspace(3) global i1 undef, align 16

declare i32 @air.simd_shuffle_xor.i32(i32, i16) local_unnamed_addr

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

; Function Attrs: mustprogress nocallback nofree nosync nounwind readnone speculatable willreturn
declare float @llvm.sqrt.f32(float) #0

define void @layer_norm_rows(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %y, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroup_position_in_grid) local_unnamed_addr {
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
  %t.3499 = icmp sgt i64 %x_n1, 0
  br i1 %t.3499, label %for.body.31.lr.ph, label %count.body.680

for.body.31.lr.ph:                                ; preds = %krn.entry
  %t.40 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.41 = zext i32 %t.40 to i64
  %t.98 = icmp ugt i64 %x_n0, %t.41
  %t.106 = mul i64 %x_n1, %t.41
  %t.107 = add i64 %x_off, %t.106
  %t.324 = and i32 %t.10, 31
  %t.325 = icmp eq i32 %t.324, 0
  %7 = lshr i32 %t.10, 3
  %t.328 = and i32 %7, 536870908
  %8 = zext i32 %t.328 to i64
  %t.329 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i64 %8
  %t.330 = bitcast i8 addrspace(3)* %t.329 to float addrspace(3)*
  %t.589 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %8
  %t.590 = bitcast i8 addrspace(3)* %t.589 to i32 addrspace(3)*
  br label %for.body.31

for.body.31:                                      ; preds = %for.body.31.lr.ph, %lane.merged.587
  %krn.count.29.slot.0102 = phi i64 [ 0, %for.body.31.lr.ph ], [ %t.662, %lane.merged.587 ]
  %mean.slot.0101 = phi float [ 0.000000e+00, %for.body.31.lr.ph ], [ %t.655, %lane.merged.587 ]
  %mean.valid.slot.0100 = phi i1 [ true, %for.body.31.lr.ph ], [ %t.656, %lane.merged.587 ]
  %t.100 = add i64 %krn.count.29.slot.0102, %t.11
  %t.101 = icmp ult i64 %t.100, %x_n1
  %t.102 = and i1 %t.98, %t.101
  br i1 %t.102, label %tile.load.103, label %tile.end.105

tile.load.103:                                    ; preds = %for.body.31
  %t.109 = add i64 %t.107, %t.100
  %t.110 = shl i64 %t.109, 2
  %t.111 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.110
  %t.112 = bitcast i8 addrspace(1)* %t.111 to float addrspace(1)*
  %t.113 = load float, float addrspace(1)* %t.112, align 4
  br label %tile.end.105

tile.end.105:                                     ; preds = %for.body.31, %tile.load.103
  %t.117 = phi float [ -0.000000e+00, %for.body.31 ], [ %t.113, %tile.load.103 ]
  %t.125 = add i64 %t.100, 128
  %t.126 = icmp ult i64 %t.125, %x_n1
  %t.127 = and i1 %t.98, %t.126
  br i1 %t.127, label %tile.load.128, label %tile.end.130

tile.load.128:                                    ; preds = %tile.end.105
  %t.132 = add i64 %t.106, %t.125
  %t.134 = add i64 %t.132, %x_off
  %t.135 = shl i64 %t.134, 2
  %t.136 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.135
  %t.137 = bitcast i8 addrspace(1)* %t.136 to float addrspace(1)*
  %t.138 = load float, float addrspace(1)* %t.137, align 4
  br label %tile.end.130

tile.end.130:                                     ; preds = %tile.end.105, %tile.load.128
  %t.139 = phi float [ %t.138, %tile.load.128 ], [ 0.000000e+00, %tile.end.105 ]
  %t.141 = fadd float %t.117, %t.139
  %t.142 = select i1 %t.127, float %t.141, float %t.117
  %t.150 = add i64 %t.100, 256
  %t.151 = icmp ult i64 %t.150, %x_n1
  %t.152 = and i1 %t.98, %t.151
  br i1 %t.152, label %tile.load.153, label %tile.end.155

tile.load.153:                                    ; preds = %tile.end.130
  %t.157 = add i64 %t.106, %t.150
  %t.159 = add i64 %t.157, %x_off
  %t.160 = shl i64 %t.159, 2
  %t.161 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.160
  %t.162 = bitcast i8 addrspace(1)* %t.161 to float addrspace(1)*
  %t.163 = load float, float addrspace(1)* %t.162, align 4
  br label %tile.end.155

tile.end.155:                                     ; preds = %tile.end.130, %tile.load.153
  %t.164 = phi float [ %t.163, %tile.load.153 ], [ 0.000000e+00, %tile.end.130 ]
  %t.166 = fadd float %t.142, %t.164
  %t.167 = select i1 %t.152, float %t.166, float %t.142
  %t.175 = add i64 %t.100, 384
  %t.176 = icmp ult i64 %t.175, %x_n1
  %t.177 = and i1 %t.98, %t.176
  br i1 %t.177, label %tile.load.178, label %tile.end.180

tile.load.178:                                    ; preds = %tile.end.155
  %t.182 = add i64 %t.106, %t.175
  %t.184 = add i64 %t.182, %x_off
  %t.185 = shl i64 %t.184, 2
  %t.186 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.185
  %t.187 = bitcast i8 addrspace(1)* %t.186 to float addrspace(1)*
  %t.188 = load float, float addrspace(1)* %t.187, align 4
  br label %tile.end.180

tile.end.180:                                     ; preds = %tile.end.155, %tile.load.178
  %t.189 = phi float [ %t.188, %tile.load.178 ], [ 0.000000e+00, %tile.end.155 ]
  %t.191 = fadd float %t.167, %t.189
  %t.192 = select i1 %t.177, float %t.191, float %t.167
  %t.200 = add i64 %t.100, 512
  %t.201 = icmp ult i64 %t.200, %x_n1
  %t.202 = and i1 %t.98, %t.201
  br i1 %t.202, label %tile.load.203, label %tile.end.205

tile.load.203:                                    ; preds = %tile.end.180
  %t.207 = add i64 %t.106, %t.200
  %t.209 = add i64 %t.207, %x_off
  %t.210 = shl i64 %t.209, 2
  %t.211 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.210
  %t.212 = bitcast i8 addrspace(1)* %t.211 to float addrspace(1)*
  %t.213 = load float, float addrspace(1)* %t.212, align 4
  br label %tile.end.205

tile.end.205:                                     ; preds = %tile.end.180, %tile.load.203
  %t.214 = phi float [ %t.213, %tile.load.203 ], [ 0.000000e+00, %tile.end.180 ]
  %t.216 = fadd float %t.192, %t.214
  %t.217 = select i1 %t.202, float %t.216, float %t.192
  %t.225 = add i64 %t.100, 640
  %t.226 = icmp ult i64 %t.225, %x_n1
  %t.227 = and i1 %t.98, %t.226
  br i1 %t.227, label %tile.load.228, label %tile.end.230

tile.load.228:                                    ; preds = %tile.end.205
  %t.232 = add i64 %t.106, %t.225
  %t.234 = add i64 %t.232, %x_off
  %t.235 = shl i64 %t.234, 2
  %t.236 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.235
  %t.237 = bitcast i8 addrspace(1)* %t.236 to float addrspace(1)*
  %t.238 = load float, float addrspace(1)* %t.237, align 4
  br label %tile.end.230

tile.end.230:                                     ; preds = %tile.end.205, %tile.load.228
  %t.239 = phi float [ %t.238, %tile.load.228 ], [ 0.000000e+00, %tile.end.205 ]
  %t.241 = fadd float %t.217, %t.239
  %t.242 = select i1 %t.227, float %t.241, float %t.217
  %t.250 = add i64 %t.100, 768
  %t.251 = icmp ult i64 %t.250, %x_n1
  %t.252 = and i1 %t.98, %t.251
  br i1 %t.252, label %tile.load.253, label %tile.end.255

tile.load.253:                                    ; preds = %tile.end.230
  %t.257 = add i64 %t.106, %t.250
  %t.259 = add i64 %t.257, %x_off
  %t.260 = shl i64 %t.259, 2
  %t.261 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.260
  %t.262 = bitcast i8 addrspace(1)* %t.261 to float addrspace(1)*
  %t.263 = load float, float addrspace(1)* %t.262, align 4
  br label %tile.end.255

tile.end.255:                                     ; preds = %tile.end.230, %tile.load.253
  %t.264 = phi float [ %t.263, %tile.load.253 ], [ 0.000000e+00, %tile.end.230 ]
  %t.266 = fadd float %t.242, %t.264
  %t.267 = select i1 %t.252, float %t.266, float %t.242
  %t.275 = add i64 %t.100, 896
  %t.276 = icmp ult i64 %t.275, %x_n1
  %t.277 = and i1 %t.98, %t.276
  br i1 %t.277, label %tile.load.278, label %tile.end.280

tile.load.278:                                    ; preds = %tile.end.255
  %t.282 = add i64 %t.106, %t.275
  %t.284 = add i64 %t.282, %x_off
  %t.285 = shl i64 %t.284, 2
  %t.286 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.285
  %t.287 = bitcast i8 addrspace(1)* %t.286 to float addrspace(1)*
  %t.288 = load float, float addrspace(1)* %t.287, align 4
  br label %tile.end.280

tile.end.280:                                     ; preds = %tile.end.255, %tile.load.278
  %t.289 = phi float [ %t.288, %tile.load.278 ], [ 0.000000e+00, %tile.end.255 ]
  %t.291 = fadd float %t.267, %t.289
  %t.292 = select i1 %t.277, float %t.291, float %t.267
  %t.294 = bitcast float %t.292 to i32
  %t.296 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.294, i16 16)
  %t.297 = bitcast i32 %t.296 to float
  %t.298 = fadd float %t.292, %t.297
  %t.300 = bitcast float %t.298 to i32
  %t.302 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.300, i16 8)
  %t.303 = bitcast i32 %t.302 to float
  %t.304 = fadd float %t.298, %t.303
  %t.306 = bitcast float %t.304 to i32
  %t.308 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.306, i16 4)
  %t.309 = bitcast i32 %t.308 to float
  %t.310 = fadd float %t.304, %t.309
  %t.312 = bitcast float %t.310 to i32
  %t.314 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.312, i16 2)
  %t.315 = bitcast i32 %t.314 to float
  %t.316 = fadd float %t.310, %t.315
  %t.318 = bitcast float %t.316 to i32
  %t.320 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.318, i16 1)
  br i1 %t.325, label %lane.lead.326, label %lane.merged.327

lane.lead.326:                                    ; preds = %tile.end.280
  %t.321 = bitcast i32 %t.320 to float
  %t.322 = fadd float %t.316, %t.321
  store float %t.322, float addrspace(3)* %t.330, align 4
  br label %lane.merged.327

lane.merged.327:                                  ; preds = %lane.lead.326, %tile.end.280
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.335 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 0), align 16
  %t.339 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 1), align 4
  %t.340 = fadd float %t.335, %t.339
  %t.344 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 2), align 8
  %t.345 = fadd float %t.340, %t.344
  %t.349 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 3), align 4
  %t.350 = fadd float %t.345, %t.349
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.385 = zext i1 %t.102 to i32
  %t.410 = zext i1 %t.127 to i32
  %t.435 = zext i1 %t.152 to i32
  %t.460 = zext i1 %t.177 to i32
  %t.485 = zext i1 %t.202 to i32
  %t.510 = zext i1 %t.227 to i32
  %t.535 = zext i1 %t.252 to i32
  %t.560 = zext i1 %t.277 to i32
  %t.412 = add nuw nsw i32 %t.435, %t.410
  %t.437 = add nuw nsw i32 %t.412, %t.460
  %t.462 = add nuw nsw i32 %t.437, %t.485
  %t.487 = add nuw nsw i32 %t.462, %t.510
  %t.512 = add nuw nsw i32 %t.487, %t.535
  %t.537 = add nuw nsw i32 %t.512, %t.560
  %t.562 = add nuw nsw i32 %t.537, %t.385
  %t.565 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.562, i16 16)
  %t.566 = add i32 %t.565, %t.562
  %t.569 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.566, i16 8)
  %t.570 = add i32 %t.566, %t.569
  %t.573 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.570, i16 4)
  %t.574 = add i32 %t.570, %t.573
  %t.577 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.574, i16 2)
  %t.578 = add i32 %t.574, %t.577
  %t.581 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.578, i16 1)
  br i1 %t.325, label %lane.lead.586, label %lane.merged.587

lane.lead.586:                                    ; preds = %lane.merged.327
  %t.582 = add i32 %t.578, %t.581
  store i32 %t.582, i32 addrspace(3)* %t.590, align 4
  br label %lane.merged.587

lane.merged.587:                                  ; preds = %lane.lead.586, %lane.merged.327
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.595 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.599 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.600 = add i32 %t.599, %t.595
  %t.604 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.605 = add i32 %t.600, %t.604
  %t.609 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.610 = sub i32 0, %t.609
  %t.611 = icmp ne i32 %t.605, %t.610
  %t.612 = select i1 %t.611, float %t.350, float 0.000000e+00
  %t.655 = fadd float %mean.slot.0101, %t.612
  %t.656 = and i1 %mean.valid.slot.0100, %t.611
  %t.662 = add i64 %krn.count.29.slot.0102, 1024
  %t.34 = icmp sgt i64 %x_n1, %t.662
  br i1 %t.34, label %for.body.31, label %count.body.680

count.body.680:                                   ; preds = %lane.merged.587, %krn.entry
  %mean.valid.slot.0.lcssa = phi i1 [ true, %krn.entry ], [ %t.656, %lane.merged.587 ]
  %mean.slot.0.lcssa = phi float [ 0.000000e+00, %krn.entry ], [ %t.655, %lane.merged.587 ]
  %t.695 = sitofp i64 %x_n1 to float
  %t.696 = fdiv float %mean.slot.0.lcssa, %t.695
  br i1 %t.3499, label %for.body.731.lr.ph, label %count.body.1373

for.body.731.lr.ph:                               ; preds = %count.body.680
  %t.736 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.737 = zext i32 %t.736 to i64
  %t.787 = icmp eq i32 %t.10, 0
  %t.845 = icmp ugt i64 %x_n0, %t.737
  %t.853 = mul i64 %x_n1, %t.737
  %t.854 = add i64 %x_off, %t.853
  %t.1097 = and i32 %t.10, 31
  %t.1098 = icmp eq i32 %t.1097, 0
  %9 = lshr i32 %t.10, 3
  %t.1101 = and i32 %9, 536870908
  %10 = zext i32 %t.1101 to i64
  %t.1102 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i64 %10
  %t.1103 = bitcast i8 addrspace(3)* %t.1102 to float addrspace(3)*
  %t.1282 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %10
  %t.1283 = bitcast i8 addrspace(3)* %t.1282 to i32 addrspace(3)*
  %11 = tail call i64 @llvm.umin.i64(i64 %t.11, i64 1023)
  %12 = call i64 @llvm.umin.i64(i64 %t.11, i64 895)
  %13 = add nuw nsw i64 %12, 128
  %14 = call i64 @llvm.umin.i64(i64 %t.11, i64 767)
  %15 = add nuw nsw i64 %14, 256
  %16 = call i64 @llvm.umin.i64(i64 %t.11, i64 639)
  %17 = add nuw nsw i64 %16, 384
  %18 = call i64 @llvm.umin.i64(i64 %t.11, i64 511)
  %19 = or i64 %18, 512
  %20 = call i64 @llvm.umin.i64(i64 %t.11, i64 383)
  %21 = add nuw nsw i64 %20, 640
  %22 = call i64 @llvm.umin.i64(i64 %t.11, i64 255)
  %23 = or i64 %22, 768
  %24 = call i64 @llvm.umin.i64(i64 %t.11, i64 127)
  %25 = or i64 %24, 896
  br label %for.body.731

for.body.731:                                     ; preds = %for.body.731.lr.ph, %lane.merged.1280
  %krn.count.729.slot.0114 = phi i64 [ 0, %for.body.731.lr.ph ], [ %t.1355, %lane.merged.1280 ]
  %variance.slot.0111 = phi float [ 0.000000e+00, %for.body.731.lr.ph ], [ %t.1348, %lane.merged.1280 ]
  %variance.valid.slot.0110 = phi i1 [ true, %for.body.731.lr.ph ], [ %t.1349, %lane.merged.1280 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.787, label %stage.store.795, label %count.end.781

stage.store.795:                                  ; preds = %for.body.731
  store float %t.696, float addrspace(3)* @krn.stage.766.0, align 16
  store i1 %mean.valid.slot.0.lcssa, i1 addrspace(3)* @krn.stage.766.valid.0, align 16
  br label %count.end.781

count.end.781:                                    ; preds = %stage.store.795, %for.body.731
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.871 = load float, float addrspace(3)* @krn.stage.766.0, align 16
  %t.881 = load i1, i1 addrspace(3)* @krn.stage.766.valid.0, align 16
  %t.847 = or i64 %krn.count.729.slot.0114, %11
  %t.848 = icmp ult i64 %t.847, %x_n1
  %t.849 = and i1 %t.845, %t.848
  br i1 %t.849, label %tile.load.850, label %tile.end.852

tile.load.850:                                    ; preds = %count.end.781
  %t.856 = add i64 %t.847, %t.854
  %t.857 = shl i64 %t.856, 2
  %t.858 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857
  %t.859 = bitcast i8 addrspace(1)* %t.858 to float addrspace(1)*
  %t.860 = load float, float addrspace(1)* %t.859, align 4
  br label %tile.end.852

tile.end.852:                                     ; preds = %count.end.781, %tile.load.850
  %t.861 = phi float [ %t.860, %tile.load.850 ], [ 0.000000e+00, %count.end.781 ]
  %t.882 = fsub float %t.861, %t.871
  %t.883 = and i1 %t.849, %t.881
  %t.847.1 = or i64 %krn.count.729.slot.0114, %13
  %t.848.1 = icmp ult i64 %t.847.1, %x_n1
  %t.849.1 = and i1 %t.845, %t.848.1
  br i1 %t.849.1, label %tile.load.850.1, label %tile.end.852.1

tile.load.850.1:                                  ; preds = %tile.end.852
  %t.856.1 = add i64 %t.847.1, %t.854
  %t.857.1 = shl i64 %t.856.1, 2
  %t.858.1 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857.1
  %t.859.1 = bitcast i8 addrspace(1)* %t.858.1 to float addrspace(1)*
  %t.860.1 = load float, float addrspace(1)* %t.859.1, align 4
  br label %tile.end.852.1

tile.end.852.1:                                   ; preds = %tile.load.850.1, %tile.end.852
  %t.861.1 = phi float [ %t.860.1, %tile.load.850.1 ], [ 0.000000e+00, %tile.end.852 ]
  %t.882.1 = fsub float %t.861.1, %t.871
  %t.883.1 = and i1 %t.849.1, %t.881
  %t.847.2 = or i64 %krn.count.729.slot.0114, %15
  %t.848.2 = icmp ult i64 %t.847.2, %x_n1
  %t.849.2 = and i1 %t.845, %t.848.2
  br i1 %t.849.2, label %tile.load.850.2, label %tile.end.852.2

tile.load.850.2:                                  ; preds = %tile.end.852.1
  %t.856.2 = add i64 %t.847.2, %t.854
  %t.857.2 = shl i64 %t.856.2, 2
  %t.858.2 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857.2
  %t.859.2 = bitcast i8 addrspace(1)* %t.858.2 to float addrspace(1)*
  %t.860.2 = load float, float addrspace(1)* %t.859.2, align 4
  br label %tile.end.852.2

tile.end.852.2:                                   ; preds = %tile.load.850.2, %tile.end.852.1
  %t.861.2 = phi float [ %t.860.2, %tile.load.850.2 ], [ 0.000000e+00, %tile.end.852.1 ]
  %t.882.2 = fsub float %t.861.2, %t.871
  %t.883.2 = and i1 %t.849.2, %t.881
  %t.847.3 = or i64 %krn.count.729.slot.0114, %17
  %t.848.3 = icmp ult i64 %t.847.3, %x_n1
  %t.849.3 = and i1 %t.845, %t.848.3
  br i1 %t.849.3, label %tile.load.850.3, label %tile.end.852.3

tile.load.850.3:                                  ; preds = %tile.end.852.2
  %t.856.3 = add i64 %t.847.3, %t.854
  %t.857.3 = shl i64 %t.856.3, 2
  %t.858.3 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857.3
  %t.859.3 = bitcast i8 addrspace(1)* %t.858.3 to float addrspace(1)*
  %t.860.3 = load float, float addrspace(1)* %t.859.3, align 4
  br label %tile.end.852.3

tile.end.852.3:                                   ; preds = %tile.load.850.3, %tile.end.852.2
  %t.861.3 = phi float [ %t.860.3, %tile.load.850.3 ], [ 0.000000e+00, %tile.end.852.2 ]
  %t.882.3 = fsub float %t.861.3, %t.871
  %t.883.3 = and i1 %t.849.3, %t.881
  %t.847.4 = or i64 %krn.count.729.slot.0114, %19
  %t.848.4 = icmp ult i64 %t.847.4, %x_n1
  %t.849.4 = and i1 %t.845, %t.848.4
  br i1 %t.849.4, label %tile.load.850.4, label %tile.end.852.4

tile.load.850.4:                                  ; preds = %tile.end.852.3
  %t.856.4 = add i64 %t.847.4, %t.854
  %t.857.4 = shl i64 %t.856.4, 2
  %t.858.4 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857.4
  %t.859.4 = bitcast i8 addrspace(1)* %t.858.4 to float addrspace(1)*
  %t.860.4 = load float, float addrspace(1)* %t.859.4, align 4
  br label %tile.end.852.4

tile.end.852.4:                                   ; preds = %tile.load.850.4, %tile.end.852.3
  %t.861.4 = phi float [ %t.860.4, %tile.load.850.4 ], [ 0.000000e+00, %tile.end.852.3 ]
  %t.882.4 = fsub float %t.861.4, %t.871
  %t.883.4 = and i1 %t.849.4, %t.881
  %t.847.5 = or i64 %krn.count.729.slot.0114, %21
  %t.848.5 = icmp ult i64 %t.847.5, %x_n1
  %t.849.5 = and i1 %t.845, %t.848.5
  br i1 %t.849.5, label %tile.load.850.5, label %tile.end.852.5

tile.load.850.5:                                  ; preds = %tile.end.852.4
  %t.856.5 = add i64 %t.847.5, %t.854
  %t.857.5 = shl i64 %t.856.5, 2
  %t.858.5 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857.5
  %t.859.5 = bitcast i8 addrspace(1)* %t.858.5 to float addrspace(1)*
  %t.860.5 = load float, float addrspace(1)* %t.859.5, align 4
  br label %tile.end.852.5

tile.end.852.5:                                   ; preds = %tile.load.850.5, %tile.end.852.4
  %t.861.5 = phi float [ %t.860.5, %tile.load.850.5 ], [ 0.000000e+00, %tile.end.852.4 ]
  %t.882.5 = fsub float %t.861.5, %t.871
  %t.883.5 = and i1 %t.849.5, %t.881
  %t.847.6 = or i64 %krn.count.729.slot.0114, %23
  %t.848.6 = icmp ult i64 %t.847.6, %x_n1
  %t.849.6 = and i1 %t.845, %t.848.6
  br i1 %t.849.6, label %tile.load.850.6, label %tile.end.852.6

tile.load.850.6:                                  ; preds = %tile.end.852.5
  %t.856.6 = add i64 %t.847.6, %t.854
  %t.857.6 = shl i64 %t.856.6, 2
  %t.858.6 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857.6
  %t.859.6 = bitcast i8 addrspace(1)* %t.858.6 to float addrspace(1)*
  %t.860.6 = load float, float addrspace(1)* %t.859.6, align 4
  br label %tile.end.852.6

tile.end.852.6:                                   ; preds = %tile.load.850.6, %tile.end.852.5
  %t.861.6 = phi float [ %t.860.6, %tile.load.850.6 ], [ 0.000000e+00, %tile.end.852.5 ]
  %t.882.6 = fsub float %t.861.6, %t.871
  %t.883.6 = and i1 %t.849.6, %t.881
  %t.847.7 = or i64 %krn.count.729.slot.0114, %25
  %t.848.7 = icmp ult i64 %t.847.7, %x_n1
  %t.849.7 = and i1 %t.845, %t.848.7
  br i1 %t.849.7, label %tile.load.850.7, label %tile.end.852.7

tile.load.850.7:                                  ; preds = %tile.end.852.6
  %t.856.7 = add i64 %t.847.7, %t.854
  %t.857.7 = shl i64 %t.856.7, 2
  %t.858.7 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857.7
  %t.859.7 = bitcast i8 addrspace(1)* %t.858.7 to float addrspace(1)*
  %t.860.7 = load float, float addrspace(1)* %t.859.7, align 4
  br label %tile.end.852.7

tile.end.852.7:                                   ; preds = %tile.load.850.7, %tile.end.852.6
  %t.861.7 = phi float [ %t.860.7, %tile.load.850.7 ], [ 0.000000e+00, %tile.end.852.6 ]
  %t.882.7 = fsub float %t.861.7, %t.871
  %t.883.7 = and i1 %t.849.7, %t.881
  %t.956 = fmul float %t.882, %t.882
  %t.960 = select i1 %t.883, float %t.956, float -0.000000e+00
  %t.971 = fmul float %t.882.1, %t.882.1
  %t.974 = fadd float %t.960, %t.971
  %t.975 = select i1 %t.883.1, float %t.974, float %t.960
  %t.986 = fmul float %t.882.2, %t.882.2
  %t.989 = fadd float %t.975, %t.986
  %t.990 = select i1 %t.883.2, float %t.989, float %t.975
  %t.1001 = fmul float %t.882.3, %t.882.3
  %t.1004 = fadd float %t.990, %t.1001
  %t.1005 = select i1 %t.883.3, float %t.1004, float %t.990
  %t.1016 = fmul float %t.882.4, %t.882.4
  %t.1019 = fadd float %t.1005, %t.1016
  %t.1020 = select i1 %t.883.4, float %t.1019, float %t.1005
  %t.1031 = fmul float %t.882.5, %t.882.5
  %t.1034 = fadd float %t.1020, %t.1031
  %t.1035 = select i1 %t.883.5, float %t.1034, float %t.1020
  %t.1046 = fmul float %t.882.6, %t.882.6
  %t.1049 = fadd float %t.1035, %t.1046
  %t.1050 = select i1 %t.883.6, float %t.1049, float %t.1035
  %t.1061 = fmul float %t.882.7, %t.882.7
  %t.1064 = fadd float %t.1050, %t.1061
  %t.1065 = select i1 %t.883.7, float %t.1064, float %t.1050
  %t.1067 = bitcast float %t.1065 to i32
  %t.1069 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1067, i16 16)
  %t.1070 = bitcast i32 %t.1069 to float
  %t.1071 = fadd float %t.1065, %t.1070
  %t.1073 = bitcast float %t.1071 to i32
  %t.1075 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1073, i16 8)
  %t.1076 = bitcast i32 %t.1075 to float
  %t.1077 = fadd float %t.1071, %t.1076
  %t.1079 = bitcast float %t.1077 to i32
  %t.1081 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1079, i16 4)
  %t.1082 = bitcast i32 %t.1081 to float
  %t.1083 = fadd float %t.1077, %t.1082
  %t.1085 = bitcast float %t.1083 to i32
  %t.1087 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1085, i16 2)
  %t.1088 = bitcast i32 %t.1087 to float
  %t.1089 = fadd float %t.1083, %t.1088
  %t.1091 = bitcast float %t.1089 to i32
  %t.1093 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1091, i16 1)
  br i1 %t.1098, label %lane.lead.1099, label %lane.merged.1100

lane.lead.1099:                                   ; preds = %tile.end.852.7
  %t.1094 = bitcast i32 %t.1093 to float
  %t.1095 = fadd float %t.1089, %t.1094
  store float %t.1095, float addrspace(3)* %t.1103, align 4
  br label %lane.merged.1100

lane.merged.1100:                                 ; preds = %lane.lead.1099, %tile.end.852.7
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1108 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 0), align 16
  %t.1112 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 1), align 4
  %t.1113 = fadd float %t.1108, %t.1112
  %t.1117 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 2), align 8
  %t.1118 = fadd float %t.1113, %t.1117
  %t.1122 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 3), align 4
  %t.1123 = fadd float %t.1118, %t.1122
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1148 = zext i1 %t.883 to i32
  %t.1163 = zext i1 %t.883.1 to i32
  %t.1165 = add nuw nsw i32 %t.1148, %t.1163
  %t.1178 = zext i1 %t.883.2 to i32
  %t.1180 = add nuw nsw i32 %t.1165, %t.1178
  %t.1193 = zext i1 %t.883.3 to i32
  %t.1195 = add nuw nsw i32 %t.1180, %t.1193
  %t.1208 = zext i1 %t.883.4 to i32
  %t.1210 = add nuw nsw i32 %t.1195, %t.1208
  %t.1223 = zext i1 %t.883.5 to i32
  %t.1225 = add nuw nsw i32 %t.1210, %t.1223
  %t.1238 = zext i1 %t.883.6 to i32
  %t.1240 = add nuw nsw i32 %t.1225, %t.1238
  %t.1253 = zext i1 %t.883.7 to i32
  %t.1255 = add nuw nsw i32 %t.1240, %t.1253
  %t.1258 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1255, i16 16)
  %t.1259 = add i32 %t.1258, %t.1255
  %t.1262 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1259, i16 8)
  %t.1263 = add i32 %t.1259, %t.1262
  %t.1266 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1263, i16 4)
  %t.1267 = add i32 %t.1263, %t.1266
  %t.1270 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1267, i16 2)
  %t.1271 = add i32 %t.1267, %t.1270
  %t.1274 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.1271, i16 1)
  br i1 %t.1098, label %lane.lead.1279, label %lane.merged.1280

lane.lead.1279:                                   ; preds = %lane.merged.1100
  %t.1275 = add i32 %t.1271, %t.1274
  store i32 %t.1275, i32 addrspace(3)* %t.1283, align 4
  br label %lane.merged.1280

lane.merged.1280:                                 ; preds = %lane.lead.1279, %lane.merged.1100
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1288 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.1292 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.1293 = add i32 %t.1292, %t.1288
  %t.1297 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.1298 = add i32 %t.1293, %t.1297
  %t.1302 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1303 = sub i32 0, %t.1302
  %t.1304 = icmp ne i32 %t.1298, %t.1303
  %t.1305 = select i1 %t.1304, float %t.1123, float 0.000000e+00
  %t.1348 = fadd float %variance.slot.0111, %t.1305
  %t.1349 = and i1 %variance.valid.slot.0110, %t.1304
  %t.1355 = add i64 %krn.count.729.slot.0114, 1024
  %t.734 = icmp sgt i64 %x_n1, %t.1355
  br i1 %t.734, label %for.body.731, label %count.body.1373

count.body.1373:                                  ; preds = %lane.merged.1280, %count.body.680
  %variance.valid.slot.0.lcssa = phi i1 [ true, %count.body.680 ], [ %t.1349, %lane.merged.1280 ]
  %variance.slot.0.lcssa = phi float [ 0.000000e+00, %count.body.680 ], [ %t.1348, %lane.merged.1280 ]
  %t.1389 = fdiv float %variance.slot.0.lcssa, %t.695
  %t.1390 = fadd float %t.1389, 0x3EE4F8B580000000
  %t.1391 = tail call float @llvm.sqrt.f32(float %t.1390)
  %t.1392 = fdiv float 1.000000e+00, %t.1391
  br i1 %t.3499, label %for.body.1399.lr.ph, label %for.end.1400

for.body.1399.lr.ph:                              ; preds = %count.body.1373
  %t.1425 = icmp eq i32 %t.10, 0
  %t.1530 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.1531 = zext i32 %t.1530 to i64
  %t.1534 = icmp ugt i64 %x_n0, %t.1531
  %t.1599 = icmp ugt i64 %y_n0, %t.1531
  %t.1542 = mul i64 %x_n1, %t.1531
  %t.1543 = add i64 %x_off, %t.1542
  %t.1608 = mul i64 %y_s0, %t.1531
  %t.1609 = add i64 %y_off, %t.1608
  br label %for.body.1399

for.body.1399:                                    ; preds = %for.body.1399.lr.ph, %count.end.1520
  %krn.count.1397.slot.0119 = phi i64 [ 0, %for.body.1399.lr.ph ], [ %t.1618, %count.end.1520 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.1425, label %stage.store.1433, label %count.end.1470.critedge

stage.store.1433:                                 ; preds = %for.body.1399
  store float %t.696, float addrspace(3)* @krn.stage.1404.0, align 16
  store i1 %mean.valid.slot.0.lcssa, i1 addrspace(3)* @krn.stage.1404.valid.0, align 16
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  store float %t.1392, float addrspace(3)* @krn.stage.1455.0, align 16
  store i1 %variance.valid.slot.0.lcssa, i1 addrspace(3)* @krn.stage.1455.valid.0, align 16
  br label %count.end.1470

count.end.1470.critedge:                          ; preds = %for.body.1399
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %count.end.1470

count.end.1470:                                   ; preds = %count.end.1470.critedge, %stage.store.1433
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.1570 = load i1, i1 addrspace(3)* @krn.stage.1404.valid.0, align 16
  %t.1592 = load i1, i1 addrspace(3)* @krn.stage.1455.valid.0, align 16
  %t.1560 = load float, float addrspace(3)* @krn.stage.1404.0, align 16
  %t.1582 = load float, float addrspace(3)* @krn.stage.1455.0, align 16
  br label %count.body.1519

count.body.1519:                                  ; preds = %count.end.1470, %guard.skip.1607
  %krn.count.1517.slot.0117 = phi i64 [ 0, %count.end.1470 ], [ %t.1616, %guard.skip.1607 ]
  %t.1524 = shl nuw nsw i64 %krn.count.1517.slot.0117, 7
  %t.1525 = add nuw nsw i64 %t.1524, %t.11
  %t.1526 = icmp ult i64 %t.1525, 1024
  %t.1527 = select i1 %t.1526, i64 %t.1525, i64 1023
  %t.1536 = add i64 %t.1527, %krn.count.1397.slot.0119
  %t.1537 = icmp ult i64 %t.1536, %x_n1
  %t.1538 = and i1 %t.1534, %t.1537
  br i1 %t.1538, label %tile.load.1539, label %tile.end.1541

tile.load.1539:                                   ; preds = %count.body.1519
  %t.1545 = add i64 %t.1543, %t.1536
  %t.1546 = shl i64 %t.1545, 2
  %t.1547 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.1546
  %t.1548 = bitcast i8 addrspace(1)* %t.1547 to float addrspace(1)*
  %t.1549 = load float, float addrspace(1)* %t.1548, align 4
  br label %tile.end.1541

tile.end.1541:                                    ; preds = %count.body.1519, %tile.load.1539
  %t.1550 = phi float [ %t.1549, %tile.load.1539 ], [ 0.000000e+00, %count.body.1519 ]
  %t.1572 = and i1 %t.1570, %t.1538
  %t.1594 = and i1 %t.1592, %t.1572
  %t.1602 = icmp ult i64 %t.1536, %y_n1
  %t.1603 = and i1 %t.1526, %t.1594
  %t.1604 = and i1 %t.1599, %t.1603
  %t.1605 = and i1 %t.1602, %t.1604
  br i1 %t.1605, label %guard.taken.1606, label %guard.skip.1607

guard.taken.1606:                                 ; preds = %tile.end.1541
  %t.1571 = fsub float %t.1550, %t.1560
  %t.1593 = fmul float %t.1582, %t.1571
  %t.1610 = mul i64 %t.1536, %y_s1
  %t.1611 = add i64 %t.1609, %t.1610
  %t.1612 = shl i64 %t.1611, 2
  %t.1613 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.1612
  %t.1614 = bitcast i8 addrspace(1)* %t.1613 to float addrspace(1)*
  store float %t.1593, float addrspace(1)* %t.1614, align 4
  br label %guard.skip.1607

guard.skip.1607:                                  ; preds = %guard.taken.1606, %tile.end.1541
  %t.1616 = add nuw nsw i64 %krn.count.1517.slot.0117, 1
  %t.1522 = icmp ult i64 %krn.count.1517.slot.0117, 7
  br i1 %t.1522, label %count.body.1519, label %count.end.1520

count.end.1520:                                   ; preds = %guard.skip.1607
  %t.1618 = add i64 %krn.count.1397.slot.0119, 1024
  %t.1402 = icmp slt i64 %t.1618, %x_n1
  br i1 %t.1402, label %for.body.1399, label %for.end.1400

for.end.1400:                                     ; preds = %count.end.1520, %count.body.1373
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.umin.i64(i64, i64) #1

attributes #0 = { mustprogress nocallback nofree nosync nounwind readnone speculatable willreturn }
attributes #1 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!llvm.module.flags = !{!14, !15, !16, !17, !18, !19, !20}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @layer_norm_rows, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!6 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!7 = !{i32 4, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!8 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!9 = !{i32 2, i32 9, i32 0}
!10 = !{!"Metal", i32 4, i32 1, i32 0}
!11 = !{!"air.compile.denorms_disable"}
!12 = !{!"air.compile.fast_math_disable"}
!13 = !{!"air.compile.framebuffer_fetch_disable"}
!14 = !{i32 1, !"wchar_size", i32 4}
!15 = !{i32 7, !"air.max_device_buffers", i32 31}
!16 = !{i32 7, !"air.max_constant_buffers", i32 31}
!17 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!18 = !{i32 7, !"air.max_textures", i32 128}
!19 = !{i32 7, !"air.max_read_write_textures", i32 8}
!20 = !{i32 7, !"air.max_samplers", i32 16}
