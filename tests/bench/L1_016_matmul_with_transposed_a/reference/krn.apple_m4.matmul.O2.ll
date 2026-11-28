; krn 0.0.1, kernel matmul, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.stage.8 = internal addrspace(3) global [8192 x i8] undef, align 16
@krn.stage.151 = internal addrspace(3) global [8192 x i8] undef, align 16
@krn.scratch.699 = internal addrspace(3) global [1024 x i8] undef, align 16

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

declare <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr

declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) local_unnamed_addr

declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr

declare void @air.simdgroup.barrier(i32, i32, i32) local_unnamed_addr

declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, float addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr

define void @matmul(i8 addrspace(1)* nocapture readonly %a, i8 addrspace(1)* nocapture readonly %b, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) local_unnamed_addr {
krn.entry:
  %a_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_n0 = load i64, i64 addrspace(2)* %a_n0.base, align 8
  %a_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %a_n1.slot to i64 addrspace(2)*
  %a_n1 = load i64, i64 addrspace(2)* %0, align 8
  %a_s0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %1 = bitcast i8 addrspace(2)* %a_s0.slot to i64 addrspace(2)*
  %a_s0 = load i64, i64 addrspace(2)* %1, align 8
  %a_s1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 24
  %2 = bitcast i8 addrspace(2)* %a_s1.slot to i64 addrspace(2)*
  %a_s1 = load i64, i64 addrspace(2)* %2, align 8
  %a_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %3 = bitcast i8 addrspace(2)* %a_off.slot to i64 addrspace(2)*
  %a_off = load i64, i64 addrspace(2)* %3, align 8
  %b_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %4 = bitcast i8 addrspace(2)* %b_n0.slot to i64 addrspace(2)*
  %b_n0 = load i64, i64 addrspace(2)* %4, align 8
  %b_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %5 = bitcast i8 addrspace(2)* %b_n1.slot to i64 addrspace(2)*
  %b_n1 = load i64, i64 addrspace(2)* %5, align 8
  %b_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %6 = bitcast i8 addrspace(2)* %b_off.slot to i64 addrspace(2)*
  %b_off = load i64, i64 addrspace(2)* %6, align 8
  %out_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 80
  %7 = bitcast i8 addrspace(2)* %out_n0.slot to i64 addrspace(2)*
  %out_n0 = load i64, i64 addrspace(2)* %7, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 88
  %8 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %8, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 112
  %9 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %9, align 8
  %t.6227 = icmp sgt i64 %a_n1, 0
  br i1 %t.6227, label %for.body.3.lr.ph, label %krn.entry.for.end.4_crit_edge

krn.entry.for.end.4_crit_edge:                    ; preds = %krn.entry
  %.pre = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %.pre375 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %.pre376 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %.pre377 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %.pre378 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %.pre379 = mul i32 %.pre378, %.pre376
  %.pre380 = add i32 %.pre379, %.pre375
  %.pre381 = mul i32 %.pre380, %.pre377
  %.pre382 = add i32 %.pre381, %.pre
  %.pre383 = zext i32 %.pre382 to i64
  %.pre384 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %.pre385 = zext i32 %.pre384 to i64
  %.pre386 = shl nuw nsw i64 %.pre385, 7
  %.pre387 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %.pre388 = zext i32 %.pre387 to i64
  %.pre389 = shl nuw nsw i64 %.pre388, 7
  br label %for.end.4

for.body.3.lr.ph:                                 ; preds = %krn.entry
  %t.9 = icmp eq i64 %a_s1, 1
  %t.10 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.11 = zext i32 %t.10 to i64
  %t.12 = shl nuw nsw i64 %t.11, 7
  %t.16 = sub i64 %a_n0, %t.12
  %10 = tail call i64 @llvm.smin.i64(i64 %t.16, i64 128)
  %t.27 = icmp sgt i64 %t.16, 127
  %t.92 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.93 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.94 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.95 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.96 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.99 = mul i32 %t.96, %t.94
  %reass.add = add i32 %t.99, %t.93
  %reass.mul = mul i32 %reass.add, %t.95
  %t.101 = add i32 %reass.mul, %t.92
  %t.102 = zext i32 %t.101 to i64
  %t.160 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.161 = zext i32 %t.160 to i64
  %t.162 = shl nuw nsw i64 %t.161, 7
  %t.166 = sub i64 %b_n1, %t.162
  %11 = tail call i64 @llvm.smin.i64(i64 %t.166, i64 128)
  %t.172 = icmp sgt i64 %t.166, 127
  %12 = and i32 %t.101, -32
  %t.330 = zext i32 %12 to i64
  %13 = shl i32 %t.101, 3
  %14 = and i32 %13, 8
  %15 = zext i32 %14 to i64
  %.mask = shl i32 %t.101, 3
  %16 = and i32 %.mask, 120
  %17 = zext i32 %16 to i64
  %t.57 = icmp ult i32 %t.101, 256
  %t.60155 = lshr i64 %t.102, 1
  %t.78 = shl nuw nsw i64 %t.60155, 6
  %t.79 = shl nuw nsw i64 %15, 2
  %t.80 = or i64 %t.79, %t.78
  %t.85 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.80
  %t.86 = bitcast i8 addrspace(3)* %t.85 to <8 x float> addrspace(3)*
  %t.65 = add nuw nsw i64 %t.60155, %t.12
  %t.70 = mul i64 %a_s0, %t.65
  %t.68 = add i64 %t.70, %15
  %t.71 = add i64 %t.68, %a_off
  %t.57.1 = icmp ult i32 %t.101, 128
  %t.56.1 = add nuw nsw i64 %t.102, 128
  %t.60155.1 = lshr i64 %t.56.1, 1
  %t.78.1 = shl nuw nsw i64 %t.60155.1, 6
  %t.79.1 = shl nuw nsw i64 %15, 2
  %t.80.1 = or i64 %t.78.1, %t.79.1
  %t.85.1 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.80.1
  %t.86.1 = bitcast i8 addrspace(3)* %t.85.1 to <8 x float> addrspace(3)*
  %t.65.1 = add nuw nsw i64 %t.60155.1, %t.12
  %t.70.1 = mul i64 %a_s0, %t.65.1
  %t.68.1 = add i64 %t.70.1, %15
  %t.71.1 = add i64 %t.68.1, %a_off
  %t.200 = icmp ult i32 %t.101, 256
  %t.203153 = lshr i64 %t.102, 4
  %t.221 = shl nuw nsw i64 %t.203153, 9
  %t.222 = shl nuw nsw i64 %17, 2
  %t.223 = or i64 %t.222, %t.221
  %t.228 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.223
  %t.229 = bitcast i8 addrspace(3)* %t.228 to <8 x float> addrspace(3)*
  %t.214 = or i64 %t.162, %17
  %t.211 = add i64 %t.214, %b_off
  %t.200.1 = icmp ult i32 %t.101, 128
  %t.199.1 = add nuw nsw i64 %t.102, 128
  %t.203153.1 = lshr i64 %t.199.1, 4
  %t.221.1 = shl nuw nsw i64 %t.203153.1, 9
  %t.222.1 = shl nuw nsw i64 %17, 2
  %t.223.1 = or i64 %t.221.1, %t.222.1
  %t.228.1 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.223.1
  %t.229.1 = bitcast i8 addrspace(3)* %t.228.1 to <8 x float> addrspace(3)*
  %t.214.1 = or i64 %t.162, %17
  %t.211.1 = add i64 %t.214.1, %b_off
  br label %for.body.3

for.body.3:                                       ; preds = %for.body.3.lr.ph, %tile.end.314
  %krn.count.1.slot.0294 = phi i64 [ 0, %for.body.3.lr.ph ], [ %t.698, %tile.end.314 ]
  %acc.simd.63.slot.0293 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.646, %tile.end.314 ]
  %acc.simd.62.slot.0292 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.644, %tile.end.314 ]
  %acc.simd.61.slot.0291 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.642, %tile.end.314 ]
  %acc.simd.60.slot.0290 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.640, %tile.end.314 ]
  %acc.simd.59.slot.0289 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.638, %tile.end.314 ]
  %acc.simd.58.slot.0288 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.636, %tile.end.314 ]
  %acc.simd.57.slot.0287 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.634, %tile.end.314 ]
  %acc.simd.56.slot.0286 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.622, %tile.end.314 ]
  %acc.simd.55.slot.0285 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.610, %tile.end.314 ]
  %acc.simd.54.slot.0284 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.608, %tile.end.314 ]
  %acc.simd.53.slot.0283 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.606, %tile.end.314 ]
  %acc.simd.52.slot.0282 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.604, %tile.end.314 ]
  %acc.simd.51.slot.0281 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.602, %tile.end.314 ]
  %acc.simd.50.slot.0280 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.600, %tile.end.314 ]
  %acc.simd.49.slot.0279 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.598, %tile.end.314 ]
  %acc.simd.48.slot.0278 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.586, %tile.end.314 ]
  %acc.simd.47.slot.0277 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.574, %tile.end.314 ]
  %acc.simd.46.slot.0276 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.572, %tile.end.314 ]
  %acc.simd.45.slot.0275 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.570, %tile.end.314 ]
  %acc.simd.44.slot.0274 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.568, %tile.end.314 ]
  %acc.simd.43.slot.0273 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.566, %tile.end.314 ]
  %acc.simd.42.slot.0272 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.564, %tile.end.314 ]
  %acc.simd.41.slot.0271 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.562, %tile.end.314 ]
  %acc.simd.40.slot.0270 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.550, %tile.end.314 ]
  %acc.simd.39.slot.0269 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.538, %tile.end.314 ]
  %acc.simd.38.slot.0268 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.536, %tile.end.314 ]
  %acc.simd.37.slot.0267 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.534, %tile.end.314 ]
  %acc.simd.36.slot.0266 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.532, %tile.end.314 ]
  %acc.simd.35.slot.0265 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.530, %tile.end.314 ]
  %acc.simd.34.slot.0264 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.528, %tile.end.314 ]
  %acc.simd.33.slot.0263 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.526, %tile.end.314 ]
  %acc.simd.32.slot.0262 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.514, %tile.end.314 ]
  %acc.simd.31.slot.0261 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.502, %tile.end.314 ]
  %acc.simd.30.slot.0260 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.500, %tile.end.314 ]
  %acc.simd.29.slot.0259 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.498, %tile.end.314 ]
  %acc.simd.28.slot.0258 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.496, %tile.end.314 ]
  %acc.simd.27.slot.0257 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.494, %tile.end.314 ]
  %acc.simd.26.slot.0256 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.492, %tile.end.314 ]
  %acc.simd.25.slot.0255 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.490, %tile.end.314 ]
  %acc.simd.24.slot.0254 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.478, %tile.end.314 ]
  %acc.simd.23.slot.0253 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.466, %tile.end.314 ]
  %acc.simd.22.slot.0252 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.464, %tile.end.314 ]
  %acc.simd.21.slot.0251 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.462, %tile.end.314 ]
  %acc.simd.20.slot.0250 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.460, %tile.end.314 ]
  %acc.simd.19.slot.0249 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.458, %tile.end.314 ]
  %acc.simd.18.slot.0248 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.456, %tile.end.314 ]
  %acc.simd.17.slot.0247 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.454, %tile.end.314 ]
  %acc.simd.16.slot.0246 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.442, %tile.end.314 ]
  %acc.simd.15.slot.0245 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.430, %tile.end.314 ]
  %acc.simd.14.slot.0244 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.428, %tile.end.314 ]
  %acc.simd.13.slot.0243 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.426, %tile.end.314 ]
  %acc.simd.12.slot.0242 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.424, %tile.end.314 ]
  %acc.simd.11.slot.0241 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.422, %tile.end.314 ]
  %acc.simd.10.slot.0240 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.420, %tile.end.314 ]
  %acc.simd.9.slot.0239 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.418, %tile.end.314 ]
  %acc.simd.8.slot.0238 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.406, %tile.end.314 ]
  %acc.simd.7.slot.0237 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.394, %tile.end.314 ]
  %acc.simd.6.slot.0236 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.392, %tile.end.314 ]
  %acc.simd.5.slot.0235 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.380, %tile.end.314 ]
  %acc.simd.4.slot.0234 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.378, %tile.end.314 ]
  %acc.simd.3.slot.0233 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.366, %tile.end.314 ]
  %acc.simd.2.slot.0232 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.364, %tile.end.314 ]
  %acc.simd.1.slot.0231 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.352, %tile.end.314 ]
  %acc.simd.0.slot.0230 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.340, %tile.end.314 ]
  %acc.box1.high.slot.0229 = phi i64 [ 128, %for.body.3.lr.ph ], [ %21, %tile.end.314 ]
  %acc.box0.high.slot.0228 = phi i64 [ 128, %for.body.3.lr.ph ], [ %20, %tile.end.314 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.20 = icmp slt i64 %krn.count.1.slot.0294, 0
  %t.21 = sub i64 0, %krn.count.1.slot.0294
  %t.22 = select i1 %t.20, i64 %t.21, i64 0
  %t.23 = sub i64 %a_n1, %krn.count.1.slot.0294
  %18 = tail call i64 @llvm.smin.i64(i64 %t.23, i64 16)
  %t.28 = icmp eq i64 %t.22, 0
  %t.29 = icmp sgt i64 %t.23, 15
  %t.31 = and i1 %t.27, %t.28
  %t.32 = and i1 %t.29, %t.31
  %t.33 = and i1 %t.9, %t.32
  br i1 %t.33, label %count.body.50.preheader, label %count.body.105

count.body.50.preheader:                          ; preds = %for.body.3
  br i1 %t.57, label %guard.taken.87, label %guard.skip.88

guard.taken.87:                                   ; preds = %count.body.50.preheader
  %t.73 = add i64 %t.71, %krn.count.1.slot.0294
  %t.74 = shl i64 %t.73, 2
  %t.75 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.74
  %t.77 = bitcast i8 addrspace(1)* %t.75 to <8 x float> addrspace(1)*
  %t.89 = load <8 x float>, <8 x float> addrspace(1)* %t.77, align 4
  store <8 x float> %t.89, <8 x float> addrspace(3)* %t.86, align 16
  br label %guard.skip.88

guard.skip.88:                                    ; preds = %guard.taken.87, %count.body.50.preheader
  br i1 %t.57.1, label %guard.taken.87.1, label %choose.end.36

guard.taken.87.1:                                 ; preds = %guard.skip.88
  %t.73.1 = add i64 %t.71.1, %krn.count.1.slot.0294
  %t.74.1 = shl i64 %t.73.1, 2
  %t.75.1 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.74.1
  %t.77.1 = bitcast i8 addrspace(1)* %t.75.1 to <8 x float> addrspace(1)*
  %t.89.1 = load <8 x float>, <8 x float> addrspace(1)* %t.77.1, align 4
  store <8 x float> %t.89.1, <8 x float> addrspace(3)* %t.86.1, align 16
  br label %choose.end.36

count.body.105:                                   ; preds = %for.body.3, %stage.skip.139
  %krn.count.103.slot.0158 = phi i64 [ %t.150, %stage.skip.139 ], [ 0, %for.body.3 ]
  %t.110 = shl nuw nsw i64 %krn.count.103.slot.0158, 7
  %t.111 = add nuw nsw i64 %t.110, %t.102
  %t.112 = icmp ult i64 %t.111, 2048
  %t.113 = select i1 %t.112, i64 %t.111, i64 2047
  %t.114 = and i64 %t.113, 15
  %t.115154 = lshr i64 %t.113, 4
  %t.119 = add nuw nsw i64 %t.115154, %t.12
  %t.120 = icmp ult i64 %t.119, %a_n0
  %t.122 = or i64 %t.114, %krn.count.1.slot.0294
  %t.123 = icmp ult i64 %t.122, %a_n1
  %t.124 = and i1 %t.120, %t.123
  br i1 %t.124, label %tile.load.125, label %tile.end.127

tile.load.125:                                    ; preds = %count.body.105
  %t.128 = mul i64 %t.119, %a_s0
  %t.129 = add i64 %t.128, %a_off
  %t.130 = mul i64 %t.122, %a_s1
  %t.131 = add i64 %t.129, %t.130
  %t.132 = shl i64 %t.131, 2
  %t.133 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.132
  %t.134 = bitcast i8 addrspace(1)* %t.133 to float addrspace(1)*
  %t.135 = load float, float addrspace(1)* %t.134, align 4
  br label %tile.end.127

tile.end.127:                                     ; preds = %count.body.105, %tile.load.125
  %t.137 = phi float [ 0.000000e+00, %count.body.105 ], [ %t.135, %tile.load.125 ]
  br i1 %t.112, label %stage.store.138, label %stage.skip.139

stage.store.138:                                  ; preds = %tile.end.127
  %t.140 = shl nuw nsw i64 %t.115154, 6
  %t.141 = shl nuw nsw i64 %t.114, 2
  %t.142 = or i64 %t.140, %t.141
  %t.147 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.142
  %t.148 = bitcast i8 addrspace(3)* %t.147 to float addrspace(3)*
  store float %t.137, float addrspace(3)* %t.148, align 4
  br label %stage.skip.139

stage.skip.139:                                   ; preds = %stage.store.138, %tile.end.127
  %t.150 = add nuw nsw i64 %krn.count.103.slot.0158, 1
  %t.108 = icmp ult i64 %krn.count.103.slot.0158, 15
  br i1 %t.108, label %count.body.105, label %choose.end.36

choose.end.36:                                    ; preds = %stage.skip.139, %guard.skip.88, %guard.taken.87.1
  %t.157 = sub i64 %b_n0, %krn.count.1.slot.0294
  %19 = tail call i64 @llvm.smin.i64(i64 %t.157, i64 16)
  %t.170 = icmp sgt i64 %t.157, 15
  %t.173 = and i1 %t.170, %t.28
  %t.175 = and i1 %t.172, %t.173
  br i1 %t.175, label %count.body.193.preheader, label %count.body.248

count.body.193.preheader:                         ; preds = %choose.end.36
  br i1 %t.200, label %guard.taken.230, label %guard.skip.231

guard.taken.230:                                  ; preds = %count.body.193.preheader
  %t.206 = add i64 %krn.count.1.slot.0294, %t.203153
  %t.213 = mul i64 %t.206, %b_n1
  %t.216 = add i64 %t.211, %t.213
  %t.217 = shl i64 %t.216, 2
  %t.218 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.217
  %t.220 = bitcast i8 addrspace(1)* %t.218 to <8 x float> addrspace(1)*
  %t.232 = load <8 x float>, <8 x float> addrspace(1)* %t.220, align 4
  store <8 x float> %t.232, <8 x float> addrspace(3)* %t.229, align 16
  br label %guard.skip.231

guard.skip.231:                                   ; preds = %guard.taken.230, %count.body.193.preheader
  br i1 %t.200.1, label %guard.taken.230.1, label %choose.end.179

guard.taken.230.1:                                ; preds = %guard.skip.231
  %t.206.1 = add i64 %krn.count.1.slot.0294, %t.203153.1
  %t.213.1 = mul i64 %t.206.1, %b_n1
  %t.216.1 = add i64 %t.211.1, %t.213.1
  %t.217.1 = shl i64 %t.216.1, 2
  %t.218.1 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.217.1
  %t.220.1 = bitcast i8 addrspace(1)* %t.218.1 to <8 x float> addrspace(1)*
  %t.232.1 = load <8 x float>, <8 x float> addrspace(1)* %t.220.1, align 4
  store <8 x float> %t.232.1, <8 x float> addrspace(3)* %t.229.1, align 16
  br label %choose.end.179

count.body.248:                                   ; preds = %choose.end.36, %stage.skip.282
  %krn.count.246.slot.0160 = phi i64 [ %t.293, %stage.skip.282 ], [ 0, %choose.end.36 ]
  %t.253 = shl nuw nsw i64 %krn.count.246.slot.0160, 7
  %t.254 = add nuw nsw i64 %t.253, %t.102
  %t.255 = icmp ult i64 %t.254, 2048
  %t.256 = select i1 %t.255, i64 %t.254, i64 2047
  %t.257 = and i64 %t.256, 127
  %t.258152 = lshr i64 %t.256, 7
  %t.260 = add i64 %t.258152, %krn.count.1.slot.0294
  %t.261 = icmp ult i64 %t.260, %b_n0
  %t.265 = or i64 %t.257, %t.162
  %t.266 = icmp ult i64 %t.265, %b_n1
  %t.267 = and i1 %t.261, %t.266
  br i1 %t.267, label %tile.load.268, label %tile.end.270

tile.load.268:                                    ; preds = %count.body.248
  %t.271 = mul i64 %t.260, %b_n1
  %t.272 = add i64 %t.265, %b_off
  %t.274 = add i64 %t.272, %t.271
  %t.275 = shl i64 %t.274, 2
  %t.276 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.275
  %t.277 = bitcast i8 addrspace(1)* %t.276 to float addrspace(1)*
  %t.278 = load float, float addrspace(1)* %t.277, align 4
  br label %tile.end.270

tile.end.270:                                     ; preds = %count.body.248, %tile.load.268
  %t.280 = phi float [ 0.000000e+00, %count.body.248 ], [ %t.278, %tile.load.268 ]
  br i1 %t.255, label %stage.store.281, label %stage.skip.282

stage.store.281:                                  ; preds = %tile.end.270
  %t.283 = shl nuw nsw i64 %t.258152, 9
  %t.284 = shl nuw nsw i64 %t.257, 2
  %t.285 = or i64 %t.283, %t.284
  %t.290 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.285
  %t.291 = bitcast i8 addrspace(3)* %t.290 to float addrspace(3)*
  store float %t.280, float addrspace(3)* %t.291, align 4
  br label %stage.skip.282

stage.skip.282:                                   ; preds = %stage.store.281, %tile.end.270
  %t.293 = add nuw nsw i64 %krn.count.246.slot.0160, 1
  %t.251 = icmp ult i64 %krn.count.246.slot.0160, 15
  br i1 %t.251, label %count.body.248, label %choose.end.179

choose.end.179:                                   ; preds = %stage.skip.282, %guard.skip.231, %guard.taken.230.1
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %tile.body.313

tile.body.313:                                    ; preds = %choose.end.179, %tile.body.313
  %t.316 = phi i1 [ true, %choose.end.179 ], [ false, %tile.body.313 ]
  %krn.tile.axis.311.slot.0226 = phi i64 [ 0, %choose.end.179 ], [ 1, %tile.body.313 ]
  %acc.simd.63.slot.1225 = phi <64 x float> [ %acc.simd.63.slot.0293, %choose.end.179 ], [ %t.646, %tile.body.313 ]
  %acc.simd.62.slot.1224 = phi <64 x float> [ %acc.simd.62.slot.0292, %choose.end.179 ], [ %t.644, %tile.body.313 ]
  %acc.simd.61.slot.1223 = phi <64 x float> [ %acc.simd.61.slot.0291, %choose.end.179 ], [ %t.642, %tile.body.313 ]
  %acc.simd.60.slot.1222 = phi <64 x float> [ %acc.simd.60.slot.0290, %choose.end.179 ], [ %t.640, %tile.body.313 ]
  %acc.simd.59.slot.1221 = phi <64 x float> [ %acc.simd.59.slot.0289, %choose.end.179 ], [ %t.638, %tile.body.313 ]
  %acc.simd.58.slot.1220 = phi <64 x float> [ %acc.simd.58.slot.0288, %choose.end.179 ], [ %t.636, %tile.body.313 ]
  %acc.simd.57.slot.1219 = phi <64 x float> [ %acc.simd.57.slot.0287, %choose.end.179 ], [ %t.634, %tile.body.313 ]
  %acc.simd.56.slot.1218 = phi <64 x float> [ %acc.simd.56.slot.0286, %choose.end.179 ], [ %t.622, %tile.body.313 ]
  %acc.simd.55.slot.1217 = phi <64 x float> [ %acc.simd.55.slot.0285, %choose.end.179 ], [ %t.610, %tile.body.313 ]
  %acc.simd.54.slot.1216 = phi <64 x float> [ %acc.simd.54.slot.0284, %choose.end.179 ], [ %t.608, %tile.body.313 ]
  %acc.simd.53.slot.1215 = phi <64 x float> [ %acc.simd.53.slot.0283, %choose.end.179 ], [ %t.606, %tile.body.313 ]
  %acc.simd.52.slot.1214 = phi <64 x float> [ %acc.simd.52.slot.0282, %choose.end.179 ], [ %t.604, %tile.body.313 ]
  %acc.simd.51.slot.1213 = phi <64 x float> [ %acc.simd.51.slot.0281, %choose.end.179 ], [ %t.602, %tile.body.313 ]
  %acc.simd.50.slot.1212 = phi <64 x float> [ %acc.simd.50.slot.0280, %choose.end.179 ], [ %t.600, %tile.body.313 ]
  %acc.simd.49.slot.1211 = phi <64 x float> [ %acc.simd.49.slot.0279, %choose.end.179 ], [ %t.598, %tile.body.313 ]
  %acc.simd.48.slot.1210 = phi <64 x float> [ %acc.simd.48.slot.0278, %choose.end.179 ], [ %t.586, %tile.body.313 ]
  %acc.simd.47.slot.1209 = phi <64 x float> [ %acc.simd.47.slot.0277, %choose.end.179 ], [ %t.574, %tile.body.313 ]
  %acc.simd.46.slot.1208 = phi <64 x float> [ %acc.simd.46.slot.0276, %choose.end.179 ], [ %t.572, %tile.body.313 ]
  %acc.simd.45.slot.1207 = phi <64 x float> [ %acc.simd.45.slot.0275, %choose.end.179 ], [ %t.570, %tile.body.313 ]
  %acc.simd.44.slot.1206 = phi <64 x float> [ %acc.simd.44.slot.0274, %choose.end.179 ], [ %t.568, %tile.body.313 ]
  %acc.simd.43.slot.1205 = phi <64 x float> [ %acc.simd.43.slot.0273, %choose.end.179 ], [ %t.566, %tile.body.313 ]
  %acc.simd.42.slot.1204 = phi <64 x float> [ %acc.simd.42.slot.0272, %choose.end.179 ], [ %t.564, %tile.body.313 ]
  %acc.simd.41.slot.1203 = phi <64 x float> [ %acc.simd.41.slot.0271, %choose.end.179 ], [ %t.562, %tile.body.313 ]
  %acc.simd.40.slot.1202 = phi <64 x float> [ %acc.simd.40.slot.0270, %choose.end.179 ], [ %t.550, %tile.body.313 ]
  %acc.simd.39.slot.1201 = phi <64 x float> [ %acc.simd.39.slot.0269, %choose.end.179 ], [ %t.538, %tile.body.313 ]
  %acc.simd.38.slot.1200 = phi <64 x float> [ %acc.simd.38.slot.0268, %choose.end.179 ], [ %t.536, %tile.body.313 ]
  %acc.simd.37.slot.1199 = phi <64 x float> [ %acc.simd.37.slot.0267, %choose.end.179 ], [ %t.534, %tile.body.313 ]
  %acc.simd.36.slot.1198 = phi <64 x float> [ %acc.simd.36.slot.0266, %choose.end.179 ], [ %t.532, %tile.body.313 ]
  %acc.simd.35.slot.1197 = phi <64 x float> [ %acc.simd.35.slot.0265, %choose.end.179 ], [ %t.530, %tile.body.313 ]
  %acc.simd.34.slot.1196 = phi <64 x float> [ %acc.simd.34.slot.0264, %choose.end.179 ], [ %t.528, %tile.body.313 ]
  %acc.simd.33.slot.1195 = phi <64 x float> [ %acc.simd.33.slot.0263, %choose.end.179 ], [ %t.526, %tile.body.313 ]
  %acc.simd.32.slot.1194 = phi <64 x float> [ %acc.simd.32.slot.0262, %choose.end.179 ], [ %t.514, %tile.body.313 ]
  %acc.simd.31.slot.1193 = phi <64 x float> [ %acc.simd.31.slot.0261, %choose.end.179 ], [ %t.502, %tile.body.313 ]
  %acc.simd.30.slot.1192 = phi <64 x float> [ %acc.simd.30.slot.0260, %choose.end.179 ], [ %t.500, %tile.body.313 ]
  %acc.simd.29.slot.1191 = phi <64 x float> [ %acc.simd.29.slot.0259, %choose.end.179 ], [ %t.498, %tile.body.313 ]
  %acc.simd.28.slot.1190 = phi <64 x float> [ %acc.simd.28.slot.0258, %choose.end.179 ], [ %t.496, %tile.body.313 ]
  %acc.simd.27.slot.1189 = phi <64 x float> [ %acc.simd.27.slot.0257, %choose.end.179 ], [ %t.494, %tile.body.313 ]
  %acc.simd.26.slot.1188 = phi <64 x float> [ %acc.simd.26.slot.0256, %choose.end.179 ], [ %t.492, %tile.body.313 ]
  %acc.simd.25.slot.1187 = phi <64 x float> [ %acc.simd.25.slot.0255, %choose.end.179 ], [ %t.490, %tile.body.313 ]
  %acc.simd.24.slot.1186 = phi <64 x float> [ %acc.simd.24.slot.0254, %choose.end.179 ], [ %t.478, %tile.body.313 ]
  %acc.simd.23.slot.1185 = phi <64 x float> [ %acc.simd.23.slot.0253, %choose.end.179 ], [ %t.466, %tile.body.313 ]
  %acc.simd.22.slot.1184 = phi <64 x float> [ %acc.simd.22.slot.0252, %choose.end.179 ], [ %t.464, %tile.body.313 ]
  %acc.simd.21.slot.1183 = phi <64 x float> [ %acc.simd.21.slot.0251, %choose.end.179 ], [ %t.462, %tile.body.313 ]
  %acc.simd.20.slot.1182 = phi <64 x float> [ %acc.simd.20.slot.0250, %choose.end.179 ], [ %t.460, %tile.body.313 ]
  %acc.simd.19.slot.1181 = phi <64 x float> [ %acc.simd.19.slot.0249, %choose.end.179 ], [ %t.458, %tile.body.313 ]
  %acc.simd.18.slot.1180 = phi <64 x float> [ %acc.simd.18.slot.0248, %choose.end.179 ], [ %t.456, %tile.body.313 ]
  %acc.simd.17.slot.1179 = phi <64 x float> [ %acc.simd.17.slot.0247, %choose.end.179 ], [ %t.454, %tile.body.313 ]
  %acc.simd.16.slot.1178 = phi <64 x float> [ %acc.simd.16.slot.0246, %choose.end.179 ], [ %t.442, %tile.body.313 ]
  %acc.simd.15.slot.1177 = phi <64 x float> [ %acc.simd.15.slot.0245, %choose.end.179 ], [ %t.430, %tile.body.313 ]
  %acc.simd.14.slot.1176 = phi <64 x float> [ %acc.simd.14.slot.0244, %choose.end.179 ], [ %t.428, %tile.body.313 ]
  %acc.simd.13.slot.1175 = phi <64 x float> [ %acc.simd.13.slot.0243, %choose.end.179 ], [ %t.426, %tile.body.313 ]
  %acc.simd.12.slot.1174 = phi <64 x float> [ %acc.simd.12.slot.0242, %choose.end.179 ], [ %t.424, %tile.body.313 ]
  %acc.simd.11.slot.1173 = phi <64 x float> [ %acc.simd.11.slot.0241, %choose.end.179 ], [ %t.422, %tile.body.313 ]
  %acc.simd.10.slot.1172 = phi <64 x float> [ %acc.simd.10.slot.0240, %choose.end.179 ], [ %t.420, %tile.body.313 ]
  %acc.simd.9.slot.1171 = phi <64 x float> [ %acc.simd.9.slot.0239, %choose.end.179 ], [ %t.418, %tile.body.313 ]
  %acc.simd.8.slot.1170 = phi <64 x float> [ %acc.simd.8.slot.0238, %choose.end.179 ], [ %t.406, %tile.body.313 ]
  %acc.simd.7.slot.1169 = phi <64 x float> [ %acc.simd.7.slot.0237, %choose.end.179 ], [ %t.394, %tile.body.313 ]
  %acc.simd.6.slot.1168 = phi <64 x float> [ %acc.simd.6.slot.0236, %choose.end.179 ], [ %t.392, %tile.body.313 ]
  %acc.simd.5.slot.1167 = phi <64 x float> [ %acc.simd.5.slot.0235, %choose.end.179 ], [ %t.380, %tile.body.313 ]
  %acc.simd.4.slot.1166 = phi <64 x float> [ %acc.simd.4.slot.0234, %choose.end.179 ], [ %t.378, %tile.body.313 ]
  %acc.simd.3.slot.1165 = phi <64 x float> [ %acc.simd.3.slot.0233, %choose.end.179 ], [ %t.366, %tile.body.313 ]
  %acc.simd.2.slot.1164 = phi <64 x float> [ %acc.simd.2.slot.0232, %choose.end.179 ], [ %t.364, %tile.body.313 ]
  %acc.simd.1.slot.1163 = phi <64 x float> [ %acc.simd.1.slot.0231, %choose.end.179 ], [ %t.352, %tile.body.313 ]
  %acc.simd.0.slot.1162 = phi <64 x float> [ %acc.simd.0.slot.0230, %choose.end.179 ], [ %t.340, %tile.body.313 ]
  %t.320 = shl nuw nsw i64 %krn.tile.axis.311.slot.0226, 5
  %t.326 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.320
  %t.327 = bitcast i8 addrspace(3)* %t.326 to float addrspace(3)*
  %t.328 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.327, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.329 = shl nuw nsw i64 %krn.tile.axis.311.slot.0226, 12
  %t.331 = add nuw nsw i64 %t.329, %t.330
  %t.336 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.331
  %t.337 = bitcast i8 addrspace(3)* %t.336 to float addrspace(3)*
  %t.338 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.337, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer)
  %t.340 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.338, <64 x float> %acc.simd.0.slot.1162)
  %t.343 = or i64 %t.320, 512
  %t.348 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.343
  %t.349 = bitcast i8 addrspace(3)* %t.348 to float addrspace(3)*
  %t.350 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.349, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.352 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.338, <64 x float> %acc.simd.1.slot.1163)
  %t.355 = add nuw nsw i64 %t.331, 128
  %t.360 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.355
  %t.361 = bitcast i8 addrspace(3)* %t.360 to float addrspace(3)*
  %t.362 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.361, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer)
  %t.364 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.362, <64 x float> %acc.simd.2.slot.1164)
  %t.366 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.362, <64 x float> %acc.simd.3.slot.1165)
  %t.369 = add nuw nsw i64 %t.331, 256
  %t.374 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.369
  %t.375 = bitcast i8 addrspace(3)* %t.374 to float addrspace(3)*
  %t.376 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.375, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer)
  %t.378 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.376, <64 x float> %acc.simd.4.slot.1166)
  %t.380 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.376, <64 x float> %acc.simd.5.slot.1167)
  %t.383 = add nuw nsw i64 %t.331, 384
  %t.388 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.383
  %t.389 = bitcast i8 addrspace(3)* %t.388 to float addrspace(3)*
  %t.390 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.389, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer)
  %t.392 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.390, <64 x float> %acc.simd.6.slot.1168)
  %t.394 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.390, <64 x float> %acc.simd.7.slot.1169)
  %t.397 = or i64 %t.320, 1024
  %t.402 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.397
  %t.403 = bitcast i8 addrspace(3)* %t.402 to float addrspace(3)*
  %t.404 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.403, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.406 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.338, <64 x float> %acc.simd.8.slot.1170)
  %t.409 = or i64 %t.320, 1536
  %t.414 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.409
  %t.415 = bitcast i8 addrspace(3)* %t.414 to float addrspace(3)*
  %t.416 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.415, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.418 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.338, <64 x float> %acc.simd.9.slot.1171)
  %t.420 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.362, <64 x float> %acc.simd.10.slot.1172)
  %t.422 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.362, <64 x float> %acc.simd.11.slot.1173)
  %t.424 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.376, <64 x float> %acc.simd.12.slot.1174)
  %t.426 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.376, <64 x float> %acc.simd.13.slot.1175)
  %t.428 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.390, <64 x float> %acc.simd.14.slot.1176)
  %t.430 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.390, <64 x float> %acc.simd.15.slot.1177)
  %t.433 = or i64 %t.320, 2048
  %t.438 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.433
  %t.439 = bitcast i8 addrspace(3)* %t.438 to float addrspace(3)*
  %t.440 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.439, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.442 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.338, <64 x float> %acc.simd.16.slot.1178)
  %t.445 = or i64 %t.320, 2560
  %t.450 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.445
  %t.451 = bitcast i8 addrspace(3)* %t.450 to float addrspace(3)*
  %t.452 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.451, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.454 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.338, <64 x float> %acc.simd.17.slot.1179)
  %t.456 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.362, <64 x float> %acc.simd.18.slot.1180)
  %t.458 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.362, <64 x float> %acc.simd.19.slot.1181)
  %t.460 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.376, <64 x float> %acc.simd.20.slot.1182)
  %t.462 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.376, <64 x float> %acc.simd.21.slot.1183)
  %t.464 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.390, <64 x float> %acc.simd.22.slot.1184)
  %t.466 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.390, <64 x float> %acc.simd.23.slot.1185)
  %t.469 = or i64 %t.320, 3072
  %t.474 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.469
  %t.475 = bitcast i8 addrspace(3)* %t.474 to float addrspace(3)*
  %t.476 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.475, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.478 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.338, <64 x float> %acc.simd.24.slot.1186)
  %t.481 = or i64 %t.320, 3584
  %t.486 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.481
  %t.487 = bitcast i8 addrspace(3)* %t.486 to float addrspace(3)*
  %t.488 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.487, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.490 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.338, <64 x float> %acc.simd.25.slot.1187)
  %t.492 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.362, <64 x float> %acc.simd.26.slot.1188)
  %t.494 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.362, <64 x float> %acc.simd.27.slot.1189)
  %t.496 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.376, <64 x float> %acc.simd.28.slot.1190)
  %t.498 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.376, <64 x float> %acc.simd.29.slot.1191)
  %t.500 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.390, <64 x float> %acc.simd.30.slot.1192)
  %t.502 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.390, <64 x float> %acc.simd.31.slot.1193)
  %t.505 = or i64 %t.320, 4096
  %t.510 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.505
  %t.511 = bitcast i8 addrspace(3)* %t.510 to float addrspace(3)*
  %t.512 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.511, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.514 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.338, <64 x float> %acc.simd.32.slot.1194)
  %t.517 = or i64 %t.320, 4608
  %t.522 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.517
  %t.523 = bitcast i8 addrspace(3)* %t.522 to float addrspace(3)*
  %t.524 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.523, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.526 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.338, <64 x float> %acc.simd.33.slot.1195)
  %t.528 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.362, <64 x float> %acc.simd.34.slot.1196)
  %t.530 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.362, <64 x float> %acc.simd.35.slot.1197)
  %t.532 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.376, <64 x float> %acc.simd.36.slot.1198)
  %t.534 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.376, <64 x float> %acc.simd.37.slot.1199)
  %t.536 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.390, <64 x float> %acc.simd.38.slot.1200)
  %t.538 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.390, <64 x float> %acc.simd.39.slot.1201)
  %t.541 = or i64 %t.320, 5120
  %t.546 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.541
  %t.547 = bitcast i8 addrspace(3)* %t.546 to float addrspace(3)*
  %t.548 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.547, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.550 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.338, <64 x float> %acc.simd.40.slot.1202)
  %t.553 = or i64 %t.320, 5632
  %t.558 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.553
  %t.559 = bitcast i8 addrspace(3)* %t.558 to float addrspace(3)*
  %t.560 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.559, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.562 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.338, <64 x float> %acc.simd.41.slot.1203)
  %t.564 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.362, <64 x float> %acc.simd.42.slot.1204)
  %t.566 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.362, <64 x float> %acc.simd.43.slot.1205)
  %t.568 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.376, <64 x float> %acc.simd.44.slot.1206)
  %t.570 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.376, <64 x float> %acc.simd.45.slot.1207)
  %t.572 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.390, <64 x float> %acc.simd.46.slot.1208)
  %t.574 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.390, <64 x float> %acc.simd.47.slot.1209)
  %t.577 = or i64 %t.320, 6144
  %t.582 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.577
  %t.583 = bitcast i8 addrspace(3)* %t.582 to float addrspace(3)*
  %t.584 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.583, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.586 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.338, <64 x float> %acc.simd.48.slot.1210)
  %t.589 = or i64 %t.320, 6656
  %t.594 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.589
  %t.595 = bitcast i8 addrspace(3)* %t.594 to float addrspace(3)*
  %t.596 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.595, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.598 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.338, <64 x float> %acc.simd.49.slot.1211)
  %t.600 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.362, <64 x float> %acc.simd.50.slot.1212)
  %t.602 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.362, <64 x float> %acc.simd.51.slot.1213)
  %t.604 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.376, <64 x float> %acc.simd.52.slot.1214)
  %t.606 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.376, <64 x float> %acc.simd.53.slot.1215)
  %t.608 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.390, <64 x float> %acc.simd.54.slot.1216)
  %t.610 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.390, <64 x float> %acc.simd.55.slot.1217)
  %t.613 = or i64 %t.320, 7168
  %t.618 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.613
  %t.619 = bitcast i8 addrspace(3)* %t.618 to float addrspace(3)*
  %t.620 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.619, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.622 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.338, <64 x float> %acc.simd.56.slot.1218)
  %t.625 = or i64 %t.320, 7680
  %t.630 = getelementptr [8192 x i8], [8192 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.625
  %t.631 = bitcast i8 addrspace(3)* %t.630 to float addrspace(3)*
  %t.632 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.631, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.634 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.338, <64 x float> %acc.simd.57.slot.1219)
  %t.636 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.362, <64 x float> %acc.simd.58.slot.1220)
  %t.638 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.362, <64 x float> %acc.simd.59.slot.1221)
  %t.640 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.376, <64 x float> %acc.simd.60.slot.1222)
  %t.642 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.376, <64 x float> %acc.simd.61.slot.1223)
  %t.644 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.390, <64 x float> %acc.simd.62.slot.1224)
  %t.646 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.390, <64 x float> %acc.simd.63.slot.1225)
  br i1 %t.316, label %tile.body.313, label %tile.end.314

tile.end.314:                                     ; preds = %tile.body.313
  %t.681 = icmp slt i64 %t.22, %18
  %t.682 = select i1 %t.681, i64 %10, i64 0
  %t.683 = icmp slt i64 %t.22, %19
  %t.684 = select i1 %t.683, i64 %11, i64 0
  %20 = tail call i64 @llvm.smin.i64(i64 %t.682, i64 %acc.box0.high.slot.0228)
  %21 = tail call i64 @llvm.smin.i64(i64 %t.684, i64 %acc.box1.high.slot.0229)
  %t.698 = add i64 %krn.count.1.slot.0294, 16
  %t.6 = icmp sgt i64 %a_n1, %t.698
  br i1 %t.6, label %for.body.3, label %for.end.4

for.end.4:                                        ; preds = %tile.end.314, %krn.entry.for.end.4_crit_edge
  %t.744.pre-phi = phi i64 [ %.pre389, %krn.entry.for.end.4_crit_edge ], [ %t.162, %tile.end.314 ]
  %t.739.pre-phi = phi i64 [ %.pre386, %krn.entry.for.end.4_crit_edge ], [ %t.12, %tile.end.314 ]
  %t.710.pre-phi = phi i64 [ %.pre383, %krn.entry.for.end.4_crit_edge ], [ %t.102, %tile.end.314 ]
  %acc.box0.high.slot.0.lcssa = phi i64 [ 128, %krn.entry.for.end.4_crit_edge ], [ %20, %tile.end.314 ]
  %acc.box1.high.slot.0.lcssa = phi i64 [ 128, %krn.entry.for.end.4_crit_edge ], [ %21, %tile.end.314 ]
  %acc.simd.0.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.340, %tile.end.314 ]
  %acc.simd.1.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.352, %tile.end.314 ]
  %acc.simd.2.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.364, %tile.end.314 ]
  %acc.simd.3.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.366, %tile.end.314 ]
  %acc.simd.4.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.378, %tile.end.314 ]
  %acc.simd.5.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.380, %tile.end.314 ]
  %acc.simd.6.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.392, %tile.end.314 ]
  %acc.simd.7.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.394, %tile.end.314 ]
  %acc.simd.8.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.406, %tile.end.314 ]
  %acc.simd.9.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.418, %tile.end.314 ]
  %acc.simd.10.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.420, %tile.end.314 ]
  %acc.simd.11.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.422, %tile.end.314 ]
  %acc.simd.12.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.424, %tile.end.314 ]
  %acc.simd.13.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.426, %tile.end.314 ]
  %acc.simd.14.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.428, %tile.end.314 ]
  %acc.simd.15.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.430, %tile.end.314 ]
  %acc.simd.16.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.442, %tile.end.314 ]
  %acc.simd.17.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.454, %tile.end.314 ]
  %acc.simd.18.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.456, %tile.end.314 ]
  %acc.simd.19.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.458, %tile.end.314 ]
  %acc.simd.20.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.460, %tile.end.314 ]
  %acc.simd.21.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.462, %tile.end.314 ]
  %acc.simd.22.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.464, %tile.end.314 ]
  %acc.simd.23.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.466, %tile.end.314 ]
  %acc.simd.24.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.478, %tile.end.314 ]
  %acc.simd.25.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.490, %tile.end.314 ]
  %acc.simd.26.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.492, %tile.end.314 ]
  %acc.simd.27.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.494, %tile.end.314 ]
  %acc.simd.28.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.496, %tile.end.314 ]
  %acc.simd.29.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.498, %tile.end.314 ]
  %acc.simd.30.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.500, %tile.end.314 ]
  %acc.simd.31.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.502, %tile.end.314 ]
  %acc.simd.32.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.514, %tile.end.314 ]
  %acc.simd.33.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.526, %tile.end.314 ]
  %acc.simd.34.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.528, %tile.end.314 ]
  %acc.simd.35.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.530, %tile.end.314 ]
  %acc.simd.36.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.532, %tile.end.314 ]
  %acc.simd.37.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.534, %tile.end.314 ]
  %acc.simd.38.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.536, %tile.end.314 ]
  %acc.simd.39.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.538, %tile.end.314 ]
  %acc.simd.40.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.550, %tile.end.314 ]
  %acc.simd.41.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.562, %tile.end.314 ]
  %acc.simd.42.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.564, %tile.end.314 ]
  %acc.simd.43.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.566, %tile.end.314 ]
  %acc.simd.44.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.568, %tile.end.314 ]
  %acc.simd.45.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.570, %tile.end.314 ]
  %acc.simd.46.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.572, %tile.end.314 ]
  %acc.simd.47.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.574, %tile.end.314 ]
  %acc.simd.48.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.586, %tile.end.314 ]
  %acc.simd.49.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.598, %tile.end.314 ]
  %acc.simd.50.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.600, %tile.end.314 ]
  %acc.simd.51.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.602, %tile.end.314 ]
  %acc.simd.52.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.604, %tile.end.314 ]
  %acc.simd.53.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.606, %tile.end.314 ]
  %acc.simd.54.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.608, %tile.end.314 ]
  %acc.simd.55.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.610, %tile.end.314 ]
  %acc.simd.56.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.622, %tile.end.314 ]
  %acc.simd.57.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.634, %tile.end.314 ]
  %acc.simd.58.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.636, %tile.end.314 ]
  %acc.simd.59.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.638, %tile.end.314 ]
  %acc.simd.60.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.640, %tile.end.314 ]
  %acc.simd.61.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.642, %tile.end.314 ]
  %acc.simd.62.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.644, %tile.end.314 ]
  %acc.simd.63.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.646, %tile.end.314 ]
  %22 = lshr i64 %t.710.pre-phi, 2
  %t.713 = and i64 %22, 1073741816
  %t.732 = add nuw nsw i64 %t.713, 32
  %t.733 = add nuw nsw i64 %t.713, 64
  %t.734 = add nuw nsw i64 %t.713, 96
  %t.736 = or i64 %22, 7
  %t.741 = icmp ult i64 %t.739.pre-phi, %out_n0
  %t.745 = add nuw nsw i64 %t.713, %t.744.pre-phi
  %t.746 = icmp ult i64 %t.745, %out_n1
  %t.750 = or i64 %t.739.pre-phi, 7
  %t.751 = icmp ult i64 %t.750, %out_n0
  %t.755 = add nuw nsw i64 %t.736, %t.744.pre-phi
  %t.756 = icmp ult i64 %t.755, %out_n1
  %t.758 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 0
  %t.760 = icmp slt i64 %t.713, %acc.box1.high.slot.0.lcssa
  %t.763 = and i1 %t.758, %t.760
  %t.765 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 7
  %t.767 = icmp slt i64 %t.736, %acc.box1.high.slot.0.lcssa
  %t.770 = and i1 %t.765, %t.767
  %t.772 = and i1 %t.741, %t.746
  %t.773 = and i1 %t.751, %t.772
  %t.774 = and i1 %t.756, %t.773
  %t.775 = and i1 %t.774, %t.763
  %t.776 = and i1 %t.770, %t.775
  br i1 %t.776, label %choose.taken.778, label %choose.missed.779

choose.taken.778:                                 ; preds = %for.end.4
  %t.791 = mul i64 %out_n1, %t.739.pre-phi
  %t.792 = add i64 %out_off, %t.745
  %t.794 = add i64 %t.792, %t.791
  %t.795 = shl i64 %t.794, 2
  %t.796 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.795
  %t.797 = bitcast i8 addrspace(1)* %t.796 to float addrspace(1)*
  %t.799 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.800 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.0.slot.0.lcssa, float addrspace(1)* %t.797, <2 x i64> %t.799, <2 x i64> %t.800, <2 x i64> zeroinitializer)
  br label %choose.end.780

choose.missed.779:                                ; preds = %for.end.4
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.805 = shl nuw nsw i64 %t.713, 5
  %t.809 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.805
  %t.810 = bitcast i8 addrspace(3)* %t.809 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.0.slot.0.lcssa, float addrspace(3)* %t.810, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.822 = lshr i64 %t.710.pre-phi, 3
  %t.825 = and i64 %t.822, 3
  %t.826 = and i64 %t.710.pre-phi, 7
  %t.838 = or i64 %t.713, %t.826
  %t.841 = icmp slt i64 %t.825, %acc.box0.high.slot.0.lcssa
  %t.843 = icmp slt i64 %t.838, %acc.box1.high.slot.0.lcssa
  %t.846 = and i1 %t.841, %t.843
  %t.850 = or i64 %t.825, %t.739.pre-phi
  %t.851 = icmp ult i64 %t.850, %out_n0
  %t.855 = add nuw nsw i64 %t.838, %t.744.pre-phi
  %t.856 = icmp ult i64 %t.855, %out_n1
  %t.857 = and i1 %t.851, %t.846
  %t.858 = and i1 %t.856, %t.857
  br i1 %t.858, label %guard.taken.859, label %guard.skip.860

guard.taken.859:                                  ; preds = %choose.missed.779
  %t.827 = or i64 %t.713, %t.825
  %t.828 = shl nuw nsw i64 %t.827, 5
  %t.829 = shl nuw nsw i64 %t.826, 2
  %t.830 = or i64 %t.828, %t.829
  %t.835 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.830
  %t.836 = bitcast i8 addrspace(3)* %t.835 to float addrspace(3)*
  %t.839 = load float, float addrspace(3)* %t.836, align 4
  %t.861 = mul i64 %out_n1, %t.850
  %t.862 = add i64 %out_off, %t.855
  %t.864 = add i64 %t.862, %t.861
  %t.865 = shl i64 %t.864, 2
  %t.866 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.865
  %t.867 = bitcast i8 addrspace(1)* %t.866 to float addrspace(1)*
  store float %t.839, float addrspace(1)* %t.867, align 4
  br label %guard.skip.860

guard.skip.860:                                   ; preds = %guard.taken.859, %choose.missed.779
  %t.869 = or i64 %t.825, 4
  %t.885 = icmp slt i64 %t.869, %acc.box0.high.slot.0.lcssa
  %t.890 = and i1 %t.885, %t.843
  %t.894 = or i64 %t.869, %t.739.pre-phi
  %t.895 = icmp ult i64 %t.894, %out_n0
  %t.901 = and i1 %t.895, %t.890
  %t.902 = and i1 %t.856, %t.901
  br i1 %t.902, label %guard.taken.903, label %choose.end.780

guard.taken.903:                                  ; preds = %guard.skip.860
  %t.871 = or i64 %t.869, %t.713
  %t.872 = shl nuw nsw i64 %t.871, 5
  %t.873 = shl nuw nsw i64 %t.826, 2
  %t.874 = or i64 %t.872, %t.873
  %t.879 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.874
  %t.880 = bitcast i8 addrspace(3)* %t.879 to float addrspace(3)*
  %t.883 = load float, float addrspace(3)* %t.880, align 4
  %t.905 = mul i64 %out_n1, %t.894
  %t.906 = add i64 %out_off, %t.855
  %t.908 = add i64 %t.906, %t.905
  %t.909 = shl i64 %t.908, 2
  %t.910 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.909
  %t.911 = bitcast i8 addrspace(1)* %t.910 to float addrspace(1)*
  store float %t.883, float addrspace(1)* %t.911, align 4
  br label %choose.end.780

choose.end.780:                                   ; preds = %guard.skip.860, %guard.taken.903, %choose.taken.778
  %t.917 = or i64 %t.739.pre-phi, 8
  %t.918 = icmp ult i64 %t.917, %out_n0
  %t.927 = or i64 %t.739.pre-phi, 15
  %t.928 = icmp ult i64 %t.927, %out_n0
  %t.935 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 8
  %t.940 = and i1 %t.935, %t.760
  %t.942 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 15
  %t.947 = and i1 %t.942, %t.767
  %t.949 = and i1 %t.918, %t.746
  %t.950 = and i1 %t.928, %t.949
  %t.951 = and i1 %t.756, %t.950
  %t.952 = and i1 %t.951, %t.940
  %t.953 = and i1 %t.947, %t.952
  br i1 %t.953, label %choose.taken.955, label %choose.missed.956

choose.taken.955:                                 ; preds = %choose.end.780
  %t.968 = mul i64 %out_n1, %t.917
  %t.969 = add i64 %out_off, %t.745
  %t.971 = add i64 %t.969, %t.968
  %t.972 = shl i64 %t.971, 2
  %t.973 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.972
  %t.974 = bitcast i8 addrspace(1)* %t.973 to float addrspace(1)*
  %t.976 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.977 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.1.slot.0.lcssa, float addrspace(1)* %t.974, <2 x i64> %t.976, <2 x i64> %t.977, <2 x i64> zeroinitializer)
  br label %choose.end.957

choose.missed.956:                                ; preds = %choose.end.780
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.982 = shl nuw nsw i64 %t.713, 5
  %t.986 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.982
  %t.987 = bitcast i8 addrspace(3)* %t.986 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.1.slot.0.lcssa, float addrspace(3)* %t.987, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.999 = lshr i64 %t.710.pre-phi, 3
  %t.1002 = and i64 %t.999, 3
  %t.1003 = and i64 %t.710.pre-phi, 7
  %t.1014 = or i64 %t.1002, 8
  %t.1015 = or i64 %t.713, %t.1003
  %t.1018 = icmp slt i64 %t.1014, %acc.box0.high.slot.0.lcssa
  %t.1020 = icmp slt i64 %t.1015, %acc.box1.high.slot.0.lcssa
  %t.1023 = and i1 %t.1018, %t.1020
  %t.1027 = or i64 %t.1014, %t.739.pre-phi
  %t.1028 = icmp ult i64 %t.1027, %out_n0
  %t.1032 = add nuw nsw i64 %t.1015, %t.744.pre-phi
  %t.1033 = icmp ult i64 %t.1032, %out_n1
  %t.1034 = and i1 %t.1028, %t.1023
  %t.1035 = and i1 %t.1033, %t.1034
  br i1 %t.1035, label %guard.taken.1036, label %guard.skip.1037

guard.taken.1036:                                 ; preds = %choose.missed.956
  %t.1004 = or i64 %t.713, %t.1002
  %t.1005 = shl nuw nsw i64 %t.1004, 5
  %t.1006 = shl nuw nsw i64 %t.1003, 2
  %t.1007 = or i64 %t.1005, %t.1006
  %t.1012 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1007
  %t.1013 = bitcast i8 addrspace(3)* %t.1012 to float addrspace(3)*
  %t.1016 = load float, float addrspace(3)* %t.1013, align 4
  %t.1038 = mul i64 %out_n1, %t.1027
  %t.1039 = add i64 %out_off, %t.1032
  %t.1041 = add i64 %t.1039, %t.1038
  %t.1042 = shl i64 %t.1041, 2
  %t.1043 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1042
  %t.1044 = bitcast i8 addrspace(1)* %t.1043 to float addrspace(1)*
  store float %t.1016, float addrspace(1)* %t.1044, align 4
  br label %guard.skip.1037

guard.skip.1037:                                  ; preds = %guard.taken.1036, %choose.missed.956
  %t.1058 = or i64 %t.1002, 12
  %t.1062 = icmp slt i64 %t.1058, %acc.box0.high.slot.0.lcssa
  %t.1067 = and i1 %t.1062, %t.1020
  %t.1071 = or i64 %t.1058, %t.739.pre-phi
  %t.1072 = icmp ult i64 %t.1071, %out_n0
  %t.1078 = and i1 %t.1072, %t.1067
  %t.1079 = and i1 %t.1033, %t.1078
  br i1 %t.1079, label %guard.taken.1080, label %choose.end.957

guard.taken.1080:                                 ; preds = %guard.skip.1037
  %t.1046 = or i64 %t.1002, %t.713
  %t.1048 = shl nuw nsw i64 %t.1046, 5
  %t.1050 = shl nuw nsw i64 %t.1003, 2
  %t.1049 = or i64 %t.1048, %t.1050
  %t.1051 = or i64 %t.1049, 128
  %t.1056 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1051
  %t.1057 = bitcast i8 addrspace(3)* %t.1056 to float addrspace(3)*
  %t.1060 = load float, float addrspace(3)* %t.1057, align 4
  %t.1082 = mul i64 %out_n1, %t.1071
  %t.1083 = add i64 %out_off, %t.1032
  %t.1085 = add i64 %t.1083, %t.1082
  %t.1086 = shl i64 %t.1085, 2
  %t.1087 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1086
  %t.1088 = bitcast i8 addrspace(1)* %t.1087 to float addrspace(1)*
  store float %t.1060, float addrspace(1)* %t.1088, align 4
  br label %choose.end.957

choose.end.957:                                   ; preds = %guard.skip.1037, %guard.taken.1080, %choose.taken.955
  %t.1090 = add nuw nsw i64 %t.713, 39
  %t.1099 = add nuw nsw i64 %t.732, %t.744.pre-phi
  %t.1100 = icmp ult i64 %t.1099, %out_n1
  %t.1109 = add nuw nsw i64 %t.1090, %t.744.pre-phi
  %t.1110 = icmp ult i64 %t.1109, %out_n1
  %t.1114 = icmp slt i64 %t.732, %acc.box1.high.slot.0.lcssa
  %t.1117 = and i1 %t.758, %t.1114
  %t.1121 = icmp slt i64 %t.1090, %acc.box1.high.slot.0.lcssa
  %t.1124 = and i1 %t.765, %t.1121
  %t.1126 = and i1 %t.741, %t.1100
  %t.1127 = and i1 %t.751, %t.1126
  %t.1128 = and i1 %t.1110, %t.1127
  %t.1129 = and i1 %t.1128, %t.1117
  %t.1130 = and i1 %t.1124, %t.1129
  br i1 %t.1130, label %choose.taken.1132, label %choose.missed.1133

choose.taken.1132:                                ; preds = %choose.end.957
  %t.1145 = mul i64 %out_n1, %t.739.pre-phi
  %t.1146 = add i64 %out_off, %t.1099
  %t.1148 = add i64 %t.1146, %t.1145
  %t.1149 = shl i64 %t.1148, 2
  %t.1150 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1149
  %t.1151 = bitcast i8 addrspace(1)* %t.1150 to float addrspace(1)*
  %t.1153 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1154 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.2.slot.0.lcssa, float addrspace(1)* %t.1151, <2 x i64> %t.1153, <2 x i64> %t.1154, <2 x i64> zeroinitializer)
  br label %choose.end.1134

choose.missed.1133:                               ; preds = %choose.end.957
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1159 = shl nuw nsw i64 %t.713, 5
  %t.1163 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1159
  %t.1164 = bitcast i8 addrspace(3)* %t.1163 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.2.slot.0.lcssa, float addrspace(3)* %t.1164, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1176 = lshr i64 %t.710.pre-phi, 3
  %t.1179 = and i64 %t.1176, 3
  %t.1180 = and i64 %t.710.pre-phi, 7
  %t.1192 = or i64 %t.732, %t.1180
  %t.1195 = icmp slt i64 %t.1179, %acc.box0.high.slot.0.lcssa
  %t.1197 = icmp slt i64 %t.1192, %acc.box1.high.slot.0.lcssa
  %t.1200 = and i1 %t.1195, %t.1197
  %t.1204 = or i64 %t.1179, %t.739.pre-phi
  %t.1205 = icmp ult i64 %t.1204, %out_n0
  %t.1209 = add nuw nsw i64 %t.1192, %t.744.pre-phi
  %t.1210 = icmp ult i64 %t.1209, %out_n1
  %t.1211 = and i1 %t.1205, %t.1200
  %t.1212 = and i1 %t.1210, %t.1211
  br i1 %t.1212, label %guard.taken.1213, label %guard.skip.1214

guard.taken.1213:                                 ; preds = %choose.missed.1133
  %t.1181 = or i64 %t.713, %t.1179
  %t.1182 = shl nuw nsw i64 %t.1181, 5
  %t.1183 = shl nuw nsw i64 %t.1180, 2
  %t.1184 = or i64 %t.1182, %t.1183
  %t.1189 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1184
  %t.1190 = bitcast i8 addrspace(3)* %t.1189 to float addrspace(3)*
  %t.1193 = load float, float addrspace(3)* %t.1190, align 4
  %t.1215 = mul i64 %out_n1, %t.1204
  %t.1216 = add i64 %out_off, %t.1209
  %t.1218 = add i64 %t.1216, %t.1215
  %t.1219 = shl i64 %t.1218, 2
  %t.1220 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1219
  %t.1221 = bitcast i8 addrspace(1)* %t.1220 to float addrspace(1)*
  store float %t.1193, float addrspace(1)* %t.1221, align 4
  br label %guard.skip.1214

guard.skip.1214:                                  ; preds = %guard.taken.1213, %choose.missed.1133
  %t.1223 = or i64 %t.1179, 4
  %t.1239 = icmp slt i64 %t.1223, %acc.box0.high.slot.0.lcssa
  %t.1244 = and i1 %t.1239, %t.1197
  %t.1248 = or i64 %t.1223, %t.739.pre-phi
  %t.1249 = icmp ult i64 %t.1248, %out_n0
  %t.1255 = and i1 %t.1249, %t.1244
  %t.1256 = and i1 %t.1210, %t.1255
  br i1 %t.1256, label %guard.taken.1257, label %choose.end.1134

guard.taken.1257:                                 ; preds = %guard.skip.1214
  %t.1225 = or i64 %t.1223, %t.713
  %t.1226 = shl nuw nsw i64 %t.1225, 5
  %t.1227 = shl nuw nsw i64 %t.1180, 2
  %t.1228 = or i64 %t.1226, %t.1227
  %t.1233 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1228
  %t.1234 = bitcast i8 addrspace(3)* %t.1233 to float addrspace(3)*
  %t.1237 = load float, float addrspace(3)* %t.1234, align 4
  %t.1259 = mul i64 %out_n1, %t.1248
  %t.1260 = add i64 %out_off, %t.1209
  %t.1262 = add i64 %t.1260, %t.1259
  %t.1263 = shl i64 %t.1262, 2
  %t.1264 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1263
  %t.1265 = bitcast i8 addrspace(1)* %t.1264 to float addrspace(1)*
  store float %t.1237, float addrspace(1)* %t.1265, align 4
  br label %choose.end.1134

choose.end.1134:                                  ; preds = %guard.skip.1214, %guard.taken.1257, %choose.taken.1132
  %t.1294 = and i1 %t.935, %t.1114
  %t.1301 = and i1 %t.942, %t.1121
  %t.1303 = and i1 %t.918, %t.1100
  %t.1304 = and i1 %t.928, %t.1303
  %t.1305 = and i1 %t.1110, %t.1304
  %t.1306 = and i1 %t.1305, %t.1294
  %t.1307 = and i1 %t.1301, %t.1306
  br i1 %t.1307, label %choose.taken.1309, label %choose.missed.1310

choose.taken.1309:                                ; preds = %choose.end.1134
  %t.1322 = mul i64 %out_n1, %t.917
  %t.1323 = add i64 %out_off, %t.1099
  %t.1325 = add i64 %t.1323, %t.1322
  %t.1326 = shl i64 %t.1325, 2
  %t.1327 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1326
  %t.1328 = bitcast i8 addrspace(1)* %t.1327 to float addrspace(1)*
  %t.1330 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1331 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.3.slot.0.lcssa, float addrspace(1)* %t.1328, <2 x i64> %t.1330, <2 x i64> %t.1331, <2 x i64> zeroinitializer)
  br label %choose.end.1311

choose.missed.1310:                               ; preds = %choose.end.1134
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1336 = shl nuw nsw i64 %t.713, 5
  %t.1340 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1336
  %t.1341 = bitcast i8 addrspace(3)* %t.1340 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.3.slot.0.lcssa, float addrspace(3)* %t.1341, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1353 = lshr i64 %t.710.pre-phi, 3
  %t.1356 = and i64 %t.1353, 3
  %t.1357 = and i64 %t.710.pre-phi, 7
  %t.1368 = or i64 %t.1356, 8
  %t.1369 = or i64 %t.732, %t.1357
  %t.1372 = icmp slt i64 %t.1368, %acc.box0.high.slot.0.lcssa
  %t.1374 = icmp slt i64 %t.1369, %acc.box1.high.slot.0.lcssa
  %t.1377 = and i1 %t.1372, %t.1374
  %t.1381 = or i64 %t.1368, %t.739.pre-phi
  %t.1382 = icmp ult i64 %t.1381, %out_n0
  %t.1386 = add nuw nsw i64 %t.1369, %t.744.pre-phi
  %t.1387 = icmp ult i64 %t.1386, %out_n1
  %t.1388 = and i1 %t.1382, %t.1377
  %t.1389 = and i1 %t.1387, %t.1388
  br i1 %t.1389, label %guard.taken.1390, label %guard.skip.1391

guard.taken.1390:                                 ; preds = %choose.missed.1310
  %t.1358 = or i64 %t.713, %t.1356
  %t.1359 = shl nuw nsw i64 %t.1358, 5
  %t.1360 = shl nuw nsw i64 %t.1357, 2
  %t.1361 = or i64 %t.1359, %t.1360
  %t.1366 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1361
  %t.1367 = bitcast i8 addrspace(3)* %t.1366 to float addrspace(3)*
  %t.1370 = load float, float addrspace(3)* %t.1367, align 4
  %t.1392 = mul i64 %out_n1, %t.1381
  %t.1393 = add i64 %out_off, %t.1386
  %t.1395 = add i64 %t.1393, %t.1392
  %t.1396 = shl i64 %t.1395, 2
  %t.1397 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1396
  %t.1398 = bitcast i8 addrspace(1)* %t.1397 to float addrspace(1)*
  store float %t.1370, float addrspace(1)* %t.1398, align 4
  br label %guard.skip.1391

guard.skip.1391:                                  ; preds = %guard.taken.1390, %choose.missed.1310
  %t.1412 = or i64 %t.1356, 12
  %t.1416 = icmp slt i64 %t.1412, %acc.box0.high.slot.0.lcssa
  %t.1421 = and i1 %t.1416, %t.1374
  %t.1425 = or i64 %t.1412, %t.739.pre-phi
  %t.1426 = icmp ult i64 %t.1425, %out_n0
  %t.1432 = and i1 %t.1426, %t.1421
  %t.1433 = and i1 %t.1387, %t.1432
  br i1 %t.1433, label %guard.taken.1434, label %choose.end.1311

guard.taken.1434:                                 ; preds = %guard.skip.1391
  %t.1400 = or i64 %t.1356, %t.713
  %t.1402 = shl nuw nsw i64 %t.1400, 5
  %t.1404 = shl nuw nsw i64 %t.1357, 2
  %t.1403 = or i64 %t.1402, %t.1404
  %t.1405 = or i64 %t.1403, 128
  %t.1410 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1405
  %t.1411 = bitcast i8 addrspace(3)* %t.1410 to float addrspace(3)*
  %t.1414 = load float, float addrspace(3)* %t.1411, align 4
  %t.1436 = mul i64 %out_n1, %t.1425
  %t.1437 = add i64 %out_off, %t.1386
  %t.1439 = add i64 %t.1437, %t.1436
  %t.1440 = shl i64 %t.1439, 2
  %t.1441 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1440
  %t.1442 = bitcast i8 addrspace(1)* %t.1441 to float addrspace(1)*
  store float %t.1414, float addrspace(1)* %t.1442, align 4
  br label %choose.end.1311

choose.end.1311:                                  ; preds = %guard.skip.1391, %guard.taken.1434, %choose.taken.1309
  %t.1444 = add nuw nsw i64 %t.713, 71
  %t.1453 = add nuw nsw i64 %t.733, %t.744.pre-phi
  %t.1454 = icmp ult i64 %t.1453, %out_n1
  %t.1463 = add nuw nsw i64 %t.1444, %t.744.pre-phi
  %t.1464 = icmp ult i64 %t.1463, %out_n1
  %t.1468 = icmp slt i64 %t.733, %acc.box1.high.slot.0.lcssa
  %t.1471 = and i1 %t.758, %t.1468
  %t.1475 = icmp slt i64 %t.1444, %acc.box1.high.slot.0.lcssa
  %t.1478 = and i1 %t.765, %t.1475
  %t.1480 = and i1 %t.741, %t.1454
  %t.1481 = and i1 %t.751, %t.1480
  %t.1482 = and i1 %t.1464, %t.1481
  %t.1483 = and i1 %t.1482, %t.1471
  %t.1484 = and i1 %t.1478, %t.1483
  br i1 %t.1484, label %choose.taken.1486, label %choose.missed.1487

choose.taken.1486:                                ; preds = %choose.end.1311
  %t.1499 = mul i64 %out_n1, %t.739.pre-phi
  %t.1500 = add i64 %out_off, %t.1453
  %t.1502 = add i64 %t.1500, %t.1499
  %t.1503 = shl i64 %t.1502, 2
  %t.1504 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1503
  %t.1505 = bitcast i8 addrspace(1)* %t.1504 to float addrspace(1)*
  %t.1507 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1508 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.4.slot.0.lcssa, float addrspace(1)* %t.1505, <2 x i64> %t.1507, <2 x i64> %t.1508, <2 x i64> zeroinitializer)
  br label %choose.end.1488

choose.missed.1487:                               ; preds = %choose.end.1311
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1513 = shl nuw nsw i64 %t.713, 5
  %t.1517 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1513
  %t.1518 = bitcast i8 addrspace(3)* %t.1517 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.4.slot.0.lcssa, float addrspace(3)* %t.1518, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1530 = lshr i64 %t.710.pre-phi, 3
  %t.1533 = and i64 %t.1530, 3
  %t.1534 = and i64 %t.710.pre-phi, 7
  %t.1546 = or i64 %t.733, %t.1534
  %t.1549 = icmp slt i64 %t.1533, %acc.box0.high.slot.0.lcssa
  %t.1551 = icmp slt i64 %t.1546, %acc.box1.high.slot.0.lcssa
  %t.1554 = and i1 %t.1549, %t.1551
  %t.1558 = or i64 %t.1533, %t.739.pre-phi
  %t.1559 = icmp ult i64 %t.1558, %out_n0
  %t.1563 = add nuw nsw i64 %t.1546, %t.744.pre-phi
  %t.1564 = icmp ult i64 %t.1563, %out_n1
  %t.1565 = and i1 %t.1559, %t.1554
  %t.1566 = and i1 %t.1564, %t.1565
  br i1 %t.1566, label %guard.taken.1567, label %guard.skip.1568

guard.taken.1567:                                 ; preds = %choose.missed.1487
  %t.1535 = or i64 %t.713, %t.1533
  %t.1536 = shl nuw nsw i64 %t.1535, 5
  %t.1537 = shl nuw nsw i64 %t.1534, 2
  %t.1538 = or i64 %t.1536, %t.1537
  %t.1543 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1538
  %t.1544 = bitcast i8 addrspace(3)* %t.1543 to float addrspace(3)*
  %t.1547 = load float, float addrspace(3)* %t.1544, align 4
  %t.1569 = mul i64 %out_n1, %t.1558
  %t.1570 = add i64 %out_off, %t.1563
  %t.1572 = add i64 %t.1570, %t.1569
  %t.1573 = shl i64 %t.1572, 2
  %t.1574 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1573
  %t.1575 = bitcast i8 addrspace(1)* %t.1574 to float addrspace(1)*
  store float %t.1547, float addrspace(1)* %t.1575, align 4
  br label %guard.skip.1568

guard.skip.1568:                                  ; preds = %guard.taken.1567, %choose.missed.1487
  %t.1577 = or i64 %t.1533, 4
  %t.1593 = icmp slt i64 %t.1577, %acc.box0.high.slot.0.lcssa
  %t.1598 = and i1 %t.1593, %t.1551
  %t.1602 = or i64 %t.1577, %t.739.pre-phi
  %t.1603 = icmp ult i64 %t.1602, %out_n0
  %t.1609 = and i1 %t.1603, %t.1598
  %t.1610 = and i1 %t.1564, %t.1609
  br i1 %t.1610, label %guard.taken.1611, label %choose.end.1488

guard.taken.1611:                                 ; preds = %guard.skip.1568
  %t.1579 = or i64 %t.1577, %t.713
  %t.1580 = shl nuw nsw i64 %t.1579, 5
  %t.1581 = shl nuw nsw i64 %t.1534, 2
  %t.1582 = or i64 %t.1580, %t.1581
  %t.1587 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1582
  %t.1588 = bitcast i8 addrspace(3)* %t.1587 to float addrspace(3)*
  %t.1591 = load float, float addrspace(3)* %t.1588, align 4
  %t.1613 = mul i64 %out_n1, %t.1602
  %t.1614 = add i64 %out_off, %t.1563
  %t.1616 = add i64 %t.1614, %t.1613
  %t.1617 = shl i64 %t.1616, 2
  %t.1618 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1617
  %t.1619 = bitcast i8 addrspace(1)* %t.1618 to float addrspace(1)*
  store float %t.1591, float addrspace(1)* %t.1619, align 4
  br label %choose.end.1488

choose.end.1488:                                  ; preds = %guard.skip.1568, %guard.taken.1611, %choose.taken.1486
  %t.1648 = and i1 %t.935, %t.1468
  %t.1655 = and i1 %t.942, %t.1475
  %t.1657 = and i1 %t.918, %t.1454
  %t.1658 = and i1 %t.928, %t.1657
  %t.1659 = and i1 %t.1464, %t.1658
  %t.1660 = and i1 %t.1659, %t.1648
  %t.1661 = and i1 %t.1655, %t.1660
  br i1 %t.1661, label %choose.taken.1663, label %choose.missed.1664

choose.taken.1663:                                ; preds = %choose.end.1488
  %t.1676 = mul i64 %out_n1, %t.917
  %t.1677 = add i64 %out_off, %t.1453
  %t.1679 = add i64 %t.1677, %t.1676
  %t.1680 = shl i64 %t.1679, 2
  %t.1681 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1680
  %t.1682 = bitcast i8 addrspace(1)* %t.1681 to float addrspace(1)*
  %t.1684 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1685 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.5.slot.0.lcssa, float addrspace(1)* %t.1682, <2 x i64> %t.1684, <2 x i64> %t.1685, <2 x i64> zeroinitializer)
  br label %choose.end.1665

choose.missed.1664:                               ; preds = %choose.end.1488
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1690 = shl nuw nsw i64 %t.713, 5
  %t.1694 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1690
  %t.1695 = bitcast i8 addrspace(3)* %t.1694 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.5.slot.0.lcssa, float addrspace(3)* %t.1695, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1707 = lshr i64 %t.710.pre-phi, 3
  %t.1710 = and i64 %t.1707, 3
  %t.1711 = and i64 %t.710.pre-phi, 7
  %t.1722 = or i64 %t.1710, 8
  %t.1723 = or i64 %t.733, %t.1711
  %t.1726 = icmp slt i64 %t.1722, %acc.box0.high.slot.0.lcssa
  %t.1728 = icmp slt i64 %t.1723, %acc.box1.high.slot.0.lcssa
  %t.1731 = and i1 %t.1726, %t.1728
  %t.1735 = or i64 %t.1722, %t.739.pre-phi
  %t.1736 = icmp ult i64 %t.1735, %out_n0
  %t.1740 = add nuw nsw i64 %t.1723, %t.744.pre-phi
  %t.1741 = icmp ult i64 %t.1740, %out_n1
  %t.1742 = and i1 %t.1736, %t.1731
  %t.1743 = and i1 %t.1741, %t.1742
  br i1 %t.1743, label %guard.taken.1744, label %guard.skip.1745

guard.taken.1744:                                 ; preds = %choose.missed.1664
  %t.1712 = or i64 %t.713, %t.1710
  %t.1713 = shl nuw nsw i64 %t.1712, 5
  %t.1714 = shl nuw nsw i64 %t.1711, 2
  %t.1715 = or i64 %t.1713, %t.1714
  %t.1720 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1715
  %t.1721 = bitcast i8 addrspace(3)* %t.1720 to float addrspace(3)*
  %t.1724 = load float, float addrspace(3)* %t.1721, align 4
  %t.1746 = mul i64 %out_n1, %t.1735
  %t.1747 = add i64 %out_off, %t.1740
  %t.1749 = add i64 %t.1747, %t.1746
  %t.1750 = shl i64 %t.1749, 2
  %t.1751 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1750
  %t.1752 = bitcast i8 addrspace(1)* %t.1751 to float addrspace(1)*
  store float %t.1724, float addrspace(1)* %t.1752, align 4
  br label %guard.skip.1745

guard.skip.1745:                                  ; preds = %guard.taken.1744, %choose.missed.1664
  %t.1766 = or i64 %t.1710, 12
  %t.1770 = icmp slt i64 %t.1766, %acc.box0.high.slot.0.lcssa
  %t.1775 = and i1 %t.1770, %t.1728
  %t.1779 = or i64 %t.1766, %t.739.pre-phi
  %t.1780 = icmp ult i64 %t.1779, %out_n0
  %t.1786 = and i1 %t.1780, %t.1775
  %t.1787 = and i1 %t.1741, %t.1786
  br i1 %t.1787, label %guard.taken.1788, label %choose.end.1665

guard.taken.1788:                                 ; preds = %guard.skip.1745
  %t.1754 = or i64 %t.1710, %t.713
  %t.1756 = shl nuw nsw i64 %t.1754, 5
  %t.1758 = shl nuw nsw i64 %t.1711, 2
  %t.1757 = or i64 %t.1756, %t.1758
  %t.1759 = or i64 %t.1757, 128
  %t.1764 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1759
  %t.1765 = bitcast i8 addrspace(3)* %t.1764 to float addrspace(3)*
  %t.1768 = load float, float addrspace(3)* %t.1765, align 4
  %t.1790 = mul i64 %out_n1, %t.1779
  %t.1791 = add i64 %out_off, %t.1740
  %t.1793 = add i64 %t.1791, %t.1790
  %t.1794 = shl i64 %t.1793, 2
  %t.1795 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1794
  %t.1796 = bitcast i8 addrspace(1)* %t.1795 to float addrspace(1)*
  store float %t.1768, float addrspace(1)* %t.1796, align 4
  br label %choose.end.1665

choose.end.1665:                                  ; preds = %guard.skip.1745, %guard.taken.1788, %choose.taken.1663
  %t.1798 = add nuw nsw i64 %t.713, 103
  %t.1807 = add nuw nsw i64 %t.734, %t.744.pre-phi
  %t.1808 = icmp ult i64 %t.1807, %out_n1
  %t.1817 = add nuw nsw i64 %t.1798, %t.744.pre-phi
  %t.1818 = icmp ult i64 %t.1817, %out_n1
  %t.1822 = icmp slt i64 %t.734, %acc.box1.high.slot.0.lcssa
  %t.1825 = and i1 %t.758, %t.1822
  %t.1829 = icmp slt i64 %t.1798, %acc.box1.high.slot.0.lcssa
  %t.1832 = and i1 %t.765, %t.1829
  %t.1834 = and i1 %t.741, %t.1808
  %t.1835 = and i1 %t.751, %t.1834
  %t.1836 = and i1 %t.1818, %t.1835
  %t.1837 = and i1 %t.1836, %t.1825
  %t.1838 = and i1 %t.1832, %t.1837
  br i1 %t.1838, label %choose.taken.1840, label %choose.missed.1841

choose.taken.1840:                                ; preds = %choose.end.1665
  %t.1853 = mul i64 %out_n1, %t.739.pre-phi
  %t.1854 = add i64 %out_off, %t.1807
  %t.1856 = add i64 %t.1854, %t.1853
  %t.1857 = shl i64 %t.1856, 2
  %t.1858 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1857
  %t.1859 = bitcast i8 addrspace(1)* %t.1858 to float addrspace(1)*
  %t.1861 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1862 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.6.slot.0.lcssa, float addrspace(1)* %t.1859, <2 x i64> %t.1861, <2 x i64> %t.1862, <2 x i64> zeroinitializer)
  br label %choose.end.1842

choose.missed.1841:                               ; preds = %choose.end.1665
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1867 = shl nuw nsw i64 %t.713, 5
  %t.1871 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1867
  %t.1872 = bitcast i8 addrspace(3)* %t.1871 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.6.slot.0.lcssa, float addrspace(3)* %t.1872, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1884 = lshr i64 %t.710.pre-phi, 3
  %t.1887 = and i64 %t.1884, 3
  %t.1888 = and i64 %t.710.pre-phi, 7
  %t.1900 = or i64 %t.734, %t.1888
  %t.1903 = icmp slt i64 %t.1887, %acc.box0.high.slot.0.lcssa
  %t.1905 = icmp slt i64 %t.1900, %acc.box1.high.slot.0.lcssa
  %t.1908 = and i1 %t.1903, %t.1905
  %t.1912 = or i64 %t.1887, %t.739.pre-phi
  %t.1913 = icmp ult i64 %t.1912, %out_n0
  %t.1917 = add nuw nsw i64 %t.1900, %t.744.pre-phi
  %t.1918 = icmp ult i64 %t.1917, %out_n1
  %t.1919 = and i1 %t.1913, %t.1908
  %t.1920 = and i1 %t.1918, %t.1919
  br i1 %t.1920, label %guard.taken.1921, label %guard.skip.1922

guard.taken.1921:                                 ; preds = %choose.missed.1841
  %t.1889 = or i64 %t.713, %t.1887
  %t.1890 = shl nuw nsw i64 %t.1889, 5
  %t.1891 = shl nuw nsw i64 %t.1888, 2
  %t.1892 = or i64 %t.1890, %t.1891
  %t.1897 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1892
  %t.1898 = bitcast i8 addrspace(3)* %t.1897 to float addrspace(3)*
  %t.1901 = load float, float addrspace(3)* %t.1898, align 4
  %t.1923 = mul i64 %out_n1, %t.1912
  %t.1924 = add i64 %out_off, %t.1917
  %t.1926 = add i64 %t.1924, %t.1923
  %t.1927 = shl i64 %t.1926, 2
  %t.1928 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1927
  %t.1929 = bitcast i8 addrspace(1)* %t.1928 to float addrspace(1)*
  store float %t.1901, float addrspace(1)* %t.1929, align 4
  br label %guard.skip.1922

guard.skip.1922:                                  ; preds = %guard.taken.1921, %choose.missed.1841
  %t.1931 = or i64 %t.1887, 4
  %t.1947 = icmp slt i64 %t.1931, %acc.box0.high.slot.0.lcssa
  %t.1952 = and i1 %t.1947, %t.1905
  %t.1956 = or i64 %t.1931, %t.739.pre-phi
  %t.1957 = icmp ult i64 %t.1956, %out_n0
  %t.1963 = and i1 %t.1957, %t.1952
  %t.1964 = and i1 %t.1918, %t.1963
  br i1 %t.1964, label %guard.taken.1965, label %choose.end.1842

guard.taken.1965:                                 ; preds = %guard.skip.1922
  %t.1933 = or i64 %t.1931, %t.713
  %t.1934 = shl nuw nsw i64 %t.1933, 5
  %t.1935 = shl nuw nsw i64 %t.1888, 2
  %t.1936 = or i64 %t.1934, %t.1935
  %t.1941 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.1936
  %t.1942 = bitcast i8 addrspace(3)* %t.1941 to float addrspace(3)*
  %t.1945 = load float, float addrspace(3)* %t.1942, align 4
  %t.1967 = mul i64 %out_n1, %t.1956
  %t.1968 = add i64 %out_off, %t.1917
  %t.1970 = add i64 %t.1968, %t.1967
  %t.1971 = shl i64 %t.1970, 2
  %t.1972 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1971
  %t.1973 = bitcast i8 addrspace(1)* %t.1972 to float addrspace(1)*
  store float %t.1945, float addrspace(1)* %t.1973, align 4
  br label %choose.end.1842

choose.end.1842:                                  ; preds = %guard.skip.1922, %guard.taken.1965, %choose.taken.1840
  %t.2002 = and i1 %t.935, %t.1822
  %t.2009 = and i1 %t.942, %t.1829
  %t.2011 = and i1 %t.918, %t.1808
  %t.2012 = and i1 %t.928, %t.2011
  %t.2013 = and i1 %t.1818, %t.2012
  %t.2014 = and i1 %t.2013, %t.2002
  %t.2015 = and i1 %t.2009, %t.2014
  br i1 %t.2015, label %choose.taken.2017, label %choose.missed.2018

choose.taken.2017:                                ; preds = %choose.end.1842
  %t.2030 = mul i64 %out_n1, %t.917
  %t.2031 = add i64 %out_off, %t.1807
  %t.2033 = add i64 %t.2031, %t.2030
  %t.2034 = shl i64 %t.2033, 2
  %t.2035 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2034
  %t.2036 = bitcast i8 addrspace(1)* %t.2035 to float addrspace(1)*
  %t.2038 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2039 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.7.slot.0.lcssa, float addrspace(1)* %t.2036, <2 x i64> %t.2038, <2 x i64> %t.2039, <2 x i64> zeroinitializer)
  br label %choose.end.2019

choose.missed.2018:                               ; preds = %choose.end.1842
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2044 = shl nuw nsw i64 %t.713, 5
  %t.2048 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2044
  %t.2049 = bitcast i8 addrspace(3)* %t.2048 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.7.slot.0.lcssa, float addrspace(3)* %t.2049, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2061 = lshr i64 %t.710.pre-phi, 3
  %t.2064 = and i64 %t.2061, 3
  %t.2065 = and i64 %t.710.pre-phi, 7
  %t.2076 = or i64 %t.2064, 8
  %t.2077 = or i64 %t.734, %t.2065
  %t.2080 = icmp slt i64 %t.2076, %acc.box0.high.slot.0.lcssa
  %t.2082 = icmp slt i64 %t.2077, %acc.box1.high.slot.0.lcssa
  %t.2085 = and i1 %t.2080, %t.2082
  %t.2089 = or i64 %t.2076, %t.739.pre-phi
  %t.2090 = icmp ult i64 %t.2089, %out_n0
  %t.2094 = add nuw nsw i64 %t.2077, %t.744.pre-phi
  %t.2095 = icmp ult i64 %t.2094, %out_n1
  %t.2096 = and i1 %t.2090, %t.2085
  %t.2097 = and i1 %t.2095, %t.2096
  br i1 %t.2097, label %guard.taken.2098, label %guard.skip.2099

guard.taken.2098:                                 ; preds = %choose.missed.2018
  %t.2066 = or i64 %t.713, %t.2064
  %t.2067 = shl nuw nsw i64 %t.2066, 5
  %t.2068 = shl nuw nsw i64 %t.2065, 2
  %t.2069 = or i64 %t.2067, %t.2068
  %t.2074 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2069
  %t.2075 = bitcast i8 addrspace(3)* %t.2074 to float addrspace(3)*
  %t.2078 = load float, float addrspace(3)* %t.2075, align 4
  %t.2100 = mul i64 %out_n1, %t.2089
  %t.2101 = add i64 %out_off, %t.2094
  %t.2103 = add i64 %t.2101, %t.2100
  %t.2104 = shl i64 %t.2103, 2
  %t.2105 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2104
  %t.2106 = bitcast i8 addrspace(1)* %t.2105 to float addrspace(1)*
  store float %t.2078, float addrspace(1)* %t.2106, align 4
  br label %guard.skip.2099

guard.skip.2099:                                  ; preds = %guard.taken.2098, %choose.missed.2018
  %t.2120 = or i64 %t.2064, 12
  %t.2124 = icmp slt i64 %t.2120, %acc.box0.high.slot.0.lcssa
  %t.2129 = and i1 %t.2124, %t.2082
  %t.2133 = or i64 %t.2120, %t.739.pre-phi
  %t.2134 = icmp ult i64 %t.2133, %out_n0
  %t.2140 = and i1 %t.2134, %t.2129
  %t.2141 = and i1 %t.2095, %t.2140
  br i1 %t.2141, label %guard.taken.2142, label %choose.end.2019

guard.taken.2142:                                 ; preds = %guard.skip.2099
  %t.2108 = or i64 %t.2064, %t.713
  %t.2110 = shl nuw nsw i64 %t.2108, 5
  %t.2112 = shl nuw nsw i64 %t.2065, 2
  %t.2111 = or i64 %t.2110, %t.2112
  %t.2113 = or i64 %t.2111, 128
  %t.2118 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2113
  %t.2119 = bitcast i8 addrspace(3)* %t.2118 to float addrspace(3)*
  %t.2122 = load float, float addrspace(3)* %t.2119, align 4
  %t.2144 = mul i64 %out_n1, %t.2133
  %t.2145 = add i64 %out_off, %t.2094
  %t.2147 = add i64 %t.2145, %t.2144
  %t.2148 = shl i64 %t.2147, 2
  %t.2149 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2148
  %t.2150 = bitcast i8 addrspace(1)* %t.2149 to float addrspace(1)*
  store float %t.2122, float addrspace(1)* %t.2150, align 4
  br label %choose.end.2019

choose.end.2019:                                  ; preds = %guard.skip.2099, %guard.taken.2142, %choose.taken.2017
  %t.2156 = or i64 %t.739.pre-phi, 16
  %t.2157 = icmp ult i64 %t.2156, %out_n0
  %t.2166 = or i64 %t.739.pre-phi, 23
  %t.2167 = icmp ult i64 %t.2166, %out_n0
  %t.2174 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 16
  %t.2179 = and i1 %t.2174, %t.760
  %t.2181 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 23
  %t.2186 = and i1 %t.2181, %t.767
  %t.2188 = and i1 %t.2157, %t.746
  %t.2189 = and i1 %t.2167, %t.2188
  %t.2190 = and i1 %t.756, %t.2189
  %t.2191 = and i1 %t.2190, %t.2179
  %t.2192 = and i1 %t.2186, %t.2191
  br i1 %t.2192, label %choose.taken.2194, label %choose.missed.2195

choose.taken.2194:                                ; preds = %choose.end.2019
  %t.2207 = mul i64 %out_n1, %t.2156
  %t.2208 = add i64 %out_off, %t.745
  %t.2210 = add i64 %t.2208, %t.2207
  %t.2211 = shl i64 %t.2210, 2
  %t.2212 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2211
  %t.2213 = bitcast i8 addrspace(1)* %t.2212 to float addrspace(1)*
  %t.2215 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2216 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.8.slot.0.lcssa, float addrspace(1)* %t.2213, <2 x i64> %t.2215, <2 x i64> %t.2216, <2 x i64> zeroinitializer)
  br label %choose.end.2196

choose.missed.2195:                               ; preds = %choose.end.2019
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2221 = shl nuw nsw i64 %t.713, 5
  %t.2225 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2221
  %t.2226 = bitcast i8 addrspace(3)* %t.2225 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.8.slot.0.lcssa, float addrspace(3)* %t.2226, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2238 = lshr i64 %t.710.pre-phi, 3
  %t.2241 = and i64 %t.2238, 3
  %t.2242 = and i64 %t.710.pre-phi, 7
  %t.2253 = or i64 %t.2241, 16
  %t.2254 = or i64 %t.713, %t.2242
  %t.2257 = icmp slt i64 %t.2253, %acc.box0.high.slot.0.lcssa
  %t.2259 = icmp slt i64 %t.2254, %acc.box1.high.slot.0.lcssa
  %t.2262 = and i1 %t.2257, %t.2259
  %t.2266 = or i64 %t.2253, %t.739.pre-phi
  %t.2267 = icmp ult i64 %t.2266, %out_n0
  %t.2271 = add nuw nsw i64 %t.2254, %t.744.pre-phi
  %t.2272 = icmp ult i64 %t.2271, %out_n1
  %t.2273 = and i1 %t.2267, %t.2262
  %t.2274 = and i1 %t.2272, %t.2273
  br i1 %t.2274, label %guard.taken.2275, label %guard.skip.2276

guard.taken.2275:                                 ; preds = %choose.missed.2195
  %t.2243 = or i64 %t.713, %t.2241
  %t.2244 = shl nuw nsw i64 %t.2243, 5
  %t.2245 = shl nuw nsw i64 %t.2242, 2
  %t.2246 = or i64 %t.2244, %t.2245
  %t.2251 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2246
  %t.2252 = bitcast i8 addrspace(3)* %t.2251 to float addrspace(3)*
  %t.2255 = load float, float addrspace(3)* %t.2252, align 4
  %t.2277 = mul i64 %out_n1, %t.2266
  %t.2278 = add i64 %out_off, %t.2271
  %t.2280 = add i64 %t.2278, %t.2277
  %t.2281 = shl i64 %t.2280, 2
  %t.2282 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2281
  %t.2283 = bitcast i8 addrspace(1)* %t.2282 to float addrspace(1)*
  store float %t.2255, float addrspace(1)* %t.2283, align 4
  br label %guard.skip.2276

guard.skip.2276:                                  ; preds = %guard.taken.2275, %choose.missed.2195
  %t.2297 = or i64 %t.2241, 20
  %t.2301 = icmp slt i64 %t.2297, %acc.box0.high.slot.0.lcssa
  %t.2306 = and i1 %t.2301, %t.2259
  %t.2310 = or i64 %t.2297, %t.739.pre-phi
  %t.2311 = icmp ult i64 %t.2310, %out_n0
  %t.2317 = and i1 %t.2311, %t.2306
  %t.2318 = and i1 %t.2272, %t.2317
  br i1 %t.2318, label %guard.taken.2319, label %choose.end.2196

guard.taken.2319:                                 ; preds = %guard.skip.2276
  %t.2285 = or i64 %t.2241, %t.713
  %t.2287 = shl nuw nsw i64 %t.2285, 5
  %t.2289 = shl nuw nsw i64 %t.2242, 2
  %t.2288 = or i64 %t.2287, %t.2289
  %t.2290 = or i64 %t.2288, 128
  %t.2295 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2290
  %t.2296 = bitcast i8 addrspace(3)* %t.2295 to float addrspace(3)*
  %t.2299 = load float, float addrspace(3)* %t.2296, align 4
  %t.2321 = mul i64 %out_n1, %t.2310
  %t.2322 = add i64 %out_off, %t.2271
  %t.2324 = add i64 %t.2322, %t.2321
  %t.2325 = shl i64 %t.2324, 2
  %t.2326 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2325
  %t.2327 = bitcast i8 addrspace(1)* %t.2326 to float addrspace(1)*
  store float %t.2299, float addrspace(1)* %t.2327, align 4
  br label %choose.end.2196

choose.end.2196:                                  ; preds = %guard.skip.2276, %guard.taken.2319, %choose.taken.2194
  %t.2333 = or i64 %t.739.pre-phi, 24
  %t.2334 = icmp ult i64 %t.2333, %out_n0
  %t.2343 = or i64 %t.739.pre-phi, 31
  %t.2344 = icmp ult i64 %t.2343, %out_n0
  %t.2351 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 24
  %t.2356 = and i1 %t.2351, %t.760
  %t.2358 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 31
  %t.2363 = and i1 %t.2358, %t.767
  %t.2365 = and i1 %t.2334, %t.746
  %t.2366 = and i1 %t.2344, %t.2365
  %t.2367 = and i1 %t.756, %t.2366
  %t.2368 = and i1 %t.2367, %t.2356
  %t.2369 = and i1 %t.2363, %t.2368
  br i1 %t.2369, label %choose.taken.2371, label %choose.missed.2372

choose.taken.2371:                                ; preds = %choose.end.2196
  %t.2384 = mul i64 %out_n1, %t.2333
  %t.2385 = add i64 %out_off, %t.745
  %t.2387 = add i64 %t.2385, %t.2384
  %t.2388 = shl i64 %t.2387, 2
  %t.2389 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2388
  %t.2390 = bitcast i8 addrspace(1)* %t.2389 to float addrspace(1)*
  %t.2392 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2393 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.9.slot.0.lcssa, float addrspace(1)* %t.2390, <2 x i64> %t.2392, <2 x i64> %t.2393, <2 x i64> zeroinitializer)
  br label %choose.end.2373

choose.missed.2372:                               ; preds = %choose.end.2196
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2398 = shl nuw nsw i64 %t.713, 5
  %t.2402 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2398
  %t.2403 = bitcast i8 addrspace(3)* %t.2402 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.9.slot.0.lcssa, float addrspace(3)* %t.2403, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2415 = lshr i64 %t.710.pre-phi, 3
  %t.2418 = and i64 %t.2415, 3
  %t.2419 = and i64 %t.710.pre-phi, 7
  %t.2430 = or i64 %t.2418, 24
  %t.2431 = or i64 %t.713, %t.2419
  %t.2434 = icmp slt i64 %t.2430, %acc.box0.high.slot.0.lcssa
  %t.2436 = icmp slt i64 %t.2431, %acc.box1.high.slot.0.lcssa
  %t.2439 = and i1 %t.2434, %t.2436
  %t.2443 = or i64 %t.2430, %t.739.pre-phi
  %t.2444 = icmp ult i64 %t.2443, %out_n0
  %t.2448 = add nuw nsw i64 %t.2431, %t.744.pre-phi
  %t.2449 = icmp ult i64 %t.2448, %out_n1
  %t.2450 = and i1 %t.2444, %t.2439
  %t.2451 = and i1 %t.2449, %t.2450
  br i1 %t.2451, label %guard.taken.2452, label %guard.skip.2453

guard.taken.2452:                                 ; preds = %choose.missed.2372
  %t.2420 = or i64 %t.713, %t.2418
  %t.2421 = shl nuw nsw i64 %t.2420, 5
  %t.2422 = shl nuw nsw i64 %t.2419, 2
  %t.2423 = or i64 %t.2421, %t.2422
  %t.2428 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2423
  %t.2429 = bitcast i8 addrspace(3)* %t.2428 to float addrspace(3)*
  %t.2432 = load float, float addrspace(3)* %t.2429, align 4
  %t.2454 = mul i64 %out_n1, %t.2443
  %t.2455 = add i64 %out_off, %t.2448
  %t.2457 = add i64 %t.2455, %t.2454
  %t.2458 = shl i64 %t.2457, 2
  %t.2459 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2458
  %t.2460 = bitcast i8 addrspace(1)* %t.2459 to float addrspace(1)*
  store float %t.2432, float addrspace(1)* %t.2460, align 4
  br label %guard.skip.2453

guard.skip.2453:                                  ; preds = %guard.taken.2452, %choose.missed.2372
  %t.2474 = or i64 %t.2418, 28
  %t.2478 = icmp slt i64 %t.2474, %acc.box0.high.slot.0.lcssa
  %t.2483 = and i1 %t.2478, %t.2436
  %t.2487 = or i64 %t.2474, %t.739.pre-phi
  %t.2488 = icmp ult i64 %t.2487, %out_n0
  %t.2494 = and i1 %t.2488, %t.2483
  %t.2495 = and i1 %t.2449, %t.2494
  br i1 %t.2495, label %guard.taken.2496, label %choose.end.2373

guard.taken.2496:                                 ; preds = %guard.skip.2453
  %t.2462 = or i64 %t.2418, %t.713
  %t.2464 = shl nuw nsw i64 %t.2462, 5
  %t.2466 = shl nuw nsw i64 %t.2419, 2
  %t.2465 = or i64 %t.2464, %t.2466
  %t.2467 = or i64 %t.2465, 128
  %t.2472 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2467
  %t.2473 = bitcast i8 addrspace(3)* %t.2472 to float addrspace(3)*
  %t.2476 = load float, float addrspace(3)* %t.2473, align 4
  %t.2498 = mul i64 %out_n1, %t.2487
  %t.2499 = add i64 %out_off, %t.2448
  %t.2501 = add i64 %t.2499, %t.2498
  %t.2502 = shl i64 %t.2501, 2
  %t.2503 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2502
  %t.2504 = bitcast i8 addrspace(1)* %t.2503 to float addrspace(1)*
  store float %t.2476, float addrspace(1)* %t.2504, align 4
  br label %choose.end.2373

choose.end.2373:                                  ; preds = %guard.skip.2453, %guard.taken.2496, %choose.taken.2371
  %t.2533 = and i1 %t.2174, %t.1114
  %t.2540 = and i1 %t.2181, %t.1121
  %t.2542 = and i1 %t.2157, %t.1100
  %t.2543 = and i1 %t.2167, %t.2542
  %t.2544 = and i1 %t.1110, %t.2543
  %t.2545 = and i1 %t.2544, %t.2533
  %t.2546 = and i1 %t.2540, %t.2545
  br i1 %t.2546, label %choose.taken.2548, label %choose.missed.2549

choose.taken.2548:                                ; preds = %choose.end.2373
  %t.2561 = mul i64 %out_n1, %t.2156
  %t.2562 = add i64 %out_off, %t.1099
  %t.2564 = add i64 %t.2562, %t.2561
  %t.2565 = shl i64 %t.2564, 2
  %t.2566 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2565
  %t.2567 = bitcast i8 addrspace(1)* %t.2566 to float addrspace(1)*
  %t.2569 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2570 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.10.slot.0.lcssa, float addrspace(1)* %t.2567, <2 x i64> %t.2569, <2 x i64> %t.2570, <2 x i64> zeroinitializer)
  br label %choose.end.2550

choose.missed.2549:                               ; preds = %choose.end.2373
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2575 = shl nuw nsw i64 %t.713, 5
  %t.2579 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2575
  %t.2580 = bitcast i8 addrspace(3)* %t.2579 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.10.slot.0.lcssa, float addrspace(3)* %t.2580, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2592 = lshr i64 %t.710.pre-phi, 3
  %t.2595 = and i64 %t.2592, 3
  %t.2596 = and i64 %t.710.pre-phi, 7
  %t.2607 = or i64 %t.2595, 16
  %t.2608 = or i64 %t.732, %t.2596
  %t.2611 = icmp slt i64 %t.2607, %acc.box0.high.slot.0.lcssa
  %t.2613 = icmp slt i64 %t.2608, %acc.box1.high.slot.0.lcssa
  %t.2616 = and i1 %t.2611, %t.2613
  %t.2620 = or i64 %t.2607, %t.739.pre-phi
  %t.2621 = icmp ult i64 %t.2620, %out_n0
  %t.2625 = add nuw nsw i64 %t.2608, %t.744.pre-phi
  %t.2626 = icmp ult i64 %t.2625, %out_n1
  %t.2627 = and i1 %t.2621, %t.2616
  %t.2628 = and i1 %t.2626, %t.2627
  br i1 %t.2628, label %guard.taken.2629, label %guard.skip.2630

guard.taken.2629:                                 ; preds = %choose.missed.2549
  %t.2597 = or i64 %t.713, %t.2595
  %t.2598 = shl nuw nsw i64 %t.2597, 5
  %t.2599 = shl nuw nsw i64 %t.2596, 2
  %t.2600 = or i64 %t.2598, %t.2599
  %t.2605 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2600
  %t.2606 = bitcast i8 addrspace(3)* %t.2605 to float addrspace(3)*
  %t.2609 = load float, float addrspace(3)* %t.2606, align 4
  %t.2631 = mul i64 %out_n1, %t.2620
  %t.2632 = add i64 %out_off, %t.2625
  %t.2634 = add i64 %t.2632, %t.2631
  %t.2635 = shl i64 %t.2634, 2
  %t.2636 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2635
  %t.2637 = bitcast i8 addrspace(1)* %t.2636 to float addrspace(1)*
  store float %t.2609, float addrspace(1)* %t.2637, align 4
  br label %guard.skip.2630

guard.skip.2630:                                  ; preds = %guard.taken.2629, %choose.missed.2549
  %t.2651 = or i64 %t.2595, 20
  %t.2655 = icmp slt i64 %t.2651, %acc.box0.high.slot.0.lcssa
  %t.2660 = and i1 %t.2655, %t.2613
  %t.2664 = or i64 %t.2651, %t.739.pre-phi
  %t.2665 = icmp ult i64 %t.2664, %out_n0
  %t.2671 = and i1 %t.2665, %t.2660
  %t.2672 = and i1 %t.2626, %t.2671
  br i1 %t.2672, label %guard.taken.2673, label %choose.end.2550

guard.taken.2673:                                 ; preds = %guard.skip.2630
  %t.2639 = or i64 %t.2595, %t.713
  %t.2641 = shl nuw nsw i64 %t.2639, 5
  %t.2643 = shl nuw nsw i64 %t.2596, 2
  %t.2642 = or i64 %t.2641, %t.2643
  %t.2644 = or i64 %t.2642, 128
  %t.2649 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2644
  %t.2650 = bitcast i8 addrspace(3)* %t.2649 to float addrspace(3)*
  %t.2653 = load float, float addrspace(3)* %t.2650, align 4
  %t.2675 = mul i64 %out_n1, %t.2664
  %t.2676 = add i64 %out_off, %t.2625
  %t.2678 = add i64 %t.2676, %t.2675
  %t.2679 = shl i64 %t.2678, 2
  %t.2680 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2679
  %t.2681 = bitcast i8 addrspace(1)* %t.2680 to float addrspace(1)*
  store float %t.2653, float addrspace(1)* %t.2681, align 4
  br label %choose.end.2550

choose.end.2550:                                  ; preds = %guard.skip.2630, %guard.taken.2673, %choose.taken.2548
  %t.2710 = and i1 %t.2351, %t.1114
  %t.2717 = and i1 %t.2358, %t.1121
  %t.2719 = and i1 %t.2334, %t.1100
  %t.2720 = and i1 %t.2344, %t.2719
  %t.2721 = and i1 %t.1110, %t.2720
  %t.2722 = and i1 %t.2721, %t.2710
  %t.2723 = and i1 %t.2717, %t.2722
  br i1 %t.2723, label %choose.taken.2725, label %choose.missed.2726

choose.taken.2725:                                ; preds = %choose.end.2550
  %t.2738 = mul i64 %out_n1, %t.2333
  %t.2739 = add i64 %out_off, %t.1099
  %t.2741 = add i64 %t.2739, %t.2738
  %t.2742 = shl i64 %t.2741, 2
  %t.2743 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2742
  %t.2744 = bitcast i8 addrspace(1)* %t.2743 to float addrspace(1)*
  %t.2746 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2747 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.11.slot.0.lcssa, float addrspace(1)* %t.2744, <2 x i64> %t.2746, <2 x i64> %t.2747, <2 x i64> zeroinitializer)
  br label %choose.end.2727

choose.missed.2726:                               ; preds = %choose.end.2550
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2752 = shl nuw nsw i64 %t.713, 5
  %t.2756 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2752
  %t.2757 = bitcast i8 addrspace(3)* %t.2756 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.11.slot.0.lcssa, float addrspace(3)* %t.2757, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2769 = lshr i64 %t.710.pre-phi, 3
  %t.2772 = and i64 %t.2769, 3
  %t.2773 = and i64 %t.710.pre-phi, 7
  %t.2784 = or i64 %t.2772, 24
  %t.2785 = or i64 %t.732, %t.2773
  %t.2788 = icmp slt i64 %t.2784, %acc.box0.high.slot.0.lcssa
  %t.2790 = icmp slt i64 %t.2785, %acc.box1.high.slot.0.lcssa
  %t.2793 = and i1 %t.2788, %t.2790
  %t.2797 = or i64 %t.2784, %t.739.pre-phi
  %t.2798 = icmp ult i64 %t.2797, %out_n0
  %t.2802 = add nuw nsw i64 %t.2785, %t.744.pre-phi
  %t.2803 = icmp ult i64 %t.2802, %out_n1
  %t.2804 = and i1 %t.2798, %t.2793
  %t.2805 = and i1 %t.2803, %t.2804
  br i1 %t.2805, label %guard.taken.2806, label %guard.skip.2807

guard.taken.2806:                                 ; preds = %choose.missed.2726
  %t.2774 = or i64 %t.713, %t.2772
  %t.2775 = shl nuw nsw i64 %t.2774, 5
  %t.2776 = shl nuw nsw i64 %t.2773, 2
  %t.2777 = or i64 %t.2775, %t.2776
  %t.2782 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2777
  %t.2783 = bitcast i8 addrspace(3)* %t.2782 to float addrspace(3)*
  %t.2786 = load float, float addrspace(3)* %t.2783, align 4
  %t.2808 = mul i64 %out_n1, %t.2797
  %t.2809 = add i64 %out_off, %t.2802
  %t.2811 = add i64 %t.2809, %t.2808
  %t.2812 = shl i64 %t.2811, 2
  %t.2813 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2812
  %t.2814 = bitcast i8 addrspace(1)* %t.2813 to float addrspace(1)*
  store float %t.2786, float addrspace(1)* %t.2814, align 4
  br label %guard.skip.2807

guard.skip.2807:                                  ; preds = %guard.taken.2806, %choose.missed.2726
  %t.2828 = or i64 %t.2772, 28
  %t.2832 = icmp slt i64 %t.2828, %acc.box0.high.slot.0.lcssa
  %t.2837 = and i1 %t.2832, %t.2790
  %t.2841 = or i64 %t.2828, %t.739.pre-phi
  %t.2842 = icmp ult i64 %t.2841, %out_n0
  %t.2848 = and i1 %t.2842, %t.2837
  %t.2849 = and i1 %t.2803, %t.2848
  br i1 %t.2849, label %guard.taken.2850, label %choose.end.2727

guard.taken.2850:                                 ; preds = %guard.skip.2807
  %t.2816 = or i64 %t.2772, %t.713
  %t.2818 = shl nuw nsw i64 %t.2816, 5
  %t.2820 = shl nuw nsw i64 %t.2773, 2
  %t.2819 = or i64 %t.2818, %t.2820
  %t.2821 = or i64 %t.2819, 128
  %t.2826 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2821
  %t.2827 = bitcast i8 addrspace(3)* %t.2826 to float addrspace(3)*
  %t.2830 = load float, float addrspace(3)* %t.2827, align 4
  %t.2852 = mul i64 %out_n1, %t.2841
  %t.2853 = add i64 %out_off, %t.2802
  %t.2855 = add i64 %t.2853, %t.2852
  %t.2856 = shl i64 %t.2855, 2
  %t.2857 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2856
  %t.2858 = bitcast i8 addrspace(1)* %t.2857 to float addrspace(1)*
  store float %t.2830, float addrspace(1)* %t.2858, align 4
  br label %choose.end.2727

choose.end.2727:                                  ; preds = %guard.skip.2807, %guard.taken.2850, %choose.taken.2725
  %t.2887 = and i1 %t.2174, %t.1468
  %t.2894 = and i1 %t.2181, %t.1475
  %t.2896 = and i1 %t.2157, %t.1454
  %t.2897 = and i1 %t.2167, %t.2896
  %t.2898 = and i1 %t.1464, %t.2897
  %t.2899 = and i1 %t.2898, %t.2887
  %t.2900 = and i1 %t.2894, %t.2899
  br i1 %t.2900, label %choose.taken.2902, label %choose.missed.2903

choose.taken.2902:                                ; preds = %choose.end.2727
  %t.2915 = mul i64 %out_n1, %t.2156
  %t.2916 = add i64 %out_off, %t.1453
  %t.2918 = add i64 %t.2916, %t.2915
  %t.2919 = shl i64 %t.2918, 2
  %t.2920 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2919
  %t.2921 = bitcast i8 addrspace(1)* %t.2920 to float addrspace(1)*
  %t.2923 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2924 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.12.slot.0.lcssa, float addrspace(1)* %t.2921, <2 x i64> %t.2923, <2 x i64> %t.2924, <2 x i64> zeroinitializer)
  br label %choose.end.2904

choose.missed.2903:                               ; preds = %choose.end.2727
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2929 = shl nuw nsw i64 %t.713, 5
  %t.2933 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2929
  %t.2934 = bitcast i8 addrspace(3)* %t.2933 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.12.slot.0.lcssa, float addrspace(3)* %t.2934, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2946 = lshr i64 %t.710.pre-phi, 3
  %t.2949 = and i64 %t.2946, 3
  %t.2950 = and i64 %t.710.pre-phi, 7
  %t.2961 = or i64 %t.2949, 16
  %t.2962 = or i64 %t.733, %t.2950
  %t.2965 = icmp slt i64 %t.2961, %acc.box0.high.slot.0.lcssa
  %t.2967 = icmp slt i64 %t.2962, %acc.box1.high.slot.0.lcssa
  %t.2970 = and i1 %t.2965, %t.2967
  %t.2974 = or i64 %t.2961, %t.739.pre-phi
  %t.2975 = icmp ult i64 %t.2974, %out_n0
  %t.2979 = add nuw nsw i64 %t.2962, %t.744.pre-phi
  %t.2980 = icmp ult i64 %t.2979, %out_n1
  %t.2981 = and i1 %t.2975, %t.2970
  %t.2982 = and i1 %t.2980, %t.2981
  br i1 %t.2982, label %guard.taken.2983, label %guard.skip.2984

guard.taken.2983:                                 ; preds = %choose.missed.2903
  %t.2951 = or i64 %t.713, %t.2949
  %t.2952 = shl nuw nsw i64 %t.2951, 5
  %t.2953 = shl nuw nsw i64 %t.2950, 2
  %t.2954 = or i64 %t.2952, %t.2953
  %t.2959 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2954
  %t.2960 = bitcast i8 addrspace(3)* %t.2959 to float addrspace(3)*
  %t.2963 = load float, float addrspace(3)* %t.2960, align 4
  %t.2985 = mul i64 %out_n1, %t.2974
  %t.2986 = add i64 %out_off, %t.2979
  %t.2988 = add i64 %t.2986, %t.2985
  %t.2989 = shl i64 %t.2988, 2
  %t.2990 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2989
  %t.2991 = bitcast i8 addrspace(1)* %t.2990 to float addrspace(1)*
  store float %t.2963, float addrspace(1)* %t.2991, align 4
  br label %guard.skip.2984

guard.skip.2984:                                  ; preds = %guard.taken.2983, %choose.missed.2903
  %t.3005 = or i64 %t.2949, 20
  %t.3009 = icmp slt i64 %t.3005, %acc.box0.high.slot.0.lcssa
  %t.3014 = and i1 %t.3009, %t.2967
  %t.3018 = or i64 %t.3005, %t.739.pre-phi
  %t.3019 = icmp ult i64 %t.3018, %out_n0
  %t.3025 = and i1 %t.3019, %t.3014
  %t.3026 = and i1 %t.2980, %t.3025
  br i1 %t.3026, label %guard.taken.3027, label %choose.end.2904

guard.taken.3027:                                 ; preds = %guard.skip.2984
  %t.2993 = or i64 %t.2949, %t.713
  %t.2995 = shl nuw nsw i64 %t.2993, 5
  %t.2997 = shl nuw nsw i64 %t.2950, 2
  %t.2996 = or i64 %t.2995, %t.2997
  %t.2998 = or i64 %t.2996, 128
  %t.3003 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.2998
  %t.3004 = bitcast i8 addrspace(3)* %t.3003 to float addrspace(3)*
  %t.3007 = load float, float addrspace(3)* %t.3004, align 4
  %t.3029 = mul i64 %out_n1, %t.3018
  %t.3030 = add i64 %out_off, %t.2979
  %t.3032 = add i64 %t.3030, %t.3029
  %t.3033 = shl i64 %t.3032, 2
  %t.3034 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3033
  %t.3035 = bitcast i8 addrspace(1)* %t.3034 to float addrspace(1)*
  store float %t.3007, float addrspace(1)* %t.3035, align 4
  br label %choose.end.2904

choose.end.2904:                                  ; preds = %guard.skip.2984, %guard.taken.3027, %choose.taken.2902
  %t.3064 = and i1 %t.2351, %t.1468
  %t.3071 = and i1 %t.2358, %t.1475
  %t.3073 = and i1 %t.2334, %t.1454
  %t.3074 = and i1 %t.2344, %t.3073
  %t.3075 = and i1 %t.1464, %t.3074
  %t.3076 = and i1 %t.3075, %t.3064
  %t.3077 = and i1 %t.3071, %t.3076
  br i1 %t.3077, label %choose.taken.3079, label %choose.missed.3080

choose.taken.3079:                                ; preds = %choose.end.2904
  %t.3092 = mul i64 %out_n1, %t.2333
  %t.3093 = add i64 %out_off, %t.1453
  %t.3095 = add i64 %t.3093, %t.3092
  %t.3096 = shl i64 %t.3095, 2
  %t.3097 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3096
  %t.3098 = bitcast i8 addrspace(1)* %t.3097 to float addrspace(1)*
  %t.3100 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3101 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.13.slot.0.lcssa, float addrspace(1)* %t.3098, <2 x i64> %t.3100, <2 x i64> %t.3101, <2 x i64> zeroinitializer)
  br label %choose.end.3081

choose.missed.3080:                               ; preds = %choose.end.2904
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3106 = shl nuw nsw i64 %t.713, 5
  %t.3110 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3106
  %t.3111 = bitcast i8 addrspace(3)* %t.3110 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.13.slot.0.lcssa, float addrspace(3)* %t.3111, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3123 = lshr i64 %t.710.pre-phi, 3
  %t.3126 = and i64 %t.3123, 3
  %t.3127 = and i64 %t.710.pre-phi, 7
  %t.3138 = or i64 %t.3126, 24
  %t.3139 = or i64 %t.733, %t.3127
  %t.3142 = icmp slt i64 %t.3138, %acc.box0.high.slot.0.lcssa
  %t.3144 = icmp slt i64 %t.3139, %acc.box1.high.slot.0.lcssa
  %t.3147 = and i1 %t.3142, %t.3144
  %t.3151 = or i64 %t.3138, %t.739.pre-phi
  %t.3152 = icmp ult i64 %t.3151, %out_n0
  %t.3156 = add nuw nsw i64 %t.3139, %t.744.pre-phi
  %t.3157 = icmp ult i64 %t.3156, %out_n1
  %t.3158 = and i1 %t.3152, %t.3147
  %t.3159 = and i1 %t.3157, %t.3158
  br i1 %t.3159, label %guard.taken.3160, label %guard.skip.3161

guard.taken.3160:                                 ; preds = %choose.missed.3080
  %t.3128 = or i64 %t.713, %t.3126
  %t.3129 = shl nuw nsw i64 %t.3128, 5
  %t.3130 = shl nuw nsw i64 %t.3127, 2
  %t.3131 = or i64 %t.3129, %t.3130
  %t.3136 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3131
  %t.3137 = bitcast i8 addrspace(3)* %t.3136 to float addrspace(3)*
  %t.3140 = load float, float addrspace(3)* %t.3137, align 4
  %t.3162 = mul i64 %out_n1, %t.3151
  %t.3163 = add i64 %out_off, %t.3156
  %t.3165 = add i64 %t.3163, %t.3162
  %t.3166 = shl i64 %t.3165, 2
  %t.3167 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3166
  %t.3168 = bitcast i8 addrspace(1)* %t.3167 to float addrspace(1)*
  store float %t.3140, float addrspace(1)* %t.3168, align 4
  br label %guard.skip.3161

guard.skip.3161:                                  ; preds = %guard.taken.3160, %choose.missed.3080
  %t.3182 = or i64 %t.3126, 28
  %t.3186 = icmp slt i64 %t.3182, %acc.box0.high.slot.0.lcssa
  %t.3191 = and i1 %t.3186, %t.3144
  %t.3195 = or i64 %t.3182, %t.739.pre-phi
  %t.3196 = icmp ult i64 %t.3195, %out_n0
  %t.3202 = and i1 %t.3196, %t.3191
  %t.3203 = and i1 %t.3157, %t.3202
  br i1 %t.3203, label %guard.taken.3204, label %choose.end.3081

guard.taken.3204:                                 ; preds = %guard.skip.3161
  %t.3170 = or i64 %t.3126, %t.713
  %t.3172 = shl nuw nsw i64 %t.3170, 5
  %t.3174 = shl nuw nsw i64 %t.3127, 2
  %t.3173 = or i64 %t.3172, %t.3174
  %t.3175 = or i64 %t.3173, 128
  %t.3180 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3175
  %t.3181 = bitcast i8 addrspace(3)* %t.3180 to float addrspace(3)*
  %t.3184 = load float, float addrspace(3)* %t.3181, align 4
  %t.3206 = mul i64 %out_n1, %t.3195
  %t.3207 = add i64 %out_off, %t.3156
  %t.3209 = add i64 %t.3207, %t.3206
  %t.3210 = shl i64 %t.3209, 2
  %t.3211 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3210
  %t.3212 = bitcast i8 addrspace(1)* %t.3211 to float addrspace(1)*
  store float %t.3184, float addrspace(1)* %t.3212, align 4
  br label %choose.end.3081

choose.end.3081:                                  ; preds = %guard.skip.3161, %guard.taken.3204, %choose.taken.3079
  %t.3241 = and i1 %t.2174, %t.1822
  %t.3248 = and i1 %t.2181, %t.1829
  %t.3250 = and i1 %t.2157, %t.1808
  %t.3251 = and i1 %t.2167, %t.3250
  %t.3252 = and i1 %t.1818, %t.3251
  %t.3253 = and i1 %t.3252, %t.3241
  %t.3254 = and i1 %t.3248, %t.3253
  br i1 %t.3254, label %choose.taken.3256, label %choose.missed.3257

choose.taken.3256:                                ; preds = %choose.end.3081
  %t.3269 = mul i64 %out_n1, %t.2156
  %t.3270 = add i64 %out_off, %t.1807
  %t.3272 = add i64 %t.3270, %t.3269
  %t.3273 = shl i64 %t.3272, 2
  %t.3274 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3273
  %t.3275 = bitcast i8 addrspace(1)* %t.3274 to float addrspace(1)*
  %t.3277 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3278 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.14.slot.0.lcssa, float addrspace(1)* %t.3275, <2 x i64> %t.3277, <2 x i64> %t.3278, <2 x i64> zeroinitializer)
  br label %choose.end.3258

choose.missed.3257:                               ; preds = %choose.end.3081
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3283 = shl nuw nsw i64 %t.713, 5
  %t.3287 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3283
  %t.3288 = bitcast i8 addrspace(3)* %t.3287 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.14.slot.0.lcssa, float addrspace(3)* %t.3288, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3300 = lshr i64 %t.710.pre-phi, 3
  %t.3303 = and i64 %t.3300, 3
  %t.3304 = and i64 %t.710.pre-phi, 7
  %t.3315 = or i64 %t.3303, 16
  %t.3316 = or i64 %t.734, %t.3304
  %t.3319 = icmp slt i64 %t.3315, %acc.box0.high.slot.0.lcssa
  %t.3321 = icmp slt i64 %t.3316, %acc.box1.high.slot.0.lcssa
  %t.3324 = and i1 %t.3319, %t.3321
  %t.3328 = or i64 %t.3315, %t.739.pre-phi
  %t.3329 = icmp ult i64 %t.3328, %out_n0
  %t.3333 = add nuw nsw i64 %t.3316, %t.744.pre-phi
  %t.3334 = icmp ult i64 %t.3333, %out_n1
  %t.3335 = and i1 %t.3329, %t.3324
  %t.3336 = and i1 %t.3334, %t.3335
  br i1 %t.3336, label %guard.taken.3337, label %guard.skip.3338

guard.taken.3337:                                 ; preds = %choose.missed.3257
  %t.3305 = or i64 %t.713, %t.3303
  %t.3306 = shl nuw nsw i64 %t.3305, 5
  %t.3307 = shl nuw nsw i64 %t.3304, 2
  %t.3308 = or i64 %t.3306, %t.3307
  %t.3313 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3308
  %t.3314 = bitcast i8 addrspace(3)* %t.3313 to float addrspace(3)*
  %t.3317 = load float, float addrspace(3)* %t.3314, align 4
  %t.3339 = mul i64 %out_n1, %t.3328
  %t.3340 = add i64 %out_off, %t.3333
  %t.3342 = add i64 %t.3340, %t.3339
  %t.3343 = shl i64 %t.3342, 2
  %t.3344 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3343
  %t.3345 = bitcast i8 addrspace(1)* %t.3344 to float addrspace(1)*
  store float %t.3317, float addrspace(1)* %t.3345, align 4
  br label %guard.skip.3338

guard.skip.3338:                                  ; preds = %guard.taken.3337, %choose.missed.3257
  %t.3359 = or i64 %t.3303, 20
  %t.3363 = icmp slt i64 %t.3359, %acc.box0.high.slot.0.lcssa
  %t.3368 = and i1 %t.3363, %t.3321
  %t.3372 = or i64 %t.3359, %t.739.pre-phi
  %t.3373 = icmp ult i64 %t.3372, %out_n0
  %t.3379 = and i1 %t.3373, %t.3368
  %t.3380 = and i1 %t.3334, %t.3379
  br i1 %t.3380, label %guard.taken.3381, label %choose.end.3258

guard.taken.3381:                                 ; preds = %guard.skip.3338
  %t.3347 = or i64 %t.3303, %t.713
  %t.3349 = shl nuw nsw i64 %t.3347, 5
  %t.3351 = shl nuw nsw i64 %t.3304, 2
  %t.3350 = or i64 %t.3349, %t.3351
  %t.3352 = or i64 %t.3350, 128
  %t.3357 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3352
  %t.3358 = bitcast i8 addrspace(3)* %t.3357 to float addrspace(3)*
  %t.3361 = load float, float addrspace(3)* %t.3358, align 4
  %t.3383 = mul i64 %out_n1, %t.3372
  %t.3384 = add i64 %out_off, %t.3333
  %t.3386 = add i64 %t.3384, %t.3383
  %t.3387 = shl i64 %t.3386, 2
  %t.3388 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3387
  %t.3389 = bitcast i8 addrspace(1)* %t.3388 to float addrspace(1)*
  store float %t.3361, float addrspace(1)* %t.3389, align 4
  br label %choose.end.3258

choose.end.3258:                                  ; preds = %guard.skip.3338, %guard.taken.3381, %choose.taken.3256
  %t.3418 = and i1 %t.2351, %t.1822
  %t.3425 = and i1 %t.2358, %t.1829
  %t.3427 = and i1 %t.2334, %t.1808
  %t.3428 = and i1 %t.2344, %t.3427
  %t.3429 = and i1 %t.1818, %t.3428
  %t.3430 = and i1 %t.3429, %t.3418
  %t.3431 = and i1 %t.3425, %t.3430
  br i1 %t.3431, label %choose.taken.3433, label %choose.missed.3434

choose.taken.3433:                                ; preds = %choose.end.3258
  %t.3446 = mul i64 %out_n1, %t.2333
  %t.3447 = add i64 %out_off, %t.1807
  %t.3449 = add i64 %t.3447, %t.3446
  %t.3450 = shl i64 %t.3449, 2
  %t.3451 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3450
  %t.3452 = bitcast i8 addrspace(1)* %t.3451 to float addrspace(1)*
  %t.3454 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3455 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.15.slot.0.lcssa, float addrspace(1)* %t.3452, <2 x i64> %t.3454, <2 x i64> %t.3455, <2 x i64> zeroinitializer)
  br label %choose.end.3435

choose.missed.3434:                               ; preds = %choose.end.3258
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3460 = shl nuw nsw i64 %t.713, 5
  %t.3464 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3460
  %t.3465 = bitcast i8 addrspace(3)* %t.3464 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.15.slot.0.lcssa, float addrspace(3)* %t.3465, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3477 = lshr i64 %t.710.pre-phi, 3
  %t.3480 = and i64 %t.3477, 3
  %t.3481 = and i64 %t.710.pre-phi, 7
  %t.3492 = or i64 %t.3480, 24
  %t.3493 = or i64 %t.734, %t.3481
  %t.3496 = icmp slt i64 %t.3492, %acc.box0.high.slot.0.lcssa
  %t.3498 = icmp slt i64 %t.3493, %acc.box1.high.slot.0.lcssa
  %t.3501 = and i1 %t.3496, %t.3498
  %t.3505 = or i64 %t.3492, %t.739.pre-phi
  %t.3506 = icmp ult i64 %t.3505, %out_n0
  %t.3510 = add nuw nsw i64 %t.3493, %t.744.pre-phi
  %t.3511 = icmp ult i64 %t.3510, %out_n1
  %t.3512 = and i1 %t.3506, %t.3501
  %t.3513 = and i1 %t.3511, %t.3512
  br i1 %t.3513, label %guard.taken.3514, label %guard.skip.3515

guard.taken.3514:                                 ; preds = %choose.missed.3434
  %t.3482 = or i64 %t.713, %t.3480
  %t.3483 = shl nuw nsw i64 %t.3482, 5
  %t.3484 = shl nuw nsw i64 %t.3481, 2
  %t.3485 = or i64 %t.3483, %t.3484
  %t.3490 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3485
  %t.3491 = bitcast i8 addrspace(3)* %t.3490 to float addrspace(3)*
  %t.3494 = load float, float addrspace(3)* %t.3491, align 4
  %t.3516 = mul i64 %out_n1, %t.3505
  %t.3517 = add i64 %out_off, %t.3510
  %t.3519 = add i64 %t.3517, %t.3516
  %t.3520 = shl i64 %t.3519, 2
  %t.3521 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3520
  %t.3522 = bitcast i8 addrspace(1)* %t.3521 to float addrspace(1)*
  store float %t.3494, float addrspace(1)* %t.3522, align 4
  br label %guard.skip.3515

guard.skip.3515:                                  ; preds = %guard.taken.3514, %choose.missed.3434
  %t.3536 = or i64 %t.3480, 28
  %t.3540 = icmp slt i64 %t.3536, %acc.box0.high.slot.0.lcssa
  %t.3545 = and i1 %t.3540, %t.3498
  %t.3549 = or i64 %t.3536, %t.739.pre-phi
  %t.3550 = icmp ult i64 %t.3549, %out_n0
  %t.3556 = and i1 %t.3550, %t.3545
  %t.3557 = and i1 %t.3511, %t.3556
  br i1 %t.3557, label %guard.taken.3558, label %choose.end.3435

guard.taken.3558:                                 ; preds = %guard.skip.3515
  %t.3524 = or i64 %t.3480, %t.713
  %t.3526 = shl nuw nsw i64 %t.3524, 5
  %t.3528 = shl nuw nsw i64 %t.3481, 2
  %t.3527 = or i64 %t.3526, %t.3528
  %t.3529 = or i64 %t.3527, 128
  %t.3534 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3529
  %t.3535 = bitcast i8 addrspace(3)* %t.3534 to float addrspace(3)*
  %t.3538 = load float, float addrspace(3)* %t.3535, align 4
  %t.3560 = mul i64 %out_n1, %t.3549
  %t.3561 = add i64 %out_off, %t.3510
  %t.3563 = add i64 %t.3561, %t.3560
  %t.3564 = shl i64 %t.3563, 2
  %t.3565 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3564
  %t.3566 = bitcast i8 addrspace(1)* %t.3565 to float addrspace(1)*
  store float %t.3538, float addrspace(1)* %t.3566, align 4
  br label %choose.end.3435

choose.end.3435:                                  ; preds = %guard.skip.3515, %guard.taken.3558, %choose.taken.3433
  %t.3572 = or i64 %t.739.pre-phi, 32
  %t.3573 = icmp ult i64 %t.3572, %out_n0
  %t.3582 = or i64 %t.739.pre-phi, 39
  %t.3583 = icmp ult i64 %t.3582, %out_n0
  %t.3590 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 32
  %t.3595 = and i1 %t.3590, %t.760
  %t.3597 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 39
  %t.3602 = and i1 %t.3597, %t.767
  %t.3604 = and i1 %t.3573, %t.746
  %t.3605 = and i1 %t.3583, %t.3604
  %t.3606 = and i1 %t.756, %t.3605
  %t.3607 = and i1 %t.3606, %t.3595
  %t.3608 = and i1 %t.3602, %t.3607
  br i1 %t.3608, label %choose.taken.3610, label %choose.missed.3611

choose.taken.3610:                                ; preds = %choose.end.3435
  %t.3623 = mul i64 %out_n1, %t.3572
  %t.3624 = add i64 %out_off, %t.745
  %t.3626 = add i64 %t.3624, %t.3623
  %t.3627 = shl i64 %t.3626, 2
  %t.3628 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3627
  %t.3629 = bitcast i8 addrspace(1)* %t.3628 to float addrspace(1)*
  %t.3631 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3632 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.16.slot.0.lcssa, float addrspace(1)* %t.3629, <2 x i64> %t.3631, <2 x i64> %t.3632, <2 x i64> zeroinitializer)
  br label %choose.end.3612

choose.missed.3611:                               ; preds = %choose.end.3435
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3637 = shl nuw nsw i64 %t.713, 5
  %t.3641 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3637
  %t.3642 = bitcast i8 addrspace(3)* %t.3641 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.16.slot.0.lcssa, float addrspace(3)* %t.3642, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3654 = lshr i64 %t.710.pre-phi, 3
  %t.3657 = and i64 %t.3654, 3
  %t.3658 = and i64 %t.710.pre-phi, 7
  %t.3669 = or i64 %t.3657, 32
  %t.3670 = or i64 %t.713, %t.3658
  %t.3673 = icmp slt i64 %t.3669, %acc.box0.high.slot.0.lcssa
  %t.3675 = icmp slt i64 %t.3670, %acc.box1.high.slot.0.lcssa
  %t.3678 = and i1 %t.3673, %t.3675
  %t.3682 = or i64 %t.3669, %t.739.pre-phi
  %t.3683 = icmp ult i64 %t.3682, %out_n0
  %t.3687 = add nuw nsw i64 %t.3670, %t.744.pre-phi
  %t.3688 = icmp ult i64 %t.3687, %out_n1
  %t.3689 = and i1 %t.3683, %t.3678
  %t.3690 = and i1 %t.3688, %t.3689
  br i1 %t.3690, label %guard.taken.3691, label %guard.skip.3692

guard.taken.3691:                                 ; preds = %choose.missed.3611
  %t.3659 = or i64 %t.713, %t.3657
  %t.3660 = shl nuw nsw i64 %t.3659, 5
  %t.3661 = shl nuw nsw i64 %t.3658, 2
  %t.3662 = or i64 %t.3660, %t.3661
  %t.3667 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3662
  %t.3668 = bitcast i8 addrspace(3)* %t.3667 to float addrspace(3)*
  %t.3671 = load float, float addrspace(3)* %t.3668, align 4
  %t.3693 = mul i64 %out_n1, %t.3682
  %t.3694 = add i64 %out_off, %t.3687
  %t.3696 = add i64 %t.3694, %t.3693
  %t.3697 = shl i64 %t.3696, 2
  %t.3698 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3697
  %t.3699 = bitcast i8 addrspace(1)* %t.3698 to float addrspace(1)*
  store float %t.3671, float addrspace(1)* %t.3699, align 4
  br label %guard.skip.3692

guard.skip.3692:                                  ; preds = %guard.taken.3691, %choose.missed.3611
  %t.3713 = or i64 %t.3657, 36
  %t.3717 = icmp slt i64 %t.3713, %acc.box0.high.slot.0.lcssa
  %t.3722 = and i1 %t.3717, %t.3675
  %t.3726 = or i64 %t.3713, %t.739.pre-phi
  %t.3727 = icmp ult i64 %t.3726, %out_n0
  %t.3733 = and i1 %t.3727, %t.3722
  %t.3734 = and i1 %t.3688, %t.3733
  br i1 %t.3734, label %guard.taken.3735, label %choose.end.3612

guard.taken.3735:                                 ; preds = %guard.skip.3692
  %t.3701 = or i64 %t.3657, %t.713
  %t.3703 = shl nuw nsw i64 %t.3701, 5
  %t.3705 = shl nuw nsw i64 %t.3658, 2
  %t.3704 = or i64 %t.3703, %t.3705
  %t.3706 = or i64 %t.3704, 128
  %t.3711 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3706
  %t.3712 = bitcast i8 addrspace(3)* %t.3711 to float addrspace(3)*
  %t.3715 = load float, float addrspace(3)* %t.3712, align 4
  %t.3737 = mul i64 %out_n1, %t.3726
  %t.3738 = add i64 %out_off, %t.3687
  %t.3740 = add i64 %t.3738, %t.3737
  %t.3741 = shl i64 %t.3740, 2
  %t.3742 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3741
  %t.3743 = bitcast i8 addrspace(1)* %t.3742 to float addrspace(1)*
  store float %t.3715, float addrspace(1)* %t.3743, align 4
  br label %choose.end.3612

choose.end.3612:                                  ; preds = %guard.skip.3692, %guard.taken.3735, %choose.taken.3610
  %t.3749 = or i64 %t.739.pre-phi, 40
  %t.3750 = icmp ult i64 %t.3749, %out_n0
  %t.3759 = or i64 %t.739.pre-phi, 47
  %t.3760 = icmp ult i64 %t.3759, %out_n0
  %t.3767 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 40
  %t.3772 = and i1 %t.3767, %t.760
  %t.3774 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 47
  %t.3779 = and i1 %t.3774, %t.767
  %t.3781 = and i1 %t.3750, %t.746
  %t.3782 = and i1 %t.3760, %t.3781
  %t.3783 = and i1 %t.756, %t.3782
  %t.3784 = and i1 %t.3783, %t.3772
  %t.3785 = and i1 %t.3779, %t.3784
  br i1 %t.3785, label %choose.taken.3787, label %choose.missed.3788

choose.taken.3787:                                ; preds = %choose.end.3612
  %t.3800 = mul i64 %out_n1, %t.3749
  %t.3801 = add i64 %out_off, %t.745
  %t.3803 = add i64 %t.3801, %t.3800
  %t.3804 = shl i64 %t.3803, 2
  %t.3805 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3804
  %t.3806 = bitcast i8 addrspace(1)* %t.3805 to float addrspace(1)*
  %t.3808 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3809 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.17.slot.0.lcssa, float addrspace(1)* %t.3806, <2 x i64> %t.3808, <2 x i64> %t.3809, <2 x i64> zeroinitializer)
  br label %choose.end.3789

choose.missed.3788:                               ; preds = %choose.end.3612
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3814 = shl nuw nsw i64 %t.713, 5
  %t.3818 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3814
  %t.3819 = bitcast i8 addrspace(3)* %t.3818 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.17.slot.0.lcssa, float addrspace(3)* %t.3819, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3831 = lshr i64 %t.710.pre-phi, 3
  %t.3834 = and i64 %t.3831, 3
  %t.3835 = and i64 %t.710.pre-phi, 7
  %t.3846 = or i64 %t.3834, 40
  %t.3847 = or i64 %t.713, %t.3835
  %t.3850 = icmp slt i64 %t.3846, %acc.box0.high.slot.0.lcssa
  %t.3852 = icmp slt i64 %t.3847, %acc.box1.high.slot.0.lcssa
  %t.3855 = and i1 %t.3850, %t.3852
  %t.3859 = or i64 %t.3846, %t.739.pre-phi
  %t.3860 = icmp ult i64 %t.3859, %out_n0
  %t.3864 = add nuw nsw i64 %t.3847, %t.744.pre-phi
  %t.3865 = icmp ult i64 %t.3864, %out_n1
  %t.3866 = and i1 %t.3860, %t.3855
  %t.3867 = and i1 %t.3865, %t.3866
  br i1 %t.3867, label %guard.taken.3868, label %guard.skip.3869

guard.taken.3868:                                 ; preds = %choose.missed.3788
  %t.3836 = or i64 %t.713, %t.3834
  %t.3837 = shl nuw nsw i64 %t.3836, 5
  %t.3838 = shl nuw nsw i64 %t.3835, 2
  %t.3839 = or i64 %t.3837, %t.3838
  %t.3844 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3839
  %t.3845 = bitcast i8 addrspace(3)* %t.3844 to float addrspace(3)*
  %t.3848 = load float, float addrspace(3)* %t.3845, align 4
  %t.3870 = mul i64 %out_n1, %t.3859
  %t.3871 = add i64 %out_off, %t.3864
  %t.3873 = add i64 %t.3871, %t.3870
  %t.3874 = shl i64 %t.3873, 2
  %t.3875 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3874
  %t.3876 = bitcast i8 addrspace(1)* %t.3875 to float addrspace(1)*
  store float %t.3848, float addrspace(1)* %t.3876, align 4
  br label %guard.skip.3869

guard.skip.3869:                                  ; preds = %guard.taken.3868, %choose.missed.3788
  %t.3890 = or i64 %t.3834, 44
  %t.3894 = icmp slt i64 %t.3890, %acc.box0.high.slot.0.lcssa
  %t.3899 = and i1 %t.3894, %t.3852
  %t.3903 = or i64 %t.3890, %t.739.pre-phi
  %t.3904 = icmp ult i64 %t.3903, %out_n0
  %t.3910 = and i1 %t.3904, %t.3899
  %t.3911 = and i1 %t.3865, %t.3910
  br i1 %t.3911, label %guard.taken.3912, label %choose.end.3789

guard.taken.3912:                                 ; preds = %guard.skip.3869
  %t.3878 = or i64 %t.3834, %t.713
  %t.3880 = shl nuw nsw i64 %t.3878, 5
  %t.3882 = shl nuw nsw i64 %t.3835, 2
  %t.3881 = or i64 %t.3880, %t.3882
  %t.3883 = or i64 %t.3881, 128
  %t.3888 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3883
  %t.3889 = bitcast i8 addrspace(3)* %t.3888 to float addrspace(3)*
  %t.3892 = load float, float addrspace(3)* %t.3889, align 4
  %t.3914 = mul i64 %out_n1, %t.3903
  %t.3915 = add i64 %out_off, %t.3864
  %t.3917 = add i64 %t.3915, %t.3914
  %t.3918 = shl i64 %t.3917, 2
  %t.3919 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3918
  %t.3920 = bitcast i8 addrspace(1)* %t.3919 to float addrspace(1)*
  store float %t.3892, float addrspace(1)* %t.3920, align 4
  br label %choose.end.3789

choose.end.3789:                                  ; preds = %guard.skip.3869, %guard.taken.3912, %choose.taken.3787
  %t.3949 = and i1 %t.3590, %t.1114
  %t.3956 = and i1 %t.3597, %t.1121
  %t.3958 = and i1 %t.3573, %t.1100
  %t.3959 = and i1 %t.3583, %t.3958
  %t.3960 = and i1 %t.1110, %t.3959
  %t.3961 = and i1 %t.3960, %t.3949
  %t.3962 = and i1 %t.3956, %t.3961
  br i1 %t.3962, label %choose.taken.3964, label %choose.missed.3965

choose.taken.3964:                                ; preds = %choose.end.3789
  %t.3977 = mul i64 %out_n1, %t.3572
  %t.3978 = add i64 %out_off, %t.1099
  %t.3980 = add i64 %t.3978, %t.3977
  %t.3981 = shl i64 %t.3980, 2
  %t.3982 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3981
  %t.3983 = bitcast i8 addrspace(1)* %t.3982 to float addrspace(1)*
  %t.3985 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3986 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.18.slot.0.lcssa, float addrspace(1)* %t.3983, <2 x i64> %t.3985, <2 x i64> %t.3986, <2 x i64> zeroinitializer)
  br label %choose.end.3966

choose.missed.3965:                               ; preds = %choose.end.3789
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3991 = shl nuw nsw i64 %t.713, 5
  %t.3995 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.3991
  %t.3996 = bitcast i8 addrspace(3)* %t.3995 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.18.slot.0.lcssa, float addrspace(3)* %t.3996, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4008 = lshr i64 %t.710.pre-phi, 3
  %t.4011 = and i64 %t.4008, 3
  %t.4012 = and i64 %t.710.pre-phi, 7
  %t.4023 = or i64 %t.4011, 32
  %t.4024 = or i64 %t.732, %t.4012
  %t.4027 = icmp slt i64 %t.4023, %acc.box0.high.slot.0.lcssa
  %t.4029 = icmp slt i64 %t.4024, %acc.box1.high.slot.0.lcssa
  %t.4032 = and i1 %t.4027, %t.4029
  %t.4036 = or i64 %t.4023, %t.739.pre-phi
  %t.4037 = icmp ult i64 %t.4036, %out_n0
  %t.4041 = add nuw nsw i64 %t.4024, %t.744.pre-phi
  %t.4042 = icmp ult i64 %t.4041, %out_n1
  %t.4043 = and i1 %t.4037, %t.4032
  %t.4044 = and i1 %t.4042, %t.4043
  br i1 %t.4044, label %guard.taken.4045, label %guard.skip.4046

guard.taken.4045:                                 ; preds = %choose.missed.3965
  %t.4013 = or i64 %t.713, %t.4011
  %t.4014 = shl nuw nsw i64 %t.4013, 5
  %t.4015 = shl nuw nsw i64 %t.4012, 2
  %t.4016 = or i64 %t.4014, %t.4015
  %t.4021 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4016
  %t.4022 = bitcast i8 addrspace(3)* %t.4021 to float addrspace(3)*
  %t.4025 = load float, float addrspace(3)* %t.4022, align 4
  %t.4047 = mul i64 %out_n1, %t.4036
  %t.4048 = add i64 %out_off, %t.4041
  %t.4050 = add i64 %t.4048, %t.4047
  %t.4051 = shl i64 %t.4050, 2
  %t.4052 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4051
  %t.4053 = bitcast i8 addrspace(1)* %t.4052 to float addrspace(1)*
  store float %t.4025, float addrspace(1)* %t.4053, align 4
  br label %guard.skip.4046

guard.skip.4046:                                  ; preds = %guard.taken.4045, %choose.missed.3965
  %t.4067 = or i64 %t.4011, 36
  %t.4071 = icmp slt i64 %t.4067, %acc.box0.high.slot.0.lcssa
  %t.4076 = and i1 %t.4071, %t.4029
  %t.4080 = or i64 %t.4067, %t.739.pre-phi
  %t.4081 = icmp ult i64 %t.4080, %out_n0
  %t.4087 = and i1 %t.4081, %t.4076
  %t.4088 = and i1 %t.4042, %t.4087
  br i1 %t.4088, label %guard.taken.4089, label %choose.end.3966

guard.taken.4089:                                 ; preds = %guard.skip.4046
  %t.4055 = or i64 %t.4011, %t.713
  %t.4057 = shl nuw nsw i64 %t.4055, 5
  %t.4059 = shl nuw nsw i64 %t.4012, 2
  %t.4058 = or i64 %t.4057, %t.4059
  %t.4060 = or i64 %t.4058, 128
  %t.4065 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4060
  %t.4066 = bitcast i8 addrspace(3)* %t.4065 to float addrspace(3)*
  %t.4069 = load float, float addrspace(3)* %t.4066, align 4
  %t.4091 = mul i64 %out_n1, %t.4080
  %t.4092 = add i64 %out_off, %t.4041
  %t.4094 = add i64 %t.4092, %t.4091
  %t.4095 = shl i64 %t.4094, 2
  %t.4096 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4095
  %t.4097 = bitcast i8 addrspace(1)* %t.4096 to float addrspace(1)*
  store float %t.4069, float addrspace(1)* %t.4097, align 4
  br label %choose.end.3966

choose.end.3966:                                  ; preds = %guard.skip.4046, %guard.taken.4089, %choose.taken.3964
  %t.4126 = and i1 %t.3767, %t.1114
  %t.4133 = and i1 %t.3774, %t.1121
  %t.4135 = and i1 %t.3750, %t.1100
  %t.4136 = and i1 %t.3760, %t.4135
  %t.4137 = and i1 %t.1110, %t.4136
  %t.4138 = and i1 %t.4137, %t.4126
  %t.4139 = and i1 %t.4133, %t.4138
  br i1 %t.4139, label %choose.taken.4141, label %choose.missed.4142

choose.taken.4141:                                ; preds = %choose.end.3966
  %t.4154 = mul i64 %out_n1, %t.3749
  %t.4155 = add i64 %out_off, %t.1099
  %t.4157 = add i64 %t.4155, %t.4154
  %t.4158 = shl i64 %t.4157, 2
  %t.4159 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4158
  %t.4160 = bitcast i8 addrspace(1)* %t.4159 to float addrspace(1)*
  %t.4162 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.4163 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.19.slot.0.lcssa, float addrspace(1)* %t.4160, <2 x i64> %t.4162, <2 x i64> %t.4163, <2 x i64> zeroinitializer)
  br label %choose.end.4143

choose.missed.4142:                               ; preds = %choose.end.3966
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4168 = shl nuw nsw i64 %t.713, 5
  %t.4172 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4168
  %t.4173 = bitcast i8 addrspace(3)* %t.4172 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.19.slot.0.lcssa, float addrspace(3)* %t.4173, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4185 = lshr i64 %t.710.pre-phi, 3
  %t.4188 = and i64 %t.4185, 3
  %t.4189 = and i64 %t.710.pre-phi, 7
  %t.4200 = or i64 %t.4188, 40
  %t.4201 = or i64 %t.732, %t.4189
  %t.4204 = icmp slt i64 %t.4200, %acc.box0.high.slot.0.lcssa
  %t.4206 = icmp slt i64 %t.4201, %acc.box1.high.slot.0.lcssa
  %t.4209 = and i1 %t.4204, %t.4206
  %t.4213 = or i64 %t.4200, %t.739.pre-phi
  %t.4214 = icmp ult i64 %t.4213, %out_n0
  %t.4218 = add nuw nsw i64 %t.4201, %t.744.pre-phi
  %t.4219 = icmp ult i64 %t.4218, %out_n1
  %t.4220 = and i1 %t.4214, %t.4209
  %t.4221 = and i1 %t.4219, %t.4220
  br i1 %t.4221, label %guard.taken.4222, label %guard.skip.4223

guard.taken.4222:                                 ; preds = %choose.missed.4142
  %t.4190 = or i64 %t.713, %t.4188
  %t.4191 = shl nuw nsw i64 %t.4190, 5
  %t.4192 = shl nuw nsw i64 %t.4189, 2
  %t.4193 = or i64 %t.4191, %t.4192
  %t.4198 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4193
  %t.4199 = bitcast i8 addrspace(3)* %t.4198 to float addrspace(3)*
  %t.4202 = load float, float addrspace(3)* %t.4199, align 4
  %t.4224 = mul i64 %out_n1, %t.4213
  %t.4225 = add i64 %out_off, %t.4218
  %t.4227 = add i64 %t.4225, %t.4224
  %t.4228 = shl i64 %t.4227, 2
  %t.4229 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4228
  %t.4230 = bitcast i8 addrspace(1)* %t.4229 to float addrspace(1)*
  store float %t.4202, float addrspace(1)* %t.4230, align 4
  br label %guard.skip.4223

guard.skip.4223:                                  ; preds = %guard.taken.4222, %choose.missed.4142
  %t.4244 = or i64 %t.4188, 44
  %t.4248 = icmp slt i64 %t.4244, %acc.box0.high.slot.0.lcssa
  %t.4253 = and i1 %t.4248, %t.4206
  %t.4257 = or i64 %t.4244, %t.739.pre-phi
  %t.4258 = icmp ult i64 %t.4257, %out_n0
  %t.4264 = and i1 %t.4258, %t.4253
  %t.4265 = and i1 %t.4219, %t.4264
  br i1 %t.4265, label %guard.taken.4266, label %choose.end.4143

guard.taken.4266:                                 ; preds = %guard.skip.4223
  %t.4232 = or i64 %t.4188, %t.713
  %t.4234 = shl nuw nsw i64 %t.4232, 5
  %t.4236 = shl nuw nsw i64 %t.4189, 2
  %t.4235 = or i64 %t.4234, %t.4236
  %t.4237 = or i64 %t.4235, 128
  %t.4242 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4237
  %t.4243 = bitcast i8 addrspace(3)* %t.4242 to float addrspace(3)*
  %t.4246 = load float, float addrspace(3)* %t.4243, align 4
  %t.4268 = mul i64 %out_n1, %t.4257
  %t.4269 = add i64 %out_off, %t.4218
  %t.4271 = add i64 %t.4269, %t.4268
  %t.4272 = shl i64 %t.4271, 2
  %t.4273 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4272
  %t.4274 = bitcast i8 addrspace(1)* %t.4273 to float addrspace(1)*
  store float %t.4246, float addrspace(1)* %t.4274, align 4
  br label %choose.end.4143

choose.end.4143:                                  ; preds = %guard.skip.4223, %guard.taken.4266, %choose.taken.4141
  %t.4303 = and i1 %t.3590, %t.1468
  %t.4310 = and i1 %t.3597, %t.1475
  %t.4312 = and i1 %t.3573, %t.1454
  %t.4313 = and i1 %t.3583, %t.4312
  %t.4314 = and i1 %t.1464, %t.4313
  %t.4315 = and i1 %t.4314, %t.4303
  %t.4316 = and i1 %t.4310, %t.4315
  br i1 %t.4316, label %choose.taken.4318, label %choose.missed.4319

choose.taken.4318:                                ; preds = %choose.end.4143
  %t.4331 = mul i64 %out_n1, %t.3572
  %t.4332 = add i64 %out_off, %t.1453
  %t.4334 = add i64 %t.4332, %t.4331
  %t.4335 = shl i64 %t.4334, 2
  %t.4336 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4335
  %t.4337 = bitcast i8 addrspace(1)* %t.4336 to float addrspace(1)*
  %t.4339 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.4340 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.20.slot.0.lcssa, float addrspace(1)* %t.4337, <2 x i64> %t.4339, <2 x i64> %t.4340, <2 x i64> zeroinitializer)
  br label %choose.end.4320

choose.missed.4319:                               ; preds = %choose.end.4143
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4345 = shl nuw nsw i64 %t.713, 5
  %t.4349 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4345
  %t.4350 = bitcast i8 addrspace(3)* %t.4349 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.20.slot.0.lcssa, float addrspace(3)* %t.4350, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4362 = lshr i64 %t.710.pre-phi, 3
  %t.4365 = and i64 %t.4362, 3
  %t.4366 = and i64 %t.710.pre-phi, 7
  %t.4377 = or i64 %t.4365, 32
  %t.4378 = or i64 %t.733, %t.4366
  %t.4381 = icmp slt i64 %t.4377, %acc.box0.high.slot.0.lcssa
  %t.4383 = icmp slt i64 %t.4378, %acc.box1.high.slot.0.lcssa
  %t.4386 = and i1 %t.4381, %t.4383
  %t.4390 = or i64 %t.4377, %t.739.pre-phi
  %t.4391 = icmp ult i64 %t.4390, %out_n0
  %t.4395 = add nuw nsw i64 %t.4378, %t.744.pre-phi
  %t.4396 = icmp ult i64 %t.4395, %out_n1
  %t.4397 = and i1 %t.4391, %t.4386
  %t.4398 = and i1 %t.4396, %t.4397
  br i1 %t.4398, label %guard.taken.4399, label %guard.skip.4400

guard.taken.4399:                                 ; preds = %choose.missed.4319
  %t.4367 = or i64 %t.713, %t.4365
  %t.4368 = shl nuw nsw i64 %t.4367, 5
  %t.4369 = shl nuw nsw i64 %t.4366, 2
  %t.4370 = or i64 %t.4368, %t.4369
  %t.4375 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4370
  %t.4376 = bitcast i8 addrspace(3)* %t.4375 to float addrspace(3)*
  %t.4379 = load float, float addrspace(3)* %t.4376, align 4
  %t.4401 = mul i64 %out_n1, %t.4390
  %t.4402 = add i64 %out_off, %t.4395
  %t.4404 = add i64 %t.4402, %t.4401
  %t.4405 = shl i64 %t.4404, 2
  %t.4406 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4405
  %t.4407 = bitcast i8 addrspace(1)* %t.4406 to float addrspace(1)*
  store float %t.4379, float addrspace(1)* %t.4407, align 4
  br label %guard.skip.4400

guard.skip.4400:                                  ; preds = %guard.taken.4399, %choose.missed.4319
  %t.4421 = or i64 %t.4365, 36
  %t.4425 = icmp slt i64 %t.4421, %acc.box0.high.slot.0.lcssa
  %t.4430 = and i1 %t.4425, %t.4383
  %t.4434 = or i64 %t.4421, %t.739.pre-phi
  %t.4435 = icmp ult i64 %t.4434, %out_n0
  %t.4441 = and i1 %t.4435, %t.4430
  %t.4442 = and i1 %t.4396, %t.4441
  br i1 %t.4442, label %guard.taken.4443, label %choose.end.4320

guard.taken.4443:                                 ; preds = %guard.skip.4400
  %t.4409 = or i64 %t.4365, %t.713
  %t.4411 = shl nuw nsw i64 %t.4409, 5
  %t.4413 = shl nuw nsw i64 %t.4366, 2
  %t.4412 = or i64 %t.4411, %t.4413
  %t.4414 = or i64 %t.4412, 128
  %t.4419 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4414
  %t.4420 = bitcast i8 addrspace(3)* %t.4419 to float addrspace(3)*
  %t.4423 = load float, float addrspace(3)* %t.4420, align 4
  %t.4445 = mul i64 %out_n1, %t.4434
  %t.4446 = add i64 %out_off, %t.4395
  %t.4448 = add i64 %t.4446, %t.4445
  %t.4449 = shl i64 %t.4448, 2
  %t.4450 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4449
  %t.4451 = bitcast i8 addrspace(1)* %t.4450 to float addrspace(1)*
  store float %t.4423, float addrspace(1)* %t.4451, align 4
  br label %choose.end.4320

choose.end.4320:                                  ; preds = %guard.skip.4400, %guard.taken.4443, %choose.taken.4318
  %t.4480 = and i1 %t.3767, %t.1468
  %t.4487 = and i1 %t.3774, %t.1475
  %t.4489 = and i1 %t.3750, %t.1454
  %t.4490 = and i1 %t.3760, %t.4489
  %t.4491 = and i1 %t.1464, %t.4490
  %t.4492 = and i1 %t.4491, %t.4480
  %t.4493 = and i1 %t.4487, %t.4492
  br i1 %t.4493, label %choose.taken.4495, label %choose.missed.4496

choose.taken.4495:                                ; preds = %choose.end.4320
  %t.4508 = mul i64 %out_n1, %t.3749
  %t.4509 = add i64 %out_off, %t.1453
  %t.4511 = add i64 %t.4509, %t.4508
  %t.4512 = shl i64 %t.4511, 2
  %t.4513 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4512
  %t.4514 = bitcast i8 addrspace(1)* %t.4513 to float addrspace(1)*
  %t.4516 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.4517 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.21.slot.0.lcssa, float addrspace(1)* %t.4514, <2 x i64> %t.4516, <2 x i64> %t.4517, <2 x i64> zeroinitializer)
  br label %choose.end.4497

choose.missed.4496:                               ; preds = %choose.end.4320
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4522 = shl nuw nsw i64 %t.713, 5
  %t.4526 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4522
  %t.4527 = bitcast i8 addrspace(3)* %t.4526 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.21.slot.0.lcssa, float addrspace(3)* %t.4527, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4539 = lshr i64 %t.710.pre-phi, 3
  %t.4542 = and i64 %t.4539, 3
  %t.4543 = and i64 %t.710.pre-phi, 7
  %t.4554 = or i64 %t.4542, 40
  %t.4555 = or i64 %t.733, %t.4543
  %t.4558 = icmp slt i64 %t.4554, %acc.box0.high.slot.0.lcssa
  %t.4560 = icmp slt i64 %t.4555, %acc.box1.high.slot.0.lcssa
  %t.4563 = and i1 %t.4558, %t.4560
  %t.4567 = or i64 %t.4554, %t.739.pre-phi
  %t.4568 = icmp ult i64 %t.4567, %out_n0
  %t.4572 = add nuw nsw i64 %t.4555, %t.744.pre-phi
  %t.4573 = icmp ult i64 %t.4572, %out_n1
  %t.4574 = and i1 %t.4568, %t.4563
  %t.4575 = and i1 %t.4573, %t.4574
  br i1 %t.4575, label %guard.taken.4576, label %guard.skip.4577

guard.taken.4576:                                 ; preds = %choose.missed.4496
  %t.4544 = or i64 %t.713, %t.4542
  %t.4545 = shl nuw nsw i64 %t.4544, 5
  %t.4546 = shl nuw nsw i64 %t.4543, 2
  %t.4547 = or i64 %t.4545, %t.4546
  %t.4552 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4547
  %t.4553 = bitcast i8 addrspace(3)* %t.4552 to float addrspace(3)*
  %t.4556 = load float, float addrspace(3)* %t.4553, align 4
  %t.4578 = mul i64 %out_n1, %t.4567
  %t.4579 = add i64 %out_off, %t.4572
  %t.4581 = add i64 %t.4579, %t.4578
  %t.4582 = shl i64 %t.4581, 2
  %t.4583 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4582
  %t.4584 = bitcast i8 addrspace(1)* %t.4583 to float addrspace(1)*
  store float %t.4556, float addrspace(1)* %t.4584, align 4
  br label %guard.skip.4577

guard.skip.4577:                                  ; preds = %guard.taken.4576, %choose.missed.4496
  %t.4598 = or i64 %t.4542, 44
  %t.4602 = icmp slt i64 %t.4598, %acc.box0.high.slot.0.lcssa
  %t.4607 = and i1 %t.4602, %t.4560
  %t.4611 = or i64 %t.4598, %t.739.pre-phi
  %t.4612 = icmp ult i64 %t.4611, %out_n0
  %t.4618 = and i1 %t.4612, %t.4607
  %t.4619 = and i1 %t.4573, %t.4618
  br i1 %t.4619, label %guard.taken.4620, label %choose.end.4497

guard.taken.4620:                                 ; preds = %guard.skip.4577
  %t.4586 = or i64 %t.4542, %t.713
  %t.4588 = shl nuw nsw i64 %t.4586, 5
  %t.4590 = shl nuw nsw i64 %t.4543, 2
  %t.4589 = or i64 %t.4588, %t.4590
  %t.4591 = or i64 %t.4589, 128
  %t.4596 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4591
  %t.4597 = bitcast i8 addrspace(3)* %t.4596 to float addrspace(3)*
  %t.4600 = load float, float addrspace(3)* %t.4597, align 4
  %t.4622 = mul i64 %out_n1, %t.4611
  %t.4623 = add i64 %out_off, %t.4572
  %t.4625 = add i64 %t.4623, %t.4622
  %t.4626 = shl i64 %t.4625, 2
  %t.4627 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4626
  %t.4628 = bitcast i8 addrspace(1)* %t.4627 to float addrspace(1)*
  store float %t.4600, float addrspace(1)* %t.4628, align 4
  br label %choose.end.4497

choose.end.4497:                                  ; preds = %guard.skip.4577, %guard.taken.4620, %choose.taken.4495
  %t.4657 = and i1 %t.3590, %t.1822
  %t.4664 = and i1 %t.3597, %t.1829
  %t.4666 = and i1 %t.3573, %t.1808
  %t.4667 = and i1 %t.3583, %t.4666
  %t.4668 = and i1 %t.1818, %t.4667
  %t.4669 = and i1 %t.4668, %t.4657
  %t.4670 = and i1 %t.4664, %t.4669
  br i1 %t.4670, label %choose.taken.4672, label %choose.missed.4673

choose.taken.4672:                                ; preds = %choose.end.4497
  %t.4685 = mul i64 %out_n1, %t.3572
  %t.4686 = add i64 %out_off, %t.1807
  %t.4688 = add i64 %t.4686, %t.4685
  %t.4689 = shl i64 %t.4688, 2
  %t.4690 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4689
  %t.4691 = bitcast i8 addrspace(1)* %t.4690 to float addrspace(1)*
  %t.4693 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.4694 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.22.slot.0.lcssa, float addrspace(1)* %t.4691, <2 x i64> %t.4693, <2 x i64> %t.4694, <2 x i64> zeroinitializer)
  br label %choose.end.4674

choose.missed.4673:                               ; preds = %choose.end.4497
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4699 = shl nuw nsw i64 %t.713, 5
  %t.4703 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4699
  %t.4704 = bitcast i8 addrspace(3)* %t.4703 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.22.slot.0.lcssa, float addrspace(3)* %t.4704, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4716 = lshr i64 %t.710.pre-phi, 3
  %t.4719 = and i64 %t.4716, 3
  %t.4720 = and i64 %t.710.pre-phi, 7
  %t.4731 = or i64 %t.4719, 32
  %t.4732 = or i64 %t.734, %t.4720
  %t.4735 = icmp slt i64 %t.4731, %acc.box0.high.slot.0.lcssa
  %t.4737 = icmp slt i64 %t.4732, %acc.box1.high.slot.0.lcssa
  %t.4740 = and i1 %t.4735, %t.4737
  %t.4744 = or i64 %t.4731, %t.739.pre-phi
  %t.4745 = icmp ult i64 %t.4744, %out_n0
  %t.4749 = add nuw nsw i64 %t.4732, %t.744.pre-phi
  %t.4750 = icmp ult i64 %t.4749, %out_n1
  %t.4751 = and i1 %t.4745, %t.4740
  %t.4752 = and i1 %t.4750, %t.4751
  br i1 %t.4752, label %guard.taken.4753, label %guard.skip.4754

guard.taken.4753:                                 ; preds = %choose.missed.4673
  %t.4721 = or i64 %t.713, %t.4719
  %t.4722 = shl nuw nsw i64 %t.4721, 5
  %t.4723 = shl nuw nsw i64 %t.4720, 2
  %t.4724 = or i64 %t.4722, %t.4723
  %t.4729 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4724
  %t.4730 = bitcast i8 addrspace(3)* %t.4729 to float addrspace(3)*
  %t.4733 = load float, float addrspace(3)* %t.4730, align 4
  %t.4755 = mul i64 %out_n1, %t.4744
  %t.4756 = add i64 %out_off, %t.4749
  %t.4758 = add i64 %t.4756, %t.4755
  %t.4759 = shl i64 %t.4758, 2
  %t.4760 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4759
  %t.4761 = bitcast i8 addrspace(1)* %t.4760 to float addrspace(1)*
  store float %t.4733, float addrspace(1)* %t.4761, align 4
  br label %guard.skip.4754

guard.skip.4754:                                  ; preds = %guard.taken.4753, %choose.missed.4673
  %t.4775 = or i64 %t.4719, 36
  %t.4779 = icmp slt i64 %t.4775, %acc.box0.high.slot.0.lcssa
  %t.4784 = and i1 %t.4779, %t.4737
  %t.4788 = or i64 %t.4775, %t.739.pre-phi
  %t.4789 = icmp ult i64 %t.4788, %out_n0
  %t.4795 = and i1 %t.4789, %t.4784
  %t.4796 = and i1 %t.4750, %t.4795
  br i1 %t.4796, label %guard.taken.4797, label %choose.end.4674

guard.taken.4797:                                 ; preds = %guard.skip.4754
  %t.4763 = or i64 %t.4719, %t.713
  %t.4765 = shl nuw nsw i64 %t.4763, 5
  %t.4767 = shl nuw nsw i64 %t.4720, 2
  %t.4766 = or i64 %t.4765, %t.4767
  %t.4768 = or i64 %t.4766, 128
  %t.4773 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4768
  %t.4774 = bitcast i8 addrspace(3)* %t.4773 to float addrspace(3)*
  %t.4777 = load float, float addrspace(3)* %t.4774, align 4
  %t.4799 = mul i64 %out_n1, %t.4788
  %t.4800 = add i64 %out_off, %t.4749
  %t.4802 = add i64 %t.4800, %t.4799
  %t.4803 = shl i64 %t.4802, 2
  %t.4804 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4803
  %t.4805 = bitcast i8 addrspace(1)* %t.4804 to float addrspace(1)*
  store float %t.4777, float addrspace(1)* %t.4805, align 4
  br label %choose.end.4674

choose.end.4674:                                  ; preds = %guard.skip.4754, %guard.taken.4797, %choose.taken.4672
  %t.4834 = and i1 %t.3767, %t.1822
  %t.4841 = and i1 %t.3774, %t.1829
  %t.4843 = and i1 %t.3750, %t.1808
  %t.4844 = and i1 %t.3760, %t.4843
  %t.4845 = and i1 %t.1818, %t.4844
  %t.4846 = and i1 %t.4845, %t.4834
  %t.4847 = and i1 %t.4841, %t.4846
  br i1 %t.4847, label %choose.taken.4849, label %choose.missed.4850

choose.taken.4849:                                ; preds = %choose.end.4674
  %t.4862 = mul i64 %out_n1, %t.3749
  %t.4863 = add i64 %out_off, %t.1807
  %t.4865 = add i64 %t.4863, %t.4862
  %t.4866 = shl i64 %t.4865, 2
  %t.4867 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4866
  %t.4868 = bitcast i8 addrspace(1)* %t.4867 to float addrspace(1)*
  %t.4870 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.4871 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.23.slot.0.lcssa, float addrspace(1)* %t.4868, <2 x i64> %t.4870, <2 x i64> %t.4871, <2 x i64> zeroinitializer)
  br label %choose.end.4851

choose.missed.4850:                               ; preds = %choose.end.4674
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4876 = shl nuw nsw i64 %t.713, 5
  %t.4880 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4876
  %t.4881 = bitcast i8 addrspace(3)* %t.4880 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.23.slot.0.lcssa, float addrspace(3)* %t.4881, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.4893 = lshr i64 %t.710.pre-phi, 3
  %t.4896 = and i64 %t.4893, 3
  %t.4897 = and i64 %t.710.pre-phi, 7
  %t.4908 = or i64 %t.4896, 40
  %t.4909 = or i64 %t.734, %t.4897
  %t.4912 = icmp slt i64 %t.4908, %acc.box0.high.slot.0.lcssa
  %t.4914 = icmp slt i64 %t.4909, %acc.box1.high.slot.0.lcssa
  %t.4917 = and i1 %t.4912, %t.4914
  %t.4921 = or i64 %t.4908, %t.739.pre-phi
  %t.4922 = icmp ult i64 %t.4921, %out_n0
  %t.4926 = add nuw nsw i64 %t.4909, %t.744.pre-phi
  %t.4927 = icmp ult i64 %t.4926, %out_n1
  %t.4928 = and i1 %t.4922, %t.4917
  %t.4929 = and i1 %t.4927, %t.4928
  br i1 %t.4929, label %guard.taken.4930, label %guard.skip.4931

guard.taken.4930:                                 ; preds = %choose.missed.4850
  %t.4898 = or i64 %t.713, %t.4896
  %t.4899 = shl nuw nsw i64 %t.4898, 5
  %t.4900 = shl nuw nsw i64 %t.4897, 2
  %t.4901 = or i64 %t.4899, %t.4900
  %t.4906 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4901
  %t.4907 = bitcast i8 addrspace(3)* %t.4906 to float addrspace(3)*
  %t.4910 = load float, float addrspace(3)* %t.4907, align 4
  %t.4932 = mul i64 %out_n1, %t.4921
  %t.4933 = add i64 %out_off, %t.4926
  %t.4935 = add i64 %t.4933, %t.4932
  %t.4936 = shl i64 %t.4935, 2
  %t.4937 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4936
  %t.4938 = bitcast i8 addrspace(1)* %t.4937 to float addrspace(1)*
  store float %t.4910, float addrspace(1)* %t.4938, align 4
  br label %guard.skip.4931

guard.skip.4931:                                  ; preds = %guard.taken.4930, %choose.missed.4850
  %t.4952 = or i64 %t.4896, 44
  %t.4956 = icmp slt i64 %t.4952, %acc.box0.high.slot.0.lcssa
  %t.4961 = and i1 %t.4956, %t.4914
  %t.4965 = or i64 %t.4952, %t.739.pre-phi
  %t.4966 = icmp ult i64 %t.4965, %out_n0
  %t.4972 = and i1 %t.4966, %t.4961
  %t.4973 = and i1 %t.4927, %t.4972
  br i1 %t.4973, label %guard.taken.4974, label %choose.end.4851

guard.taken.4974:                                 ; preds = %guard.skip.4931
  %t.4940 = or i64 %t.4896, %t.713
  %t.4942 = shl nuw nsw i64 %t.4940, 5
  %t.4944 = shl nuw nsw i64 %t.4897, 2
  %t.4943 = or i64 %t.4942, %t.4944
  %t.4945 = or i64 %t.4943, 128
  %t.4950 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.4945
  %t.4951 = bitcast i8 addrspace(3)* %t.4950 to float addrspace(3)*
  %t.4954 = load float, float addrspace(3)* %t.4951, align 4
  %t.4976 = mul i64 %out_n1, %t.4965
  %t.4977 = add i64 %out_off, %t.4926
  %t.4979 = add i64 %t.4977, %t.4976
  %t.4980 = shl i64 %t.4979, 2
  %t.4981 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4980
  %t.4982 = bitcast i8 addrspace(1)* %t.4981 to float addrspace(1)*
  store float %t.4954, float addrspace(1)* %t.4982, align 4
  br label %choose.end.4851

choose.end.4851:                                  ; preds = %guard.skip.4931, %guard.taken.4974, %choose.taken.4849
  %t.4988 = or i64 %t.739.pre-phi, 48
  %t.4989 = icmp ult i64 %t.4988, %out_n0
  %t.4998 = or i64 %t.739.pre-phi, 55
  %t.4999 = icmp ult i64 %t.4998, %out_n0
  %t.5006 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 48
  %t.5011 = and i1 %t.5006, %t.760
  %t.5013 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 55
  %t.5018 = and i1 %t.5013, %t.767
  %t.5020 = and i1 %t.4989, %t.746
  %t.5021 = and i1 %t.4999, %t.5020
  %t.5022 = and i1 %t.756, %t.5021
  %t.5023 = and i1 %t.5022, %t.5011
  %t.5024 = and i1 %t.5018, %t.5023
  br i1 %t.5024, label %choose.taken.5026, label %choose.missed.5027

choose.taken.5026:                                ; preds = %choose.end.4851
  %t.5039 = mul i64 %out_n1, %t.4988
  %t.5040 = add i64 %out_off, %t.745
  %t.5042 = add i64 %t.5040, %t.5039
  %t.5043 = shl i64 %t.5042, 2
  %t.5044 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5043
  %t.5045 = bitcast i8 addrspace(1)* %t.5044 to float addrspace(1)*
  %t.5047 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.5048 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.24.slot.0.lcssa, float addrspace(1)* %t.5045, <2 x i64> %t.5047, <2 x i64> %t.5048, <2 x i64> zeroinitializer)
  br label %choose.end.5028

choose.missed.5027:                               ; preds = %choose.end.4851
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5053 = shl nuw nsw i64 %t.713, 5
  %t.5057 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5053
  %t.5058 = bitcast i8 addrspace(3)* %t.5057 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.24.slot.0.lcssa, float addrspace(3)* %t.5058, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5070 = lshr i64 %t.710.pre-phi, 3
  %t.5073 = and i64 %t.5070, 3
  %t.5074 = and i64 %t.710.pre-phi, 7
  %t.5085 = or i64 %t.5073, 48
  %t.5086 = or i64 %t.713, %t.5074
  %t.5089 = icmp slt i64 %t.5085, %acc.box0.high.slot.0.lcssa
  %t.5091 = icmp slt i64 %t.5086, %acc.box1.high.slot.0.lcssa
  %t.5094 = and i1 %t.5089, %t.5091
  %t.5098 = or i64 %t.5085, %t.739.pre-phi
  %t.5099 = icmp ult i64 %t.5098, %out_n0
  %t.5103 = add nuw nsw i64 %t.5086, %t.744.pre-phi
  %t.5104 = icmp ult i64 %t.5103, %out_n1
  %t.5105 = and i1 %t.5099, %t.5094
  %t.5106 = and i1 %t.5104, %t.5105
  br i1 %t.5106, label %guard.taken.5107, label %guard.skip.5108

guard.taken.5107:                                 ; preds = %choose.missed.5027
  %t.5075 = or i64 %t.713, %t.5073
  %t.5076 = shl nuw nsw i64 %t.5075, 5
  %t.5077 = shl nuw nsw i64 %t.5074, 2
  %t.5078 = or i64 %t.5076, %t.5077
  %t.5083 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5078
  %t.5084 = bitcast i8 addrspace(3)* %t.5083 to float addrspace(3)*
  %t.5087 = load float, float addrspace(3)* %t.5084, align 4
  %t.5109 = mul i64 %out_n1, %t.5098
  %t.5110 = add i64 %out_off, %t.5103
  %t.5112 = add i64 %t.5110, %t.5109
  %t.5113 = shl i64 %t.5112, 2
  %t.5114 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5113
  %t.5115 = bitcast i8 addrspace(1)* %t.5114 to float addrspace(1)*
  store float %t.5087, float addrspace(1)* %t.5115, align 4
  br label %guard.skip.5108

guard.skip.5108:                                  ; preds = %guard.taken.5107, %choose.missed.5027
  %t.5129 = or i64 %t.5073, 52
  %t.5133 = icmp slt i64 %t.5129, %acc.box0.high.slot.0.lcssa
  %t.5138 = and i1 %t.5133, %t.5091
  %t.5142 = or i64 %t.5129, %t.739.pre-phi
  %t.5143 = icmp ult i64 %t.5142, %out_n0
  %t.5149 = and i1 %t.5143, %t.5138
  %t.5150 = and i1 %t.5104, %t.5149
  br i1 %t.5150, label %guard.taken.5151, label %choose.end.5028

guard.taken.5151:                                 ; preds = %guard.skip.5108
  %t.5117 = or i64 %t.5073, %t.713
  %t.5119 = shl nuw nsw i64 %t.5117, 5
  %t.5121 = shl nuw nsw i64 %t.5074, 2
  %t.5120 = or i64 %t.5119, %t.5121
  %t.5122 = or i64 %t.5120, 128
  %t.5127 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5122
  %t.5128 = bitcast i8 addrspace(3)* %t.5127 to float addrspace(3)*
  %t.5131 = load float, float addrspace(3)* %t.5128, align 4
  %t.5153 = mul i64 %out_n1, %t.5142
  %t.5154 = add i64 %out_off, %t.5103
  %t.5156 = add i64 %t.5154, %t.5153
  %t.5157 = shl i64 %t.5156, 2
  %t.5158 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5157
  %t.5159 = bitcast i8 addrspace(1)* %t.5158 to float addrspace(1)*
  store float %t.5131, float addrspace(1)* %t.5159, align 4
  br label %choose.end.5028

choose.end.5028:                                  ; preds = %guard.skip.5108, %guard.taken.5151, %choose.taken.5026
  %t.5165 = or i64 %t.739.pre-phi, 56
  %t.5166 = icmp ult i64 %t.5165, %out_n0
  %t.5175 = or i64 %t.739.pre-phi, 63
  %t.5176 = icmp ult i64 %t.5175, %out_n0
  %t.5183 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 56
  %t.5188 = and i1 %t.5183, %t.760
  %t.5190 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 63
  %t.5195 = and i1 %t.5190, %t.767
  %t.5197 = and i1 %t.5166, %t.746
  %t.5198 = and i1 %t.5176, %t.5197
  %t.5199 = and i1 %t.756, %t.5198
  %t.5200 = and i1 %t.5199, %t.5188
  %t.5201 = and i1 %t.5195, %t.5200
  br i1 %t.5201, label %choose.taken.5203, label %choose.missed.5204

choose.taken.5203:                                ; preds = %choose.end.5028
  %t.5216 = mul i64 %out_n1, %t.5165
  %t.5217 = add i64 %out_off, %t.745
  %t.5219 = add i64 %t.5217, %t.5216
  %t.5220 = shl i64 %t.5219, 2
  %t.5221 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5220
  %t.5222 = bitcast i8 addrspace(1)* %t.5221 to float addrspace(1)*
  %t.5224 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.5225 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.25.slot.0.lcssa, float addrspace(1)* %t.5222, <2 x i64> %t.5224, <2 x i64> %t.5225, <2 x i64> zeroinitializer)
  br label %choose.end.5205

choose.missed.5204:                               ; preds = %choose.end.5028
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5230 = shl nuw nsw i64 %t.713, 5
  %t.5234 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5230
  %t.5235 = bitcast i8 addrspace(3)* %t.5234 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.25.slot.0.lcssa, float addrspace(3)* %t.5235, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5247 = lshr i64 %t.710.pre-phi, 3
  %t.5250 = and i64 %t.5247, 3
  %t.5251 = and i64 %t.710.pre-phi, 7
  %t.5262 = or i64 %t.5250, 56
  %t.5263 = or i64 %t.713, %t.5251
  %t.5266 = icmp slt i64 %t.5262, %acc.box0.high.slot.0.lcssa
  %t.5268 = icmp slt i64 %t.5263, %acc.box1.high.slot.0.lcssa
  %t.5271 = and i1 %t.5266, %t.5268
  %t.5275 = or i64 %t.5262, %t.739.pre-phi
  %t.5276 = icmp ult i64 %t.5275, %out_n0
  %t.5280 = add nuw nsw i64 %t.5263, %t.744.pre-phi
  %t.5281 = icmp ult i64 %t.5280, %out_n1
  %t.5282 = and i1 %t.5276, %t.5271
  %t.5283 = and i1 %t.5281, %t.5282
  br i1 %t.5283, label %guard.taken.5284, label %guard.skip.5285

guard.taken.5284:                                 ; preds = %choose.missed.5204
  %t.5252 = or i64 %t.713, %t.5250
  %t.5253 = shl nuw nsw i64 %t.5252, 5
  %t.5254 = shl nuw nsw i64 %t.5251, 2
  %t.5255 = or i64 %t.5253, %t.5254
  %t.5260 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5255
  %t.5261 = bitcast i8 addrspace(3)* %t.5260 to float addrspace(3)*
  %t.5264 = load float, float addrspace(3)* %t.5261, align 4
  %t.5286 = mul i64 %out_n1, %t.5275
  %t.5287 = add i64 %out_off, %t.5280
  %t.5289 = add i64 %t.5287, %t.5286
  %t.5290 = shl i64 %t.5289, 2
  %t.5291 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5290
  %t.5292 = bitcast i8 addrspace(1)* %t.5291 to float addrspace(1)*
  store float %t.5264, float addrspace(1)* %t.5292, align 4
  br label %guard.skip.5285

guard.skip.5285:                                  ; preds = %guard.taken.5284, %choose.missed.5204
  %t.5306 = or i64 %t.5250, 60
  %t.5310 = icmp slt i64 %t.5306, %acc.box0.high.slot.0.lcssa
  %t.5315 = and i1 %t.5310, %t.5268
  %t.5319 = or i64 %t.5306, %t.739.pre-phi
  %t.5320 = icmp ult i64 %t.5319, %out_n0
  %t.5326 = and i1 %t.5320, %t.5315
  %t.5327 = and i1 %t.5281, %t.5326
  br i1 %t.5327, label %guard.taken.5328, label %choose.end.5205

guard.taken.5328:                                 ; preds = %guard.skip.5285
  %t.5294 = or i64 %t.5250, %t.713
  %t.5296 = shl nuw nsw i64 %t.5294, 5
  %t.5298 = shl nuw nsw i64 %t.5251, 2
  %t.5297 = or i64 %t.5296, %t.5298
  %t.5299 = or i64 %t.5297, 128
  %t.5304 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5299
  %t.5305 = bitcast i8 addrspace(3)* %t.5304 to float addrspace(3)*
  %t.5308 = load float, float addrspace(3)* %t.5305, align 4
  %t.5330 = mul i64 %out_n1, %t.5319
  %t.5331 = add i64 %out_off, %t.5280
  %t.5333 = add i64 %t.5331, %t.5330
  %t.5334 = shl i64 %t.5333, 2
  %t.5335 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5334
  %t.5336 = bitcast i8 addrspace(1)* %t.5335 to float addrspace(1)*
  store float %t.5308, float addrspace(1)* %t.5336, align 4
  br label %choose.end.5205

choose.end.5205:                                  ; preds = %guard.skip.5285, %guard.taken.5328, %choose.taken.5203
  %t.5365 = and i1 %t.5006, %t.1114
  %t.5372 = and i1 %t.5013, %t.1121
  %t.5374 = and i1 %t.4989, %t.1100
  %t.5375 = and i1 %t.4999, %t.5374
  %t.5376 = and i1 %t.1110, %t.5375
  %t.5377 = and i1 %t.5376, %t.5365
  %t.5378 = and i1 %t.5372, %t.5377
  br i1 %t.5378, label %choose.taken.5380, label %choose.missed.5381

choose.taken.5380:                                ; preds = %choose.end.5205
  %t.5393 = mul i64 %out_n1, %t.4988
  %t.5394 = add i64 %out_off, %t.1099
  %t.5396 = add i64 %t.5394, %t.5393
  %t.5397 = shl i64 %t.5396, 2
  %t.5398 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5397
  %t.5399 = bitcast i8 addrspace(1)* %t.5398 to float addrspace(1)*
  %t.5401 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.5402 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.26.slot.0.lcssa, float addrspace(1)* %t.5399, <2 x i64> %t.5401, <2 x i64> %t.5402, <2 x i64> zeroinitializer)
  br label %choose.end.5382

choose.missed.5381:                               ; preds = %choose.end.5205
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5407 = shl nuw nsw i64 %t.713, 5
  %t.5411 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5407
  %t.5412 = bitcast i8 addrspace(3)* %t.5411 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.26.slot.0.lcssa, float addrspace(3)* %t.5412, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5424 = lshr i64 %t.710.pre-phi, 3
  %t.5427 = and i64 %t.5424, 3
  %t.5428 = and i64 %t.710.pre-phi, 7
  %t.5439 = or i64 %t.5427, 48
  %t.5440 = or i64 %t.732, %t.5428
  %t.5443 = icmp slt i64 %t.5439, %acc.box0.high.slot.0.lcssa
  %t.5445 = icmp slt i64 %t.5440, %acc.box1.high.slot.0.lcssa
  %t.5448 = and i1 %t.5443, %t.5445
  %t.5452 = or i64 %t.5439, %t.739.pre-phi
  %t.5453 = icmp ult i64 %t.5452, %out_n0
  %t.5457 = add nuw nsw i64 %t.5440, %t.744.pre-phi
  %t.5458 = icmp ult i64 %t.5457, %out_n1
  %t.5459 = and i1 %t.5453, %t.5448
  %t.5460 = and i1 %t.5458, %t.5459
  br i1 %t.5460, label %guard.taken.5461, label %guard.skip.5462

guard.taken.5461:                                 ; preds = %choose.missed.5381
  %t.5429 = or i64 %t.713, %t.5427
  %t.5430 = shl nuw nsw i64 %t.5429, 5
  %t.5431 = shl nuw nsw i64 %t.5428, 2
  %t.5432 = or i64 %t.5430, %t.5431
  %t.5437 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5432
  %t.5438 = bitcast i8 addrspace(3)* %t.5437 to float addrspace(3)*
  %t.5441 = load float, float addrspace(3)* %t.5438, align 4
  %t.5463 = mul i64 %out_n1, %t.5452
  %t.5464 = add i64 %out_off, %t.5457
  %t.5466 = add i64 %t.5464, %t.5463
  %t.5467 = shl i64 %t.5466, 2
  %t.5468 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5467
  %t.5469 = bitcast i8 addrspace(1)* %t.5468 to float addrspace(1)*
  store float %t.5441, float addrspace(1)* %t.5469, align 4
  br label %guard.skip.5462

guard.skip.5462:                                  ; preds = %guard.taken.5461, %choose.missed.5381
  %t.5483 = or i64 %t.5427, 52
  %t.5487 = icmp slt i64 %t.5483, %acc.box0.high.slot.0.lcssa
  %t.5492 = and i1 %t.5487, %t.5445
  %t.5496 = or i64 %t.5483, %t.739.pre-phi
  %t.5497 = icmp ult i64 %t.5496, %out_n0
  %t.5503 = and i1 %t.5497, %t.5492
  %t.5504 = and i1 %t.5458, %t.5503
  br i1 %t.5504, label %guard.taken.5505, label %choose.end.5382

guard.taken.5505:                                 ; preds = %guard.skip.5462
  %t.5471 = or i64 %t.5427, %t.713
  %t.5473 = shl nuw nsw i64 %t.5471, 5
  %t.5475 = shl nuw nsw i64 %t.5428, 2
  %t.5474 = or i64 %t.5473, %t.5475
  %t.5476 = or i64 %t.5474, 128
  %t.5481 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5476
  %t.5482 = bitcast i8 addrspace(3)* %t.5481 to float addrspace(3)*
  %t.5485 = load float, float addrspace(3)* %t.5482, align 4
  %t.5507 = mul i64 %out_n1, %t.5496
  %t.5508 = add i64 %out_off, %t.5457
  %t.5510 = add i64 %t.5508, %t.5507
  %t.5511 = shl i64 %t.5510, 2
  %t.5512 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5511
  %t.5513 = bitcast i8 addrspace(1)* %t.5512 to float addrspace(1)*
  store float %t.5485, float addrspace(1)* %t.5513, align 4
  br label %choose.end.5382

choose.end.5382:                                  ; preds = %guard.skip.5462, %guard.taken.5505, %choose.taken.5380
  %t.5542 = and i1 %t.5183, %t.1114
  %t.5549 = and i1 %t.5190, %t.1121
  %t.5551 = and i1 %t.5166, %t.1100
  %t.5552 = and i1 %t.5176, %t.5551
  %t.5553 = and i1 %t.1110, %t.5552
  %t.5554 = and i1 %t.5553, %t.5542
  %t.5555 = and i1 %t.5549, %t.5554
  br i1 %t.5555, label %choose.taken.5557, label %choose.missed.5558

choose.taken.5557:                                ; preds = %choose.end.5382
  %t.5570 = mul i64 %out_n1, %t.5165
  %t.5571 = add i64 %out_off, %t.1099
  %t.5573 = add i64 %t.5571, %t.5570
  %t.5574 = shl i64 %t.5573, 2
  %t.5575 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5574
  %t.5576 = bitcast i8 addrspace(1)* %t.5575 to float addrspace(1)*
  %t.5578 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.5579 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.27.slot.0.lcssa, float addrspace(1)* %t.5576, <2 x i64> %t.5578, <2 x i64> %t.5579, <2 x i64> zeroinitializer)
  br label %choose.end.5559

choose.missed.5558:                               ; preds = %choose.end.5382
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5584 = shl nuw nsw i64 %t.713, 5
  %t.5588 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5584
  %t.5589 = bitcast i8 addrspace(3)* %t.5588 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.27.slot.0.lcssa, float addrspace(3)* %t.5589, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5601 = lshr i64 %t.710.pre-phi, 3
  %t.5604 = and i64 %t.5601, 3
  %t.5605 = and i64 %t.710.pre-phi, 7
  %t.5616 = or i64 %t.5604, 56
  %t.5617 = or i64 %t.732, %t.5605
  %t.5620 = icmp slt i64 %t.5616, %acc.box0.high.slot.0.lcssa
  %t.5622 = icmp slt i64 %t.5617, %acc.box1.high.slot.0.lcssa
  %t.5625 = and i1 %t.5620, %t.5622
  %t.5629 = or i64 %t.5616, %t.739.pre-phi
  %t.5630 = icmp ult i64 %t.5629, %out_n0
  %t.5634 = add nuw nsw i64 %t.5617, %t.744.pre-phi
  %t.5635 = icmp ult i64 %t.5634, %out_n1
  %t.5636 = and i1 %t.5630, %t.5625
  %t.5637 = and i1 %t.5635, %t.5636
  br i1 %t.5637, label %guard.taken.5638, label %guard.skip.5639

guard.taken.5638:                                 ; preds = %choose.missed.5558
  %t.5606 = or i64 %t.713, %t.5604
  %t.5607 = shl nuw nsw i64 %t.5606, 5
  %t.5608 = shl nuw nsw i64 %t.5605, 2
  %t.5609 = or i64 %t.5607, %t.5608
  %t.5614 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5609
  %t.5615 = bitcast i8 addrspace(3)* %t.5614 to float addrspace(3)*
  %t.5618 = load float, float addrspace(3)* %t.5615, align 4
  %t.5640 = mul i64 %out_n1, %t.5629
  %t.5641 = add i64 %out_off, %t.5634
  %t.5643 = add i64 %t.5641, %t.5640
  %t.5644 = shl i64 %t.5643, 2
  %t.5645 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5644
  %t.5646 = bitcast i8 addrspace(1)* %t.5645 to float addrspace(1)*
  store float %t.5618, float addrspace(1)* %t.5646, align 4
  br label %guard.skip.5639

guard.skip.5639:                                  ; preds = %guard.taken.5638, %choose.missed.5558
  %t.5660 = or i64 %t.5604, 60
  %t.5664 = icmp slt i64 %t.5660, %acc.box0.high.slot.0.lcssa
  %t.5669 = and i1 %t.5664, %t.5622
  %t.5673 = or i64 %t.5660, %t.739.pre-phi
  %t.5674 = icmp ult i64 %t.5673, %out_n0
  %t.5680 = and i1 %t.5674, %t.5669
  %t.5681 = and i1 %t.5635, %t.5680
  br i1 %t.5681, label %guard.taken.5682, label %choose.end.5559

guard.taken.5682:                                 ; preds = %guard.skip.5639
  %t.5648 = or i64 %t.5604, %t.713
  %t.5650 = shl nuw nsw i64 %t.5648, 5
  %t.5652 = shl nuw nsw i64 %t.5605, 2
  %t.5651 = or i64 %t.5650, %t.5652
  %t.5653 = or i64 %t.5651, 128
  %t.5658 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5653
  %t.5659 = bitcast i8 addrspace(3)* %t.5658 to float addrspace(3)*
  %t.5662 = load float, float addrspace(3)* %t.5659, align 4
  %t.5684 = mul i64 %out_n1, %t.5673
  %t.5685 = add i64 %out_off, %t.5634
  %t.5687 = add i64 %t.5685, %t.5684
  %t.5688 = shl i64 %t.5687, 2
  %t.5689 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5688
  %t.5690 = bitcast i8 addrspace(1)* %t.5689 to float addrspace(1)*
  store float %t.5662, float addrspace(1)* %t.5690, align 4
  br label %choose.end.5559

choose.end.5559:                                  ; preds = %guard.skip.5639, %guard.taken.5682, %choose.taken.5557
  %t.5719 = and i1 %t.5006, %t.1468
  %t.5726 = and i1 %t.5013, %t.1475
  %t.5728 = and i1 %t.4989, %t.1454
  %t.5729 = and i1 %t.4999, %t.5728
  %t.5730 = and i1 %t.1464, %t.5729
  %t.5731 = and i1 %t.5730, %t.5719
  %t.5732 = and i1 %t.5726, %t.5731
  br i1 %t.5732, label %choose.taken.5734, label %choose.missed.5735

choose.taken.5734:                                ; preds = %choose.end.5559
  %t.5747 = mul i64 %out_n1, %t.4988
  %t.5748 = add i64 %out_off, %t.1453
  %t.5750 = add i64 %t.5748, %t.5747
  %t.5751 = shl i64 %t.5750, 2
  %t.5752 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5751
  %t.5753 = bitcast i8 addrspace(1)* %t.5752 to float addrspace(1)*
  %t.5755 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.5756 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.28.slot.0.lcssa, float addrspace(1)* %t.5753, <2 x i64> %t.5755, <2 x i64> %t.5756, <2 x i64> zeroinitializer)
  br label %choose.end.5736

choose.missed.5735:                               ; preds = %choose.end.5559
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5761 = shl nuw nsw i64 %t.713, 5
  %t.5765 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5761
  %t.5766 = bitcast i8 addrspace(3)* %t.5765 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.28.slot.0.lcssa, float addrspace(3)* %t.5766, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5778 = lshr i64 %t.710.pre-phi, 3
  %t.5781 = and i64 %t.5778, 3
  %t.5782 = and i64 %t.710.pre-phi, 7
  %t.5793 = or i64 %t.5781, 48
  %t.5794 = or i64 %t.733, %t.5782
  %t.5797 = icmp slt i64 %t.5793, %acc.box0.high.slot.0.lcssa
  %t.5799 = icmp slt i64 %t.5794, %acc.box1.high.slot.0.lcssa
  %t.5802 = and i1 %t.5797, %t.5799
  %t.5806 = or i64 %t.5793, %t.739.pre-phi
  %t.5807 = icmp ult i64 %t.5806, %out_n0
  %t.5811 = add nuw nsw i64 %t.5794, %t.744.pre-phi
  %t.5812 = icmp ult i64 %t.5811, %out_n1
  %t.5813 = and i1 %t.5807, %t.5802
  %t.5814 = and i1 %t.5812, %t.5813
  br i1 %t.5814, label %guard.taken.5815, label %guard.skip.5816

guard.taken.5815:                                 ; preds = %choose.missed.5735
  %t.5783 = or i64 %t.713, %t.5781
  %t.5784 = shl nuw nsw i64 %t.5783, 5
  %t.5785 = shl nuw nsw i64 %t.5782, 2
  %t.5786 = or i64 %t.5784, %t.5785
  %t.5791 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5786
  %t.5792 = bitcast i8 addrspace(3)* %t.5791 to float addrspace(3)*
  %t.5795 = load float, float addrspace(3)* %t.5792, align 4
  %t.5817 = mul i64 %out_n1, %t.5806
  %t.5818 = add i64 %out_off, %t.5811
  %t.5820 = add i64 %t.5818, %t.5817
  %t.5821 = shl i64 %t.5820, 2
  %t.5822 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5821
  %t.5823 = bitcast i8 addrspace(1)* %t.5822 to float addrspace(1)*
  store float %t.5795, float addrspace(1)* %t.5823, align 4
  br label %guard.skip.5816

guard.skip.5816:                                  ; preds = %guard.taken.5815, %choose.missed.5735
  %t.5837 = or i64 %t.5781, 52
  %t.5841 = icmp slt i64 %t.5837, %acc.box0.high.slot.0.lcssa
  %t.5846 = and i1 %t.5841, %t.5799
  %t.5850 = or i64 %t.5837, %t.739.pre-phi
  %t.5851 = icmp ult i64 %t.5850, %out_n0
  %t.5857 = and i1 %t.5851, %t.5846
  %t.5858 = and i1 %t.5812, %t.5857
  br i1 %t.5858, label %guard.taken.5859, label %choose.end.5736

guard.taken.5859:                                 ; preds = %guard.skip.5816
  %t.5825 = or i64 %t.5781, %t.713
  %t.5827 = shl nuw nsw i64 %t.5825, 5
  %t.5829 = shl nuw nsw i64 %t.5782, 2
  %t.5828 = or i64 %t.5827, %t.5829
  %t.5830 = or i64 %t.5828, 128
  %t.5835 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5830
  %t.5836 = bitcast i8 addrspace(3)* %t.5835 to float addrspace(3)*
  %t.5839 = load float, float addrspace(3)* %t.5836, align 4
  %t.5861 = mul i64 %out_n1, %t.5850
  %t.5862 = add i64 %out_off, %t.5811
  %t.5864 = add i64 %t.5862, %t.5861
  %t.5865 = shl i64 %t.5864, 2
  %t.5866 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5865
  %t.5867 = bitcast i8 addrspace(1)* %t.5866 to float addrspace(1)*
  store float %t.5839, float addrspace(1)* %t.5867, align 4
  br label %choose.end.5736

choose.end.5736:                                  ; preds = %guard.skip.5816, %guard.taken.5859, %choose.taken.5734
  %t.5896 = and i1 %t.5183, %t.1468
  %t.5903 = and i1 %t.5190, %t.1475
  %t.5905 = and i1 %t.5166, %t.1454
  %t.5906 = and i1 %t.5176, %t.5905
  %t.5907 = and i1 %t.1464, %t.5906
  %t.5908 = and i1 %t.5907, %t.5896
  %t.5909 = and i1 %t.5903, %t.5908
  br i1 %t.5909, label %choose.taken.5911, label %choose.missed.5912

choose.taken.5911:                                ; preds = %choose.end.5736
  %t.5924 = mul i64 %out_n1, %t.5165
  %t.5925 = add i64 %out_off, %t.1453
  %t.5927 = add i64 %t.5925, %t.5924
  %t.5928 = shl i64 %t.5927, 2
  %t.5929 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5928
  %t.5930 = bitcast i8 addrspace(1)* %t.5929 to float addrspace(1)*
  %t.5932 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.5933 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.29.slot.0.lcssa, float addrspace(1)* %t.5930, <2 x i64> %t.5932, <2 x i64> %t.5933, <2 x i64> zeroinitializer)
  br label %choose.end.5913

choose.missed.5912:                               ; preds = %choose.end.5736
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5938 = shl nuw nsw i64 %t.713, 5
  %t.5942 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5938
  %t.5943 = bitcast i8 addrspace(3)* %t.5942 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.29.slot.0.lcssa, float addrspace(3)* %t.5943, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.5955 = lshr i64 %t.710.pre-phi, 3
  %t.5958 = and i64 %t.5955, 3
  %t.5959 = and i64 %t.710.pre-phi, 7
  %t.5970 = or i64 %t.5958, 56
  %t.5971 = or i64 %t.733, %t.5959
  %t.5974 = icmp slt i64 %t.5970, %acc.box0.high.slot.0.lcssa
  %t.5976 = icmp slt i64 %t.5971, %acc.box1.high.slot.0.lcssa
  %t.5979 = and i1 %t.5974, %t.5976
  %t.5983 = or i64 %t.5970, %t.739.pre-phi
  %t.5984 = icmp ult i64 %t.5983, %out_n0
  %t.5988 = add nuw nsw i64 %t.5971, %t.744.pre-phi
  %t.5989 = icmp ult i64 %t.5988, %out_n1
  %t.5990 = and i1 %t.5984, %t.5979
  %t.5991 = and i1 %t.5989, %t.5990
  br i1 %t.5991, label %guard.taken.5992, label %guard.skip.5993

guard.taken.5992:                                 ; preds = %choose.missed.5912
  %t.5960 = or i64 %t.713, %t.5958
  %t.5961 = shl nuw nsw i64 %t.5960, 5
  %t.5962 = shl nuw nsw i64 %t.5959, 2
  %t.5963 = or i64 %t.5961, %t.5962
  %t.5968 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.5963
  %t.5969 = bitcast i8 addrspace(3)* %t.5968 to float addrspace(3)*
  %t.5972 = load float, float addrspace(3)* %t.5969, align 4
  %t.5994 = mul i64 %out_n1, %t.5983
  %t.5995 = add i64 %out_off, %t.5988
  %t.5997 = add i64 %t.5995, %t.5994
  %t.5998 = shl i64 %t.5997, 2
  %t.5999 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5998
  %t.6000 = bitcast i8 addrspace(1)* %t.5999 to float addrspace(1)*
  store float %t.5972, float addrspace(1)* %t.6000, align 4
  br label %guard.skip.5993

guard.skip.5993:                                  ; preds = %guard.taken.5992, %choose.missed.5912
  %t.6014 = or i64 %t.5958, 60
  %t.6018 = icmp slt i64 %t.6014, %acc.box0.high.slot.0.lcssa
  %t.6023 = and i1 %t.6018, %t.5976
  %t.6027 = or i64 %t.6014, %t.739.pre-phi
  %t.6028 = icmp ult i64 %t.6027, %out_n0
  %t.6034 = and i1 %t.6028, %t.6023
  %t.6035 = and i1 %t.5989, %t.6034
  br i1 %t.6035, label %guard.taken.6036, label %choose.end.5913

guard.taken.6036:                                 ; preds = %guard.skip.5993
  %t.6002 = or i64 %t.5958, %t.713
  %t.6004 = shl nuw nsw i64 %t.6002, 5
  %t.6006 = shl nuw nsw i64 %t.5959, 2
  %t.6005 = or i64 %t.6004, %t.6006
  %t.6007 = or i64 %t.6005, 128
  %t.6012 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6007
  %t.6013 = bitcast i8 addrspace(3)* %t.6012 to float addrspace(3)*
  %t.6016 = load float, float addrspace(3)* %t.6013, align 4
  %t.6038 = mul i64 %out_n1, %t.6027
  %t.6039 = add i64 %out_off, %t.5988
  %t.6041 = add i64 %t.6039, %t.6038
  %t.6042 = shl i64 %t.6041, 2
  %t.6043 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6042
  %t.6044 = bitcast i8 addrspace(1)* %t.6043 to float addrspace(1)*
  store float %t.6016, float addrspace(1)* %t.6044, align 4
  br label %choose.end.5913

choose.end.5913:                                  ; preds = %guard.skip.5993, %guard.taken.6036, %choose.taken.5911
  %t.6073 = and i1 %t.5006, %t.1822
  %t.6080 = and i1 %t.5013, %t.1829
  %t.6082 = and i1 %t.4989, %t.1808
  %t.6083 = and i1 %t.4999, %t.6082
  %t.6084 = and i1 %t.1818, %t.6083
  %t.6085 = and i1 %t.6084, %t.6073
  %t.6086 = and i1 %t.6080, %t.6085
  br i1 %t.6086, label %choose.taken.6088, label %choose.missed.6089

choose.taken.6088:                                ; preds = %choose.end.5913
  %t.6101 = mul i64 %out_n1, %t.4988
  %t.6102 = add i64 %out_off, %t.1807
  %t.6104 = add i64 %t.6102, %t.6101
  %t.6105 = shl i64 %t.6104, 2
  %t.6106 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6105
  %t.6107 = bitcast i8 addrspace(1)* %t.6106 to float addrspace(1)*
  %t.6109 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.6110 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.30.slot.0.lcssa, float addrspace(1)* %t.6107, <2 x i64> %t.6109, <2 x i64> %t.6110, <2 x i64> zeroinitializer)
  br label %choose.end.6090

choose.missed.6089:                               ; preds = %choose.end.5913
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6115 = shl nuw nsw i64 %t.713, 5
  %t.6119 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6115
  %t.6120 = bitcast i8 addrspace(3)* %t.6119 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.30.slot.0.lcssa, float addrspace(3)* %t.6120, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6132 = lshr i64 %t.710.pre-phi, 3
  %t.6135 = and i64 %t.6132, 3
  %t.6136 = and i64 %t.710.pre-phi, 7
  %t.6147 = or i64 %t.6135, 48
  %t.6148 = or i64 %t.734, %t.6136
  %t.6151 = icmp slt i64 %t.6147, %acc.box0.high.slot.0.lcssa
  %t.6153 = icmp slt i64 %t.6148, %acc.box1.high.slot.0.lcssa
  %t.6156 = and i1 %t.6151, %t.6153
  %t.6160 = or i64 %t.6147, %t.739.pre-phi
  %t.6161 = icmp ult i64 %t.6160, %out_n0
  %t.6165 = add nuw nsw i64 %t.6148, %t.744.pre-phi
  %t.6166 = icmp ult i64 %t.6165, %out_n1
  %t.6167 = and i1 %t.6161, %t.6156
  %t.6168 = and i1 %t.6166, %t.6167
  br i1 %t.6168, label %guard.taken.6169, label %guard.skip.6170

guard.taken.6169:                                 ; preds = %choose.missed.6089
  %t.6137 = or i64 %t.713, %t.6135
  %t.6138 = shl nuw nsw i64 %t.6137, 5
  %t.6139 = shl nuw nsw i64 %t.6136, 2
  %t.6140 = or i64 %t.6138, %t.6139
  %t.6145 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6140
  %t.6146 = bitcast i8 addrspace(3)* %t.6145 to float addrspace(3)*
  %t.6149 = load float, float addrspace(3)* %t.6146, align 4
  %t.6171 = mul i64 %out_n1, %t.6160
  %t.6172 = add i64 %out_off, %t.6165
  %t.6174 = add i64 %t.6172, %t.6171
  %t.6175 = shl i64 %t.6174, 2
  %t.6176 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6175
  %t.6177 = bitcast i8 addrspace(1)* %t.6176 to float addrspace(1)*
  store float %t.6149, float addrspace(1)* %t.6177, align 4
  br label %guard.skip.6170

guard.skip.6170:                                  ; preds = %guard.taken.6169, %choose.missed.6089
  %t.6191 = or i64 %t.6135, 52
  %t.6195 = icmp slt i64 %t.6191, %acc.box0.high.slot.0.lcssa
  %t.6200 = and i1 %t.6195, %t.6153
  %t.6204 = or i64 %t.6191, %t.739.pre-phi
  %t.6205 = icmp ult i64 %t.6204, %out_n0
  %t.6211 = and i1 %t.6205, %t.6200
  %t.6212 = and i1 %t.6166, %t.6211
  br i1 %t.6212, label %guard.taken.6213, label %choose.end.6090

guard.taken.6213:                                 ; preds = %guard.skip.6170
  %t.6179 = or i64 %t.6135, %t.713
  %t.6181 = shl nuw nsw i64 %t.6179, 5
  %t.6183 = shl nuw nsw i64 %t.6136, 2
  %t.6182 = or i64 %t.6181, %t.6183
  %t.6184 = or i64 %t.6182, 128
  %t.6189 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6184
  %t.6190 = bitcast i8 addrspace(3)* %t.6189 to float addrspace(3)*
  %t.6193 = load float, float addrspace(3)* %t.6190, align 4
  %t.6215 = mul i64 %out_n1, %t.6204
  %t.6216 = add i64 %out_off, %t.6165
  %t.6218 = add i64 %t.6216, %t.6215
  %t.6219 = shl i64 %t.6218, 2
  %t.6220 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6219
  %t.6221 = bitcast i8 addrspace(1)* %t.6220 to float addrspace(1)*
  store float %t.6193, float addrspace(1)* %t.6221, align 4
  br label %choose.end.6090

choose.end.6090:                                  ; preds = %guard.skip.6170, %guard.taken.6213, %choose.taken.6088
  %t.6250 = and i1 %t.5183, %t.1822
  %t.6257 = and i1 %t.5190, %t.1829
  %t.6259 = and i1 %t.5166, %t.1808
  %t.6260 = and i1 %t.5176, %t.6259
  %t.6261 = and i1 %t.1818, %t.6260
  %t.6262 = and i1 %t.6261, %t.6250
  %t.6263 = and i1 %t.6257, %t.6262
  br i1 %t.6263, label %choose.taken.6265, label %choose.missed.6266

choose.taken.6265:                                ; preds = %choose.end.6090
  %t.6278 = mul i64 %out_n1, %t.5165
  %t.6279 = add i64 %out_off, %t.1807
  %t.6281 = add i64 %t.6279, %t.6278
  %t.6282 = shl i64 %t.6281, 2
  %t.6283 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6282
  %t.6284 = bitcast i8 addrspace(1)* %t.6283 to float addrspace(1)*
  %t.6286 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.6287 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.31.slot.0.lcssa, float addrspace(1)* %t.6284, <2 x i64> %t.6286, <2 x i64> %t.6287, <2 x i64> zeroinitializer)
  br label %choose.end.6267

choose.missed.6266:                               ; preds = %choose.end.6090
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6292 = shl nuw nsw i64 %t.713, 5
  %t.6296 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6292
  %t.6297 = bitcast i8 addrspace(3)* %t.6296 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.31.slot.0.lcssa, float addrspace(3)* %t.6297, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6309 = lshr i64 %t.710.pre-phi, 3
  %t.6312 = and i64 %t.6309, 3
  %t.6313 = and i64 %t.710.pre-phi, 7
  %t.6324 = or i64 %t.6312, 56
  %t.6325 = or i64 %t.734, %t.6313
  %t.6328 = icmp slt i64 %t.6324, %acc.box0.high.slot.0.lcssa
  %t.6330 = icmp slt i64 %t.6325, %acc.box1.high.slot.0.lcssa
  %t.6333 = and i1 %t.6328, %t.6330
  %t.6337 = or i64 %t.6324, %t.739.pre-phi
  %t.6338 = icmp ult i64 %t.6337, %out_n0
  %t.6342 = add nuw nsw i64 %t.6325, %t.744.pre-phi
  %t.6343 = icmp ult i64 %t.6342, %out_n1
  %t.6344 = and i1 %t.6338, %t.6333
  %t.6345 = and i1 %t.6343, %t.6344
  br i1 %t.6345, label %guard.taken.6346, label %guard.skip.6347

guard.taken.6346:                                 ; preds = %choose.missed.6266
  %t.6314 = or i64 %t.713, %t.6312
  %t.6315 = shl nuw nsw i64 %t.6314, 5
  %t.6316 = shl nuw nsw i64 %t.6313, 2
  %t.6317 = or i64 %t.6315, %t.6316
  %t.6322 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6317
  %t.6323 = bitcast i8 addrspace(3)* %t.6322 to float addrspace(3)*
  %t.6326 = load float, float addrspace(3)* %t.6323, align 4
  %t.6348 = mul i64 %out_n1, %t.6337
  %t.6349 = add i64 %out_off, %t.6342
  %t.6351 = add i64 %t.6349, %t.6348
  %t.6352 = shl i64 %t.6351, 2
  %t.6353 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6352
  %t.6354 = bitcast i8 addrspace(1)* %t.6353 to float addrspace(1)*
  store float %t.6326, float addrspace(1)* %t.6354, align 4
  br label %guard.skip.6347

guard.skip.6347:                                  ; preds = %guard.taken.6346, %choose.missed.6266
  %t.6368 = or i64 %t.6312, 60
  %t.6372 = icmp slt i64 %t.6368, %acc.box0.high.slot.0.lcssa
  %t.6377 = and i1 %t.6372, %t.6330
  %t.6381 = or i64 %t.6368, %t.739.pre-phi
  %t.6382 = icmp ult i64 %t.6381, %out_n0
  %t.6388 = and i1 %t.6382, %t.6377
  %t.6389 = and i1 %t.6343, %t.6388
  br i1 %t.6389, label %guard.taken.6390, label %choose.end.6267

guard.taken.6390:                                 ; preds = %guard.skip.6347
  %t.6356 = or i64 %t.6312, %t.713
  %t.6358 = shl nuw nsw i64 %t.6356, 5
  %t.6360 = shl nuw nsw i64 %t.6313, 2
  %t.6359 = or i64 %t.6358, %t.6360
  %t.6361 = or i64 %t.6359, 128
  %t.6366 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6361
  %t.6367 = bitcast i8 addrspace(3)* %t.6366 to float addrspace(3)*
  %t.6370 = load float, float addrspace(3)* %t.6367, align 4
  %t.6392 = mul i64 %out_n1, %t.6381
  %t.6393 = add i64 %out_off, %t.6342
  %t.6395 = add i64 %t.6393, %t.6392
  %t.6396 = shl i64 %t.6395, 2
  %t.6397 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6396
  %t.6398 = bitcast i8 addrspace(1)* %t.6397 to float addrspace(1)*
  store float %t.6370, float addrspace(1)* %t.6398, align 4
  br label %choose.end.6267

choose.end.6267:                                  ; preds = %guard.skip.6347, %guard.taken.6390, %choose.taken.6265
  %t.6404 = or i64 %t.739.pre-phi, 64
  %t.6405 = icmp ult i64 %t.6404, %out_n0
  %t.6414 = or i64 %t.739.pre-phi, 71
  %t.6415 = icmp ult i64 %t.6414, %out_n0
  %t.6422 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 64
  %t.6427 = and i1 %t.6422, %t.760
  %t.6429 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 71
  %t.6434 = and i1 %t.6429, %t.767
  %t.6436 = and i1 %t.6405, %t.746
  %t.6437 = and i1 %t.6415, %t.6436
  %t.6438 = and i1 %t.756, %t.6437
  %t.6439 = and i1 %t.6438, %t.6427
  %t.6440 = and i1 %t.6434, %t.6439
  br i1 %t.6440, label %choose.taken.6442, label %choose.missed.6443

choose.taken.6442:                                ; preds = %choose.end.6267
  %t.6455 = mul i64 %out_n1, %t.6404
  %t.6456 = add i64 %out_off, %t.745
  %t.6458 = add i64 %t.6456, %t.6455
  %t.6459 = shl i64 %t.6458, 2
  %t.6460 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6459
  %t.6461 = bitcast i8 addrspace(1)* %t.6460 to float addrspace(1)*
  %t.6463 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.6464 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.32.slot.0.lcssa, float addrspace(1)* %t.6461, <2 x i64> %t.6463, <2 x i64> %t.6464, <2 x i64> zeroinitializer)
  br label %choose.end.6444

choose.missed.6443:                               ; preds = %choose.end.6267
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6469 = shl nuw nsw i64 %t.713, 5
  %t.6473 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6469
  %t.6474 = bitcast i8 addrspace(3)* %t.6473 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.32.slot.0.lcssa, float addrspace(3)* %t.6474, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6486 = lshr i64 %t.710.pre-phi, 3
  %t.6489 = and i64 %t.6486, 3
  %t.6490 = and i64 %t.710.pre-phi, 7
  %t.6501 = or i64 %t.6489, 64
  %t.6502 = or i64 %t.713, %t.6490
  %t.6505 = icmp slt i64 %t.6501, %acc.box0.high.slot.0.lcssa
  %t.6507 = icmp slt i64 %t.6502, %acc.box1.high.slot.0.lcssa
  %t.6510 = and i1 %t.6505, %t.6507
  %t.6514 = or i64 %t.6501, %t.739.pre-phi
  %t.6515 = icmp ult i64 %t.6514, %out_n0
  %t.6519 = add nuw nsw i64 %t.6502, %t.744.pre-phi
  %t.6520 = icmp ult i64 %t.6519, %out_n1
  %t.6521 = and i1 %t.6515, %t.6510
  %t.6522 = and i1 %t.6520, %t.6521
  br i1 %t.6522, label %guard.taken.6523, label %guard.skip.6524

guard.taken.6523:                                 ; preds = %choose.missed.6443
  %t.6491 = or i64 %t.713, %t.6489
  %t.6492 = shl nuw nsw i64 %t.6491, 5
  %t.6493 = shl nuw nsw i64 %t.6490, 2
  %t.6494 = or i64 %t.6492, %t.6493
  %t.6499 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6494
  %t.6500 = bitcast i8 addrspace(3)* %t.6499 to float addrspace(3)*
  %t.6503 = load float, float addrspace(3)* %t.6500, align 4
  %t.6525 = mul i64 %out_n1, %t.6514
  %t.6526 = add i64 %out_off, %t.6519
  %t.6528 = add i64 %t.6526, %t.6525
  %t.6529 = shl i64 %t.6528, 2
  %t.6530 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6529
  %t.6531 = bitcast i8 addrspace(1)* %t.6530 to float addrspace(1)*
  store float %t.6503, float addrspace(1)* %t.6531, align 4
  br label %guard.skip.6524

guard.skip.6524:                                  ; preds = %guard.taken.6523, %choose.missed.6443
  %t.6545 = or i64 %t.6489, 68
  %t.6549 = icmp slt i64 %t.6545, %acc.box0.high.slot.0.lcssa
  %t.6554 = and i1 %t.6549, %t.6507
  %t.6558 = or i64 %t.6545, %t.739.pre-phi
  %t.6559 = icmp ult i64 %t.6558, %out_n0
  %t.6565 = and i1 %t.6559, %t.6554
  %t.6566 = and i1 %t.6520, %t.6565
  br i1 %t.6566, label %guard.taken.6567, label %choose.end.6444

guard.taken.6567:                                 ; preds = %guard.skip.6524
  %t.6533 = or i64 %t.6489, %t.713
  %t.6535 = shl nuw nsw i64 %t.6533, 5
  %t.6537 = shl nuw nsw i64 %t.6490, 2
  %t.6536 = or i64 %t.6535, %t.6537
  %t.6538 = or i64 %t.6536, 128
  %t.6543 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6538
  %t.6544 = bitcast i8 addrspace(3)* %t.6543 to float addrspace(3)*
  %t.6547 = load float, float addrspace(3)* %t.6544, align 4
  %t.6569 = mul i64 %out_n1, %t.6558
  %t.6570 = add i64 %out_off, %t.6519
  %t.6572 = add i64 %t.6570, %t.6569
  %t.6573 = shl i64 %t.6572, 2
  %t.6574 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6573
  %t.6575 = bitcast i8 addrspace(1)* %t.6574 to float addrspace(1)*
  store float %t.6547, float addrspace(1)* %t.6575, align 4
  br label %choose.end.6444

choose.end.6444:                                  ; preds = %guard.skip.6524, %guard.taken.6567, %choose.taken.6442
  %t.6581 = or i64 %t.739.pre-phi, 72
  %t.6582 = icmp ult i64 %t.6581, %out_n0
  %t.6591 = or i64 %t.739.pre-phi, 79
  %t.6592 = icmp ult i64 %t.6591, %out_n0
  %t.6599 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 72
  %t.6604 = and i1 %t.6599, %t.760
  %t.6606 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 79
  %t.6611 = and i1 %t.6606, %t.767
  %t.6613 = and i1 %t.6582, %t.746
  %t.6614 = and i1 %t.6592, %t.6613
  %t.6615 = and i1 %t.756, %t.6614
  %t.6616 = and i1 %t.6615, %t.6604
  %t.6617 = and i1 %t.6611, %t.6616
  br i1 %t.6617, label %choose.taken.6619, label %choose.missed.6620

choose.taken.6619:                                ; preds = %choose.end.6444
  %t.6632 = mul i64 %out_n1, %t.6581
  %t.6633 = add i64 %out_off, %t.745
  %t.6635 = add i64 %t.6633, %t.6632
  %t.6636 = shl i64 %t.6635, 2
  %t.6637 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6636
  %t.6638 = bitcast i8 addrspace(1)* %t.6637 to float addrspace(1)*
  %t.6640 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.6641 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.33.slot.0.lcssa, float addrspace(1)* %t.6638, <2 x i64> %t.6640, <2 x i64> %t.6641, <2 x i64> zeroinitializer)
  br label %choose.end.6621

choose.missed.6620:                               ; preds = %choose.end.6444
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6646 = shl nuw nsw i64 %t.713, 5
  %t.6650 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6646
  %t.6651 = bitcast i8 addrspace(3)* %t.6650 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.33.slot.0.lcssa, float addrspace(3)* %t.6651, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6663 = lshr i64 %t.710.pre-phi, 3
  %t.6666 = and i64 %t.6663, 3
  %t.6667 = and i64 %t.710.pre-phi, 7
  %t.6678 = or i64 %t.6666, 72
  %t.6679 = or i64 %t.713, %t.6667
  %t.6682 = icmp slt i64 %t.6678, %acc.box0.high.slot.0.lcssa
  %t.6684 = icmp slt i64 %t.6679, %acc.box1.high.slot.0.lcssa
  %t.6687 = and i1 %t.6682, %t.6684
  %t.6691 = or i64 %t.6678, %t.739.pre-phi
  %t.6692 = icmp ult i64 %t.6691, %out_n0
  %t.6696 = add nuw nsw i64 %t.6679, %t.744.pre-phi
  %t.6697 = icmp ult i64 %t.6696, %out_n1
  %t.6698 = and i1 %t.6692, %t.6687
  %t.6699 = and i1 %t.6697, %t.6698
  br i1 %t.6699, label %guard.taken.6700, label %guard.skip.6701

guard.taken.6700:                                 ; preds = %choose.missed.6620
  %t.6668 = or i64 %t.713, %t.6666
  %t.6669 = shl nuw nsw i64 %t.6668, 5
  %t.6670 = shl nuw nsw i64 %t.6667, 2
  %t.6671 = or i64 %t.6669, %t.6670
  %t.6676 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6671
  %t.6677 = bitcast i8 addrspace(3)* %t.6676 to float addrspace(3)*
  %t.6680 = load float, float addrspace(3)* %t.6677, align 4
  %t.6702 = mul i64 %out_n1, %t.6691
  %t.6703 = add i64 %out_off, %t.6696
  %t.6705 = add i64 %t.6703, %t.6702
  %t.6706 = shl i64 %t.6705, 2
  %t.6707 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6706
  %t.6708 = bitcast i8 addrspace(1)* %t.6707 to float addrspace(1)*
  store float %t.6680, float addrspace(1)* %t.6708, align 4
  br label %guard.skip.6701

guard.skip.6701:                                  ; preds = %guard.taken.6700, %choose.missed.6620
  %t.6722 = or i64 %t.6666, 76
  %t.6726 = icmp slt i64 %t.6722, %acc.box0.high.slot.0.lcssa
  %t.6731 = and i1 %t.6726, %t.6684
  %t.6735 = or i64 %t.6722, %t.739.pre-phi
  %t.6736 = icmp ult i64 %t.6735, %out_n0
  %t.6742 = and i1 %t.6736, %t.6731
  %t.6743 = and i1 %t.6697, %t.6742
  br i1 %t.6743, label %guard.taken.6744, label %choose.end.6621

guard.taken.6744:                                 ; preds = %guard.skip.6701
  %t.6710 = or i64 %t.6666, %t.713
  %t.6712 = shl nuw nsw i64 %t.6710, 5
  %t.6714 = shl nuw nsw i64 %t.6667, 2
  %t.6713 = or i64 %t.6712, %t.6714
  %t.6715 = or i64 %t.6713, 128
  %t.6720 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6715
  %t.6721 = bitcast i8 addrspace(3)* %t.6720 to float addrspace(3)*
  %t.6724 = load float, float addrspace(3)* %t.6721, align 4
  %t.6746 = mul i64 %out_n1, %t.6735
  %t.6747 = add i64 %out_off, %t.6696
  %t.6749 = add i64 %t.6747, %t.6746
  %t.6750 = shl i64 %t.6749, 2
  %t.6751 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6750
  %t.6752 = bitcast i8 addrspace(1)* %t.6751 to float addrspace(1)*
  store float %t.6724, float addrspace(1)* %t.6752, align 4
  br label %choose.end.6621

choose.end.6621:                                  ; preds = %guard.skip.6701, %guard.taken.6744, %choose.taken.6619
  %t.6781 = and i1 %t.6422, %t.1114
  %t.6788 = and i1 %t.6429, %t.1121
  %t.6790 = and i1 %t.6405, %t.1100
  %t.6791 = and i1 %t.6415, %t.6790
  %t.6792 = and i1 %t.1110, %t.6791
  %t.6793 = and i1 %t.6792, %t.6781
  %t.6794 = and i1 %t.6788, %t.6793
  br i1 %t.6794, label %choose.taken.6796, label %choose.missed.6797

choose.taken.6796:                                ; preds = %choose.end.6621
  %t.6809 = mul i64 %out_n1, %t.6404
  %t.6810 = add i64 %out_off, %t.1099
  %t.6812 = add i64 %t.6810, %t.6809
  %t.6813 = shl i64 %t.6812, 2
  %t.6814 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6813
  %t.6815 = bitcast i8 addrspace(1)* %t.6814 to float addrspace(1)*
  %t.6817 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.6818 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.34.slot.0.lcssa, float addrspace(1)* %t.6815, <2 x i64> %t.6817, <2 x i64> %t.6818, <2 x i64> zeroinitializer)
  br label %choose.end.6798

choose.missed.6797:                               ; preds = %choose.end.6621
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6823 = shl nuw nsw i64 %t.713, 5
  %t.6827 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6823
  %t.6828 = bitcast i8 addrspace(3)* %t.6827 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.34.slot.0.lcssa, float addrspace(3)* %t.6828, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.6840 = lshr i64 %t.710.pre-phi, 3
  %t.6843 = and i64 %t.6840, 3
  %t.6844 = and i64 %t.710.pre-phi, 7
  %t.6855 = or i64 %t.6843, 64
  %t.6856 = or i64 %t.732, %t.6844
  %t.6859 = icmp slt i64 %t.6855, %acc.box0.high.slot.0.lcssa
  %t.6861 = icmp slt i64 %t.6856, %acc.box1.high.slot.0.lcssa
  %t.6864 = and i1 %t.6859, %t.6861
  %t.6868 = or i64 %t.6855, %t.739.pre-phi
  %t.6869 = icmp ult i64 %t.6868, %out_n0
  %t.6873 = add nuw nsw i64 %t.6856, %t.744.pre-phi
  %t.6874 = icmp ult i64 %t.6873, %out_n1
  %t.6875 = and i1 %t.6869, %t.6864
  %t.6876 = and i1 %t.6874, %t.6875
  br i1 %t.6876, label %guard.taken.6877, label %guard.skip.6878

guard.taken.6877:                                 ; preds = %choose.missed.6797
  %t.6845 = or i64 %t.713, %t.6843
  %t.6846 = shl nuw nsw i64 %t.6845, 5
  %t.6847 = shl nuw nsw i64 %t.6844, 2
  %t.6848 = or i64 %t.6846, %t.6847
  %t.6853 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6848
  %t.6854 = bitcast i8 addrspace(3)* %t.6853 to float addrspace(3)*
  %t.6857 = load float, float addrspace(3)* %t.6854, align 4
  %t.6879 = mul i64 %out_n1, %t.6868
  %t.6880 = add i64 %out_off, %t.6873
  %t.6882 = add i64 %t.6880, %t.6879
  %t.6883 = shl i64 %t.6882, 2
  %t.6884 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6883
  %t.6885 = bitcast i8 addrspace(1)* %t.6884 to float addrspace(1)*
  store float %t.6857, float addrspace(1)* %t.6885, align 4
  br label %guard.skip.6878

guard.skip.6878:                                  ; preds = %guard.taken.6877, %choose.missed.6797
  %t.6899 = or i64 %t.6843, 68
  %t.6903 = icmp slt i64 %t.6899, %acc.box0.high.slot.0.lcssa
  %t.6908 = and i1 %t.6903, %t.6861
  %t.6912 = or i64 %t.6899, %t.739.pre-phi
  %t.6913 = icmp ult i64 %t.6912, %out_n0
  %t.6919 = and i1 %t.6913, %t.6908
  %t.6920 = and i1 %t.6874, %t.6919
  br i1 %t.6920, label %guard.taken.6921, label %choose.end.6798

guard.taken.6921:                                 ; preds = %guard.skip.6878
  %t.6887 = or i64 %t.6843, %t.713
  %t.6889 = shl nuw nsw i64 %t.6887, 5
  %t.6891 = shl nuw nsw i64 %t.6844, 2
  %t.6890 = or i64 %t.6889, %t.6891
  %t.6892 = or i64 %t.6890, 128
  %t.6897 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.6892
  %t.6898 = bitcast i8 addrspace(3)* %t.6897 to float addrspace(3)*
  %t.6901 = load float, float addrspace(3)* %t.6898, align 4
  %t.6923 = mul i64 %out_n1, %t.6912
  %t.6924 = add i64 %out_off, %t.6873
  %t.6926 = add i64 %t.6924, %t.6923
  %t.6927 = shl i64 %t.6926, 2
  %t.6928 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6927
  %t.6929 = bitcast i8 addrspace(1)* %t.6928 to float addrspace(1)*
  store float %t.6901, float addrspace(1)* %t.6929, align 4
  br label %choose.end.6798

choose.end.6798:                                  ; preds = %guard.skip.6878, %guard.taken.6921, %choose.taken.6796
  %t.6958 = and i1 %t.6599, %t.1114
  %t.6965 = and i1 %t.6606, %t.1121
  %t.6967 = and i1 %t.6582, %t.1100
  %t.6968 = and i1 %t.6592, %t.6967
  %t.6969 = and i1 %t.1110, %t.6968
  %t.6970 = and i1 %t.6969, %t.6958
  %t.6971 = and i1 %t.6965, %t.6970
  br i1 %t.6971, label %choose.taken.6973, label %choose.missed.6974

choose.taken.6973:                                ; preds = %choose.end.6798
  %t.6986 = mul i64 %out_n1, %t.6581
  %t.6987 = add i64 %out_off, %t.1099
  %t.6989 = add i64 %t.6987, %t.6986
  %t.6990 = shl i64 %t.6989, 2
  %t.6991 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6990
  %t.6992 = bitcast i8 addrspace(1)* %t.6991 to float addrspace(1)*
  %t.6994 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.6995 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.35.slot.0.lcssa, float addrspace(1)* %t.6992, <2 x i64> %t.6994, <2 x i64> %t.6995, <2 x i64> zeroinitializer)
  br label %choose.end.6975

choose.missed.6974:                               ; preds = %choose.end.6798
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7000 = shl nuw nsw i64 %t.713, 5
  %t.7004 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7000
  %t.7005 = bitcast i8 addrspace(3)* %t.7004 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.35.slot.0.lcssa, float addrspace(3)* %t.7005, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7017 = lshr i64 %t.710.pre-phi, 3
  %t.7020 = and i64 %t.7017, 3
  %t.7021 = and i64 %t.710.pre-phi, 7
  %t.7032 = or i64 %t.7020, 72
  %t.7033 = or i64 %t.732, %t.7021
  %t.7036 = icmp slt i64 %t.7032, %acc.box0.high.slot.0.lcssa
  %t.7038 = icmp slt i64 %t.7033, %acc.box1.high.slot.0.lcssa
  %t.7041 = and i1 %t.7036, %t.7038
  %t.7045 = or i64 %t.7032, %t.739.pre-phi
  %t.7046 = icmp ult i64 %t.7045, %out_n0
  %t.7050 = add nuw nsw i64 %t.7033, %t.744.pre-phi
  %t.7051 = icmp ult i64 %t.7050, %out_n1
  %t.7052 = and i1 %t.7046, %t.7041
  %t.7053 = and i1 %t.7051, %t.7052
  br i1 %t.7053, label %guard.taken.7054, label %guard.skip.7055

guard.taken.7054:                                 ; preds = %choose.missed.6974
  %t.7022 = or i64 %t.713, %t.7020
  %t.7023 = shl nuw nsw i64 %t.7022, 5
  %t.7024 = shl nuw nsw i64 %t.7021, 2
  %t.7025 = or i64 %t.7023, %t.7024
  %t.7030 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7025
  %t.7031 = bitcast i8 addrspace(3)* %t.7030 to float addrspace(3)*
  %t.7034 = load float, float addrspace(3)* %t.7031, align 4
  %t.7056 = mul i64 %out_n1, %t.7045
  %t.7057 = add i64 %out_off, %t.7050
  %t.7059 = add i64 %t.7057, %t.7056
  %t.7060 = shl i64 %t.7059, 2
  %t.7061 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7060
  %t.7062 = bitcast i8 addrspace(1)* %t.7061 to float addrspace(1)*
  store float %t.7034, float addrspace(1)* %t.7062, align 4
  br label %guard.skip.7055

guard.skip.7055:                                  ; preds = %guard.taken.7054, %choose.missed.6974
  %t.7076 = or i64 %t.7020, 76
  %t.7080 = icmp slt i64 %t.7076, %acc.box0.high.slot.0.lcssa
  %t.7085 = and i1 %t.7080, %t.7038
  %t.7089 = or i64 %t.7076, %t.739.pre-phi
  %t.7090 = icmp ult i64 %t.7089, %out_n0
  %t.7096 = and i1 %t.7090, %t.7085
  %t.7097 = and i1 %t.7051, %t.7096
  br i1 %t.7097, label %guard.taken.7098, label %choose.end.6975

guard.taken.7098:                                 ; preds = %guard.skip.7055
  %t.7064 = or i64 %t.7020, %t.713
  %t.7066 = shl nuw nsw i64 %t.7064, 5
  %t.7068 = shl nuw nsw i64 %t.7021, 2
  %t.7067 = or i64 %t.7066, %t.7068
  %t.7069 = or i64 %t.7067, 128
  %t.7074 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7069
  %t.7075 = bitcast i8 addrspace(3)* %t.7074 to float addrspace(3)*
  %t.7078 = load float, float addrspace(3)* %t.7075, align 4
  %t.7100 = mul i64 %out_n1, %t.7089
  %t.7101 = add i64 %out_off, %t.7050
  %t.7103 = add i64 %t.7101, %t.7100
  %t.7104 = shl i64 %t.7103, 2
  %t.7105 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7104
  %t.7106 = bitcast i8 addrspace(1)* %t.7105 to float addrspace(1)*
  store float %t.7078, float addrspace(1)* %t.7106, align 4
  br label %choose.end.6975

choose.end.6975:                                  ; preds = %guard.skip.7055, %guard.taken.7098, %choose.taken.6973
  %t.7135 = and i1 %t.6422, %t.1468
  %t.7142 = and i1 %t.6429, %t.1475
  %t.7144 = and i1 %t.6405, %t.1454
  %t.7145 = and i1 %t.6415, %t.7144
  %t.7146 = and i1 %t.1464, %t.7145
  %t.7147 = and i1 %t.7146, %t.7135
  %t.7148 = and i1 %t.7142, %t.7147
  br i1 %t.7148, label %choose.taken.7150, label %choose.missed.7151

choose.taken.7150:                                ; preds = %choose.end.6975
  %t.7163 = mul i64 %out_n1, %t.6404
  %t.7164 = add i64 %out_off, %t.1453
  %t.7166 = add i64 %t.7164, %t.7163
  %t.7167 = shl i64 %t.7166, 2
  %t.7168 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7167
  %t.7169 = bitcast i8 addrspace(1)* %t.7168 to float addrspace(1)*
  %t.7171 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.7172 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.36.slot.0.lcssa, float addrspace(1)* %t.7169, <2 x i64> %t.7171, <2 x i64> %t.7172, <2 x i64> zeroinitializer)
  br label %choose.end.7152

choose.missed.7151:                               ; preds = %choose.end.6975
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7177 = shl nuw nsw i64 %t.713, 5
  %t.7181 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7177
  %t.7182 = bitcast i8 addrspace(3)* %t.7181 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.36.slot.0.lcssa, float addrspace(3)* %t.7182, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7194 = lshr i64 %t.710.pre-phi, 3
  %t.7197 = and i64 %t.7194, 3
  %t.7198 = and i64 %t.710.pre-phi, 7
  %t.7209 = or i64 %t.7197, 64
  %t.7210 = or i64 %t.733, %t.7198
  %t.7213 = icmp slt i64 %t.7209, %acc.box0.high.slot.0.lcssa
  %t.7215 = icmp slt i64 %t.7210, %acc.box1.high.slot.0.lcssa
  %t.7218 = and i1 %t.7213, %t.7215
  %t.7222 = or i64 %t.7209, %t.739.pre-phi
  %t.7223 = icmp ult i64 %t.7222, %out_n0
  %t.7227 = add nuw nsw i64 %t.7210, %t.744.pre-phi
  %t.7228 = icmp ult i64 %t.7227, %out_n1
  %t.7229 = and i1 %t.7223, %t.7218
  %t.7230 = and i1 %t.7228, %t.7229
  br i1 %t.7230, label %guard.taken.7231, label %guard.skip.7232

guard.taken.7231:                                 ; preds = %choose.missed.7151
  %t.7199 = or i64 %t.713, %t.7197
  %t.7200 = shl nuw nsw i64 %t.7199, 5
  %t.7201 = shl nuw nsw i64 %t.7198, 2
  %t.7202 = or i64 %t.7200, %t.7201
  %t.7207 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7202
  %t.7208 = bitcast i8 addrspace(3)* %t.7207 to float addrspace(3)*
  %t.7211 = load float, float addrspace(3)* %t.7208, align 4
  %t.7233 = mul i64 %out_n1, %t.7222
  %t.7234 = add i64 %out_off, %t.7227
  %t.7236 = add i64 %t.7234, %t.7233
  %t.7237 = shl i64 %t.7236, 2
  %t.7238 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7237
  %t.7239 = bitcast i8 addrspace(1)* %t.7238 to float addrspace(1)*
  store float %t.7211, float addrspace(1)* %t.7239, align 4
  br label %guard.skip.7232

guard.skip.7232:                                  ; preds = %guard.taken.7231, %choose.missed.7151
  %t.7253 = or i64 %t.7197, 68
  %t.7257 = icmp slt i64 %t.7253, %acc.box0.high.slot.0.lcssa
  %t.7262 = and i1 %t.7257, %t.7215
  %t.7266 = or i64 %t.7253, %t.739.pre-phi
  %t.7267 = icmp ult i64 %t.7266, %out_n0
  %t.7273 = and i1 %t.7267, %t.7262
  %t.7274 = and i1 %t.7228, %t.7273
  br i1 %t.7274, label %guard.taken.7275, label %choose.end.7152

guard.taken.7275:                                 ; preds = %guard.skip.7232
  %t.7241 = or i64 %t.7197, %t.713
  %t.7243 = shl nuw nsw i64 %t.7241, 5
  %t.7245 = shl nuw nsw i64 %t.7198, 2
  %t.7244 = or i64 %t.7243, %t.7245
  %t.7246 = or i64 %t.7244, 128
  %t.7251 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7246
  %t.7252 = bitcast i8 addrspace(3)* %t.7251 to float addrspace(3)*
  %t.7255 = load float, float addrspace(3)* %t.7252, align 4
  %t.7277 = mul i64 %out_n1, %t.7266
  %t.7278 = add i64 %out_off, %t.7227
  %t.7280 = add i64 %t.7278, %t.7277
  %t.7281 = shl i64 %t.7280, 2
  %t.7282 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7281
  %t.7283 = bitcast i8 addrspace(1)* %t.7282 to float addrspace(1)*
  store float %t.7255, float addrspace(1)* %t.7283, align 4
  br label %choose.end.7152

choose.end.7152:                                  ; preds = %guard.skip.7232, %guard.taken.7275, %choose.taken.7150
  %t.7312 = and i1 %t.6599, %t.1468
  %t.7319 = and i1 %t.6606, %t.1475
  %t.7321 = and i1 %t.6582, %t.1454
  %t.7322 = and i1 %t.6592, %t.7321
  %t.7323 = and i1 %t.1464, %t.7322
  %t.7324 = and i1 %t.7323, %t.7312
  %t.7325 = and i1 %t.7319, %t.7324
  br i1 %t.7325, label %choose.taken.7327, label %choose.missed.7328

choose.taken.7327:                                ; preds = %choose.end.7152
  %t.7340 = mul i64 %out_n1, %t.6581
  %t.7341 = add i64 %out_off, %t.1453
  %t.7343 = add i64 %t.7341, %t.7340
  %t.7344 = shl i64 %t.7343, 2
  %t.7345 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7344
  %t.7346 = bitcast i8 addrspace(1)* %t.7345 to float addrspace(1)*
  %t.7348 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.7349 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.37.slot.0.lcssa, float addrspace(1)* %t.7346, <2 x i64> %t.7348, <2 x i64> %t.7349, <2 x i64> zeroinitializer)
  br label %choose.end.7329

choose.missed.7328:                               ; preds = %choose.end.7152
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7354 = shl nuw nsw i64 %t.713, 5
  %t.7358 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7354
  %t.7359 = bitcast i8 addrspace(3)* %t.7358 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.37.slot.0.lcssa, float addrspace(3)* %t.7359, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7371 = lshr i64 %t.710.pre-phi, 3
  %t.7374 = and i64 %t.7371, 3
  %t.7375 = and i64 %t.710.pre-phi, 7
  %t.7386 = or i64 %t.7374, 72
  %t.7387 = or i64 %t.733, %t.7375
  %t.7390 = icmp slt i64 %t.7386, %acc.box0.high.slot.0.lcssa
  %t.7392 = icmp slt i64 %t.7387, %acc.box1.high.slot.0.lcssa
  %t.7395 = and i1 %t.7390, %t.7392
  %t.7399 = or i64 %t.7386, %t.739.pre-phi
  %t.7400 = icmp ult i64 %t.7399, %out_n0
  %t.7404 = add nuw nsw i64 %t.7387, %t.744.pre-phi
  %t.7405 = icmp ult i64 %t.7404, %out_n1
  %t.7406 = and i1 %t.7400, %t.7395
  %t.7407 = and i1 %t.7405, %t.7406
  br i1 %t.7407, label %guard.taken.7408, label %guard.skip.7409

guard.taken.7408:                                 ; preds = %choose.missed.7328
  %t.7376 = or i64 %t.713, %t.7374
  %t.7377 = shl nuw nsw i64 %t.7376, 5
  %t.7378 = shl nuw nsw i64 %t.7375, 2
  %t.7379 = or i64 %t.7377, %t.7378
  %t.7384 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7379
  %t.7385 = bitcast i8 addrspace(3)* %t.7384 to float addrspace(3)*
  %t.7388 = load float, float addrspace(3)* %t.7385, align 4
  %t.7410 = mul i64 %out_n1, %t.7399
  %t.7411 = add i64 %out_off, %t.7404
  %t.7413 = add i64 %t.7411, %t.7410
  %t.7414 = shl i64 %t.7413, 2
  %t.7415 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7414
  %t.7416 = bitcast i8 addrspace(1)* %t.7415 to float addrspace(1)*
  store float %t.7388, float addrspace(1)* %t.7416, align 4
  br label %guard.skip.7409

guard.skip.7409:                                  ; preds = %guard.taken.7408, %choose.missed.7328
  %t.7430 = or i64 %t.7374, 76
  %t.7434 = icmp slt i64 %t.7430, %acc.box0.high.slot.0.lcssa
  %t.7439 = and i1 %t.7434, %t.7392
  %t.7443 = or i64 %t.7430, %t.739.pre-phi
  %t.7444 = icmp ult i64 %t.7443, %out_n0
  %t.7450 = and i1 %t.7444, %t.7439
  %t.7451 = and i1 %t.7405, %t.7450
  br i1 %t.7451, label %guard.taken.7452, label %choose.end.7329

guard.taken.7452:                                 ; preds = %guard.skip.7409
  %t.7418 = or i64 %t.7374, %t.713
  %t.7420 = shl nuw nsw i64 %t.7418, 5
  %t.7422 = shl nuw nsw i64 %t.7375, 2
  %t.7421 = or i64 %t.7420, %t.7422
  %t.7423 = or i64 %t.7421, 128
  %t.7428 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7423
  %t.7429 = bitcast i8 addrspace(3)* %t.7428 to float addrspace(3)*
  %t.7432 = load float, float addrspace(3)* %t.7429, align 4
  %t.7454 = mul i64 %out_n1, %t.7443
  %t.7455 = add i64 %out_off, %t.7404
  %t.7457 = add i64 %t.7455, %t.7454
  %t.7458 = shl i64 %t.7457, 2
  %t.7459 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7458
  %t.7460 = bitcast i8 addrspace(1)* %t.7459 to float addrspace(1)*
  store float %t.7432, float addrspace(1)* %t.7460, align 4
  br label %choose.end.7329

choose.end.7329:                                  ; preds = %guard.skip.7409, %guard.taken.7452, %choose.taken.7327
  %t.7489 = and i1 %t.6422, %t.1822
  %t.7496 = and i1 %t.6429, %t.1829
  %t.7498 = and i1 %t.6405, %t.1808
  %t.7499 = and i1 %t.6415, %t.7498
  %t.7500 = and i1 %t.1818, %t.7499
  %t.7501 = and i1 %t.7500, %t.7489
  %t.7502 = and i1 %t.7496, %t.7501
  br i1 %t.7502, label %choose.taken.7504, label %choose.missed.7505

choose.taken.7504:                                ; preds = %choose.end.7329
  %t.7517 = mul i64 %out_n1, %t.6404
  %t.7518 = add i64 %out_off, %t.1807
  %t.7520 = add i64 %t.7518, %t.7517
  %t.7521 = shl i64 %t.7520, 2
  %t.7522 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7521
  %t.7523 = bitcast i8 addrspace(1)* %t.7522 to float addrspace(1)*
  %t.7525 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.7526 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.38.slot.0.lcssa, float addrspace(1)* %t.7523, <2 x i64> %t.7525, <2 x i64> %t.7526, <2 x i64> zeroinitializer)
  br label %choose.end.7506

choose.missed.7505:                               ; preds = %choose.end.7329
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7531 = shl nuw nsw i64 %t.713, 5
  %t.7535 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7531
  %t.7536 = bitcast i8 addrspace(3)* %t.7535 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.38.slot.0.lcssa, float addrspace(3)* %t.7536, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7548 = lshr i64 %t.710.pre-phi, 3
  %t.7551 = and i64 %t.7548, 3
  %t.7552 = and i64 %t.710.pre-phi, 7
  %t.7563 = or i64 %t.7551, 64
  %t.7564 = or i64 %t.734, %t.7552
  %t.7567 = icmp slt i64 %t.7563, %acc.box0.high.slot.0.lcssa
  %t.7569 = icmp slt i64 %t.7564, %acc.box1.high.slot.0.lcssa
  %t.7572 = and i1 %t.7567, %t.7569
  %t.7576 = or i64 %t.7563, %t.739.pre-phi
  %t.7577 = icmp ult i64 %t.7576, %out_n0
  %t.7581 = add nuw nsw i64 %t.7564, %t.744.pre-phi
  %t.7582 = icmp ult i64 %t.7581, %out_n1
  %t.7583 = and i1 %t.7577, %t.7572
  %t.7584 = and i1 %t.7582, %t.7583
  br i1 %t.7584, label %guard.taken.7585, label %guard.skip.7586

guard.taken.7585:                                 ; preds = %choose.missed.7505
  %t.7553 = or i64 %t.713, %t.7551
  %t.7554 = shl nuw nsw i64 %t.7553, 5
  %t.7555 = shl nuw nsw i64 %t.7552, 2
  %t.7556 = or i64 %t.7554, %t.7555
  %t.7561 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7556
  %t.7562 = bitcast i8 addrspace(3)* %t.7561 to float addrspace(3)*
  %t.7565 = load float, float addrspace(3)* %t.7562, align 4
  %t.7587 = mul i64 %out_n1, %t.7576
  %t.7588 = add i64 %out_off, %t.7581
  %t.7590 = add i64 %t.7588, %t.7587
  %t.7591 = shl i64 %t.7590, 2
  %t.7592 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7591
  %t.7593 = bitcast i8 addrspace(1)* %t.7592 to float addrspace(1)*
  store float %t.7565, float addrspace(1)* %t.7593, align 4
  br label %guard.skip.7586

guard.skip.7586:                                  ; preds = %guard.taken.7585, %choose.missed.7505
  %t.7607 = or i64 %t.7551, 68
  %t.7611 = icmp slt i64 %t.7607, %acc.box0.high.slot.0.lcssa
  %t.7616 = and i1 %t.7611, %t.7569
  %t.7620 = or i64 %t.7607, %t.739.pre-phi
  %t.7621 = icmp ult i64 %t.7620, %out_n0
  %t.7627 = and i1 %t.7621, %t.7616
  %t.7628 = and i1 %t.7582, %t.7627
  br i1 %t.7628, label %guard.taken.7629, label %choose.end.7506

guard.taken.7629:                                 ; preds = %guard.skip.7586
  %t.7595 = or i64 %t.7551, %t.713
  %t.7597 = shl nuw nsw i64 %t.7595, 5
  %t.7599 = shl nuw nsw i64 %t.7552, 2
  %t.7598 = or i64 %t.7597, %t.7599
  %t.7600 = or i64 %t.7598, 128
  %t.7605 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7600
  %t.7606 = bitcast i8 addrspace(3)* %t.7605 to float addrspace(3)*
  %t.7609 = load float, float addrspace(3)* %t.7606, align 4
  %t.7631 = mul i64 %out_n1, %t.7620
  %t.7632 = add i64 %out_off, %t.7581
  %t.7634 = add i64 %t.7632, %t.7631
  %t.7635 = shl i64 %t.7634, 2
  %t.7636 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7635
  %t.7637 = bitcast i8 addrspace(1)* %t.7636 to float addrspace(1)*
  store float %t.7609, float addrspace(1)* %t.7637, align 4
  br label %choose.end.7506

choose.end.7506:                                  ; preds = %guard.skip.7586, %guard.taken.7629, %choose.taken.7504
  %t.7666 = and i1 %t.6599, %t.1822
  %t.7673 = and i1 %t.6606, %t.1829
  %t.7675 = and i1 %t.6582, %t.1808
  %t.7676 = and i1 %t.6592, %t.7675
  %t.7677 = and i1 %t.1818, %t.7676
  %t.7678 = and i1 %t.7677, %t.7666
  %t.7679 = and i1 %t.7673, %t.7678
  br i1 %t.7679, label %choose.taken.7681, label %choose.missed.7682

choose.taken.7681:                                ; preds = %choose.end.7506
  %t.7694 = mul i64 %out_n1, %t.6581
  %t.7695 = add i64 %out_off, %t.1807
  %t.7697 = add i64 %t.7695, %t.7694
  %t.7698 = shl i64 %t.7697, 2
  %t.7699 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7698
  %t.7700 = bitcast i8 addrspace(1)* %t.7699 to float addrspace(1)*
  %t.7702 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.7703 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.39.slot.0.lcssa, float addrspace(1)* %t.7700, <2 x i64> %t.7702, <2 x i64> %t.7703, <2 x i64> zeroinitializer)
  br label %choose.end.7683

choose.missed.7682:                               ; preds = %choose.end.7506
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7708 = shl nuw nsw i64 %t.713, 5
  %t.7712 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7708
  %t.7713 = bitcast i8 addrspace(3)* %t.7712 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.39.slot.0.lcssa, float addrspace(3)* %t.7713, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7725 = lshr i64 %t.710.pre-phi, 3
  %t.7728 = and i64 %t.7725, 3
  %t.7729 = and i64 %t.710.pre-phi, 7
  %t.7740 = or i64 %t.7728, 72
  %t.7741 = or i64 %t.734, %t.7729
  %t.7744 = icmp slt i64 %t.7740, %acc.box0.high.slot.0.lcssa
  %t.7746 = icmp slt i64 %t.7741, %acc.box1.high.slot.0.lcssa
  %t.7749 = and i1 %t.7744, %t.7746
  %t.7753 = or i64 %t.7740, %t.739.pre-phi
  %t.7754 = icmp ult i64 %t.7753, %out_n0
  %t.7758 = add nuw nsw i64 %t.7741, %t.744.pre-phi
  %t.7759 = icmp ult i64 %t.7758, %out_n1
  %t.7760 = and i1 %t.7754, %t.7749
  %t.7761 = and i1 %t.7759, %t.7760
  br i1 %t.7761, label %guard.taken.7762, label %guard.skip.7763

guard.taken.7762:                                 ; preds = %choose.missed.7682
  %t.7730 = or i64 %t.713, %t.7728
  %t.7731 = shl nuw nsw i64 %t.7730, 5
  %t.7732 = shl nuw nsw i64 %t.7729, 2
  %t.7733 = or i64 %t.7731, %t.7732
  %t.7738 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7733
  %t.7739 = bitcast i8 addrspace(3)* %t.7738 to float addrspace(3)*
  %t.7742 = load float, float addrspace(3)* %t.7739, align 4
  %t.7764 = mul i64 %out_n1, %t.7753
  %t.7765 = add i64 %out_off, %t.7758
  %t.7767 = add i64 %t.7765, %t.7764
  %t.7768 = shl i64 %t.7767, 2
  %t.7769 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7768
  %t.7770 = bitcast i8 addrspace(1)* %t.7769 to float addrspace(1)*
  store float %t.7742, float addrspace(1)* %t.7770, align 4
  br label %guard.skip.7763

guard.skip.7763:                                  ; preds = %guard.taken.7762, %choose.missed.7682
  %t.7784 = or i64 %t.7728, 76
  %t.7788 = icmp slt i64 %t.7784, %acc.box0.high.slot.0.lcssa
  %t.7793 = and i1 %t.7788, %t.7746
  %t.7797 = or i64 %t.7784, %t.739.pre-phi
  %t.7798 = icmp ult i64 %t.7797, %out_n0
  %t.7804 = and i1 %t.7798, %t.7793
  %t.7805 = and i1 %t.7759, %t.7804
  br i1 %t.7805, label %guard.taken.7806, label %choose.end.7683

guard.taken.7806:                                 ; preds = %guard.skip.7763
  %t.7772 = or i64 %t.7728, %t.713
  %t.7774 = shl nuw nsw i64 %t.7772, 5
  %t.7776 = shl nuw nsw i64 %t.7729, 2
  %t.7775 = or i64 %t.7774, %t.7776
  %t.7777 = or i64 %t.7775, 128
  %t.7782 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7777
  %t.7783 = bitcast i8 addrspace(3)* %t.7782 to float addrspace(3)*
  %t.7786 = load float, float addrspace(3)* %t.7783, align 4
  %t.7808 = mul i64 %out_n1, %t.7797
  %t.7809 = add i64 %out_off, %t.7758
  %t.7811 = add i64 %t.7809, %t.7808
  %t.7812 = shl i64 %t.7811, 2
  %t.7813 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7812
  %t.7814 = bitcast i8 addrspace(1)* %t.7813 to float addrspace(1)*
  store float %t.7786, float addrspace(1)* %t.7814, align 4
  br label %choose.end.7683

choose.end.7683:                                  ; preds = %guard.skip.7763, %guard.taken.7806, %choose.taken.7681
  %t.7820 = or i64 %t.739.pre-phi, 80
  %t.7821 = icmp ult i64 %t.7820, %out_n0
  %t.7830 = or i64 %t.739.pre-phi, 87
  %t.7831 = icmp ult i64 %t.7830, %out_n0
  %t.7838 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 80
  %t.7843 = and i1 %t.7838, %t.760
  %t.7845 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 87
  %t.7850 = and i1 %t.7845, %t.767
  %t.7852 = and i1 %t.7821, %t.746
  %t.7853 = and i1 %t.7831, %t.7852
  %t.7854 = and i1 %t.756, %t.7853
  %t.7855 = and i1 %t.7854, %t.7843
  %t.7856 = and i1 %t.7850, %t.7855
  br i1 %t.7856, label %choose.taken.7858, label %choose.missed.7859

choose.taken.7858:                                ; preds = %choose.end.7683
  %t.7871 = mul i64 %out_n1, %t.7820
  %t.7872 = add i64 %out_off, %t.745
  %t.7874 = add i64 %t.7872, %t.7871
  %t.7875 = shl i64 %t.7874, 2
  %t.7876 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7875
  %t.7877 = bitcast i8 addrspace(1)* %t.7876 to float addrspace(1)*
  %t.7879 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.7880 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.40.slot.0.lcssa, float addrspace(1)* %t.7877, <2 x i64> %t.7879, <2 x i64> %t.7880, <2 x i64> zeroinitializer)
  br label %choose.end.7860

choose.missed.7859:                               ; preds = %choose.end.7683
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7885 = shl nuw nsw i64 %t.713, 5
  %t.7889 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7885
  %t.7890 = bitcast i8 addrspace(3)* %t.7889 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.40.slot.0.lcssa, float addrspace(3)* %t.7890, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.7902 = lshr i64 %t.710.pre-phi, 3
  %t.7905 = and i64 %t.7902, 3
  %t.7906 = and i64 %t.710.pre-phi, 7
  %t.7917 = or i64 %t.7905, 80
  %t.7918 = or i64 %t.713, %t.7906
  %t.7921 = icmp slt i64 %t.7917, %acc.box0.high.slot.0.lcssa
  %t.7923 = icmp slt i64 %t.7918, %acc.box1.high.slot.0.lcssa
  %t.7926 = and i1 %t.7921, %t.7923
  %t.7930 = or i64 %t.7917, %t.739.pre-phi
  %t.7931 = icmp ult i64 %t.7930, %out_n0
  %t.7935 = add nuw nsw i64 %t.7918, %t.744.pre-phi
  %t.7936 = icmp ult i64 %t.7935, %out_n1
  %t.7937 = and i1 %t.7931, %t.7926
  %t.7938 = and i1 %t.7936, %t.7937
  br i1 %t.7938, label %guard.taken.7939, label %guard.skip.7940

guard.taken.7939:                                 ; preds = %choose.missed.7859
  %t.7907 = or i64 %t.713, %t.7905
  %t.7908 = shl nuw nsw i64 %t.7907, 5
  %t.7909 = shl nuw nsw i64 %t.7906, 2
  %t.7910 = or i64 %t.7908, %t.7909
  %t.7915 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7910
  %t.7916 = bitcast i8 addrspace(3)* %t.7915 to float addrspace(3)*
  %t.7919 = load float, float addrspace(3)* %t.7916, align 4
  %t.7941 = mul i64 %out_n1, %t.7930
  %t.7942 = add i64 %out_off, %t.7935
  %t.7944 = add i64 %t.7942, %t.7941
  %t.7945 = shl i64 %t.7944, 2
  %t.7946 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7945
  %t.7947 = bitcast i8 addrspace(1)* %t.7946 to float addrspace(1)*
  store float %t.7919, float addrspace(1)* %t.7947, align 4
  br label %guard.skip.7940

guard.skip.7940:                                  ; preds = %guard.taken.7939, %choose.missed.7859
  %t.7961 = or i64 %t.7905, 84
  %t.7965 = icmp slt i64 %t.7961, %acc.box0.high.slot.0.lcssa
  %t.7970 = and i1 %t.7965, %t.7923
  %t.7974 = or i64 %t.7961, %t.739.pre-phi
  %t.7975 = icmp ult i64 %t.7974, %out_n0
  %t.7981 = and i1 %t.7975, %t.7970
  %t.7982 = and i1 %t.7936, %t.7981
  br i1 %t.7982, label %guard.taken.7983, label %choose.end.7860

guard.taken.7983:                                 ; preds = %guard.skip.7940
  %t.7949 = or i64 %t.7905, %t.713
  %t.7951 = shl nuw nsw i64 %t.7949, 5
  %t.7953 = shl nuw nsw i64 %t.7906, 2
  %t.7952 = or i64 %t.7951, %t.7953
  %t.7954 = or i64 %t.7952, 128
  %t.7959 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.7954
  %t.7960 = bitcast i8 addrspace(3)* %t.7959 to float addrspace(3)*
  %t.7963 = load float, float addrspace(3)* %t.7960, align 4
  %t.7985 = mul i64 %out_n1, %t.7974
  %t.7986 = add i64 %out_off, %t.7935
  %t.7988 = add i64 %t.7986, %t.7985
  %t.7989 = shl i64 %t.7988, 2
  %t.7990 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7989
  %t.7991 = bitcast i8 addrspace(1)* %t.7990 to float addrspace(1)*
  store float %t.7963, float addrspace(1)* %t.7991, align 4
  br label %choose.end.7860

choose.end.7860:                                  ; preds = %guard.skip.7940, %guard.taken.7983, %choose.taken.7858
  %t.7997 = or i64 %t.739.pre-phi, 88
  %t.7998 = icmp ult i64 %t.7997, %out_n0
  %t.8007 = or i64 %t.739.pre-phi, 95
  %t.8008 = icmp ult i64 %t.8007, %out_n0
  %t.8015 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 88
  %t.8020 = and i1 %t.8015, %t.760
  %t.8022 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 95
  %t.8027 = and i1 %t.8022, %t.767
  %t.8029 = and i1 %t.7998, %t.746
  %t.8030 = and i1 %t.8008, %t.8029
  %t.8031 = and i1 %t.756, %t.8030
  %t.8032 = and i1 %t.8031, %t.8020
  %t.8033 = and i1 %t.8027, %t.8032
  br i1 %t.8033, label %choose.taken.8035, label %choose.missed.8036

choose.taken.8035:                                ; preds = %choose.end.7860
  %t.8048 = mul i64 %out_n1, %t.7997
  %t.8049 = add i64 %out_off, %t.745
  %t.8051 = add i64 %t.8049, %t.8048
  %t.8052 = shl i64 %t.8051, 2
  %t.8053 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8052
  %t.8054 = bitcast i8 addrspace(1)* %t.8053 to float addrspace(1)*
  %t.8056 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.8057 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.41.slot.0.lcssa, float addrspace(1)* %t.8054, <2 x i64> %t.8056, <2 x i64> %t.8057, <2 x i64> zeroinitializer)
  br label %choose.end.8037

choose.missed.8036:                               ; preds = %choose.end.7860
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8062 = shl nuw nsw i64 %t.713, 5
  %t.8066 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8062
  %t.8067 = bitcast i8 addrspace(3)* %t.8066 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.41.slot.0.lcssa, float addrspace(3)* %t.8067, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8079 = lshr i64 %t.710.pre-phi, 3
  %t.8082 = and i64 %t.8079, 3
  %t.8083 = and i64 %t.710.pre-phi, 7
  %t.8094 = or i64 %t.8082, 88
  %t.8095 = or i64 %t.713, %t.8083
  %t.8098 = icmp slt i64 %t.8094, %acc.box0.high.slot.0.lcssa
  %t.8100 = icmp slt i64 %t.8095, %acc.box1.high.slot.0.lcssa
  %t.8103 = and i1 %t.8098, %t.8100
  %t.8107 = or i64 %t.8094, %t.739.pre-phi
  %t.8108 = icmp ult i64 %t.8107, %out_n0
  %t.8112 = add nuw nsw i64 %t.8095, %t.744.pre-phi
  %t.8113 = icmp ult i64 %t.8112, %out_n1
  %t.8114 = and i1 %t.8108, %t.8103
  %t.8115 = and i1 %t.8113, %t.8114
  br i1 %t.8115, label %guard.taken.8116, label %guard.skip.8117

guard.taken.8116:                                 ; preds = %choose.missed.8036
  %t.8084 = or i64 %t.713, %t.8082
  %t.8085 = shl nuw nsw i64 %t.8084, 5
  %t.8086 = shl nuw nsw i64 %t.8083, 2
  %t.8087 = or i64 %t.8085, %t.8086
  %t.8092 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8087
  %t.8093 = bitcast i8 addrspace(3)* %t.8092 to float addrspace(3)*
  %t.8096 = load float, float addrspace(3)* %t.8093, align 4
  %t.8118 = mul i64 %out_n1, %t.8107
  %t.8119 = add i64 %out_off, %t.8112
  %t.8121 = add i64 %t.8119, %t.8118
  %t.8122 = shl i64 %t.8121, 2
  %t.8123 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8122
  %t.8124 = bitcast i8 addrspace(1)* %t.8123 to float addrspace(1)*
  store float %t.8096, float addrspace(1)* %t.8124, align 4
  br label %guard.skip.8117

guard.skip.8117:                                  ; preds = %guard.taken.8116, %choose.missed.8036
  %t.8138 = or i64 %t.8082, 92
  %t.8142 = icmp slt i64 %t.8138, %acc.box0.high.slot.0.lcssa
  %t.8147 = and i1 %t.8142, %t.8100
  %t.8151 = or i64 %t.8138, %t.739.pre-phi
  %t.8152 = icmp ult i64 %t.8151, %out_n0
  %t.8158 = and i1 %t.8152, %t.8147
  %t.8159 = and i1 %t.8113, %t.8158
  br i1 %t.8159, label %guard.taken.8160, label %choose.end.8037

guard.taken.8160:                                 ; preds = %guard.skip.8117
  %t.8126 = or i64 %t.8082, %t.713
  %t.8128 = shl nuw nsw i64 %t.8126, 5
  %t.8130 = shl nuw nsw i64 %t.8083, 2
  %t.8129 = or i64 %t.8128, %t.8130
  %t.8131 = or i64 %t.8129, 128
  %t.8136 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8131
  %t.8137 = bitcast i8 addrspace(3)* %t.8136 to float addrspace(3)*
  %t.8140 = load float, float addrspace(3)* %t.8137, align 4
  %t.8162 = mul i64 %out_n1, %t.8151
  %t.8163 = add i64 %out_off, %t.8112
  %t.8165 = add i64 %t.8163, %t.8162
  %t.8166 = shl i64 %t.8165, 2
  %t.8167 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8166
  %t.8168 = bitcast i8 addrspace(1)* %t.8167 to float addrspace(1)*
  store float %t.8140, float addrspace(1)* %t.8168, align 4
  br label %choose.end.8037

choose.end.8037:                                  ; preds = %guard.skip.8117, %guard.taken.8160, %choose.taken.8035
  %t.8197 = and i1 %t.7838, %t.1114
  %t.8204 = and i1 %t.7845, %t.1121
  %t.8206 = and i1 %t.7821, %t.1100
  %t.8207 = and i1 %t.7831, %t.8206
  %t.8208 = and i1 %t.1110, %t.8207
  %t.8209 = and i1 %t.8208, %t.8197
  %t.8210 = and i1 %t.8204, %t.8209
  br i1 %t.8210, label %choose.taken.8212, label %choose.missed.8213

choose.taken.8212:                                ; preds = %choose.end.8037
  %t.8225 = mul i64 %out_n1, %t.7820
  %t.8226 = add i64 %out_off, %t.1099
  %t.8228 = add i64 %t.8226, %t.8225
  %t.8229 = shl i64 %t.8228, 2
  %t.8230 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8229
  %t.8231 = bitcast i8 addrspace(1)* %t.8230 to float addrspace(1)*
  %t.8233 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.8234 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.42.slot.0.lcssa, float addrspace(1)* %t.8231, <2 x i64> %t.8233, <2 x i64> %t.8234, <2 x i64> zeroinitializer)
  br label %choose.end.8214

choose.missed.8213:                               ; preds = %choose.end.8037
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8239 = shl nuw nsw i64 %t.713, 5
  %t.8243 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8239
  %t.8244 = bitcast i8 addrspace(3)* %t.8243 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.42.slot.0.lcssa, float addrspace(3)* %t.8244, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8256 = lshr i64 %t.710.pre-phi, 3
  %t.8259 = and i64 %t.8256, 3
  %t.8260 = and i64 %t.710.pre-phi, 7
  %t.8271 = or i64 %t.8259, 80
  %t.8272 = or i64 %t.732, %t.8260
  %t.8275 = icmp slt i64 %t.8271, %acc.box0.high.slot.0.lcssa
  %t.8277 = icmp slt i64 %t.8272, %acc.box1.high.slot.0.lcssa
  %t.8280 = and i1 %t.8275, %t.8277
  %t.8284 = or i64 %t.8271, %t.739.pre-phi
  %t.8285 = icmp ult i64 %t.8284, %out_n0
  %t.8289 = add nuw nsw i64 %t.8272, %t.744.pre-phi
  %t.8290 = icmp ult i64 %t.8289, %out_n1
  %t.8291 = and i1 %t.8285, %t.8280
  %t.8292 = and i1 %t.8290, %t.8291
  br i1 %t.8292, label %guard.taken.8293, label %guard.skip.8294

guard.taken.8293:                                 ; preds = %choose.missed.8213
  %t.8261 = or i64 %t.713, %t.8259
  %t.8262 = shl nuw nsw i64 %t.8261, 5
  %t.8263 = shl nuw nsw i64 %t.8260, 2
  %t.8264 = or i64 %t.8262, %t.8263
  %t.8269 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8264
  %t.8270 = bitcast i8 addrspace(3)* %t.8269 to float addrspace(3)*
  %t.8273 = load float, float addrspace(3)* %t.8270, align 4
  %t.8295 = mul i64 %out_n1, %t.8284
  %t.8296 = add i64 %out_off, %t.8289
  %t.8298 = add i64 %t.8296, %t.8295
  %t.8299 = shl i64 %t.8298, 2
  %t.8300 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8299
  %t.8301 = bitcast i8 addrspace(1)* %t.8300 to float addrspace(1)*
  store float %t.8273, float addrspace(1)* %t.8301, align 4
  br label %guard.skip.8294

guard.skip.8294:                                  ; preds = %guard.taken.8293, %choose.missed.8213
  %t.8315 = or i64 %t.8259, 84
  %t.8319 = icmp slt i64 %t.8315, %acc.box0.high.slot.0.lcssa
  %t.8324 = and i1 %t.8319, %t.8277
  %t.8328 = or i64 %t.8315, %t.739.pre-phi
  %t.8329 = icmp ult i64 %t.8328, %out_n0
  %t.8335 = and i1 %t.8329, %t.8324
  %t.8336 = and i1 %t.8290, %t.8335
  br i1 %t.8336, label %guard.taken.8337, label %choose.end.8214

guard.taken.8337:                                 ; preds = %guard.skip.8294
  %t.8303 = or i64 %t.8259, %t.713
  %t.8305 = shl nuw nsw i64 %t.8303, 5
  %t.8307 = shl nuw nsw i64 %t.8260, 2
  %t.8306 = or i64 %t.8305, %t.8307
  %t.8308 = or i64 %t.8306, 128
  %t.8313 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8308
  %t.8314 = bitcast i8 addrspace(3)* %t.8313 to float addrspace(3)*
  %t.8317 = load float, float addrspace(3)* %t.8314, align 4
  %t.8339 = mul i64 %out_n1, %t.8328
  %t.8340 = add i64 %out_off, %t.8289
  %t.8342 = add i64 %t.8340, %t.8339
  %t.8343 = shl i64 %t.8342, 2
  %t.8344 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8343
  %t.8345 = bitcast i8 addrspace(1)* %t.8344 to float addrspace(1)*
  store float %t.8317, float addrspace(1)* %t.8345, align 4
  br label %choose.end.8214

choose.end.8214:                                  ; preds = %guard.skip.8294, %guard.taken.8337, %choose.taken.8212
  %t.8374 = and i1 %t.8015, %t.1114
  %t.8381 = and i1 %t.8022, %t.1121
  %t.8383 = and i1 %t.7998, %t.1100
  %t.8384 = and i1 %t.8008, %t.8383
  %t.8385 = and i1 %t.1110, %t.8384
  %t.8386 = and i1 %t.8385, %t.8374
  %t.8387 = and i1 %t.8381, %t.8386
  br i1 %t.8387, label %choose.taken.8389, label %choose.missed.8390

choose.taken.8389:                                ; preds = %choose.end.8214
  %t.8402 = mul i64 %out_n1, %t.7997
  %t.8403 = add i64 %out_off, %t.1099
  %t.8405 = add i64 %t.8403, %t.8402
  %t.8406 = shl i64 %t.8405, 2
  %t.8407 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8406
  %t.8408 = bitcast i8 addrspace(1)* %t.8407 to float addrspace(1)*
  %t.8410 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.8411 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.43.slot.0.lcssa, float addrspace(1)* %t.8408, <2 x i64> %t.8410, <2 x i64> %t.8411, <2 x i64> zeroinitializer)
  br label %choose.end.8391

choose.missed.8390:                               ; preds = %choose.end.8214
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8416 = shl nuw nsw i64 %t.713, 5
  %t.8420 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8416
  %t.8421 = bitcast i8 addrspace(3)* %t.8420 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.43.slot.0.lcssa, float addrspace(3)* %t.8421, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8433 = lshr i64 %t.710.pre-phi, 3
  %t.8436 = and i64 %t.8433, 3
  %t.8437 = and i64 %t.710.pre-phi, 7
  %t.8448 = or i64 %t.8436, 88
  %t.8449 = or i64 %t.732, %t.8437
  %t.8452 = icmp slt i64 %t.8448, %acc.box0.high.slot.0.lcssa
  %t.8454 = icmp slt i64 %t.8449, %acc.box1.high.slot.0.lcssa
  %t.8457 = and i1 %t.8452, %t.8454
  %t.8461 = or i64 %t.8448, %t.739.pre-phi
  %t.8462 = icmp ult i64 %t.8461, %out_n0
  %t.8466 = add nuw nsw i64 %t.8449, %t.744.pre-phi
  %t.8467 = icmp ult i64 %t.8466, %out_n1
  %t.8468 = and i1 %t.8462, %t.8457
  %t.8469 = and i1 %t.8467, %t.8468
  br i1 %t.8469, label %guard.taken.8470, label %guard.skip.8471

guard.taken.8470:                                 ; preds = %choose.missed.8390
  %t.8438 = or i64 %t.713, %t.8436
  %t.8439 = shl nuw nsw i64 %t.8438, 5
  %t.8440 = shl nuw nsw i64 %t.8437, 2
  %t.8441 = or i64 %t.8439, %t.8440
  %t.8446 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8441
  %t.8447 = bitcast i8 addrspace(3)* %t.8446 to float addrspace(3)*
  %t.8450 = load float, float addrspace(3)* %t.8447, align 4
  %t.8472 = mul i64 %out_n1, %t.8461
  %t.8473 = add i64 %out_off, %t.8466
  %t.8475 = add i64 %t.8473, %t.8472
  %t.8476 = shl i64 %t.8475, 2
  %t.8477 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8476
  %t.8478 = bitcast i8 addrspace(1)* %t.8477 to float addrspace(1)*
  store float %t.8450, float addrspace(1)* %t.8478, align 4
  br label %guard.skip.8471

guard.skip.8471:                                  ; preds = %guard.taken.8470, %choose.missed.8390
  %t.8492 = or i64 %t.8436, 92
  %t.8496 = icmp slt i64 %t.8492, %acc.box0.high.slot.0.lcssa
  %t.8501 = and i1 %t.8496, %t.8454
  %t.8505 = or i64 %t.8492, %t.739.pre-phi
  %t.8506 = icmp ult i64 %t.8505, %out_n0
  %t.8512 = and i1 %t.8506, %t.8501
  %t.8513 = and i1 %t.8467, %t.8512
  br i1 %t.8513, label %guard.taken.8514, label %choose.end.8391

guard.taken.8514:                                 ; preds = %guard.skip.8471
  %t.8480 = or i64 %t.8436, %t.713
  %t.8482 = shl nuw nsw i64 %t.8480, 5
  %t.8484 = shl nuw nsw i64 %t.8437, 2
  %t.8483 = or i64 %t.8482, %t.8484
  %t.8485 = or i64 %t.8483, 128
  %t.8490 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8485
  %t.8491 = bitcast i8 addrspace(3)* %t.8490 to float addrspace(3)*
  %t.8494 = load float, float addrspace(3)* %t.8491, align 4
  %t.8516 = mul i64 %out_n1, %t.8505
  %t.8517 = add i64 %out_off, %t.8466
  %t.8519 = add i64 %t.8517, %t.8516
  %t.8520 = shl i64 %t.8519, 2
  %t.8521 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8520
  %t.8522 = bitcast i8 addrspace(1)* %t.8521 to float addrspace(1)*
  store float %t.8494, float addrspace(1)* %t.8522, align 4
  br label %choose.end.8391

choose.end.8391:                                  ; preds = %guard.skip.8471, %guard.taken.8514, %choose.taken.8389
  %t.8551 = and i1 %t.7838, %t.1468
  %t.8558 = and i1 %t.7845, %t.1475
  %t.8560 = and i1 %t.7821, %t.1454
  %t.8561 = and i1 %t.7831, %t.8560
  %t.8562 = and i1 %t.1464, %t.8561
  %t.8563 = and i1 %t.8562, %t.8551
  %t.8564 = and i1 %t.8558, %t.8563
  br i1 %t.8564, label %choose.taken.8566, label %choose.missed.8567

choose.taken.8566:                                ; preds = %choose.end.8391
  %t.8579 = mul i64 %out_n1, %t.7820
  %t.8580 = add i64 %out_off, %t.1453
  %t.8582 = add i64 %t.8580, %t.8579
  %t.8583 = shl i64 %t.8582, 2
  %t.8584 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8583
  %t.8585 = bitcast i8 addrspace(1)* %t.8584 to float addrspace(1)*
  %t.8587 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.8588 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.44.slot.0.lcssa, float addrspace(1)* %t.8585, <2 x i64> %t.8587, <2 x i64> %t.8588, <2 x i64> zeroinitializer)
  br label %choose.end.8568

choose.missed.8567:                               ; preds = %choose.end.8391
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8593 = shl nuw nsw i64 %t.713, 5
  %t.8597 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8593
  %t.8598 = bitcast i8 addrspace(3)* %t.8597 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.44.slot.0.lcssa, float addrspace(3)* %t.8598, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8610 = lshr i64 %t.710.pre-phi, 3
  %t.8613 = and i64 %t.8610, 3
  %t.8614 = and i64 %t.710.pre-phi, 7
  %t.8625 = or i64 %t.8613, 80
  %t.8626 = or i64 %t.733, %t.8614
  %t.8629 = icmp slt i64 %t.8625, %acc.box0.high.slot.0.lcssa
  %t.8631 = icmp slt i64 %t.8626, %acc.box1.high.slot.0.lcssa
  %t.8634 = and i1 %t.8629, %t.8631
  %t.8638 = or i64 %t.8625, %t.739.pre-phi
  %t.8639 = icmp ult i64 %t.8638, %out_n0
  %t.8643 = add nuw nsw i64 %t.8626, %t.744.pre-phi
  %t.8644 = icmp ult i64 %t.8643, %out_n1
  %t.8645 = and i1 %t.8639, %t.8634
  %t.8646 = and i1 %t.8644, %t.8645
  br i1 %t.8646, label %guard.taken.8647, label %guard.skip.8648

guard.taken.8647:                                 ; preds = %choose.missed.8567
  %t.8615 = or i64 %t.713, %t.8613
  %t.8616 = shl nuw nsw i64 %t.8615, 5
  %t.8617 = shl nuw nsw i64 %t.8614, 2
  %t.8618 = or i64 %t.8616, %t.8617
  %t.8623 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8618
  %t.8624 = bitcast i8 addrspace(3)* %t.8623 to float addrspace(3)*
  %t.8627 = load float, float addrspace(3)* %t.8624, align 4
  %t.8649 = mul i64 %out_n1, %t.8638
  %t.8650 = add i64 %out_off, %t.8643
  %t.8652 = add i64 %t.8650, %t.8649
  %t.8653 = shl i64 %t.8652, 2
  %t.8654 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8653
  %t.8655 = bitcast i8 addrspace(1)* %t.8654 to float addrspace(1)*
  store float %t.8627, float addrspace(1)* %t.8655, align 4
  br label %guard.skip.8648

guard.skip.8648:                                  ; preds = %guard.taken.8647, %choose.missed.8567
  %t.8669 = or i64 %t.8613, 84
  %t.8673 = icmp slt i64 %t.8669, %acc.box0.high.slot.0.lcssa
  %t.8678 = and i1 %t.8673, %t.8631
  %t.8682 = or i64 %t.8669, %t.739.pre-phi
  %t.8683 = icmp ult i64 %t.8682, %out_n0
  %t.8689 = and i1 %t.8683, %t.8678
  %t.8690 = and i1 %t.8644, %t.8689
  br i1 %t.8690, label %guard.taken.8691, label %choose.end.8568

guard.taken.8691:                                 ; preds = %guard.skip.8648
  %t.8657 = or i64 %t.8613, %t.713
  %t.8659 = shl nuw nsw i64 %t.8657, 5
  %t.8661 = shl nuw nsw i64 %t.8614, 2
  %t.8660 = or i64 %t.8659, %t.8661
  %t.8662 = or i64 %t.8660, 128
  %t.8667 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8662
  %t.8668 = bitcast i8 addrspace(3)* %t.8667 to float addrspace(3)*
  %t.8671 = load float, float addrspace(3)* %t.8668, align 4
  %t.8693 = mul i64 %out_n1, %t.8682
  %t.8694 = add i64 %out_off, %t.8643
  %t.8696 = add i64 %t.8694, %t.8693
  %t.8697 = shl i64 %t.8696, 2
  %t.8698 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8697
  %t.8699 = bitcast i8 addrspace(1)* %t.8698 to float addrspace(1)*
  store float %t.8671, float addrspace(1)* %t.8699, align 4
  br label %choose.end.8568

choose.end.8568:                                  ; preds = %guard.skip.8648, %guard.taken.8691, %choose.taken.8566
  %t.8728 = and i1 %t.8015, %t.1468
  %t.8735 = and i1 %t.8022, %t.1475
  %t.8737 = and i1 %t.7998, %t.1454
  %t.8738 = and i1 %t.8008, %t.8737
  %t.8739 = and i1 %t.1464, %t.8738
  %t.8740 = and i1 %t.8739, %t.8728
  %t.8741 = and i1 %t.8735, %t.8740
  br i1 %t.8741, label %choose.taken.8743, label %choose.missed.8744

choose.taken.8743:                                ; preds = %choose.end.8568
  %t.8756 = mul i64 %out_n1, %t.7997
  %t.8757 = add i64 %out_off, %t.1453
  %t.8759 = add i64 %t.8757, %t.8756
  %t.8760 = shl i64 %t.8759, 2
  %t.8761 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8760
  %t.8762 = bitcast i8 addrspace(1)* %t.8761 to float addrspace(1)*
  %t.8764 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.8765 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.45.slot.0.lcssa, float addrspace(1)* %t.8762, <2 x i64> %t.8764, <2 x i64> %t.8765, <2 x i64> zeroinitializer)
  br label %choose.end.8745

choose.missed.8744:                               ; preds = %choose.end.8568
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8770 = shl nuw nsw i64 %t.713, 5
  %t.8774 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8770
  %t.8775 = bitcast i8 addrspace(3)* %t.8774 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.45.slot.0.lcssa, float addrspace(3)* %t.8775, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8787 = lshr i64 %t.710.pre-phi, 3
  %t.8790 = and i64 %t.8787, 3
  %t.8791 = and i64 %t.710.pre-phi, 7
  %t.8802 = or i64 %t.8790, 88
  %t.8803 = or i64 %t.733, %t.8791
  %t.8806 = icmp slt i64 %t.8802, %acc.box0.high.slot.0.lcssa
  %t.8808 = icmp slt i64 %t.8803, %acc.box1.high.slot.0.lcssa
  %t.8811 = and i1 %t.8806, %t.8808
  %t.8815 = or i64 %t.8802, %t.739.pre-phi
  %t.8816 = icmp ult i64 %t.8815, %out_n0
  %t.8820 = add nuw nsw i64 %t.8803, %t.744.pre-phi
  %t.8821 = icmp ult i64 %t.8820, %out_n1
  %t.8822 = and i1 %t.8816, %t.8811
  %t.8823 = and i1 %t.8821, %t.8822
  br i1 %t.8823, label %guard.taken.8824, label %guard.skip.8825

guard.taken.8824:                                 ; preds = %choose.missed.8744
  %t.8792 = or i64 %t.713, %t.8790
  %t.8793 = shl nuw nsw i64 %t.8792, 5
  %t.8794 = shl nuw nsw i64 %t.8791, 2
  %t.8795 = or i64 %t.8793, %t.8794
  %t.8800 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8795
  %t.8801 = bitcast i8 addrspace(3)* %t.8800 to float addrspace(3)*
  %t.8804 = load float, float addrspace(3)* %t.8801, align 4
  %t.8826 = mul i64 %out_n1, %t.8815
  %t.8827 = add i64 %out_off, %t.8820
  %t.8829 = add i64 %t.8827, %t.8826
  %t.8830 = shl i64 %t.8829, 2
  %t.8831 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8830
  %t.8832 = bitcast i8 addrspace(1)* %t.8831 to float addrspace(1)*
  store float %t.8804, float addrspace(1)* %t.8832, align 4
  br label %guard.skip.8825

guard.skip.8825:                                  ; preds = %guard.taken.8824, %choose.missed.8744
  %t.8846 = or i64 %t.8790, 92
  %t.8850 = icmp slt i64 %t.8846, %acc.box0.high.slot.0.lcssa
  %t.8855 = and i1 %t.8850, %t.8808
  %t.8859 = or i64 %t.8846, %t.739.pre-phi
  %t.8860 = icmp ult i64 %t.8859, %out_n0
  %t.8866 = and i1 %t.8860, %t.8855
  %t.8867 = and i1 %t.8821, %t.8866
  br i1 %t.8867, label %guard.taken.8868, label %choose.end.8745

guard.taken.8868:                                 ; preds = %guard.skip.8825
  %t.8834 = or i64 %t.8790, %t.713
  %t.8836 = shl nuw nsw i64 %t.8834, 5
  %t.8838 = shl nuw nsw i64 %t.8791, 2
  %t.8837 = or i64 %t.8836, %t.8838
  %t.8839 = or i64 %t.8837, 128
  %t.8844 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8839
  %t.8845 = bitcast i8 addrspace(3)* %t.8844 to float addrspace(3)*
  %t.8848 = load float, float addrspace(3)* %t.8845, align 4
  %t.8870 = mul i64 %out_n1, %t.8859
  %t.8871 = add i64 %out_off, %t.8820
  %t.8873 = add i64 %t.8871, %t.8870
  %t.8874 = shl i64 %t.8873, 2
  %t.8875 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8874
  %t.8876 = bitcast i8 addrspace(1)* %t.8875 to float addrspace(1)*
  store float %t.8848, float addrspace(1)* %t.8876, align 4
  br label %choose.end.8745

choose.end.8745:                                  ; preds = %guard.skip.8825, %guard.taken.8868, %choose.taken.8743
  %t.8905 = and i1 %t.7838, %t.1822
  %t.8912 = and i1 %t.7845, %t.1829
  %t.8914 = and i1 %t.7821, %t.1808
  %t.8915 = and i1 %t.7831, %t.8914
  %t.8916 = and i1 %t.1818, %t.8915
  %t.8917 = and i1 %t.8916, %t.8905
  %t.8918 = and i1 %t.8912, %t.8917
  br i1 %t.8918, label %choose.taken.8920, label %choose.missed.8921

choose.taken.8920:                                ; preds = %choose.end.8745
  %t.8933 = mul i64 %out_n1, %t.7820
  %t.8934 = add i64 %out_off, %t.1807
  %t.8936 = add i64 %t.8934, %t.8933
  %t.8937 = shl i64 %t.8936, 2
  %t.8938 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8937
  %t.8939 = bitcast i8 addrspace(1)* %t.8938 to float addrspace(1)*
  %t.8941 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.8942 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.46.slot.0.lcssa, float addrspace(1)* %t.8939, <2 x i64> %t.8941, <2 x i64> %t.8942, <2 x i64> zeroinitializer)
  br label %choose.end.8922

choose.missed.8921:                               ; preds = %choose.end.8745
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8947 = shl nuw nsw i64 %t.713, 5
  %t.8951 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8947
  %t.8952 = bitcast i8 addrspace(3)* %t.8951 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.46.slot.0.lcssa, float addrspace(3)* %t.8952, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.8964 = lshr i64 %t.710.pre-phi, 3
  %t.8967 = and i64 %t.8964, 3
  %t.8968 = and i64 %t.710.pre-phi, 7
  %t.8979 = or i64 %t.8967, 80
  %t.8980 = or i64 %t.734, %t.8968
  %t.8983 = icmp slt i64 %t.8979, %acc.box0.high.slot.0.lcssa
  %t.8985 = icmp slt i64 %t.8980, %acc.box1.high.slot.0.lcssa
  %t.8988 = and i1 %t.8983, %t.8985
  %t.8992 = or i64 %t.8979, %t.739.pre-phi
  %t.8993 = icmp ult i64 %t.8992, %out_n0
  %t.8997 = add nuw nsw i64 %t.8980, %t.744.pre-phi
  %t.8998 = icmp ult i64 %t.8997, %out_n1
  %t.8999 = and i1 %t.8993, %t.8988
  %t.9000 = and i1 %t.8998, %t.8999
  br i1 %t.9000, label %guard.taken.9001, label %guard.skip.9002

guard.taken.9001:                                 ; preds = %choose.missed.8921
  %t.8969 = or i64 %t.713, %t.8967
  %t.8970 = shl nuw nsw i64 %t.8969, 5
  %t.8971 = shl nuw nsw i64 %t.8968, 2
  %t.8972 = or i64 %t.8970, %t.8971
  %t.8977 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.8972
  %t.8978 = bitcast i8 addrspace(3)* %t.8977 to float addrspace(3)*
  %t.8981 = load float, float addrspace(3)* %t.8978, align 4
  %t.9003 = mul i64 %out_n1, %t.8992
  %t.9004 = add i64 %out_off, %t.8997
  %t.9006 = add i64 %t.9004, %t.9003
  %t.9007 = shl i64 %t.9006, 2
  %t.9008 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9007
  %t.9009 = bitcast i8 addrspace(1)* %t.9008 to float addrspace(1)*
  store float %t.8981, float addrspace(1)* %t.9009, align 4
  br label %guard.skip.9002

guard.skip.9002:                                  ; preds = %guard.taken.9001, %choose.missed.8921
  %t.9023 = or i64 %t.8967, 84
  %t.9027 = icmp slt i64 %t.9023, %acc.box0.high.slot.0.lcssa
  %t.9032 = and i1 %t.9027, %t.8985
  %t.9036 = or i64 %t.9023, %t.739.pre-phi
  %t.9037 = icmp ult i64 %t.9036, %out_n0
  %t.9043 = and i1 %t.9037, %t.9032
  %t.9044 = and i1 %t.8998, %t.9043
  br i1 %t.9044, label %guard.taken.9045, label %choose.end.8922

guard.taken.9045:                                 ; preds = %guard.skip.9002
  %t.9011 = or i64 %t.8967, %t.713
  %t.9013 = shl nuw nsw i64 %t.9011, 5
  %t.9015 = shl nuw nsw i64 %t.8968, 2
  %t.9014 = or i64 %t.9013, %t.9015
  %t.9016 = or i64 %t.9014, 128
  %t.9021 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9016
  %t.9022 = bitcast i8 addrspace(3)* %t.9021 to float addrspace(3)*
  %t.9025 = load float, float addrspace(3)* %t.9022, align 4
  %t.9047 = mul i64 %out_n1, %t.9036
  %t.9048 = add i64 %out_off, %t.8997
  %t.9050 = add i64 %t.9048, %t.9047
  %t.9051 = shl i64 %t.9050, 2
  %t.9052 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9051
  %t.9053 = bitcast i8 addrspace(1)* %t.9052 to float addrspace(1)*
  store float %t.9025, float addrspace(1)* %t.9053, align 4
  br label %choose.end.8922

choose.end.8922:                                  ; preds = %guard.skip.9002, %guard.taken.9045, %choose.taken.8920
  %t.9082 = and i1 %t.8015, %t.1822
  %t.9089 = and i1 %t.8022, %t.1829
  %t.9091 = and i1 %t.7998, %t.1808
  %t.9092 = and i1 %t.8008, %t.9091
  %t.9093 = and i1 %t.1818, %t.9092
  %t.9094 = and i1 %t.9093, %t.9082
  %t.9095 = and i1 %t.9089, %t.9094
  br i1 %t.9095, label %choose.taken.9097, label %choose.missed.9098

choose.taken.9097:                                ; preds = %choose.end.8922
  %t.9110 = mul i64 %out_n1, %t.7997
  %t.9111 = add i64 %out_off, %t.1807
  %t.9113 = add i64 %t.9111, %t.9110
  %t.9114 = shl i64 %t.9113, 2
  %t.9115 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9114
  %t.9116 = bitcast i8 addrspace(1)* %t.9115 to float addrspace(1)*
  %t.9118 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.9119 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.47.slot.0.lcssa, float addrspace(1)* %t.9116, <2 x i64> %t.9118, <2 x i64> %t.9119, <2 x i64> zeroinitializer)
  br label %choose.end.9099

choose.missed.9098:                               ; preds = %choose.end.8922
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9124 = shl nuw nsw i64 %t.713, 5
  %t.9128 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9124
  %t.9129 = bitcast i8 addrspace(3)* %t.9128 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.47.slot.0.lcssa, float addrspace(3)* %t.9129, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9141 = lshr i64 %t.710.pre-phi, 3
  %t.9144 = and i64 %t.9141, 3
  %t.9145 = and i64 %t.710.pre-phi, 7
  %t.9156 = or i64 %t.9144, 88
  %t.9157 = or i64 %t.734, %t.9145
  %t.9160 = icmp slt i64 %t.9156, %acc.box0.high.slot.0.lcssa
  %t.9162 = icmp slt i64 %t.9157, %acc.box1.high.slot.0.lcssa
  %t.9165 = and i1 %t.9160, %t.9162
  %t.9169 = or i64 %t.9156, %t.739.pre-phi
  %t.9170 = icmp ult i64 %t.9169, %out_n0
  %t.9174 = add nuw nsw i64 %t.9157, %t.744.pre-phi
  %t.9175 = icmp ult i64 %t.9174, %out_n1
  %t.9176 = and i1 %t.9170, %t.9165
  %t.9177 = and i1 %t.9175, %t.9176
  br i1 %t.9177, label %guard.taken.9178, label %guard.skip.9179

guard.taken.9178:                                 ; preds = %choose.missed.9098
  %t.9146 = or i64 %t.713, %t.9144
  %t.9147 = shl nuw nsw i64 %t.9146, 5
  %t.9148 = shl nuw nsw i64 %t.9145, 2
  %t.9149 = or i64 %t.9147, %t.9148
  %t.9154 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9149
  %t.9155 = bitcast i8 addrspace(3)* %t.9154 to float addrspace(3)*
  %t.9158 = load float, float addrspace(3)* %t.9155, align 4
  %t.9180 = mul i64 %out_n1, %t.9169
  %t.9181 = add i64 %out_off, %t.9174
  %t.9183 = add i64 %t.9181, %t.9180
  %t.9184 = shl i64 %t.9183, 2
  %t.9185 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9184
  %t.9186 = bitcast i8 addrspace(1)* %t.9185 to float addrspace(1)*
  store float %t.9158, float addrspace(1)* %t.9186, align 4
  br label %guard.skip.9179

guard.skip.9179:                                  ; preds = %guard.taken.9178, %choose.missed.9098
  %t.9200 = or i64 %t.9144, 92
  %t.9204 = icmp slt i64 %t.9200, %acc.box0.high.slot.0.lcssa
  %t.9209 = and i1 %t.9204, %t.9162
  %t.9213 = or i64 %t.9200, %t.739.pre-phi
  %t.9214 = icmp ult i64 %t.9213, %out_n0
  %t.9220 = and i1 %t.9214, %t.9209
  %t.9221 = and i1 %t.9175, %t.9220
  br i1 %t.9221, label %guard.taken.9222, label %choose.end.9099

guard.taken.9222:                                 ; preds = %guard.skip.9179
  %t.9188 = or i64 %t.9144, %t.713
  %t.9190 = shl nuw nsw i64 %t.9188, 5
  %t.9192 = shl nuw nsw i64 %t.9145, 2
  %t.9191 = or i64 %t.9190, %t.9192
  %t.9193 = or i64 %t.9191, 128
  %t.9198 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9193
  %t.9199 = bitcast i8 addrspace(3)* %t.9198 to float addrspace(3)*
  %t.9202 = load float, float addrspace(3)* %t.9199, align 4
  %t.9224 = mul i64 %out_n1, %t.9213
  %t.9225 = add i64 %out_off, %t.9174
  %t.9227 = add i64 %t.9225, %t.9224
  %t.9228 = shl i64 %t.9227, 2
  %t.9229 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9228
  %t.9230 = bitcast i8 addrspace(1)* %t.9229 to float addrspace(1)*
  store float %t.9202, float addrspace(1)* %t.9230, align 4
  br label %choose.end.9099

choose.end.9099:                                  ; preds = %guard.skip.9179, %guard.taken.9222, %choose.taken.9097
  %t.9236 = or i64 %t.739.pre-phi, 96
  %t.9237 = icmp ult i64 %t.9236, %out_n0
  %t.9246 = or i64 %t.739.pre-phi, 103
  %t.9247 = icmp ult i64 %t.9246, %out_n0
  %t.9254 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 96
  %t.9259 = and i1 %t.9254, %t.760
  %t.9261 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 103
  %t.9266 = and i1 %t.9261, %t.767
  %t.9268 = and i1 %t.9237, %t.746
  %t.9269 = and i1 %t.9247, %t.9268
  %t.9270 = and i1 %t.756, %t.9269
  %t.9271 = and i1 %t.9270, %t.9259
  %t.9272 = and i1 %t.9266, %t.9271
  br i1 %t.9272, label %choose.taken.9274, label %choose.missed.9275

choose.taken.9274:                                ; preds = %choose.end.9099
  %t.9287 = mul i64 %out_n1, %t.9236
  %t.9288 = add i64 %out_off, %t.745
  %t.9290 = add i64 %t.9288, %t.9287
  %t.9291 = shl i64 %t.9290, 2
  %t.9292 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9291
  %t.9293 = bitcast i8 addrspace(1)* %t.9292 to float addrspace(1)*
  %t.9295 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.9296 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.48.slot.0.lcssa, float addrspace(1)* %t.9293, <2 x i64> %t.9295, <2 x i64> %t.9296, <2 x i64> zeroinitializer)
  br label %choose.end.9276

choose.missed.9275:                               ; preds = %choose.end.9099
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9301 = shl nuw nsw i64 %t.713, 5
  %t.9305 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9301
  %t.9306 = bitcast i8 addrspace(3)* %t.9305 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.48.slot.0.lcssa, float addrspace(3)* %t.9306, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9318 = lshr i64 %t.710.pre-phi, 3
  %t.9321 = and i64 %t.9318, 3
  %t.9322 = and i64 %t.710.pre-phi, 7
  %t.9333 = or i64 %t.9321, 96
  %t.9334 = or i64 %t.713, %t.9322
  %t.9337 = icmp slt i64 %t.9333, %acc.box0.high.slot.0.lcssa
  %t.9339 = icmp slt i64 %t.9334, %acc.box1.high.slot.0.lcssa
  %t.9342 = and i1 %t.9337, %t.9339
  %t.9346 = or i64 %t.9333, %t.739.pre-phi
  %t.9347 = icmp ult i64 %t.9346, %out_n0
  %t.9351 = add nuw nsw i64 %t.9334, %t.744.pre-phi
  %t.9352 = icmp ult i64 %t.9351, %out_n1
  %t.9353 = and i1 %t.9347, %t.9342
  %t.9354 = and i1 %t.9352, %t.9353
  br i1 %t.9354, label %guard.taken.9355, label %guard.skip.9356

guard.taken.9355:                                 ; preds = %choose.missed.9275
  %t.9323 = or i64 %t.713, %t.9321
  %t.9324 = shl nuw nsw i64 %t.9323, 5
  %t.9325 = shl nuw nsw i64 %t.9322, 2
  %t.9326 = or i64 %t.9324, %t.9325
  %t.9331 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9326
  %t.9332 = bitcast i8 addrspace(3)* %t.9331 to float addrspace(3)*
  %t.9335 = load float, float addrspace(3)* %t.9332, align 4
  %t.9357 = mul i64 %out_n1, %t.9346
  %t.9358 = add i64 %out_off, %t.9351
  %t.9360 = add i64 %t.9358, %t.9357
  %t.9361 = shl i64 %t.9360, 2
  %t.9362 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9361
  %t.9363 = bitcast i8 addrspace(1)* %t.9362 to float addrspace(1)*
  store float %t.9335, float addrspace(1)* %t.9363, align 4
  br label %guard.skip.9356

guard.skip.9356:                                  ; preds = %guard.taken.9355, %choose.missed.9275
  %t.9377 = or i64 %t.9321, 100
  %t.9381 = icmp slt i64 %t.9377, %acc.box0.high.slot.0.lcssa
  %t.9386 = and i1 %t.9381, %t.9339
  %t.9390 = or i64 %t.9377, %t.739.pre-phi
  %t.9391 = icmp ult i64 %t.9390, %out_n0
  %t.9397 = and i1 %t.9391, %t.9386
  %t.9398 = and i1 %t.9352, %t.9397
  br i1 %t.9398, label %guard.taken.9399, label %choose.end.9276

guard.taken.9399:                                 ; preds = %guard.skip.9356
  %t.9365 = or i64 %t.9321, %t.713
  %t.9367 = shl nuw nsw i64 %t.9365, 5
  %t.9369 = shl nuw nsw i64 %t.9322, 2
  %t.9368 = or i64 %t.9367, %t.9369
  %t.9370 = or i64 %t.9368, 128
  %t.9375 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9370
  %t.9376 = bitcast i8 addrspace(3)* %t.9375 to float addrspace(3)*
  %t.9379 = load float, float addrspace(3)* %t.9376, align 4
  %t.9401 = mul i64 %out_n1, %t.9390
  %t.9402 = add i64 %out_off, %t.9351
  %t.9404 = add i64 %t.9402, %t.9401
  %t.9405 = shl i64 %t.9404, 2
  %t.9406 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9405
  %t.9407 = bitcast i8 addrspace(1)* %t.9406 to float addrspace(1)*
  store float %t.9379, float addrspace(1)* %t.9407, align 4
  br label %choose.end.9276

choose.end.9276:                                  ; preds = %guard.skip.9356, %guard.taken.9399, %choose.taken.9274
  %t.9413 = or i64 %t.739.pre-phi, 104
  %t.9414 = icmp ult i64 %t.9413, %out_n0
  %t.9423 = or i64 %t.739.pre-phi, 111
  %t.9424 = icmp ult i64 %t.9423, %out_n0
  %t.9431 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 104
  %t.9436 = and i1 %t.9431, %t.760
  %t.9438 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 111
  %t.9443 = and i1 %t.9438, %t.767
  %t.9445 = and i1 %t.9414, %t.746
  %t.9446 = and i1 %t.9424, %t.9445
  %t.9447 = and i1 %t.756, %t.9446
  %t.9448 = and i1 %t.9447, %t.9436
  %t.9449 = and i1 %t.9443, %t.9448
  br i1 %t.9449, label %choose.taken.9451, label %choose.missed.9452

choose.taken.9451:                                ; preds = %choose.end.9276
  %t.9464 = mul i64 %out_n1, %t.9413
  %t.9465 = add i64 %out_off, %t.745
  %t.9467 = add i64 %t.9465, %t.9464
  %t.9468 = shl i64 %t.9467, 2
  %t.9469 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9468
  %t.9470 = bitcast i8 addrspace(1)* %t.9469 to float addrspace(1)*
  %t.9472 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.9473 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.49.slot.0.lcssa, float addrspace(1)* %t.9470, <2 x i64> %t.9472, <2 x i64> %t.9473, <2 x i64> zeroinitializer)
  br label %choose.end.9453

choose.missed.9452:                               ; preds = %choose.end.9276
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9478 = shl nuw nsw i64 %t.713, 5
  %t.9482 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9478
  %t.9483 = bitcast i8 addrspace(3)* %t.9482 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.49.slot.0.lcssa, float addrspace(3)* %t.9483, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9495 = lshr i64 %t.710.pre-phi, 3
  %t.9498 = and i64 %t.9495, 3
  %t.9499 = and i64 %t.710.pre-phi, 7
  %t.9510 = or i64 %t.9498, 104
  %t.9511 = or i64 %t.713, %t.9499
  %t.9514 = icmp slt i64 %t.9510, %acc.box0.high.slot.0.lcssa
  %t.9516 = icmp slt i64 %t.9511, %acc.box1.high.slot.0.lcssa
  %t.9519 = and i1 %t.9514, %t.9516
  %t.9523 = or i64 %t.9510, %t.739.pre-phi
  %t.9524 = icmp ult i64 %t.9523, %out_n0
  %t.9528 = add nuw nsw i64 %t.9511, %t.744.pre-phi
  %t.9529 = icmp ult i64 %t.9528, %out_n1
  %t.9530 = and i1 %t.9524, %t.9519
  %t.9531 = and i1 %t.9529, %t.9530
  br i1 %t.9531, label %guard.taken.9532, label %guard.skip.9533

guard.taken.9532:                                 ; preds = %choose.missed.9452
  %t.9500 = or i64 %t.713, %t.9498
  %t.9501 = shl nuw nsw i64 %t.9500, 5
  %t.9502 = shl nuw nsw i64 %t.9499, 2
  %t.9503 = or i64 %t.9501, %t.9502
  %t.9508 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9503
  %t.9509 = bitcast i8 addrspace(3)* %t.9508 to float addrspace(3)*
  %t.9512 = load float, float addrspace(3)* %t.9509, align 4
  %t.9534 = mul i64 %out_n1, %t.9523
  %t.9535 = add i64 %out_off, %t.9528
  %t.9537 = add i64 %t.9535, %t.9534
  %t.9538 = shl i64 %t.9537, 2
  %t.9539 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9538
  %t.9540 = bitcast i8 addrspace(1)* %t.9539 to float addrspace(1)*
  store float %t.9512, float addrspace(1)* %t.9540, align 4
  br label %guard.skip.9533

guard.skip.9533:                                  ; preds = %guard.taken.9532, %choose.missed.9452
  %t.9554 = or i64 %t.9498, 108
  %t.9558 = icmp slt i64 %t.9554, %acc.box0.high.slot.0.lcssa
  %t.9563 = and i1 %t.9558, %t.9516
  %t.9567 = or i64 %t.9554, %t.739.pre-phi
  %t.9568 = icmp ult i64 %t.9567, %out_n0
  %t.9574 = and i1 %t.9568, %t.9563
  %t.9575 = and i1 %t.9529, %t.9574
  br i1 %t.9575, label %guard.taken.9576, label %choose.end.9453

guard.taken.9576:                                 ; preds = %guard.skip.9533
  %t.9542 = or i64 %t.9498, %t.713
  %t.9544 = shl nuw nsw i64 %t.9542, 5
  %t.9546 = shl nuw nsw i64 %t.9499, 2
  %t.9545 = or i64 %t.9544, %t.9546
  %t.9547 = or i64 %t.9545, 128
  %t.9552 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9547
  %t.9553 = bitcast i8 addrspace(3)* %t.9552 to float addrspace(3)*
  %t.9556 = load float, float addrspace(3)* %t.9553, align 4
  %t.9578 = mul i64 %out_n1, %t.9567
  %t.9579 = add i64 %out_off, %t.9528
  %t.9581 = add i64 %t.9579, %t.9578
  %t.9582 = shl i64 %t.9581, 2
  %t.9583 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9582
  %t.9584 = bitcast i8 addrspace(1)* %t.9583 to float addrspace(1)*
  store float %t.9556, float addrspace(1)* %t.9584, align 4
  br label %choose.end.9453

choose.end.9453:                                  ; preds = %guard.skip.9533, %guard.taken.9576, %choose.taken.9451
  %t.9613 = and i1 %t.9254, %t.1114
  %t.9620 = and i1 %t.9261, %t.1121
  %t.9622 = and i1 %t.9237, %t.1100
  %t.9623 = and i1 %t.9247, %t.9622
  %t.9624 = and i1 %t.1110, %t.9623
  %t.9625 = and i1 %t.9624, %t.9613
  %t.9626 = and i1 %t.9620, %t.9625
  br i1 %t.9626, label %choose.taken.9628, label %choose.missed.9629

choose.taken.9628:                                ; preds = %choose.end.9453
  %t.9641 = mul i64 %out_n1, %t.9236
  %t.9642 = add i64 %out_off, %t.1099
  %t.9644 = add i64 %t.9642, %t.9641
  %t.9645 = shl i64 %t.9644, 2
  %t.9646 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9645
  %t.9647 = bitcast i8 addrspace(1)* %t.9646 to float addrspace(1)*
  %t.9649 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.9650 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.50.slot.0.lcssa, float addrspace(1)* %t.9647, <2 x i64> %t.9649, <2 x i64> %t.9650, <2 x i64> zeroinitializer)
  br label %choose.end.9630

choose.missed.9629:                               ; preds = %choose.end.9453
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9655 = shl nuw nsw i64 %t.713, 5
  %t.9659 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9655
  %t.9660 = bitcast i8 addrspace(3)* %t.9659 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.50.slot.0.lcssa, float addrspace(3)* %t.9660, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9672 = lshr i64 %t.710.pre-phi, 3
  %t.9675 = and i64 %t.9672, 3
  %t.9676 = and i64 %t.710.pre-phi, 7
  %t.9687 = or i64 %t.9675, 96
  %t.9688 = or i64 %t.732, %t.9676
  %t.9691 = icmp slt i64 %t.9687, %acc.box0.high.slot.0.lcssa
  %t.9693 = icmp slt i64 %t.9688, %acc.box1.high.slot.0.lcssa
  %t.9696 = and i1 %t.9691, %t.9693
  %t.9700 = or i64 %t.9687, %t.739.pre-phi
  %t.9701 = icmp ult i64 %t.9700, %out_n0
  %t.9705 = add nuw nsw i64 %t.9688, %t.744.pre-phi
  %t.9706 = icmp ult i64 %t.9705, %out_n1
  %t.9707 = and i1 %t.9701, %t.9696
  %t.9708 = and i1 %t.9706, %t.9707
  br i1 %t.9708, label %guard.taken.9709, label %guard.skip.9710

guard.taken.9709:                                 ; preds = %choose.missed.9629
  %t.9677 = or i64 %t.713, %t.9675
  %t.9678 = shl nuw nsw i64 %t.9677, 5
  %t.9679 = shl nuw nsw i64 %t.9676, 2
  %t.9680 = or i64 %t.9678, %t.9679
  %t.9685 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9680
  %t.9686 = bitcast i8 addrspace(3)* %t.9685 to float addrspace(3)*
  %t.9689 = load float, float addrspace(3)* %t.9686, align 4
  %t.9711 = mul i64 %out_n1, %t.9700
  %t.9712 = add i64 %out_off, %t.9705
  %t.9714 = add i64 %t.9712, %t.9711
  %t.9715 = shl i64 %t.9714, 2
  %t.9716 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9715
  %t.9717 = bitcast i8 addrspace(1)* %t.9716 to float addrspace(1)*
  store float %t.9689, float addrspace(1)* %t.9717, align 4
  br label %guard.skip.9710

guard.skip.9710:                                  ; preds = %guard.taken.9709, %choose.missed.9629
  %t.9731 = or i64 %t.9675, 100
  %t.9735 = icmp slt i64 %t.9731, %acc.box0.high.slot.0.lcssa
  %t.9740 = and i1 %t.9735, %t.9693
  %t.9744 = or i64 %t.9731, %t.739.pre-phi
  %t.9745 = icmp ult i64 %t.9744, %out_n0
  %t.9751 = and i1 %t.9745, %t.9740
  %t.9752 = and i1 %t.9706, %t.9751
  br i1 %t.9752, label %guard.taken.9753, label %choose.end.9630

guard.taken.9753:                                 ; preds = %guard.skip.9710
  %t.9719 = or i64 %t.9675, %t.713
  %t.9721 = shl nuw nsw i64 %t.9719, 5
  %t.9723 = shl nuw nsw i64 %t.9676, 2
  %t.9722 = or i64 %t.9721, %t.9723
  %t.9724 = or i64 %t.9722, 128
  %t.9729 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9724
  %t.9730 = bitcast i8 addrspace(3)* %t.9729 to float addrspace(3)*
  %t.9733 = load float, float addrspace(3)* %t.9730, align 4
  %t.9755 = mul i64 %out_n1, %t.9744
  %t.9756 = add i64 %out_off, %t.9705
  %t.9758 = add i64 %t.9756, %t.9755
  %t.9759 = shl i64 %t.9758, 2
  %t.9760 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9759
  %t.9761 = bitcast i8 addrspace(1)* %t.9760 to float addrspace(1)*
  store float %t.9733, float addrspace(1)* %t.9761, align 4
  br label %choose.end.9630

choose.end.9630:                                  ; preds = %guard.skip.9710, %guard.taken.9753, %choose.taken.9628
  %t.9790 = and i1 %t.9431, %t.1114
  %t.9797 = and i1 %t.9438, %t.1121
  %t.9799 = and i1 %t.9414, %t.1100
  %t.9800 = and i1 %t.9424, %t.9799
  %t.9801 = and i1 %t.1110, %t.9800
  %t.9802 = and i1 %t.9801, %t.9790
  %t.9803 = and i1 %t.9797, %t.9802
  br i1 %t.9803, label %choose.taken.9805, label %choose.missed.9806

choose.taken.9805:                                ; preds = %choose.end.9630
  %t.9818 = mul i64 %out_n1, %t.9413
  %t.9819 = add i64 %out_off, %t.1099
  %t.9821 = add i64 %t.9819, %t.9818
  %t.9822 = shl i64 %t.9821, 2
  %t.9823 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9822
  %t.9824 = bitcast i8 addrspace(1)* %t.9823 to float addrspace(1)*
  %t.9826 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.9827 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.51.slot.0.lcssa, float addrspace(1)* %t.9824, <2 x i64> %t.9826, <2 x i64> %t.9827, <2 x i64> zeroinitializer)
  br label %choose.end.9807

choose.missed.9806:                               ; preds = %choose.end.9630
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9832 = shl nuw nsw i64 %t.713, 5
  %t.9836 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9832
  %t.9837 = bitcast i8 addrspace(3)* %t.9836 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.51.slot.0.lcssa, float addrspace(3)* %t.9837, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.9849 = lshr i64 %t.710.pre-phi, 3
  %t.9852 = and i64 %t.9849, 3
  %t.9853 = and i64 %t.710.pre-phi, 7
  %t.9864 = or i64 %t.9852, 104
  %t.9865 = or i64 %t.732, %t.9853
  %t.9868 = icmp slt i64 %t.9864, %acc.box0.high.slot.0.lcssa
  %t.9870 = icmp slt i64 %t.9865, %acc.box1.high.slot.0.lcssa
  %t.9873 = and i1 %t.9868, %t.9870
  %t.9877 = or i64 %t.9864, %t.739.pre-phi
  %t.9878 = icmp ult i64 %t.9877, %out_n0
  %t.9882 = add nuw nsw i64 %t.9865, %t.744.pre-phi
  %t.9883 = icmp ult i64 %t.9882, %out_n1
  %t.9884 = and i1 %t.9878, %t.9873
  %t.9885 = and i1 %t.9883, %t.9884
  br i1 %t.9885, label %guard.taken.9886, label %guard.skip.9887

guard.taken.9886:                                 ; preds = %choose.missed.9806
  %t.9854 = or i64 %t.713, %t.9852
  %t.9855 = shl nuw nsw i64 %t.9854, 5
  %t.9856 = shl nuw nsw i64 %t.9853, 2
  %t.9857 = or i64 %t.9855, %t.9856
  %t.9862 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9857
  %t.9863 = bitcast i8 addrspace(3)* %t.9862 to float addrspace(3)*
  %t.9866 = load float, float addrspace(3)* %t.9863, align 4
  %t.9888 = mul i64 %out_n1, %t.9877
  %t.9889 = add i64 %out_off, %t.9882
  %t.9891 = add i64 %t.9889, %t.9888
  %t.9892 = shl i64 %t.9891, 2
  %t.9893 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9892
  %t.9894 = bitcast i8 addrspace(1)* %t.9893 to float addrspace(1)*
  store float %t.9866, float addrspace(1)* %t.9894, align 4
  br label %guard.skip.9887

guard.skip.9887:                                  ; preds = %guard.taken.9886, %choose.missed.9806
  %t.9908 = or i64 %t.9852, 108
  %t.9912 = icmp slt i64 %t.9908, %acc.box0.high.slot.0.lcssa
  %t.9917 = and i1 %t.9912, %t.9870
  %t.9921 = or i64 %t.9908, %t.739.pre-phi
  %t.9922 = icmp ult i64 %t.9921, %out_n0
  %t.9928 = and i1 %t.9922, %t.9917
  %t.9929 = and i1 %t.9883, %t.9928
  br i1 %t.9929, label %guard.taken.9930, label %choose.end.9807

guard.taken.9930:                                 ; preds = %guard.skip.9887
  %t.9896 = or i64 %t.9852, %t.713
  %t.9898 = shl nuw nsw i64 %t.9896, 5
  %t.9900 = shl nuw nsw i64 %t.9853, 2
  %t.9899 = or i64 %t.9898, %t.9900
  %t.9901 = or i64 %t.9899, 128
  %t.9906 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.9901
  %t.9907 = bitcast i8 addrspace(3)* %t.9906 to float addrspace(3)*
  %t.9910 = load float, float addrspace(3)* %t.9907, align 4
  %t.9932 = mul i64 %out_n1, %t.9921
  %t.9933 = add i64 %out_off, %t.9882
  %t.9935 = add i64 %t.9933, %t.9932
  %t.9936 = shl i64 %t.9935, 2
  %t.9937 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9936
  %t.9938 = bitcast i8 addrspace(1)* %t.9937 to float addrspace(1)*
  store float %t.9910, float addrspace(1)* %t.9938, align 4
  br label %choose.end.9807

choose.end.9807:                                  ; preds = %guard.skip.9887, %guard.taken.9930, %choose.taken.9805
  %t.9967 = and i1 %t.9254, %t.1468
  %t.9974 = and i1 %t.9261, %t.1475
  %t.9976 = and i1 %t.9237, %t.1454
  %t.9977 = and i1 %t.9247, %t.9976
  %t.9978 = and i1 %t.1464, %t.9977
  %t.9979 = and i1 %t.9978, %t.9967
  %t.9980 = and i1 %t.9974, %t.9979
  br i1 %t.9980, label %choose.taken.9982, label %choose.missed.9983

choose.taken.9982:                                ; preds = %choose.end.9807
  %t.9995 = mul i64 %out_n1, %t.9236
  %t.9996 = add i64 %out_off, %t.1453
  %t.9998 = add i64 %t.9996, %t.9995
  %t.9999 = shl i64 %t.9998, 2
  %t.10000 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9999
  %t.10001 = bitcast i8 addrspace(1)* %t.10000 to float addrspace(1)*
  %t.10003 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.10004 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.52.slot.0.lcssa, float addrspace(1)* %t.10001, <2 x i64> %t.10003, <2 x i64> %t.10004, <2 x i64> zeroinitializer)
  br label %choose.end.9984

choose.missed.9983:                               ; preds = %choose.end.9807
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10009 = shl nuw nsw i64 %t.713, 5
  %t.10013 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10009
  %t.10014 = bitcast i8 addrspace(3)* %t.10013 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.52.slot.0.lcssa, float addrspace(3)* %t.10014, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10026 = lshr i64 %t.710.pre-phi, 3
  %t.10029 = and i64 %t.10026, 3
  %t.10030 = and i64 %t.710.pre-phi, 7
  %t.10041 = or i64 %t.10029, 96
  %t.10042 = or i64 %t.733, %t.10030
  %t.10045 = icmp slt i64 %t.10041, %acc.box0.high.slot.0.lcssa
  %t.10047 = icmp slt i64 %t.10042, %acc.box1.high.slot.0.lcssa
  %t.10050 = and i1 %t.10045, %t.10047
  %t.10054 = or i64 %t.10041, %t.739.pre-phi
  %t.10055 = icmp ult i64 %t.10054, %out_n0
  %t.10059 = add nuw nsw i64 %t.10042, %t.744.pre-phi
  %t.10060 = icmp ult i64 %t.10059, %out_n1
  %t.10061 = and i1 %t.10055, %t.10050
  %t.10062 = and i1 %t.10060, %t.10061
  br i1 %t.10062, label %guard.taken.10063, label %guard.skip.10064

guard.taken.10063:                                ; preds = %choose.missed.9983
  %t.10031 = or i64 %t.713, %t.10029
  %t.10032 = shl nuw nsw i64 %t.10031, 5
  %t.10033 = shl nuw nsw i64 %t.10030, 2
  %t.10034 = or i64 %t.10032, %t.10033
  %t.10039 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10034
  %t.10040 = bitcast i8 addrspace(3)* %t.10039 to float addrspace(3)*
  %t.10043 = load float, float addrspace(3)* %t.10040, align 4
  %t.10065 = mul i64 %out_n1, %t.10054
  %t.10066 = add i64 %out_off, %t.10059
  %t.10068 = add i64 %t.10066, %t.10065
  %t.10069 = shl i64 %t.10068, 2
  %t.10070 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10069
  %t.10071 = bitcast i8 addrspace(1)* %t.10070 to float addrspace(1)*
  store float %t.10043, float addrspace(1)* %t.10071, align 4
  br label %guard.skip.10064

guard.skip.10064:                                 ; preds = %guard.taken.10063, %choose.missed.9983
  %t.10085 = or i64 %t.10029, 100
  %t.10089 = icmp slt i64 %t.10085, %acc.box0.high.slot.0.lcssa
  %t.10094 = and i1 %t.10089, %t.10047
  %t.10098 = or i64 %t.10085, %t.739.pre-phi
  %t.10099 = icmp ult i64 %t.10098, %out_n0
  %t.10105 = and i1 %t.10099, %t.10094
  %t.10106 = and i1 %t.10060, %t.10105
  br i1 %t.10106, label %guard.taken.10107, label %choose.end.9984

guard.taken.10107:                                ; preds = %guard.skip.10064
  %t.10073 = or i64 %t.10029, %t.713
  %t.10075 = shl nuw nsw i64 %t.10073, 5
  %t.10077 = shl nuw nsw i64 %t.10030, 2
  %t.10076 = or i64 %t.10075, %t.10077
  %t.10078 = or i64 %t.10076, 128
  %t.10083 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10078
  %t.10084 = bitcast i8 addrspace(3)* %t.10083 to float addrspace(3)*
  %t.10087 = load float, float addrspace(3)* %t.10084, align 4
  %t.10109 = mul i64 %out_n1, %t.10098
  %t.10110 = add i64 %out_off, %t.10059
  %t.10112 = add i64 %t.10110, %t.10109
  %t.10113 = shl i64 %t.10112, 2
  %t.10114 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10113
  %t.10115 = bitcast i8 addrspace(1)* %t.10114 to float addrspace(1)*
  store float %t.10087, float addrspace(1)* %t.10115, align 4
  br label %choose.end.9984

choose.end.9984:                                  ; preds = %guard.skip.10064, %guard.taken.10107, %choose.taken.9982
  %t.10144 = and i1 %t.9431, %t.1468
  %t.10151 = and i1 %t.9438, %t.1475
  %t.10153 = and i1 %t.9414, %t.1454
  %t.10154 = and i1 %t.9424, %t.10153
  %t.10155 = and i1 %t.1464, %t.10154
  %t.10156 = and i1 %t.10155, %t.10144
  %t.10157 = and i1 %t.10151, %t.10156
  br i1 %t.10157, label %choose.taken.10159, label %choose.missed.10160

choose.taken.10159:                               ; preds = %choose.end.9984
  %t.10172 = mul i64 %out_n1, %t.9413
  %t.10173 = add i64 %out_off, %t.1453
  %t.10175 = add i64 %t.10173, %t.10172
  %t.10176 = shl i64 %t.10175, 2
  %t.10177 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10176
  %t.10178 = bitcast i8 addrspace(1)* %t.10177 to float addrspace(1)*
  %t.10180 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.10181 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.53.slot.0.lcssa, float addrspace(1)* %t.10178, <2 x i64> %t.10180, <2 x i64> %t.10181, <2 x i64> zeroinitializer)
  br label %choose.end.10161

choose.missed.10160:                              ; preds = %choose.end.9984
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10186 = shl nuw nsw i64 %t.713, 5
  %t.10190 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10186
  %t.10191 = bitcast i8 addrspace(3)* %t.10190 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.53.slot.0.lcssa, float addrspace(3)* %t.10191, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10203 = lshr i64 %t.710.pre-phi, 3
  %t.10206 = and i64 %t.10203, 3
  %t.10207 = and i64 %t.710.pre-phi, 7
  %t.10218 = or i64 %t.10206, 104
  %t.10219 = or i64 %t.733, %t.10207
  %t.10222 = icmp slt i64 %t.10218, %acc.box0.high.slot.0.lcssa
  %t.10224 = icmp slt i64 %t.10219, %acc.box1.high.slot.0.lcssa
  %t.10227 = and i1 %t.10222, %t.10224
  %t.10231 = or i64 %t.10218, %t.739.pre-phi
  %t.10232 = icmp ult i64 %t.10231, %out_n0
  %t.10236 = add nuw nsw i64 %t.10219, %t.744.pre-phi
  %t.10237 = icmp ult i64 %t.10236, %out_n1
  %t.10238 = and i1 %t.10232, %t.10227
  %t.10239 = and i1 %t.10237, %t.10238
  br i1 %t.10239, label %guard.taken.10240, label %guard.skip.10241

guard.taken.10240:                                ; preds = %choose.missed.10160
  %t.10208 = or i64 %t.713, %t.10206
  %t.10209 = shl nuw nsw i64 %t.10208, 5
  %t.10210 = shl nuw nsw i64 %t.10207, 2
  %t.10211 = or i64 %t.10209, %t.10210
  %t.10216 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10211
  %t.10217 = bitcast i8 addrspace(3)* %t.10216 to float addrspace(3)*
  %t.10220 = load float, float addrspace(3)* %t.10217, align 4
  %t.10242 = mul i64 %out_n1, %t.10231
  %t.10243 = add i64 %out_off, %t.10236
  %t.10245 = add i64 %t.10243, %t.10242
  %t.10246 = shl i64 %t.10245, 2
  %t.10247 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10246
  %t.10248 = bitcast i8 addrspace(1)* %t.10247 to float addrspace(1)*
  store float %t.10220, float addrspace(1)* %t.10248, align 4
  br label %guard.skip.10241

guard.skip.10241:                                 ; preds = %guard.taken.10240, %choose.missed.10160
  %t.10262 = or i64 %t.10206, 108
  %t.10266 = icmp slt i64 %t.10262, %acc.box0.high.slot.0.lcssa
  %t.10271 = and i1 %t.10266, %t.10224
  %t.10275 = or i64 %t.10262, %t.739.pre-phi
  %t.10276 = icmp ult i64 %t.10275, %out_n0
  %t.10282 = and i1 %t.10276, %t.10271
  %t.10283 = and i1 %t.10237, %t.10282
  br i1 %t.10283, label %guard.taken.10284, label %choose.end.10161

guard.taken.10284:                                ; preds = %guard.skip.10241
  %t.10250 = or i64 %t.10206, %t.713
  %t.10252 = shl nuw nsw i64 %t.10250, 5
  %t.10254 = shl nuw nsw i64 %t.10207, 2
  %t.10253 = or i64 %t.10252, %t.10254
  %t.10255 = or i64 %t.10253, 128
  %t.10260 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10255
  %t.10261 = bitcast i8 addrspace(3)* %t.10260 to float addrspace(3)*
  %t.10264 = load float, float addrspace(3)* %t.10261, align 4
  %t.10286 = mul i64 %out_n1, %t.10275
  %t.10287 = add i64 %out_off, %t.10236
  %t.10289 = add i64 %t.10287, %t.10286
  %t.10290 = shl i64 %t.10289, 2
  %t.10291 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10290
  %t.10292 = bitcast i8 addrspace(1)* %t.10291 to float addrspace(1)*
  store float %t.10264, float addrspace(1)* %t.10292, align 4
  br label %choose.end.10161

choose.end.10161:                                 ; preds = %guard.skip.10241, %guard.taken.10284, %choose.taken.10159
  %t.10321 = and i1 %t.9254, %t.1822
  %t.10328 = and i1 %t.9261, %t.1829
  %t.10330 = and i1 %t.9237, %t.1808
  %t.10331 = and i1 %t.9247, %t.10330
  %t.10332 = and i1 %t.1818, %t.10331
  %t.10333 = and i1 %t.10332, %t.10321
  %t.10334 = and i1 %t.10328, %t.10333
  br i1 %t.10334, label %choose.taken.10336, label %choose.missed.10337

choose.taken.10336:                               ; preds = %choose.end.10161
  %t.10349 = mul i64 %out_n1, %t.9236
  %t.10350 = add i64 %out_off, %t.1807
  %t.10352 = add i64 %t.10350, %t.10349
  %t.10353 = shl i64 %t.10352, 2
  %t.10354 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10353
  %t.10355 = bitcast i8 addrspace(1)* %t.10354 to float addrspace(1)*
  %t.10357 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.10358 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.54.slot.0.lcssa, float addrspace(1)* %t.10355, <2 x i64> %t.10357, <2 x i64> %t.10358, <2 x i64> zeroinitializer)
  br label %choose.end.10338

choose.missed.10337:                              ; preds = %choose.end.10161
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10363 = shl nuw nsw i64 %t.713, 5
  %t.10367 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10363
  %t.10368 = bitcast i8 addrspace(3)* %t.10367 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.54.slot.0.lcssa, float addrspace(3)* %t.10368, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10380 = lshr i64 %t.710.pre-phi, 3
  %t.10383 = and i64 %t.10380, 3
  %t.10384 = and i64 %t.710.pre-phi, 7
  %t.10395 = or i64 %t.10383, 96
  %t.10396 = or i64 %t.734, %t.10384
  %t.10399 = icmp slt i64 %t.10395, %acc.box0.high.slot.0.lcssa
  %t.10401 = icmp slt i64 %t.10396, %acc.box1.high.slot.0.lcssa
  %t.10404 = and i1 %t.10399, %t.10401
  %t.10408 = or i64 %t.10395, %t.739.pre-phi
  %t.10409 = icmp ult i64 %t.10408, %out_n0
  %t.10413 = add nuw nsw i64 %t.10396, %t.744.pre-phi
  %t.10414 = icmp ult i64 %t.10413, %out_n1
  %t.10415 = and i1 %t.10409, %t.10404
  %t.10416 = and i1 %t.10414, %t.10415
  br i1 %t.10416, label %guard.taken.10417, label %guard.skip.10418

guard.taken.10417:                                ; preds = %choose.missed.10337
  %t.10385 = or i64 %t.713, %t.10383
  %t.10386 = shl nuw nsw i64 %t.10385, 5
  %t.10387 = shl nuw nsw i64 %t.10384, 2
  %t.10388 = or i64 %t.10386, %t.10387
  %t.10393 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10388
  %t.10394 = bitcast i8 addrspace(3)* %t.10393 to float addrspace(3)*
  %t.10397 = load float, float addrspace(3)* %t.10394, align 4
  %t.10419 = mul i64 %out_n1, %t.10408
  %t.10420 = add i64 %out_off, %t.10413
  %t.10422 = add i64 %t.10420, %t.10419
  %t.10423 = shl i64 %t.10422, 2
  %t.10424 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10423
  %t.10425 = bitcast i8 addrspace(1)* %t.10424 to float addrspace(1)*
  store float %t.10397, float addrspace(1)* %t.10425, align 4
  br label %guard.skip.10418

guard.skip.10418:                                 ; preds = %guard.taken.10417, %choose.missed.10337
  %t.10439 = or i64 %t.10383, 100
  %t.10443 = icmp slt i64 %t.10439, %acc.box0.high.slot.0.lcssa
  %t.10448 = and i1 %t.10443, %t.10401
  %t.10452 = or i64 %t.10439, %t.739.pre-phi
  %t.10453 = icmp ult i64 %t.10452, %out_n0
  %t.10459 = and i1 %t.10453, %t.10448
  %t.10460 = and i1 %t.10414, %t.10459
  br i1 %t.10460, label %guard.taken.10461, label %choose.end.10338

guard.taken.10461:                                ; preds = %guard.skip.10418
  %t.10427 = or i64 %t.10383, %t.713
  %t.10429 = shl nuw nsw i64 %t.10427, 5
  %t.10431 = shl nuw nsw i64 %t.10384, 2
  %t.10430 = or i64 %t.10429, %t.10431
  %t.10432 = or i64 %t.10430, 128
  %t.10437 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10432
  %t.10438 = bitcast i8 addrspace(3)* %t.10437 to float addrspace(3)*
  %t.10441 = load float, float addrspace(3)* %t.10438, align 4
  %t.10463 = mul i64 %out_n1, %t.10452
  %t.10464 = add i64 %out_off, %t.10413
  %t.10466 = add i64 %t.10464, %t.10463
  %t.10467 = shl i64 %t.10466, 2
  %t.10468 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10467
  %t.10469 = bitcast i8 addrspace(1)* %t.10468 to float addrspace(1)*
  store float %t.10441, float addrspace(1)* %t.10469, align 4
  br label %choose.end.10338

choose.end.10338:                                 ; preds = %guard.skip.10418, %guard.taken.10461, %choose.taken.10336
  %t.10498 = and i1 %t.9431, %t.1822
  %t.10505 = and i1 %t.9438, %t.1829
  %t.10507 = and i1 %t.9414, %t.1808
  %t.10508 = and i1 %t.9424, %t.10507
  %t.10509 = and i1 %t.1818, %t.10508
  %t.10510 = and i1 %t.10509, %t.10498
  %t.10511 = and i1 %t.10505, %t.10510
  br i1 %t.10511, label %choose.taken.10513, label %choose.missed.10514

choose.taken.10513:                               ; preds = %choose.end.10338
  %t.10526 = mul i64 %out_n1, %t.9413
  %t.10527 = add i64 %out_off, %t.1807
  %t.10529 = add i64 %t.10527, %t.10526
  %t.10530 = shl i64 %t.10529, 2
  %t.10531 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10530
  %t.10532 = bitcast i8 addrspace(1)* %t.10531 to float addrspace(1)*
  %t.10534 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.10535 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.55.slot.0.lcssa, float addrspace(1)* %t.10532, <2 x i64> %t.10534, <2 x i64> %t.10535, <2 x i64> zeroinitializer)
  br label %choose.end.10515

choose.missed.10514:                              ; preds = %choose.end.10338
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10540 = shl nuw nsw i64 %t.713, 5
  %t.10544 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10540
  %t.10545 = bitcast i8 addrspace(3)* %t.10544 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.55.slot.0.lcssa, float addrspace(3)* %t.10545, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10557 = lshr i64 %t.710.pre-phi, 3
  %t.10560 = and i64 %t.10557, 3
  %t.10561 = and i64 %t.710.pre-phi, 7
  %t.10572 = or i64 %t.10560, 104
  %t.10573 = or i64 %t.734, %t.10561
  %t.10576 = icmp slt i64 %t.10572, %acc.box0.high.slot.0.lcssa
  %t.10578 = icmp slt i64 %t.10573, %acc.box1.high.slot.0.lcssa
  %t.10581 = and i1 %t.10576, %t.10578
  %t.10585 = or i64 %t.10572, %t.739.pre-phi
  %t.10586 = icmp ult i64 %t.10585, %out_n0
  %t.10590 = add nuw nsw i64 %t.10573, %t.744.pre-phi
  %t.10591 = icmp ult i64 %t.10590, %out_n1
  %t.10592 = and i1 %t.10586, %t.10581
  %t.10593 = and i1 %t.10591, %t.10592
  br i1 %t.10593, label %guard.taken.10594, label %guard.skip.10595

guard.taken.10594:                                ; preds = %choose.missed.10514
  %t.10562 = or i64 %t.713, %t.10560
  %t.10563 = shl nuw nsw i64 %t.10562, 5
  %t.10564 = shl nuw nsw i64 %t.10561, 2
  %t.10565 = or i64 %t.10563, %t.10564
  %t.10570 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10565
  %t.10571 = bitcast i8 addrspace(3)* %t.10570 to float addrspace(3)*
  %t.10574 = load float, float addrspace(3)* %t.10571, align 4
  %t.10596 = mul i64 %out_n1, %t.10585
  %t.10597 = add i64 %out_off, %t.10590
  %t.10599 = add i64 %t.10597, %t.10596
  %t.10600 = shl i64 %t.10599, 2
  %t.10601 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10600
  %t.10602 = bitcast i8 addrspace(1)* %t.10601 to float addrspace(1)*
  store float %t.10574, float addrspace(1)* %t.10602, align 4
  br label %guard.skip.10595

guard.skip.10595:                                 ; preds = %guard.taken.10594, %choose.missed.10514
  %t.10616 = or i64 %t.10560, 108
  %t.10620 = icmp slt i64 %t.10616, %acc.box0.high.slot.0.lcssa
  %t.10625 = and i1 %t.10620, %t.10578
  %t.10629 = or i64 %t.10616, %t.739.pre-phi
  %t.10630 = icmp ult i64 %t.10629, %out_n0
  %t.10636 = and i1 %t.10630, %t.10625
  %t.10637 = and i1 %t.10591, %t.10636
  br i1 %t.10637, label %guard.taken.10638, label %choose.end.10515

guard.taken.10638:                                ; preds = %guard.skip.10595
  %t.10604 = or i64 %t.10560, %t.713
  %t.10606 = shl nuw nsw i64 %t.10604, 5
  %t.10608 = shl nuw nsw i64 %t.10561, 2
  %t.10607 = or i64 %t.10606, %t.10608
  %t.10609 = or i64 %t.10607, 128
  %t.10614 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10609
  %t.10615 = bitcast i8 addrspace(3)* %t.10614 to float addrspace(3)*
  %t.10618 = load float, float addrspace(3)* %t.10615, align 4
  %t.10640 = mul i64 %out_n1, %t.10629
  %t.10641 = add i64 %out_off, %t.10590
  %t.10643 = add i64 %t.10641, %t.10640
  %t.10644 = shl i64 %t.10643, 2
  %t.10645 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10644
  %t.10646 = bitcast i8 addrspace(1)* %t.10645 to float addrspace(1)*
  store float %t.10618, float addrspace(1)* %t.10646, align 4
  br label %choose.end.10515

choose.end.10515:                                 ; preds = %guard.skip.10595, %guard.taken.10638, %choose.taken.10513
  %t.10652 = or i64 %t.739.pre-phi, 112
  %t.10653 = icmp ult i64 %t.10652, %out_n0
  %t.10662 = or i64 %t.739.pre-phi, 119
  %t.10663 = icmp ult i64 %t.10662, %out_n0
  %t.10670 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 112
  %t.10675 = and i1 %t.10670, %t.760
  %t.10677 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 119
  %t.10682 = and i1 %t.10677, %t.767
  %t.10684 = and i1 %t.10653, %t.746
  %t.10685 = and i1 %t.10663, %t.10684
  %t.10686 = and i1 %t.756, %t.10685
  %t.10687 = and i1 %t.10686, %t.10675
  %t.10688 = and i1 %t.10682, %t.10687
  br i1 %t.10688, label %choose.taken.10690, label %choose.missed.10691

choose.taken.10690:                               ; preds = %choose.end.10515
  %t.10703 = mul i64 %out_n1, %t.10652
  %t.10704 = add i64 %out_off, %t.745
  %t.10706 = add i64 %t.10704, %t.10703
  %t.10707 = shl i64 %t.10706, 2
  %t.10708 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10707
  %t.10709 = bitcast i8 addrspace(1)* %t.10708 to float addrspace(1)*
  %t.10711 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.10712 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.56.slot.0.lcssa, float addrspace(1)* %t.10709, <2 x i64> %t.10711, <2 x i64> %t.10712, <2 x i64> zeroinitializer)
  br label %choose.end.10692

choose.missed.10691:                              ; preds = %choose.end.10515
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10717 = shl nuw nsw i64 %t.713, 5
  %t.10721 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10717
  %t.10722 = bitcast i8 addrspace(3)* %t.10721 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.56.slot.0.lcssa, float addrspace(3)* %t.10722, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10734 = lshr i64 %t.710.pre-phi, 3
  %t.10737 = and i64 %t.10734, 3
  %t.10738 = and i64 %t.710.pre-phi, 7
  %t.10749 = or i64 %t.10737, 112
  %t.10750 = or i64 %t.713, %t.10738
  %t.10753 = icmp slt i64 %t.10749, %acc.box0.high.slot.0.lcssa
  %t.10755 = icmp slt i64 %t.10750, %acc.box1.high.slot.0.lcssa
  %t.10758 = and i1 %t.10753, %t.10755
  %t.10762 = or i64 %t.10749, %t.739.pre-phi
  %t.10763 = icmp ult i64 %t.10762, %out_n0
  %t.10767 = add nuw nsw i64 %t.10750, %t.744.pre-phi
  %t.10768 = icmp ult i64 %t.10767, %out_n1
  %t.10769 = and i1 %t.10763, %t.10758
  %t.10770 = and i1 %t.10768, %t.10769
  br i1 %t.10770, label %guard.taken.10771, label %guard.skip.10772

guard.taken.10771:                                ; preds = %choose.missed.10691
  %t.10739 = or i64 %t.713, %t.10737
  %t.10740 = shl nuw nsw i64 %t.10739, 5
  %t.10741 = shl nuw nsw i64 %t.10738, 2
  %t.10742 = or i64 %t.10740, %t.10741
  %t.10747 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10742
  %t.10748 = bitcast i8 addrspace(3)* %t.10747 to float addrspace(3)*
  %t.10751 = load float, float addrspace(3)* %t.10748, align 4
  %t.10773 = mul i64 %out_n1, %t.10762
  %t.10774 = add i64 %out_off, %t.10767
  %t.10776 = add i64 %t.10774, %t.10773
  %t.10777 = shl i64 %t.10776, 2
  %t.10778 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10777
  %t.10779 = bitcast i8 addrspace(1)* %t.10778 to float addrspace(1)*
  store float %t.10751, float addrspace(1)* %t.10779, align 4
  br label %guard.skip.10772

guard.skip.10772:                                 ; preds = %guard.taken.10771, %choose.missed.10691
  %t.10793 = or i64 %t.10737, 116
  %t.10797 = icmp slt i64 %t.10793, %acc.box0.high.slot.0.lcssa
  %t.10802 = and i1 %t.10797, %t.10755
  %t.10806 = or i64 %t.10793, %t.739.pre-phi
  %t.10807 = icmp ult i64 %t.10806, %out_n0
  %t.10813 = and i1 %t.10807, %t.10802
  %t.10814 = and i1 %t.10768, %t.10813
  br i1 %t.10814, label %guard.taken.10815, label %choose.end.10692

guard.taken.10815:                                ; preds = %guard.skip.10772
  %t.10781 = or i64 %t.10737, %t.713
  %t.10783 = shl nuw nsw i64 %t.10781, 5
  %t.10785 = shl nuw nsw i64 %t.10738, 2
  %t.10784 = or i64 %t.10783, %t.10785
  %t.10786 = or i64 %t.10784, 128
  %t.10791 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10786
  %t.10792 = bitcast i8 addrspace(3)* %t.10791 to float addrspace(3)*
  %t.10795 = load float, float addrspace(3)* %t.10792, align 4
  %t.10817 = mul i64 %out_n1, %t.10806
  %t.10818 = add i64 %out_off, %t.10767
  %t.10820 = add i64 %t.10818, %t.10817
  %t.10821 = shl i64 %t.10820, 2
  %t.10822 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10821
  %t.10823 = bitcast i8 addrspace(1)* %t.10822 to float addrspace(1)*
  store float %t.10795, float addrspace(1)* %t.10823, align 4
  br label %choose.end.10692

choose.end.10692:                                 ; preds = %guard.skip.10772, %guard.taken.10815, %choose.taken.10690
  %t.10829 = or i64 %t.739.pre-phi, 120
  %t.10830 = icmp ult i64 %t.10829, %out_n0
  %t.10839 = or i64 %t.739.pre-phi, 127
  %t.10840 = icmp ult i64 %t.10839, %out_n0
  %t.10847 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 120
  %t.10852 = and i1 %t.10847, %t.760
  %t.10854 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 127
  %t.10859 = and i1 %t.10854, %t.767
  %t.10861 = and i1 %t.10830, %t.746
  %t.10862 = and i1 %t.10840, %t.10861
  %t.10863 = and i1 %t.756, %t.10862
  %t.10864 = and i1 %t.10863, %t.10852
  %t.10865 = and i1 %t.10859, %t.10864
  br i1 %t.10865, label %choose.taken.10867, label %choose.missed.10868

choose.taken.10867:                               ; preds = %choose.end.10692
  %t.10880 = mul i64 %out_n1, %t.10829
  %t.10881 = add i64 %out_off, %t.745
  %t.10883 = add i64 %t.10881, %t.10880
  %t.10884 = shl i64 %t.10883, 2
  %t.10885 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10884
  %t.10886 = bitcast i8 addrspace(1)* %t.10885 to float addrspace(1)*
  %t.10888 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.10889 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.57.slot.0.lcssa, float addrspace(1)* %t.10886, <2 x i64> %t.10888, <2 x i64> %t.10889, <2 x i64> zeroinitializer)
  br label %choose.end.10869

choose.missed.10868:                              ; preds = %choose.end.10692
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10894 = shl nuw nsw i64 %t.713, 5
  %t.10898 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10894
  %t.10899 = bitcast i8 addrspace(3)* %t.10898 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.57.slot.0.lcssa, float addrspace(3)* %t.10899, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.10911 = lshr i64 %t.710.pre-phi, 3
  %t.10914 = and i64 %t.10911, 3
  %t.10915 = and i64 %t.710.pre-phi, 7
  %t.10926 = or i64 %t.10914, 120
  %t.10927 = or i64 %t.713, %t.10915
  %t.10930 = icmp slt i64 %t.10926, %acc.box0.high.slot.0.lcssa
  %t.10932 = icmp slt i64 %t.10927, %acc.box1.high.slot.0.lcssa
  %t.10935 = and i1 %t.10930, %t.10932
  %t.10939 = or i64 %t.10926, %t.739.pre-phi
  %t.10940 = icmp ult i64 %t.10939, %out_n0
  %t.10944 = add nuw nsw i64 %t.10927, %t.744.pre-phi
  %t.10945 = icmp ult i64 %t.10944, %out_n1
  %t.10946 = and i1 %t.10940, %t.10935
  %t.10947 = and i1 %t.10945, %t.10946
  br i1 %t.10947, label %guard.taken.10948, label %guard.skip.10949

guard.taken.10948:                                ; preds = %choose.missed.10868
  %t.10916 = or i64 %t.713, %t.10914
  %t.10917 = shl nuw nsw i64 %t.10916, 5
  %t.10918 = shl nuw nsw i64 %t.10915, 2
  %t.10919 = or i64 %t.10917, %t.10918
  %t.10924 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10919
  %t.10925 = bitcast i8 addrspace(3)* %t.10924 to float addrspace(3)*
  %t.10928 = load float, float addrspace(3)* %t.10925, align 4
  %t.10950 = mul i64 %out_n1, %t.10939
  %t.10951 = add i64 %out_off, %t.10944
  %t.10953 = add i64 %t.10951, %t.10950
  %t.10954 = shl i64 %t.10953, 2
  %t.10955 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10954
  %t.10956 = bitcast i8 addrspace(1)* %t.10955 to float addrspace(1)*
  store float %t.10928, float addrspace(1)* %t.10956, align 4
  br label %guard.skip.10949

guard.skip.10949:                                 ; preds = %guard.taken.10948, %choose.missed.10868
  %t.10970 = or i64 %t.10914, 124
  %t.10974 = icmp slt i64 %t.10970, %acc.box0.high.slot.0.lcssa
  %t.10979 = and i1 %t.10974, %t.10932
  %t.10983 = or i64 %t.10970, %t.739.pre-phi
  %t.10984 = icmp ult i64 %t.10983, %out_n0
  %t.10990 = and i1 %t.10984, %t.10979
  %t.10991 = and i1 %t.10945, %t.10990
  br i1 %t.10991, label %guard.taken.10992, label %choose.end.10869

guard.taken.10992:                                ; preds = %guard.skip.10949
  %t.10958 = or i64 %t.10914, %t.713
  %t.10960 = shl nuw nsw i64 %t.10958, 5
  %t.10962 = shl nuw nsw i64 %t.10915, 2
  %t.10961 = or i64 %t.10960, %t.10962
  %t.10963 = or i64 %t.10961, 128
  %t.10968 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.10963
  %t.10969 = bitcast i8 addrspace(3)* %t.10968 to float addrspace(3)*
  %t.10972 = load float, float addrspace(3)* %t.10969, align 4
  %t.10994 = mul i64 %out_n1, %t.10983
  %t.10995 = add i64 %out_off, %t.10944
  %t.10997 = add i64 %t.10995, %t.10994
  %t.10998 = shl i64 %t.10997, 2
  %t.10999 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10998
  %t.11000 = bitcast i8 addrspace(1)* %t.10999 to float addrspace(1)*
  store float %t.10972, float addrspace(1)* %t.11000, align 4
  br label %choose.end.10869

choose.end.10869:                                 ; preds = %guard.skip.10949, %guard.taken.10992, %choose.taken.10867
  %t.11029 = and i1 %t.10670, %t.1114
  %t.11036 = and i1 %t.10677, %t.1121
  %t.11038 = and i1 %t.10653, %t.1100
  %t.11039 = and i1 %t.10663, %t.11038
  %t.11040 = and i1 %t.1110, %t.11039
  %t.11041 = and i1 %t.11040, %t.11029
  %t.11042 = and i1 %t.11036, %t.11041
  br i1 %t.11042, label %choose.taken.11044, label %choose.missed.11045

choose.taken.11044:                               ; preds = %choose.end.10869
  %t.11057 = mul i64 %out_n1, %t.10652
  %t.11058 = add i64 %out_off, %t.1099
  %t.11060 = add i64 %t.11058, %t.11057
  %t.11061 = shl i64 %t.11060, 2
  %t.11062 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11061
  %t.11063 = bitcast i8 addrspace(1)* %t.11062 to float addrspace(1)*
  %t.11065 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.11066 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.58.slot.0.lcssa, float addrspace(1)* %t.11063, <2 x i64> %t.11065, <2 x i64> %t.11066, <2 x i64> zeroinitializer)
  br label %choose.end.11046

choose.missed.11045:                              ; preds = %choose.end.10869
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11071 = shl nuw nsw i64 %t.713, 5
  %t.11075 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11071
  %t.11076 = bitcast i8 addrspace(3)* %t.11075 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.58.slot.0.lcssa, float addrspace(3)* %t.11076, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11088 = lshr i64 %t.710.pre-phi, 3
  %t.11091 = and i64 %t.11088, 3
  %t.11092 = and i64 %t.710.pre-phi, 7
  %t.11103 = or i64 %t.11091, 112
  %t.11104 = or i64 %t.732, %t.11092
  %t.11107 = icmp slt i64 %t.11103, %acc.box0.high.slot.0.lcssa
  %t.11109 = icmp slt i64 %t.11104, %acc.box1.high.slot.0.lcssa
  %t.11112 = and i1 %t.11107, %t.11109
  %t.11116 = or i64 %t.11103, %t.739.pre-phi
  %t.11117 = icmp ult i64 %t.11116, %out_n0
  %t.11121 = add nuw nsw i64 %t.11104, %t.744.pre-phi
  %t.11122 = icmp ult i64 %t.11121, %out_n1
  %t.11123 = and i1 %t.11117, %t.11112
  %t.11124 = and i1 %t.11122, %t.11123
  br i1 %t.11124, label %guard.taken.11125, label %guard.skip.11126

guard.taken.11125:                                ; preds = %choose.missed.11045
  %t.11093 = or i64 %t.713, %t.11091
  %t.11094 = shl nuw nsw i64 %t.11093, 5
  %t.11095 = shl nuw nsw i64 %t.11092, 2
  %t.11096 = or i64 %t.11094, %t.11095
  %t.11101 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11096
  %t.11102 = bitcast i8 addrspace(3)* %t.11101 to float addrspace(3)*
  %t.11105 = load float, float addrspace(3)* %t.11102, align 4
  %t.11127 = mul i64 %out_n1, %t.11116
  %t.11128 = add i64 %out_off, %t.11121
  %t.11130 = add i64 %t.11128, %t.11127
  %t.11131 = shl i64 %t.11130, 2
  %t.11132 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11131
  %t.11133 = bitcast i8 addrspace(1)* %t.11132 to float addrspace(1)*
  store float %t.11105, float addrspace(1)* %t.11133, align 4
  br label %guard.skip.11126

guard.skip.11126:                                 ; preds = %guard.taken.11125, %choose.missed.11045
  %t.11147 = or i64 %t.11091, 116
  %t.11151 = icmp slt i64 %t.11147, %acc.box0.high.slot.0.lcssa
  %t.11156 = and i1 %t.11151, %t.11109
  %t.11160 = or i64 %t.11147, %t.739.pre-phi
  %t.11161 = icmp ult i64 %t.11160, %out_n0
  %t.11167 = and i1 %t.11161, %t.11156
  %t.11168 = and i1 %t.11122, %t.11167
  br i1 %t.11168, label %guard.taken.11169, label %choose.end.11046

guard.taken.11169:                                ; preds = %guard.skip.11126
  %t.11135 = or i64 %t.11091, %t.713
  %t.11137 = shl nuw nsw i64 %t.11135, 5
  %t.11139 = shl nuw nsw i64 %t.11092, 2
  %t.11138 = or i64 %t.11137, %t.11139
  %t.11140 = or i64 %t.11138, 128
  %t.11145 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11140
  %t.11146 = bitcast i8 addrspace(3)* %t.11145 to float addrspace(3)*
  %t.11149 = load float, float addrspace(3)* %t.11146, align 4
  %t.11171 = mul i64 %out_n1, %t.11160
  %t.11172 = add i64 %out_off, %t.11121
  %t.11174 = add i64 %t.11172, %t.11171
  %t.11175 = shl i64 %t.11174, 2
  %t.11176 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11175
  %t.11177 = bitcast i8 addrspace(1)* %t.11176 to float addrspace(1)*
  store float %t.11149, float addrspace(1)* %t.11177, align 4
  br label %choose.end.11046

choose.end.11046:                                 ; preds = %guard.skip.11126, %guard.taken.11169, %choose.taken.11044
  %t.11206 = and i1 %t.10847, %t.1114
  %t.11213 = and i1 %t.10854, %t.1121
  %t.11215 = and i1 %t.10830, %t.1100
  %t.11216 = and i1 %t.10840, %t.11215
  %t.11217 = and i1 %t.1110, %t.11216
  %t.11218 = and i1 %t.11217, %t.11206
  %t.11219 = and i1 %t.11213, %t.11218
  br i1 %t.11219, label %choose.taken.11221, label %choose.missed.11222

choose.taken.11221:                               ; preds = %choose.end.11046
  %t.11234 = mul i64 %out_n1, %t.10829
  %t.11235 = add i64 %out_off, %t.1099
  %t.11237 = add i64 %t.11235, %t.11234
  %t.11238 = shl i64 %t.11237, 2
  %t.11239 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11238
  %t.11240 = bitcast i8 addrspace(1)* %t.11239 to float addrspace(1)*
  %t.11242 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.11243 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.59.slot.0.lcssa, float addrspace(1)* %t.11240, <2 x i64> %t.11242, <2 x i64> %t.11243, <2 x i64> zeroinitializer)
  br label %choose.end.11223

choose.missed.11222:                              ; preds = %choose.end.11046
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11248 = shl nuw nsw i64 %t.713, 5
  %t.11252 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11248
  %t.11253 = bitcast i8 addrspace(3)* %t.11252 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.59.slot.0.lcssa, float addrspace(3)* %t.11253, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11265 = lshr i64 %t.710.pre-phi, 3
  %t.11268 = and i64 %t.11265, 3
  %t.11269 = and i64 %t.710.pre-phi, 7
  %t.11280 = or i64 %t.11268, 120
  %t.11281 = or i64 %t.732, %t.11269
  %t.11284 = icmp slt i64 %t.11280, %acc.box0.high.slot.0.lcssa
  %t.11286 = icmp slt i64 %t.11281, %acc.box1.high.slot.0.lcssa
  %t.11289 = and i1 %t.11284, %t.11286
  %t.11293 = or i64 %t.11280, %t.739.pre-phi
  %t.11294 = icmp ult i64 %t.11293, %out_n0
  %t.11298 = add nuw nsw i64 %t.11281, %t.744.pre-phi
  %t.11299 = icmp ult i64 %t.11298, %out_n1
  %t.11300 = and i1 %t.11294, %t.11289
  %t.11301 = and i1 %t.11299, %t.11300
  br i1 %t.11301, label %guard.taken.11302, label %guard.skip.11303

guard.taken.11302:                                ; preds = %choose.missed.11222
  %t.11270 = or i64 %t.713, %t.11268
  %t.11271 = shl nuw nsw i64 %t.11270, 5
  %t.11272 = shl nuw nsw i64 %t.11269, 2
  %t.11273 = or i64 %t.11271, %t.11272
  %t.11278 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11273
  %t.11279 = bitcast i8 addrspace(3)* %t.11278 to float addrspace(3)*
  %t.11282 = load float, float addrspace(3)* %t.11279, align 4
  %t.11304 = mul i64 %out_n1, %t.11293
  %t.11305 = add i64 %out_off, %t.11298
  %t.11307 = add i64 %t.11305, %t.11304
  %t.11308 = shl i64 %t.11307, 2
  %t.11309 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11308
  %t.11310 = bitcast i8 addrspace(1)* %t.11309 to float addrspace(1)*
  store float %t.11282, float addrspace(1)* %t.11310, align 4
  br label %guard.skip.11303

guard.skip.11303:                                 ; preds = %guard.taken.11302, %choose.missed.11222
  %t.11324 = or i64 %t.11268, 124
  %t.11328 = icmp slt i64 %t.11324, %acc.box0.high.slot.0.lcssa
  %t.11333 = and i1 %t.11328, %t.11286
  %t.11337 = or i64 %t.11324, %t.739.pre-phi
  %t.11338 = icmp ult i64 %t.11337, %out_n0
  %t.11344 = and i1 %t.11338, %t.11333
  %t.11345 = and i1 %t.11299, %t.11344
  br i1 %t.11345, label %guard.taken.11346, label %choose.end.11223

guard.taken.11346:                                ; preds = %guard.skip.11303
  %t.11312 = or i64 %t.11268, %t.713
  %t.11314 = shl nuw nsw i64 %t.11312, 5
  %t.11316 = shl nuw nsw i64 %t.11269, 2
  %t.11315 = or i64 %t.11314, %t.11316
  %t.11317 = or i64 %t.11315, 128
  %t.11322 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11317
  %t.11323 = bitcast i8 addrspace(3)* %t.11322 to float addrspace(3)*
  %t.11326 = load float, float addrspace(3)* %t.11323, align 4
  %t.11348 = mul i64 %out_n1, %t.11337
  %t.11349 = add i64 %out_off, %t.11298
  %t.11351 = add i64 %t.11349, %t.11348
  %t.11352 = shl i64 %t.11351, 2
  %t.11353 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11352
  %t.11354 = bitcast i8 addrspace(1)* %t.11353 to float addrspace(1)*
  store float %t.11326, float addrspace(1)* %t.11354, align 4
  br label %choose.end.11223

choose.end.11223:                                 ; preds = %guard.skip.11303, %guard.taken.11346, %choose.taken.11221
  %t.11383 = and i1 %t.10670, %t.1468
  %t.11390 = and i1 %t.10677, %t.1475
  %t.11392 = and i1 %t.10653, %t.1454
  %t.11393 = and i1 %t.10663, %t.11392
  %t.11394 = and i1 %t.1464, %t.11393
  %t.11395 = and i1 %t.11394, %t.11383
  %t.11396 = and i1 %t.11390, %t.11395
  br i1 %t.11396, label %choose.taken.11398, label %choose.missed.11399

choose.taken.11398:                               ; preds = %choose.end.11223
  %t.11411 = mul i64 %out_n1, %t.10652
  %t.11412 = add i64 %out_off, %t.1453
  %t.11414 = add i64 %t.11412, %t.11411
  %t.11415 = shl i64 %t.11414, 2
  %t.11416 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11415
  %t.11417 = bitcast i8 addrspace(1)* %t.11416 to float addrspace(1)*
  %t.11419 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.11420 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.60.slot.0.lcssa, float addrspace(1)* %t.11417, <2 x i64> %t.11419, <2 x i64> %t.11420, <2 x i64> zeroinitializer)
  br label %choose.end.11400

choose.missed.11399:                              ; preds = %choose.end.11223
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11425 = shl nuw nsw i64 %t.713, 5
  %t.11429 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11425
  %t.11430 = bitcast i8 addrspace(3)* %t.11429 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.60.slot.0.lcssa, float addrspace(3)* %t.11430, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11442 = lshr i64 %t.710.pre-phi, 3
  %t.11445 = and i64 %t.11442, 3
  %t.11446 = and i64 %t.710.pre-phi, 7
  %t.11457 = or i64 %t.11445, 112
  %t.11458 = or i64 %t.733, %t.11446
  %t.11461 = icmp slt i64 %t.11457, %acc.box0.high.slot.0.lcssa
  %t.11463 = icmp slt i64 %t.11458, %acc.box1.high.slot.0.lcssa
  %t.11466 = and i1 %t.11461, %t.11463
  %t.11470 = or i64 %t.11457, %t.739.pre-phi
  %t.11471 = icmp ult i64 %t.11470, %out_n0
  %t.11475 = add nuw nsw i64 %t.11458, %t.744.pre-phi
  %t.11476 = icmp ult i64 %t.11475, %out_n1
  %t.11477 = and i1 %t.11471, %t.11466
  %t.11478 = and i1 %t.11476, %t.11477
  br i1 %t.11478, label %guard.taken.11479, label %guard.skip.11480

guard.taken.11479:                                ; preds = %choose.missed.11399
  %t.11447 = or i64 %t.713, %t.11445
  %t.11448 = shl nuw nsw i64 %t.11447, 5
  %t.11449 = shl nuw nsw i64 %t.11446, 2
  %t.11450 = or i64 %t.11448, %t.11449
  %t.11455 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11450
  %t.11456 = bitcast i8 addrspace(3)* %t.11455 to float addrspace(3)*
  %t.11459 = load float, float addrspace(3)* %t.11456, align 4
  %t.11481 = mul i64 %out_n1, %t.11470
  %t.11482 = add i64 %out_off, %t.11475
  %t.11484 = add i64 %t.11482, %t.11481
  %t.11485 = shl i64 %t.11484, 2
  %t.11486 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11485
  %t.11487 = bitcast i8 addrspace(1)* %t.11486 to float addrspace(1)*
  store float %t.11459, float addrspace(1)* %t.11487, align 4
  br label %guard.skip.11480

guard.skip.11480:                                 ; preds = %guard.taken.11479, %choose.missed.11399
  %t.11501 = or i64 %t.11445, 116
  %t.11505 = icmp slt i64 %t.11501, %acc.box0.high.slot.0.lcssa
  %t.11510 = and i1 %t.11505, %t.11463
  %t.11514 = or i64 %t.11501, %t.739.pre-phi
  %t.11515 = icmp ult i64 %t.11514, %out_n0
  %t.11521 = and i1 %t.11515, %t.11510
  %t.11522 = and i1 %t.11476, %t.11521
  br i1 %t.11522, label %guard.taken.11523, label %choose.end.11400

guard.taken.11523:                                ; preds = %guard.skip.11480
  %t.11489 = or i64 %t.11445, %t.713
  %t.11491 = shl nuw nsw i64 %t.11489, 5
  %t.11493 = shl nuw nsw i64 %t.11446, 2
  %t.11492 = or i64 %t.11491, %t.11493
  %t.11494 = or i64 %t.11492, 128
  %t.11499 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11494
  %t.11500 = bitcast i8 addrspace(3)* %t.11499 to float addrspace(3)*
  %t.11503 = load float, float addrspace(3)* %t.11500, align 4
  %t.11525 = mul i64 %out_n1, %t.11514
  %t.11526 = add i64 %out_off, %t.11475
  %t.11528 = add i64 %t.11526, %t.11525
  %t.11529 = shl i64 %t.11528, 2
  %t.11530 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11529
  %t.11531 = bitcast i8 addrspace(1)* %t.11530 to float addrspace(1)*
  store float %t.11503, float addrspace(1)* %t.11531, align 4
  br label %choose.end.11400

choose.end.11400:                                 ; preds = %guard.skip.11480, %guard.taken.11523, %choose.taken.11398
  %t.11560 = and i1 %t.10847, %t.1468
  %t.11567 = and i1 %t.10854, %t.1475
  %t.11569 = and i1 %t.10830, %t.1454
  %t.11570 = and i1 %t.10840, %t.11569
  %t.11571 = and i1 %t.1464, %t.11570
  %t.11572 = and i1 %t.11571, %t.11560
  %t.11573 = and i1 %t.11567, %t.11572
  br i1 %t.11573, label %choose.taken.11575, label %choose.missed.11576

choose.taken.11575:                               ; preds = %choose.end.11400
  %t.11588 = mul i64 %out_n1, %t.10829
  %t.11589 = add i64 %out_off, %t.1453
  %t.11591 = add i64 %t.11589, %t.11588
  %t.11592 = shl i64 %t.11591, 2
  %t.11593 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11592
  %t.11594 = bitcast i8 addrspace(1)* %t.11593 to float addrspace(1)*
  %t.11596 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.11597 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.61.slot.0.lcssa, float addrspace(1)* %t.11594, <2 x i64> %t.11596, <2 x i64> %t.11597, <2 x i64> zeroinitializer)
  br label %choose.end.11577

choose.missed.11576:                              ; preds = %choose.end.11400
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11602 = shl nuw nsw i64 %t.713, 5
  %t.11606 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11602
  %t.11607 = bitcast i8 addrspace(3)* %t.11606 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.61.slot.0.lcssa, float addrspace(3)* %t.11607, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11619 = lshr i64 %t.710.pre-phi, 3
  %t.11622 = and i64 %t.11619, 3
  %t.11623 = and i64 %t.710.pre-phi, 7
  %t.11634 = or i64 %t.11622, 120
  %t.11635 = or i64 %t.733, %t.11623
  %t.11638 = icmp slt i64 %t.11634, %acc.box0.high.slot.0.lcssa
  %t.11640 = icmp slt i64 %t.11635, %acc.box1.high.slot.0.lcssa
  %t.11643 = and i1 %t.11638, %t.11640
  %t.11647 = or i64 %t.11634, %t.739.pre-phi
  %t.11648 = icmp ult i64 %t.11647, %out_n0
  %t.11652 = add nuw nsw i64 %t.11635, %t.744.pre-phi
  %t.11653 = icmp ult i64 %t.11652, %out_n1
  %t.11654 = and i1 %t.11648, %t.11643
  %t.11655 = and i1 %t.11653, %t.11654
  br i1 %t.11655, label %guard.taken.11656, label %guard.skip.11657

guard.taken.11656:                                ; preds = %choose.missed.11576
  %t.11624 = or i64 %t.713, %t.11622
  %t.11625 = shl nuw nsw i64 %t.11624, 5
  %t.11626 = shl nuw nsw i64 %t.11623, 2
  %t.11627 = or i64 %t.11625, %t.11626
  %t.11632 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11627
  %t.11633 = bitcast i8 addrspace(3)* %t.11632 to float addrspace(3)*
  %t.11636 = load float, float addrspace(3)* %t.11633, align 4
  %t.11658 = mul i64 %out_n1, %t.11647
  %t.11659 = add i64 %out_off, %t.11652
  %t.11661 = add i64 %t.11659, %t.11658
  %t.11662 = shl i64 %t.11661, 2
  %t.11663 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11662
  %t.11664 = bitcast i8 addrspace(1)* %t.11663 to float addrspace(1)*
  store float %t.11636, float addrspace(1)* %t.11664, align 4
  br label %guard.skip.11657

guard.skip.11657:                                 ; preds = %guard.taken.11656, %choose.missed.11576
  %t.11678 = or i64 %t.11622, 124
  %t.11682 = icmp slt i64 %t.11678, %acc.box0.high.slot.0.lcssa
  %t.11687 = and i1 %t.11682, %t.11640
  %t.11691 = or i64 %t.11678, %t.739.pre-phi
  %t.11692 = icmp ult i64 %t.11691, %out_n0
  %t.11698 = and i1 %t.11692, %t.11687
  %t.11699 = and i1 %t.11653, %t.11698
  br i1 %t.11699, label %guard.taken.11700, label %choose.end.11577

guard.taken.11700:                                ; preds = %guard.skip.11657
  %t.11666 = or i64 %t.11622, %t.713
  %t.11668 = shl nuw nsw i64 %t.11666, 5
  %t.11670 = shl nuw nsw i64 %t.11623, 2
  %t.11669 = or i64 %t.11668, %t.11670
  %t.11671 = or i64 %t.11669, 128
  %t.11676 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11671
  %t.11677 = bitcast i8 addrspace(3)* %t.11676 to float addrspace(3)*
  %t.11680 = load float, float addrspace(3)* %t.11677, align 4
  %t.11702 = mul i64 %out_n1, %t.11691
  %t.11703 = add i64 %out_off, %t.11652
  %t.11705 = add i64 %t.11703, %t.11702
  %t.11706 = shl i64 %t.11705, 2
  %t.11707 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11706
  %t.11708 = bitcast i8 addrspace(1)* %t.11707 to float addrspace(1)*
  store float %t.11680, float addrspace(1)* %t.11708, align 4
  br label %choose.end.11577

choose.end.11577:                                 ; preds = %guard.skip.11657, %guard.taken.11700, %choose.taken.11575
  %t.11737 = and i1 %t.10670, %t.1822
  %t.11744 = and i1 %t.10677, %t.1829
  %t.11746 = and i1 %t.10653, %t.1808
  %t.11747 = and i1 %t.10663, %t.11746
  %t.11748 = and i1 %t.1818, %t.11747
  %t.11749 = and i1 %t.11748, %t.11737
  %t.11750 = and i1 %t.11744, %t.11749
  br i1 %t.11750, label %choose.taken.11752, label %choose.missed.11753

choose.taken.11752:                               ; preds = %choose.end.11577
  %t.11765 = mul i64 %out_n1, %t.10652
  %t.11766 = add i64 %out_off, %t.1807
  %t.11768 = add i64 %t.11766, %t.11765
  %t.11769 = shl i64 %t.11768, 2
  %t.11770 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11769
  %t.11771 = bitcast i8 addrspace(1)* %t.11770 to float addrspace(1)*
  %t.11773 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.11774 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.62.slot.0.lcssa, float addrspace(1)* %t.11771, <2 x i64> %t.11773, <2 x i64> %t.11774, <2 x i64> zeroinitializer)
  br label %choose.end.11754

choose.missed.11753:                              ; preds = %choose.end.11577
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11779 = shl nuw nsw i64 %t.713, 5
  %t.11783 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11779
  %t.11784 = bitcast i8 addrspace(3)* %t.11783 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.62.slot.0.lcssa, float addrspace(3)* %t.11784, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11796 = lshr i64 %t.710.pre-phi, 3
  %t.11799 = and i64 %t.11796, 3
  %t.11800 = and i64 %t.710.pre-phi, 7
  %t.11811 = or i64 %t.11799, 112
  %t.11812 = or i64 %t.734, %t.11800
  %t.11815 = icmp slt i64 %t.11811, %acc.box0.high.slot.0.lcssa
  %t.11817 = icmp slt i64 %t.11812, %acc.box1.high.slot.0.lcssa
  %t.11820 = and i1 %t.11815, %t.11817
  %t.11824 = or i64 %t.11811, %t.739.pre-phi
  %t.11825 = icmp ult i64 %t.11824, %out_n0
  %t.11829 = add nuw nsw i64 %t.11812, %t.744.pre-phi
  %t.11830 = icmp ult i64 %t.11829, %out_n1
  %t.11831 = and i1 %t.11825, %t.11820
  %t.11832 = and i1 %t.11830, %t.11831
  br i1 %t.11832, label %guard.taken.11833, label %guard.skip.11834

guard.taken.11833:                                ; preds = %choose.missed.11753
  %t.11801 = or i64 %t.713, %t.11799
  %t.11802 = shl nuw nsw i64 %t.11801, 5
  %t.11803 = shl nuw nsw i64 %t.11800, 2
  %t.11804 = or i64 %t.11802, %t.11803
  %t.11809 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11804
  %t.11810 = bitcast i8 addrspace(3)* %t.11809 to float addrspace(3)*
  %t.11813 = load float, float addrspace(3)* %t.11810, align 4
  %t.11835 = mul i64 %out_n1, %t.11824
  %t.11836 = add i64 %out_off, %t.11829
  %t.11838 = add i64 %t.11836, %t.11835
  %t.11839 = shl i64 %t.11838, 2
  %t.11840 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11839
  %t.11841 = bitcast i8 addrspace(1)* %t.11840 to float addrspace(1)*
  store float %t.11813, float addrspace(1)* %t.11841, align 4
  br label %guard.skip.11834

guard.skip.11834:                                 ; preds = %guard.taken.11833, %choose.missed.11753
  %t.11855 = or i64 %t.11799, 116
  %t.11859 = icmp slt i64 %t.11855, %acc.box0.high.slot.0.lcssa
  %t.11864 = and i1 %t.11859, %t.11817
  %t.11868 = or i64 %t.11855, %t.739.pre-phi
  %t.11869 = icmp ult i64 %t.11868, %out_n0
  %t.11875 = and i1 %t.11869, %t.11864
  %t.11876 = and i1 %t.11830, %t.11875
  br i1 %t.11876, label %guard.taken.11877, label %choose.end.11754

guard.taken.11877:                                ; preds = %guard.skip.11834
  %t.11843 = or i64 %t.11799, %t.713
  %t.11845 = shl nuw nsw i64 %t.11843, 5
  %t.11847 = shl nuw nsw i64 %t.11800, 2
  %t.11846 = or i64 %t.11845, %t.11847
  %t.11848 = or i64 %t.11846, 128
  %t.11853 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11848
  %t.11854 = bitcast i8 addrspace(3)* %t.11853 to float addrspace(3)*
  %t.11857 = load float, float addrspace(3)* %t.11854, align 4
  %t.11879 = mul i64 %out_n1, %t.11868
  %t.11880 = add i64 %out_off, %t.11829
  %t.11882 = add i64 %t.11880, %t.11879
  %t.11883 = shl i64 %t.11882, 2
  %t.11884 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11883
  %t.11885 = bitcast i8 addrspace(1)* %t.11884 to float addrspace(1)*
  store float %t.11857, float addrspace(1)* %t.11885, align 4
  br label %choose.end.11754

choose.end.11754:                                 ; preds = %guard.skip.11834, %guard.taken.11877, %choose.taken.11752
  %t.11914 = and i1 %t.10847, %t.1822
  %t.11921 = and i1 %t.10854, %t.1829
  %t.11923 = and i1 %t.10830, %t.1808
  %t.11924 = and i1 %t.10840, %t.11923
  %t.11925 = and i1 %t.1818, %t.11924
  %t.11926 = and i1 %t.11925, %t.11914
  %t.11927 = and i1 %t.11921, %t.11926
  br i1 %t.11927, label %choose.taken.11929, label %choose.missed.11930

choose.taken.11929:                               ; preds = %choose.end.11754
  %t.11942 = mul i64 %out_n1, %t.10829
  %t.11943 = add i64 %out_off, %t.1807
  %t.11945 = add i64 %t.11943, %t.11942
  %t.11946 = shl i64 %t.11945, 2
  %t.11947 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11946
  %t.11948 = bitcast i8 addrspace(1)* %t.11947 to float addrspace(1)*
  %t.11950 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.11951 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.63.slot.0.lcssa, float addrspace(1)* %t.11948, <2 x i64> %t.11950, <2 x i64> %t.11951, <2 x i64> zeroinitializer)
  br label %choose.end.11931

choose.missed.11930:                              ; preds = %choose.end.11754
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11956 = shl nuw nsw i64 %t.713, 5
  %t.11960 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11956
  %t.11961 = bitcast i8 addrspace(3)* %t.11960 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.63.slot.0.lcssa, float addrspace(3)* %t.11961, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.11973 = lshr i64 %t.710.pre-phi, 3
  %t.11976 = and i64 %t.11973, 3
  %t.11977 = and i64 %t.710.pre-phi, 7
  %t.11988 = or i64 %t.11976, 120
  %t.11989 = or i64 %t.734, %t.11977
  %t.11992 = icmp slt i64 %t.11988, %acc.box0.high.slot.0.lcssa
  %t.11994 = icmp slt i64 %t.11989, %acc.box1.high.slot.0.lcssa
  %t.11997 = and i1 %t.11992, %t.11994
  %t.12001 = or i64 %t.11988, %t.739.pre-phi
  %t.12002 = icmp ult i64 %t.12001, %out_n0
  %t.12006 = add nuw nsw i64 %t.11989, %t.744.pre-phi
  %t.12007 = icmp ult i64 %t.12006, %out_n1
  %t.12008 = and i1 %t.12002, %t.11997
  %t.12009 = and i1 %t.12007, %t.12008
  br i1 %t.12009, label %guard.taken.12010, label %guard.skip.12011

guard.taken.12010:                                ; preds = %choose.missed.11930
  %t.11978 = or i64 %t.713, %t.11976
  %t.11979 = shl nuw nsw i64 %t.11978, 5
  %t.11980 = shl nuw nsw i64 %t.11977, 2
  %t.11981 = or i64 %t.11979, %t.11980
  %t.11986 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.11981
  %t.11987 = bitcast i8 addrspace(3)* %t.11986 to float addrspace(3)*
  %t.11990 = load float, float addrspace(3)* %t.11987, align 4
  %t.12012 = mul i64 %out_n1, %t.12001
  %t.12013 = add i64 %out_off, %t.12006
  %t.12015 = add i64 %t.12013, %t.12012
  %t.12016 = shl i64 %t.12015, 2
  %t.12017 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.12016
  %t.12018 = bitcast i8 addrspace(1)* %t.12017 to float addrspace(1)*
  store float %t.11990, float addrspace(1)* %t.12018, align 4
  br label %guard.skip.12011

guard.skip.12011:                                 ; preds = %guard.taken.12010, %choose.missed.11930
  %t.12032 = or i64 %t.11976, 124
  %t.12036 = icmp slt i64 %t.12032, %acc.box0.high.slot.0.lcssa
  %t.12041 = and i1 %t.12036, %t.11994
  %t.12045 = or i64 %t.12032, %t.739.pre-phi
  %t.12046 = icmp ult i64 %t.12045, %out_n0
  %t.12052 = and i1 %t.12046, %t.12041
  %t.12053 = and i1 %t.12007, %t.12052
  br i1 %t.12053, label %guard.taken.12054, label %choose.end.11931

guard.taken.12054:                                ; preds = %guard.skip.12011
  %t.12020 = or i64 %t.11976, %t.713
  %t.12022 = shl nuw nsw i64 %t.12020, 5
  %t.12024 = shl nuw nsw i64 %t.11977, 2
  %t.12023 = or i64 %t.12022, %t.12024
  %t.12025 = or i64 %t.12023, 128
  %t.12030 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.699, i64 0, i64 %t.12025
  %t.12031 = bitcast i8 addrspace(3)* %t.12030 to float addrspace(3)*
  %t.12034 = load float, float addrspace(3)* %t.12031, align 4
  %t.12056 = mul i64 %out_n1, %t.12045
  %t.12057 = add i64 %out_off, %t.12006
  %t.12059 = add i64 %t.12057, %t.12056
  %t.12060 = shl i64 %t.12059, 2
  %t.12061 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.12060
  %t.12062 = bitcast i8 addrspace(1)* %t.12061 to float addrspace(1)*
  store float %t.12034, float addrspace(1)* %t.12062, align 4
  br label %choose.end.11931

choose.end.11931:                                 ; preds = %guard.skip.12011, %guard.taken.12054, %choose.taken.11929
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.smin.i64(i64, i64) #0

attributes #0 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!llvm.module.flags = !{!15, !16, !17, !18, !19, !20, !21}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @matmul, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 120, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!7 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!8 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!9 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!10 = !{i32 2, i32 9, i32 0}
!11 = !{!"Metal", i32 4, i32 1, i32 0}
!12 = !{!"air.compile.denorms_disable"}
!13 = !{!"air.compile.fast_math_disable"}
!14 = !{!"air.compile.framebuffer_fetch_disable"}
!15 = !{i32 1, !"wchar_size", i32 4}
!16 = !{i32 7, !"air.max_device_buffers", i32 31}
!17 = !{i32 7, !"air.max_constant_buffers", i32 31}
!18 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!19 = !{i32 7, !"air.max_textures", i32 128}
!20 = !{i32 7, !"air.max_read_write_textures", i32 8}
!21 = !{i32 7, !"air.max_samplers", i32 16}
