; krn 0.0.1, kernel matmul, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.stage.8 = internal addrspace(3) global [4096 x i8] undef, align 16
@krn.stage.151 = internal addrspace(3) global [4096 x i8] undef, align 16
@krn.scratch.501 = internal addrspace(3) global [1024 x i8] undef, align 16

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
  %a_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %1 = bitcast i8 addrspace(2)* %a_off.slot to i64 addrspace(2)*
  %a_off = load i64, i64 addrspace(2)* %1, align 8
  %b_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %2 = bitcast i8 addrspace(2)* %b_n0.slot to i64 addrspace(2)*
  %b_n0 = load i64, i64 addrspace(2)* %2, align 8
  %b_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %3 = bitcast i8 addrspace(2)* %b_n1.slot to i64 addrspace(2)*
  %b_n1 = load i64, i64 addrspace(2)* %3, align 8
  %b_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %4 = bitcast i8 addrspace(2)* %b_off.slot to i64 addrspace(2)*
  %b_off = load i64, i64 addrspace(2)* %4, align 8
  %out_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 80
  %5 = bitcast i8 addrspace(2)* %out_n0.slot to i64 addrspace(2)*
  %out_n0 = load i64, i64 addrspace(2)* %5, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 88
  %6 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %6, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 112
  %7 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %7, align 8
  %t.681 = icmp sgt i64 %a_n1, 0
  br i1 %t.681, label %for.body.3.lr.ph, label %krn.entry.for.end.4_crit_edge

krn.entry.for.end.4_crit_edge:                    ; preds = %krn.entry
  %.pre = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %.pre131 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %.pre132 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %.pre133 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %.pre134 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %.pre135 = mul i32 %.pre134, %.pre132
  %.pre136 = add i32 %.pre135, %.pre131
  %.pre137 = mul i32 %.pre136, %.pre133
  %.pre138 = add i32 %.pre137, %.pre
  %.pre139 = zext i32 %.pre138 to i64
  %.pre140 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %.pre141 = zext i32 %.pre140 to i64
  %.pre142 = shl nuw nsw i64 %.pre141, 6
  %.pre143 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %.pre144 = zext i32 %.pre143 to i64
  %.pre145 = shl nuw nsw i64 %.pre144, 6
  br label %for.end.4

for.body.3.lr.ph:                                 ; preds = %krn.entry
  %t.10 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.11 = zext i32 %t.10 to i64
  %t.12 = shl nuw nsw i64 %t.11, 6
  %t.16 = sub i64 %a_n0, %t.12
  %8 = tail call i64 @llvm.smin.i64(i64 %t.16, i64 64)
  %t.27 = icmp sgt i64 %t.16, 63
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
  %t.57 = icmp ult i32 %t.101, 128
  %t.6059 = lshr i64 %t.102, 1
  %t.78 = shl nuw nsw i64 %t.6059, 6
  %t.59 = shl nuw nsw i64 %t.102, 3
  %t.61 = and i64 %t.59, 8
  %t.79 = shl nuw nsw i64 %t.61, 2
  %t.80 = or i64 %t.79, %t.78
  %t.85 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.80
  %t.86 = bitcast i8 addrspace(3)* %t.85 to <8 x float> addrspace(3)*
  %t.65 = add nuw nsw i64 %t.6059, %t.12
  %t.70 = mul i64 %a_n1, %t.65
  %t.160 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.161 = zext i32 %t.160 to i64
  %t.162 = shl nuw nsw i64 %t.161, 6
  %t.166 = sub i64 %b_n1, %t.162
  %9 = tail call i64 @llvm.smin.i64(i64 %t.166, i64 64)
  %t.172 = icmp sgt i64 %t.166, 63
  %t.20357 = lshr i64 %t.102, 3
  %t.221 = shl nuw nsw i64 %t.20357, 8
  %t.204 = and i64 %t.59, 56
  %t.222 = shl nuw nsw i64 %t.204, 2
  %t.223 = or i64 %t.222, %t.221
  %t.228 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.223
  %t.229 = bitcast i8 addrspace(3)* %t.228 to <8 x float> addrspace(3)*
  %10 = and i32 %t.101, -32
  %t.328 = zext i32 %10 to i64
  %t.68 = add i64 %t.70, %t.61
  %t.71 = add i64 %t.68, %a_off
  %t.214 = or i64 %t.204, %t.162
  %t.211 = add i64 %t.214, %b_off
  br label %for.body.3

for.body.3:                                       ; preds = %for.body.3.lr.ph, %tile.end.312
  %krn.count.1.slot.0100 = phi i64 [ 0, %for.body.3.lr.ph ], [ %t.500, %tile.end.312 ]
  %acc.simd.15.slot.099 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.448, %tile.end.312 ]
  %acc.simd.14.slot.098 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.446, %tile.end.312 ]
  %acc.simd.13.slot.097 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.444, %tile.end.312 ]
  %acc.simd.12.slot.096 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.432, %tile.end.312 ]
  %acc.simd.11.slot.095 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.420, %tile.end.312 ]
  %acc.simd.10.slot.094 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.418, %tile.end.312 ]
  %acc.simd.9.slot.093 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.416, %tile.end.312 ]
  %acc.simd.8.slot.092 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.404, %tile.end.312 ]
  %acc.simd.7.slot.091 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.392, %tile.end.312 ]
  %acc.simd.6.slot.090 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.390, %tile.end.312 ]
  %acc.simd.5.slot.089 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.388, %tile.end.312 ]
  %acc.simd.4.slot.088 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.376, %tile.end.312 ]
  %acc.simd.3.slot.087 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.364, %tile.end.312 ]
  %acc.simd.2.slot.086 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.362, %tile.end.312 ]
  %acc.simd.1.slot.085 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.350, %tile.end.312 ]
  %acc.simd.0.slot.084 = phi <64 x float> [ zeroinitializer, %for.body.3.lr.ph ], [ %t.338, %tile.end.312 ]
  %acc.box1.high.slot.083 = phi i64 [ 64, %for.body.3.lr.ph ], [ %14, %tile.end.312 ]
  %acc.box0.high.slot.082 = phi i64 [ 64, %for.body.3.lr.ph ], [ %13, %tile.end.312 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.20 = icmp slt i64 %krn.count.1.slot.0100, 0
  %t.21 = sub i64 0, %krn.count.1.slot.0100
  %t.22 = select i1 %t.20, i64 %t.21, i64 0
  %t.23 = sub i64 %a_n1, %krn.count.1.slot.0100
  %11 = tail call i64 @llvm.smin.i64(i64 %t.23, i64 16)
  %t.28 = icmp eq i64 %t.22, 0
  %t.29 = icmp sgt i64 %t.23, 15
  %t.31 = and i1 %t.27, %t.28
  %t.32 = and i1 %t.29, %t.31
  br i1 %t.32, label %choose.taken.34, label %count.body.105

choose.taken.34:                                  ; preds = %for.body.3
  br i1 %t.57, label %guard.taken.87, label %choose.end.36

guard.taken.87:                                   ; preds = %choose.taken.34
  %t.73 = add i64 %t.71, %krn.count.1.slot.0100
  %t.74 = shl i64 %t.73, 2
  %t.75 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.74
  %t.77 = bitcast i8 addrspace(1)* %t.75 to <8 x float> addrspace(1)*
  %t.89 = load <8 x float>, <8 x float> addrspace(1)* %t.77, align 4
  store <8 x float> %t.89, <8 x float> addrspace(3)* %t.86, align 16
  br label %choose.end.36

count.body.105:                                   ; preds = %for.body.3, %stage.skip.139
  %krn.count.103.slot.060 = phi i64 [ %t.150, %stage.skip.139 ], [ 0, %for.body.3 ]
  %t.110 = shl nuw nsw i64 %krn.count.103.slot.060, 7
  %t.111 = add nuw nsw i64 %t.110, %t.102
  %t.112 = icmp ult i64 %t.111, 1024
  %t.113 = select i1 %t.112, i64 %t.111, i64 1023
  %t.114 = and i64 %t.113, 15
  %t.11558 = lshr i64 %t.113, 4
  %t.119 = add nuw nsw i64 %t.11558, %t.12
  %t.120 = icmp ult i64 %t.119, %a_n0
  %t.122 = or i64 %t.114, %krn.count.1.slot.0100
  %t.123 = icmp ult i64 %t.122, %a_n1
  %t.124 = and i1 %t.120, %t.123
  br i1 %t.124, label %tile.load.125, label %tile.end.127

tile.load.125:                                    ; preds = %count.body.105
  %t.128 = mul i64 %t.119, %a_n1
  %t.129 = add i64 %t.122, %a_off
  %t.131 = add i64 %t.129, %t.128
  %t.132 = shl i64 %t.131, 2
  %t.133 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.132
  %t.134 = bitcast i8 addrspace(1)* %t.133 to float addrspace(1)*
  %t.135 = load float, float addrspace(1)* %t.134, align 4
  br label %tile.end.127

tile.end.127:                                     ; preds = %count.body.105, %tile.load.125
  %t.137 = phi float [ 0.000000e+00, %count.body.105 ], [ %t.135, %tile.load.125 ]
  br i1 %t.112, label %stage.store.138, label %stage.skip.139

stage.store.138:                                  ; preds = %tile.end.127
  %t.140 = shl nuw nsw i64 %t.11558, 6
  %t.141 = shl nuw nsw i64 %t.114, 2
  %t.142 = or i64 %t.140, %t.141
  %t.147 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.142
  %t.148 = bitcast i8 addrspace(3)* %t.147 to float addrspace(3)*
  store float %t.137, float addrspace(3)* %t.148, align 4
  br label %stage.skip.139

stage.skip.139:                                   ; preds = %stage.store.138, %tile.end.127
  %t.150 = add nuw nsw i64 %krn.count.103.slot.060, 1
  %t.108 = icmp ult i64 %krn.count.103.slot.060, 7
  br i1 %t.108, label %count.body.105, label %choose.end.36

choose.end.36:                                    ; preds = %stage.skip.139, %guard.taken.87, %choose.taken.34
  %t.157 = sub i64 %b_n0, %krn.count.1.slot.0100
  %12 = tail call i64 @llvm.smin.i64(i64 %t.157, i64 16)
  %t.170 = icmp sgt i64 %t.157, 15
  %t.173 = and i1 %t.170, %t.28
  %t.175 = and i1 %t.172, %t.173
  br i1 %t.175, label %choose.taken.177, label %count.body.248

choose.taken.177:                                 ; preds = %choose.end.36
  br i1 %t.57, label %guard.taken.230, label %choose.end.179

guard.taken.230:                                  ; preds = %choose.taken.177
  %t.206 = add i64 %krn.count.1.slot.0100, %t.20357
  %t.213 = mul i64 %t.206, %b_n1
  %t.216 = add i64 %t.211, %t.213
  %t.217 = shl i64 %t.216, 2
  %t.218 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.217
  %t.220 = bitcast i8 addrspace(1)* %t.218 to <8 x float> addrspace(1)*
  %t.232 = load <8 x float>, <8 x float> addrspace(1)* %t.220, align 4
  store <8 x float> %t.232, <8 x float> addrspace(3)* %t.229, align 16
  br label %choose.end.179

count.body.248:                                   ; preds = %choose.end.36, %stage.skip.282
  %krn.count.246.slot.061 = phi i64 [ %t.293, %stage.skip.282 ], [ 0, %choose.end.36 ]
  %t.253 = shl nuw nsw i64 %krn.count.246.slot.061, 7
  %t.254 = add nuw nsw i64 %t.253, %t.102
  %t.255 = icmp ult i64 %t.254, 1024
  %t.256 = select i1 %t.255, i64 %t.254, i64 1023
  %t.257 = and i64 %t.256, 63
  %t.25856 = lshr i64 %t.256, 6
  %t.260 = add i64 %t.25856, %krn.count.1.slot.0100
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
  %t.283 = shl nuw nsw i64 %t.25856, 8
  %t.284 = shl nuw nsw i64 %t.257, 2
  %t.285 = or i64 %t.283, %t.284
  %t.290 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.285
  %t.291 = bitcast i8 addrspace(3)* %t.290 to float addrspace(3)*
  store float %t.280, float addrspace(3)* %t.291, align 4
  br label %stage.skip.282

stage.skip.282:                                   ; preds = %stage.store.281, %tile.end.270
  %t.293 = add nuw nsw i64 %krn.count.246.slot.061, 1
  %t.251 = icmp ult i64 %krn.count.246.slot.061, 7
  br i1 %t.251, label %count.body.248, label %choose.end.179

choose.end.179:                                   ; preds = %stage.skip.282, %guard.taken.230, %choose.taken.177
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %tile.body.311

tile.body.311:                                    ; preds = %choose.end.179, %tile.body.311
  %t.314 = phi i1 [ true, %choose.end.179 ], [ false, %tile.body.311 ]
  %krn.tile.axis.309.slot.078 = phi i64 [ 0, %choose.end.179 ], [ 1, %tile.body.311 ]
  %acc.simd.15.slot.177 = phi <64 x float> [ %acc.simd.15.slot.099, %choose.end.179 ], [ %t.448, %tile.body.311 ]
  %acc.simd.14.slot.176 = phi <64 x float> [ %acc.simd.14.slot.098, %choose.end.179 ], [ %t.446, %tile.body.311 ]
  %acc.simd.13.slot.175 = phi <64 x float> [ %acc.simd.13.slot.097, %choose.end.179 ], [ %t.444, %tile.body.311 ]
  %acc.simd.12.slot.174 = phi <64 x float> [ %acc.simd.12.slot.096, %choose.end.179 ], [ %t.432, %tile.body.311 ]
  %acc.simd.11.slot.173 = phi <64 x float> [ %acc.simd.11.slot.095, %choose.end.179 ], [ %t.420, %tile.body.311 ]
  %acc.simd.10.slot.172 = phi <64 x float> [ %acc.simd.10.slot.094, %choose.end.179 ], [ %t.418, %tile.body.311 ]
  %acc.simd.9.slot.171 = phi <64 x float> [ %acc.simd.9.slot.093, %choose.end.179 ], [ %t.416, %tile.body.311 ]
  %acc.simd.8.slot.170 = phi <64 x float> [ %acc.simd.8.slot.092, %choose.end.179 ], [ %t.404, %tile.body.311 ]
  %acc.simd.7.slot.169 = phi <64 x float> [ %acc.simd.7.slot.091, %choose.end.179 ], [ %t.392, %tile.body.311 ]
  %acc.simd.6.slot.168 = phi <64 x float> [ %acc.simd.6.slot.090, %choose.end.179 ], [ %t.390, %tile.body.311 ]
  %acc.simd.5.slot.167 = phi <64 x float> [ %acc.simd.5.slot.089, %choose.end.179 ], [ %t.388, %tile.body.311 ]
  %acc.simd.4.slot.166 = phi <64 x float> [ %acc.simd.4.slot.088, %choose.end.179 ], [ %t.376, %tile.body.311 ]
  %acc.simd.3.slot.165 = phi <64 x float> [ %acc.simd.3.slot.087, %choose.end.179 ], [ %t.364, %tile.body.311 ]
  %acc.simd.2.slot.164 = phi <64 x float> [ %acc.simd.2.slot.086, %choose.end.179 ], [ %t.362, %tile.body.311 ]
  %acc.simd.1.slot.163 = phi <64 x float> [ %acc.simd.1.slot.085, %choose.end.179 ], [ %t.350, %tile.body.311 ]
  %acc.simd.0.slot.162 = phi <64 x float> [ %acc.simd.0.slot.084, %choose.end.179 ], [ %t.338, %tile.body.311 ]
  %t.318 = shl nuw nsw i64 %krn.tile.axis.309.slot.078, 5
  %t.324 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.318
  %t.325 = bitcast i8 addrspace(3)* %t.324 to float addrspace(3)*
  %t.326 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.325, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.327 = shl nuw nsw i64 %krn.tile.axis.309.slot.078, 11
  %t.329 = add nuw nsw i64 %t.327, %t.328
  %t.334 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.329
  %t.335 = bitcast i8 addrspace(3)* %t.334 to float addrspace(3)*
  %t.336 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.335, <2 x i64> <i64 64, i64 8>, <2 x i64> <i64 1, i64 64>, <2 x i64> zeroinitializer)
  %t.338 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.326, <64 x float> %t.336, <64 x float> %acc.simd.0.slot.162)
  %t.341 = or i64 %t.318, 512
  %t.346 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.341
  %t.347 = bitcast i8 addrspace(3)* %t.346 to float addrspace(3)*
  %t.348 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.347, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.350 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.348, <64 x float> %t.336, <64 x float> %acc.simd.1.slot.163)
  %t.353 = add nuw nsw i64 %t.329, 128
  %t.358 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.151, i64 0, i64 %t.353
  %t.359 = bitcast i8 addrspace(3)* %t.358 to float addrspace(3)*
  %t.360 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.359, <2 x i64> <i64 64, i64 8>, <2 x i64> <i64 1, i64 64>, <2 x i64> zeroinitializer)
  %t.362 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.326, <64 x float> %t.360, <64 x float> %acc.simd.2.slot.164)
  %t.364 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.348, <64 x float> %t.360, <64 x float> %acc.simd.3.slot.165)
  %t.367 = or i64 %t.318, 1024
  %t.372 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.367
  %t.373 = bitcast i8 addrspace(3)* %t.372 to float addrspace(3)*
  %t.374 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.373, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.376 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.374, <64 x float> %t.336, <64 x float> %acc.simd.4.slot.166)
  %t.379 = or i64 %t.318, 1536
  %t.384 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.379
  %t.385 = bitcast i8 addrspace(3)* %t.384 to float addrspace(3)*
  %t.386 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.385, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.388 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.386, <64 x float> %t.336, <64 x float> %acc.simd.5.slot.167)
  %t.390 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.374, <64 x float> %t.360, <64 x float> %acc.simd.6.slot.168)
  %t.392 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.386, <64 x float> %t.360, <64 x float> %acc.simd.7.slot.169)
  %t.395 = or i64 %t.318, 2048
  %t.400 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.395
  %t.401 = bitcast i8 addrspace(3)* %t.400 to float addrspace(3)*
  %t.402 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.401, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.404 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.402, <64 x float> %t.336, <64 x float> %acc.simd.8.slot.170)
  %t.407 = or i64 %t.318, 2560
  %t.412 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.407
  %t.413 = bitcast i8 addrspace(3)* %t.412 to float addrspace(3)*
  %t.414 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.413, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.416 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.414, <64 x float> %t.336, <64 x float> %acc.simd.9.slot.171)
  %t.418 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.402, <64 x float> %t.360, <64 x float> %acc.simd.10.slot.172)
  %t.420 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.414, <64 x float> %t.360, <64 x float> %acc.simd.11.slot.173)
  %t.423 = or i64 %t.318, 3072
  %t.428 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.423
  %t.429 = bitcast i8 addrspace(3)* %t.428 to float addrspace(3)*
  %t.430 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.429, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.432 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.430, <64 x float> %t.336, <64 x float> %acc.simd.12.slot.174)
  %t.435 = or i64 %t.318, 3584
  %t.440 = getelementptr [4096 x i8], [4096 x i8] addrspace(3)* @krn.stage.8, i64 0, i64 %t.435
  %t.441 = bitcast i8 addrspace(3)* %t.440 to float addrspace(3)*
  %t.442 = tail call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.441, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer)
  %t.444 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.442, <64 x float> %t.336, <64 x float> %acc.simd.13.slot.175)
  %t.446 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.430, <64 x float> %t.360, <64 x float> %acc.simd.14.slot.176)
  %t.448 = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.442, <64 x float> %t.360, <64 x float> %acc.simd.15.slot.177)
  br i1 %t.314, label %tile.body.311, label %tile.end.312

tile.end.312:                                     ; preds = %tile.body.311
  %t.483 = icmp slt i64 %t.22, %11
  %t.484 = select i1 %t.483, i64 %8, i64 0
  %t.485 = icmp slt i64 %t.22, %12
  %t.486 = select i1 %t.485, i64 %9, i64 0
  %13 = tail call i64 @llvm.smin.i64(i64 %t.484, i64 %acc.box0.high.slot.082)
  %14 = tail call i64 @llvm.smin.i64(i64 %t.486, i64 %acc.box1.high.slot.083)
  %t.500 = add i64 %krn.count.1.slot.0100, 16
  %t.6 = icmp sgt i64 %a_n1, %t.500
  br i1 %t.6, label %for.body.3, label %for.end.4

for.end.4:                                        ; preds = %tile.end.312, %krn.entry.for.end.4_crit_edge
  %t.544.pre-phi = phi i64 [ %.pre145, %krn.entry.for.end.4_crit_edge ], [ %t.162, %tile.end.312 ]
  %t.539.pre-phi = phi i64 [ %.pre142, %krn.entry.for.end.4_crit_edge ], [ %t.12, %tile.end.312 ]
  %t.512.pre-phi = phi i64 [ %.pre139, %krn.entry.for.end.4_crit_edge ], [ %t.102, %tile.end.312 ]
  %acc.box0.high.slot.0.lcssa = phi i64 [ 64, %krn.entry.for.end.4_crit_edge ], [ %13, %tile.end.312 ]
  %acc.box1.high.slot.0.lcssa = phi i64 [ 64, %krn.entry.for.end.4_crit_edge ], [ %14, %tile.end.312 ]
  %acc.simd.0.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.338, %tile.end.312 ]
  %acc.simd.1.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.350, %tile.end.312 ]
  %acc.simd.2.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.362, %tile.end.312 ]
  %acc.simd.3.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.364, %tile.end.312 ]
  %acc.simd.4.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.376, %tile.end.312 ]
  %acc.simd.5.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.388, %tile.end.312 ]
  %acc.simd.6.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.390, %tile.end.312 ]
  %acc.simd.7.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.392, %tile.end.312 ]
  %acc.simd.8.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.404, %tile.end.312 ]
  %acc.simd.9.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.416, %tile.end.312 ]
  %acc.simd.10.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.418, %tile.end.312 ]
  %acc.simd.11.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.420, %tile.end.312 ]
  %acc.simd.12.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.432, %tile.end.312 ]
  %acc.simd.13.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.444, %tile.end.312 ]
  %acc.simd.14.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.446, %tile.end.312 ]
  %acc.simd.15.slot.0.lcssa = phi <64 x float> [ zeroinitializer, %krn.entry.for.end.4_crit_edge ], [ %t.448, %tile.end.312 ]
  %15 = lshr i64 %t.512.pre-phi, 2
  %t.515 = and i64 %15, 1073741816
  %t.534 = add nuw nsw i64 %t.515, 32
  %t.536 = or i64 %15, 7
  %t.541 = icmp ult i64 %t.539.pre-phi, %out_n0
  %t.545 = add nuw nsw i64 %t.515, %t.544.pre-phi
  %t.546 = icmp ult i64 %t.545, %out_n1
  %t.550 = or i64 %t.539.pre-phi, 7
  %t.551 = icmp ult i64 %t.550, %out_n0
  %t.555 = add nuw nsw i64 %t.536, %t.544.pre-phi
  %t.556 = icmp ult i64 %t.555, %out_n1
  %t.558 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 0
  %t.560 = icmp slt i64 %t.515, %acc.box1.high.slot.0.lcssa
  %t.563 = and i1 %t.558, %t.560
  %t.565 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 7
  %t.567 = icmp slt i64 %t.536, %acc.box1.high.slot.0.lcssa
  %t.570 = and i1 %t.565, %t.567
  %t.572 = and i1 %t.541, %t.546
  %t.573 = and i1 %t.551, %t.572
  %t.574 = and i1 %t.556, %t.573
  %t.575 = and i1 %t.574, %t.563
  %t.576 = and i1 %t.570, %t.575
  br i1 %t.576, label %choose.taken.578, label %choose.missed.579

choose.taken.578:                                 ; preds = %for.end.4
  %t.591 = mul i64 %out_n1, %t.539.pre-phi
  %t.592 = add i64 %out_off, %t.545
  %t.594 = add i64 %t.592, %t.591
  %t.595 = shl i64 %t.594, 2
  %t.596 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.595
  %t.597 = bitcast i8 addrspace(1)* %t.596 to float addrspace(1)*
  %t.599 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.600 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.0.slot.0.lcssa, float addrspace(1)* %t.597, <2 x i64> %t.599, <2 x i64> %t.600, <2 x i64> zeroinitializer)
  br label %choose.end.580

choose.missed.579:                                ; preds = %for.end.4
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.605 = shl nuw nsw i64 %t.515, 5
  %t.609 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.605
  %t.610 = bitcast i8 addrspace(3)* %t.609 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.0.slot.0.lcssa, float addrspace(3)* %t.610, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.622 = lshr i64 %t.512.pre-phi, 3
  %t.625 = and i64 %t.622, 3
  %t.626 = and i64 %t.512.pre-phi, 7
  %t.638 = or i64 %t.515, %t.626
  %t.641 = icmp slt i64 %t.625, %acc.box0.high.slot.0.lcssa
  %t.643 = icmp slt i64 %t.638, %acc.box1.high.slot.0.lcssa
  %t.646 = and i1 %t.641, %t.643
  %t.650 = or i64 %t.625, %t.539.pre-phi
  %t.651 = icmp ult i64 %t.650, %out_n0
  %t.655 = add nuw nsw i64 %t.638, %t.544.pre-phi
  %t.656 = icmp ult i64 %t.655, %out_n1
  %t.657 = and i1 %t.651, %t.646
  %t.658 = and i1 %t.656, %t.657
  br i1 %t.658, label %guard.taken.659, label %guard.skip.660

guard.taken.659:                                  ; preds = %choose.missed.579
  %t.627 = or i64 %t.515, %t.625
  %t.628 = shl nuw nsw i64 %t.627, 5
  %t.629 = shl nuw nsw i64 %t.626, 2
  %t.630 = or i64 %t.628, %t.629
  %t.635 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.630
  %t.636 = bitcast i8 addrspace(3)* %t.635 to float addrspace(3)*
  %t.639 = load float, float addrspace(3)* %t.636, align 4
  %t.661 = mul i64 %out_n1, %t.650
  %t.662 = add i64 %out_off, %t.655
  %t.664 = add i64 %t.662, %t.661
  %t.665 = shl i64 %t.664, 2
  %t.666 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.665
  %t.667 = bitcast i8 addrspace(1)* %t.666 to float addrspace(1)*
  store float %t.639, float addrspace(1)* %t.667, align 4
  br label %guard.skip.660

guard.skip.660:                                   ; preds = %guard.taken.659, %choose.missed.579
  %t.669 = or i64 %t.625, 4
  %t.685 = icmp slt i64 %t.669, %acc.box0.high.slot.0.lcssa
  %t.690 = and i1 %t.685, %t.643
  %t.694 = or i64 %t.669, %t.539.pre-phi
  %t.695 = icmp ult i64 %t.694, %out_n0
  %t.701 = and i1 %t.695, %t.690
  %t.702 = and i1 %t.656, %t.701
  br i1 %t.702, label %guard.taken.703, label %choose.end.580

guard.taken.703:                                  ; preds = %guard.skip.660
  %t.671 = or i64 %t.669, %t.515
  %t.672 = shl nuw nsw i64 %t.671, 5
  %t.673 = shl nuw nsw i64 %t.626, 2
  %t.674 = or i64 %t.672, %t.673
  %t.679 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.674
  %t.680 = bitcast i8 addrspace(3)* %t.679 to float addrspace(3)*
  %t.683 = load float, float addrspace(3)* %t.680, align 4
  %t.705 = mul i64 %out_n1, %t.694
  %t.706 = add i64 %out_off, %t.655
  %t.708 = add i64 %t.706, %t.705
  %t.709 = shl i64 %t.708, 2
  %t.710 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.709
  %t.711 = bitcast i8 addrspace(1)* %t.710 to float addrspace(1)*
  store float %t.683, float addrspace(1)* %t.711, align 4
  br label %choose.end.580

choose.end.580:                                   ; preds = %guard.skip.660, %guard.taken.703, %choose.taken.578
  %t.717 = or i64 %t.539.pre-phi, 8
  %t.718 = icmp ult i64 %t.717, %out_n0
  %t.727 = or i64 %t.539.pre-phi, 15
  %t.728 = icmp ult i64 %t.727, %out_n0
  %t.735 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 8
  %t.740 = and i1 %t.735, %t.560
  %t.742 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 15
  %t.747 = and i1 %t.742, %t.567
  %t.749 = and i1 %t.718, %t.546
  %t.750 = and i1 %t.728, %t.749
  %t.751 = and i1 %t.556, %t.750
  %t.752 = and i1 %t.751, %t.740
  %t.753 = and i1 %t.747, %t.752
  br i1 %t.753, label %choose.taken.755, label %choose.missed.756

choose.taken.755:                                 ; preds = %choose.end.580
  %t.768 = mul i64 %out_n1, %t.717
  %t.769 = add i64 %out_off, %t.545
  %t.771 = add i64 %t.769, %t.768
  %t.772 = shl i64 %t.771, 2
  %t.773 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.772
  %t.774 = bitcast i8 addrspace(1)* %t.773 to float addrspace(1)*
  %t.776 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.777 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.1.slot.0.lcssa, float addrspace(1)* %t.774, <2 x i64> %t.776, <2 x i64> %t.777, <2 x i64> zeroinitializer)
  br label %choose.end.757

choose.missed.756:                                ; preds = %choose.end.580
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.782 = shl nuw nsw i64 %t.515, 5
  %t.786 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.782
  %t.787 = bitcast i8 addrspace(3)* %t.786 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.1.slot.0.lcssa, float addrspace(3)* %t.787, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.799 = lshr i64 %t.512.pre-phi, 3
  %t.802 = and i64 %t.799, 3
  %t.803 = and i64 %t.512.pre-phi, 7
  %t.814 = or i64 %t.802, 8
  %t.815 = or i64 %t.515, %t.803
  %t.818 = icmp slt i64 %t.814, %acc.box0.high.slot.0.lcssa
  %t.820 = icmp slt i64 %t.815, %acc.box1.high.slot.0.lcssa
  %t.823 = and i1 %t.818, %t.820
  %t.827 = or i64 %t.814, %t.539.pre-phi
  %t.828 = icmp ult i64 %t.827, %out_n0
  %t.832 = add nuw nsw i64 %t.815, %t.544.pre-phi
  %t.833 = icmp ult i64 %t.832, %out_n1
  %t.834 = and i1 %t.828, %t.823
  %t.835 = and i1 %t.833, %t.834
  br i1 %t.835, label %guard.taken.836, label %guard.skip.837

guard.taken.836:                                  ; preds = %choose.missed.756
  %t.804 = or i64 %t.515, %t.802
  %t.805 = shl nuw nsw i64 %t.804, 5
  %t.806 = shl nuw nsw i64 %t.803, 2
  %t.807 = or i64 %t.805, %t.806
  %t.812 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.807
  %t.813 = bitcast i8 addrspace(3)* %t.812 to float addrspace(3)*
  %t.816 = load float, float addrspace(3)* %t.813, align 4
  %t.838 = mul i64 %out_n1, %t.827
  %t.839 = add i64 %out_off, %t.832
  %t.841 = add i64 %t.839, %t.838
  %t.842 = shl i64 %t.841, 2
  %t.843 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.842
  %t.844 = bitcast i8 addrspace(1)* %t.843 to float addrspace(1)*
  store float %t.816, float addrspace(1)* %t.844, align 4
  br label %guard.skip.837

guard.skip.837:                                   ; preds = %guard.taken.836, %choose.missed.756
  %t.858 = or i64 %t.802, 12
  %t.862 = icmp slt i64 %t.858, %acc.box0.high.slot.0.lcssa
  %t.867 = and i1 %t.862, %t.820
  %t.871 = or i64 %t.858, %t.539.pre-phi
  %t.872 = icmp ult i64 %t.871, %out_n0
  %t.878 = and i1 %t.872, %t.867
  %t.879 = and i1 %t.833, %t.878
  br i1 %t.879, label %guard.taken.880, label %choose.end.757

guard.taken.880:                                  ; preds = %guard.skip.837
  %t.846 = or i64 %t.802, %t.515
  %t.848 = shl nuw nsw i64 %t.846, 5
  %t.850 = shl nuw nsw i64 %t.803, 2
  %t.849 = or i64 %t.848, %t.850
  %t.851 = or i64 %t.849, 128
  %t.856 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.851
  %t.857 = bitcast i8 addrspace(3)* %t.856 to float addrspace(3)*
  %t.860 = load float, float addrspace(3)* %t.857, align 4
  %t.882 = mul i64 %out_n1, %t.871
  %t.883 = add i64 %out_off, %t.832
  %t.885 = add i64 %t.883, %t.882
  %t.886 = shl i64 %t.885, 2
  %t.887 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.886
  %t.888 = bitcast i8 addrspace(1)* %t.887 to float addrspace(1)*
  store float %t.860, float addrspace(1)* %t.888, align 4
  br label %choose.end.757

choose.end.757:                                   ; preds = %guard.skip.837, %guard.taken.880, %choose.taken.755
  %t.890 = add nuw nsw i64 %t.515, 39
  %t.899 = add nuw nsw i64 %t.534, %t.544.pre-phi
  %t.900 = icmp ult i64 %t.899, %out_n1
  %t.909 = add nuw nsw i64 %t.890, %t.544.pre-phi
  %t.910 = icmp ult i64 %t.909, %out_n1
  %t.914 = icmp slt i64 %t.534, %acc.box1.high.slot.0.lcssa
  %t.917 = and i1 %t.558, %t.914
  %t.921 = icmp slt i64 %t.890, %acc.box1.high.slot.0.lcssa
  %t.924 = and i1 %t.565, %t.921
  %t.926 = and i1 %t.541, %t.900
  %t.927 = and i1 %t.551, %t.926
  %t.928 = and i1 %t.910, %t.927
  %t.929 = and i1 %t.928, %t.917
  %t.930 = and i1 %t.924, %t.929
  br i1 %t.930, label %choose.taken.932, label %choose.missed.933

choose.taken.932:                                 ; preds = %choose.end.757
  %t.945 = mul i64 %out_n1, %t.539.pre-phi
  %t.946 = add i64 %out_off, %t.899
  %t.948 = add i64 %t.946, %t.945
  %t.949 = shl i64 %t.948, 2
  %t.950 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.949
  %t.951 = bitcast i8 addrspace(1)* %t.950 to float addrspace(1)*
  %t.953 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.954 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.2.slot.0.lcssa, float addrspace(1)* %t.951, <2 x i64> %t.953, <2 x i64> %t.954, <2 x i64> zeroinitializer)
  br label %choose.end.934

choose.missed.933:                                ; preds = %choose.end.757
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.959 = shl nuw nsw i64 %t.515, 5
  %t.963 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.959
  %t.964 = bitcast i8 addrspace(3)* %t.963 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.2.slot.0.lcssa, float addrspace(3)* %t.964, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.976 = lshr i64 %t.512.pre-phi, 3
  %t.979 = and i64 %t.976, 3
  %t.980 = and i64 %t.512.pre-phi, 7
  %t.992 = or i64 %t.534, %t.980
  %t.995 = icmp slt i64 %t.979, %acc.box0.high.slot.0.lcssa
  %t.997 = icmp slt i64 %t.992, %acc.box1.high.slot.0.lcssa
  %t.1000 = and i1 %t.995, %t.997
  %t.1004 = or i64 %t.979, %t.539.pre-phi
  %t.1005 = icmp ult i64 %t.1004, %out_n0
  %t.1009 = add nuw nsw i64 %t.992, %t.544.pre-phi
  %t.1010 = icmp ult i64 %t.1009, %out_n1
  %t.1011 = and i1 %t.1005, %t.1000
  %t.1012 = and i1 %t.1010, %t.1011
  br i1 %t.1012, label %guard.taken.1013, label %guard.skip.1014

guard.taken.1013:                                 ; preds = %choose.missed.933
  %t.981 = or i64 %t.515, %t.979
  %t.982 = shl nuw nsw i64 %t.981, 5
  %t.983 = shl nuw nsw i64 %t.980, 2
  %t.984 = or i64 %t.982, %t.983
  %t.989 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.984
  %t.990 = bitcast i8 addrspace(3)* %t.989 to float addrspace(3)*
  %t.993 = load float, float addrspace(3)* %t.990, align 4
  %t.1015 = mul i64 %out_n1, %t.1004
  %t.1016 = add i64 %out_off, %t.1009
  %t.1018 = add i64 %t.1016, %t.1015
  %t.1019 = shl i64 %t.1018, 2
  %t.1020 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1019
  %t.1021 = bitcast i8 addrspace(1)* %t.1020 to float addrspace(1)*
  store float %t.993, float addrspace(1)* %t.1021, align 4
  br label %guard.skip.1014

guard.skip.1014:                                  ; preds = %guard.taken.1013, %choose.missed.933
  %t.1023 = or i64 %t.979, 4
  %t.1039 = icmp slt i64 %t.1023, %acc.box0.high.slot.0.lcssa
  %t.1044 = and i1 %t.1039, %t.997
  %t.1048 = or i64 %t.1023, %t.539.pre-phi
  %t.1049 = icmp ult i64 %t.1048, %out_n0
  %t.1055 = and i1 %t.1049, %t.1044
  %t.1056 = and i1 %t.1010, %t.1055
  br i1 %t.1056, label %guard.taken.1057, label %choose.end.934

guard.taken.1057:                                 ; preds = %guard.skip.1014
  %t.1025 = or i64 %t.1023, %t.515
  %t.1026 = shl nuw nsw i64 %t.1025, 5
  %t.1027 = shl nuw nsw i64 %t.980, 2
  %t.1028 = or i64 %t.1026, %t.1027
  %t.1033 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1028
  %t.1034 = bitcast i8 addrspace(3)* %t.1033 to float addrspace(3)*
  %t.1037 = load float, float addrspace(3)* %t.1034, align 4
  %t.1059 = mul i64 %out_n1, %t.1048
  %t.1060 = add i64 %out_off, %t.1009
  %t.1062 = add i64 %t.1060, %t.1059
  %t.1063 = shl i64 %t.1062, 2
  %t.1064 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1063
  %t.1065 = bitcast i8 addrspace(1)* %t.1064 to float addrspace(1)*
  store float %t.1037, float addrspace(1)* %t.1065, align 4
  br label %choose.end.934

choose.end.934:                                   ; preds = %guard.skip.1014, %guard.taken.1057, %choose.taken.932
  %t.1094 = and i1 %t.735, %t.914
  %t.1101 = and i1 %t.742, %t.921
  %t.1103 = and i1 %t.718, %t.900
  %t.1104 = and i1 %t.728, %t.1103
  %t.1105 = and i1 %t.910, %t.1104
  %t.1106 = and i1 %t.1105, %t.1094
  %t.1107 = and i1 %t.1101, %t.1106
  br i1 %t.1107, label %choose.taken.1109, label %choose.missed.1110

choose.taken.1109:                                ; preds = %choose.end.934
  %t.1122 = mul i64 %out_n1, %t.717
  %t.1123 = add i64 %out_off, %t.899
  %t.1125 = add i64 %t.1123, %t.1122
  %t.1126 = shl i64 %t.1125, 2
  %t.1127 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1126
  %t.1128 = bitcast i8 addrspace(1)* %t.1127 to float addrspace(1)*
  %t.1130 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1131 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.3.slot.0.lcssa, float addrspace(1)* %t.1128, <2 x i64> %t.1130, <2 x i64> %t.1131, <2 x i64> zeroinitializer)
  br label %choose.end.1111

choose.missed.1110:                               ; preds = %choose.end.934
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1136 = shl nuw nsw i64 %t.515, 5
  %t.1140 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1136
  %t.1141 = bitcast i8 addrspace(3)* %t.1140 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.3.slot.0.lcssa, float addrspace(3)* %t.1141, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1153 = lshr i64 %t.512.pre-phi, 3
  %t.1156 = and i64 %t.1153, 3
  %t.1157 = and i64 %t.512.pre-phi, 7
  %t.1168 = or i64 %t.1156, 8
  %t.1169 = or i64 %t.534, %t.1157
  %t.1172 = icmp slt i64 %t.1168, %acc.box0.high.slot.0.lcssa
  %t.1174 = icmp slt i64 %t.1169, %acc.box1.high.slot.0.lcssa
  %t.1177 = and i1 %t.1172, %t.1174
  %t.1181 = or i64 %t.1168, %t.539.pre-phi
  %t.1182 = icmp ult i64 %t.1181, %out_n0
  %t.1186 = add nuw nsw i64 %t.1169, %t.544.pre-phi
  %t.1187 = icmp ult i64 %t.1186, %out_n1
  %t.1188 = and i1 %t.1182, %t.1177
  %t.1189 = and i1 %t.1187, %t.1188
  br i1 %t.1189, label %guard.taken.1190, label %guard.skip.1191

guard.taken.1190:                                 ; preds = %choose.missed.1110
  %t.1158 = or i64 %t.515, %t.1156
  %t.1159 = shl nuw nsw i64 %t.1158, 5
  %t.1160 = shl nuw nsw i64 %t.1157, 2
  %t.1161 = or i64 %t.1159, %t.1160
  %t.1166 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1161
  %t.1167 = bitcast i8 addrspace(3)* %t.1166 to float addrspace(3)*
  %t.1170 = load float, float addrspace(3)* %t.1167, align 4
  %t.1192 = mul i64 %out_n1, %t.1181
  %t.1193 = add i64 %out_off, %t.1186
  %t.1195 = add i64 %t.1193, %t.1192
  %t.1196 = shl i64 %t.1195, 2
  %t.1197 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1196
  %t.1198 = bitcast i8 addrspace(1)* %t.1197 to float addrspace(1)*
  store float %t.1170, float addrspace(1)* %t.1198, align 4
  br label %guard.skip.1191

guard.skip.1191:                                  ; preds = %guard.taken.1190, %choose.missed.1110
  %t.1212 = or i64 %t.1156, 12
  %t.1216 = icmp slt i64 %t.1212, %acc.box0.high.slot.0.lcssa
  %t.1221 = and i1 %t.1216, %t.1174
  %t.1225 = or i64 %t.1212, %t.539.pre-phi
  %t.1226 = icmp ult i64 %t.1225, %out_n0
  %t.1232 = and i1 %t.1226, %t.1221
  %t.1233 = and i1 %t.1187, %t.1232
  br i1 %t.1233, label %guard.taken.1234, label %choose.end.1111

guard.taken.1234:                                 ; preds = %guard.skip.1191
  %t.1200 = or i64 %t.1156, %t.515
  %t.1202 = shl nuw nsw i64 %t.1200, 5
  %t.1204 = shl nuw nsw i64 %t.1157, 2
  %t.1203 = or i64 %t.1202, %t.1204
  %t.1205 = or i64 %t.1203, 128
  %t.1210 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1205
  %t.1211 = bitcast i8 addrspace(3)* %t.1210 to float addrspace(3)*
  %t.1214 = load float, float addrspace(3)* %t.1211, align 4
  %t.1236 = mul i64 %out_n1, %t.1225
  %t.1237 = add i64 %out_off, %t.1186
  %t.1239 = add i64 %t.1237, %t.1236
  %t.1240 = shl i64 %t.1239, 2
  %t.1241 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1240
  %t.1242 = bitcast i8 addrspace(1)* %t.1241 to float addrspace(1)*
  store float %t.1214, float addrspace(1)* %t.1242, align 4
  br label %choose.end.1111

choose.end.1111:                                  ; preds = %guard.skip.1191, %guard.taken.1234, %choose.taken.1109
  %t.1248 = or i64 %t.539.pre-phi, 16
  %t.1249 = icmp ult i64 %t.1248, %out_n0
  %t.1258 = or i64 %t.539.pre-phi, 23
  %t.1259 = icmp ult i64 %t.1258, %out_n0
  %t.1266 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 16
  %t.1271 = and i1 %t.1266, %t.560
  %t.1273 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 23
  %t.1278 = and i1 %t.1273, %t.567
  %t.1280 = and i1 %t.1249, %t.546
  %t.1281 = and i1 %t.1259, %t.1280
  %t.1282 = and i1 %t.556, %t.1281
  %t.1283 = and i1 %t.1282, %t.1271
  %t.1284 = and i1 %t.1278, %t.1283
  br i1 %t.1284, label %choose.taken.1286, label %choose.missed.1287

choose.taken.1286:                                ; preds = %choose.end.1111
  %t.1299 = mul i64 %out_n1, %t.1248
  %t.1300 = add i64 %out_off, %t.545
  %t.1302 = add i64 %t.1300, %t.1299
  %t.1303 = shl i64 %t.1302, 2
  %t.1304 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1303
  %t.1305 = bitcast i8 addrspace(1)* %t.1304 to float addrspace(1)*
  %t.1307 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1308 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.4.slot.0.lcssa, float addrspace(1)* %t.1305, <2 x i64> %t.1307, <2 x i64> %t.1308, <2 x i64> zeroinitializer)
  br label %choose.end.1288

choose.missed.1287:                               ; preds = %choose.end.1111
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1313 = shl nuw nsw i64 %t.515, 5
  %t.1317 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1313
  %t.1318 = bitcast i8 addrspace(3)* %t.1317 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.4.slot.0.lcssa, float addrspace(3)* %t.1318, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1330 = lshr i64 %t.512.pre-phi, 3
  %t.1333 = and i64 %t.1330, 3
  %t.1334 = and i64 %t.512.pre-phi, 7
  %t.1345 = or i64 %t.1333, 16
  %t.1346 = or i64 %t.515, %t.1334
  %t.1349 = icmp slt i64 %t.1345, %acc.box0.high.slot.0.lcssa
  %t.1351 = icmp slt i64 %t.1346, %acc.box1.high.slot.0.lcssa
  %t.1354 = and i1 %t.1349, %t.1351
  %t.1358 = or i64 %t.1345, %t.539.pre-phi
  %t.1359 = icmp ult i64 %t.1358, %out_n0
  %t.1363 = add nuw nsw i64 %t.1346, %t.544.pre-phi
  %t.1364 = icmp ult i64 %t.1363, %out_n1
  %t.1365 = and i1 %t.1359, %t.1354
  %t.1366 = and i1 %t.1364, %t.1365
  br i1 %t.1366, label %guard.taken.1367, label %guard.skip.1368

guard.taken.1367:                                 ; preds = %choose.missed.1287
  %t.1335 = or i64 %t.515, %t.1333
  %t.1336 = shl nuw nsw i64 %t.1335, 5
  %t.1337 = shl nuw nsw i64 %t.1334, 2
  %t.1338 = or i64 %t.1336, %t.1337
  %t.1343 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1338
  %t.1344 = bitcast i8 addrspace(3)* %t.1343 to float addrspace(3)*
  %t.1347 = load float, float addrspace(3)* %t.1344, align 4
  %t.1369 = mul i64 %out_n1, %t.1358
  %t.1370 = add i64 %out_off, %t.1363
  %t.1372 = add i64 %t.1370, %t.1369
  %t.1373 = shl i64 %t.1372, 2
  %t.1374 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1373
  %t.1375 = bitcast i8 addrspace(1)* %t.1374 to float addrspace(1)*
  store float %t.1347, float addrspace(1)* %t.1375, align 4
  br label %guard.skip.1368

guard.skip.1368:                                  ; preds = %guard.taken.1367, %choose.missed.1287
  %t.1389 = or i64 %t.1333, 20
  %t.1393 = icmp slt i64 %t.1389, %acc.box0.high.slot.0.lcssa
  %t.1398 = and i1 %t.1393, %t.1351
  %t.1402 = or i64 %t.1389, %t.539.pre-phi
  %t.1403 = icmp ult i64 %t.1402, %out_n0
  %t.1409 = and i1 %t.1403, %t.1398
  %t.1410 = and i1 %t.1364, %t.1409
  br i1 %t.1410, label %guard.taken.1411, label %choose.end.1288

guard.taken.1411:                                 ; preds = %guard.skip.1368
  %t.1377 = or i64 %t.1333, %t.515
  %t.1379 = shl nuw nsw i64 %t.1377, 5
  %t.1381 = shl nuw nsw i64 %t.1334, 2
  %t.1380 = or i64 %t.1379, %t.1381
  %t.1382 = or i64 %t.1380, 128
  %t.1387 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1382
  %t.1388 = bitcast i8 addrspace(3)* %t.1387 to float addrspace(3)*
  %t.1391 = load float, float addrspace(3)* %t.1388, align 4
  %t.1413 = mul i64 %out_n1, %t.1402
  %t.1414 = add i64 %out_off, %t.1363
  %t.1416 = add i64 %t.1414, %t.1413
  %t.1417 = shl i64 %t.1416, 2
  %t.1418 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1417
  %t.1419 = bitcast i8 addrspace(1)* %t.1418 to float addrspace(1)*
  store float %t.1391, float addrspace(1)* %t.1419, align 4
  br label %choose.end.1288

choose.end.1288:                                  ; preds = %guard.skip.1368, %guard.taken.1411, %choose.taken.1286
  %t.1425 = or i64 %t.539.pre-phi, 24
  %t.1426 = icmp ult i64 %t.1425, %out_n0
  %t.1435 = or i64 %t.539.pre-phi, 31
  %t.1436 = icmp ult i64 %t.1435, %out_n0
  %t.1443 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 24
  %t.1448 = and i1 %t.1443, %t.560
  %t.1450 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 31
  %t.1455 = and i1 %t.1450, %t.567
  %t.1457 = and i1 %t.1426, %t.546
  %t.1458 = and i1 %t.1436, %t.1457
  %t.1459 = and i1 %t.556, %t.1458
  %t.1460 = and i1 %t.1459, %t.1448
  %t.1461 = and i1 %t.1455, %t.1460
  br i1 %t.1461, label %choose.taken.1463, label %choose.missed.1464

choose.taken.1463:                                ; preds = %choose.end.1288
  %t.1476 = mul i64 %out_n1, %t.1425
  %t.1477 = add i64 %out_off, %t.545
  %t.1479 = add i64 %t.1477, %t.1476
  %t.1480 = shl i64 %t.1479, 2
  %t.1481 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1480
  %t.1482 = bitcast i8 addrspace(1)* %t.1481 to float addrspace(1)*
  %t.1484 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1485 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.5.slot.0.lcssa, float addrspace(1)* %t.1482, <2 x i64> %t.1484, <2 x i64> %t.1485, <2 x i64> zeroinitializer)
  br label %choose.end.1465

choose.missed.1464:                               ; preds = %choose.end.1288
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1490 = shl nuw nsw i64 %t.515, 5
  %t.1494 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1490
  %t.1495 = bitcast i8 addrspace(3)* %t.1494 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.5.slot.0.lcssa, float addrspace(3)* %t.1495, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1507 = lshr i64 %t.512.pre-phi, 3
  %t.1510 = and i64 %t.1507, 3
  %t.1511 = and i64 %t.512.pre-phi, 7
  %t.1522 = or i64 %t.1510, 24
  %t.1523 = or i64 %t.515, %t.1511
  %t.1526 = icmp slt i64 %t.1522, %acc.box0.high.slot.0.lcssa
  %t.1528 = icmp slt i64 %t.1523, %acc.box1.high.slot.0.lcssa
  %t.1531 = and i1 %t.1526, %t.1528
  %t.1535 = or i64 %t.1522, %t.539.pre-phi
  %t.1536 = icmp ult i64 %t.1535, %out_n0
  %t.1540 = add nuw nsw i64 %t.1523, %t.544.pre-phi
  %t.1541 = icmp ult i64 %t.1540, %out_n1
  %t.1542 = and i1 %t.1536, %t.1531
  %t.1543 = and i1 %t.1541, %t.1542
  br i1 %t.1543, label %guard.taken.1544, label %guard.skip.1545

guard.taken.1544:                                 ; preds = %choose.missed.1464
  %t.1512 = or i64 %t.515, %t.1510
  %t.1513 = shl nuw nsw i64 %t.1512, 5
  %t.1514 = shl nuw nsw i64 %t.1511, 2
  %t.1515 = or i64 %t.1513, %t.1514
  %t.1520 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1515
  %t.1521 = bitcast i8 addrspace(3)* %t.1520 to float addrspace(3)*
  %t.1524 = load float, float addrspace(3)* %t.1521, align 4
  %t.1546 = mul i64 %out_n1, %t.1535
  %t.1547 = add i64 %out_off, %t.1540
  %t.1549 = add i64 %t.1547, %t.1546
  %t.1550 = shl i64 %t.1549, 2
  %t.1551 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1550
  %t.1552 = bitcast i8 addrspace(1)* %t.1551 to float addrspace(1)*
  store float %t.1524, float addrspace(1)* %t.1552, align 4
  br label %guard.skip.1545

guard.skip.1545:                                  ; preds = %guard.taken.1544, %choose.missed.1464
  %t.1566 = or i64 %t.1510, 28
  %t.1570 = icmp slt i64 %t.1566, %acc.box0.high.slot.0.lcssa
  %t.1575 = and i1 %t.1570, %t.1528
  %t.1579 = or i64 %t.1566, %t.539.pre-phi
  %t.1580 = icmp ult i64 %t.1579, %out_n0
  %t.1586 = and i1 %t.1580, %t.1575
  %t.1587 = and i1 %t.1541, %t.1586
  br i1 %t.1587, label %guard.taken.1588, label %choose.end.1465

guard.taken.1588:                                 ; preds = %guard.skip.1545
  %t.1554 = or i64 %t.1510, %t.515
  %t.1556 = shl nuw nsw i64 %t.1554, 5
  %t.1558 = shl nuw nsw i64 %t.1511, 2
  %t.1557 = or i64 %t.1556, %t.1558
  %t.1559 = or i64 %t.1557, 128
  %t.1564 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1559
  %t.1565 = bitcast i8 addrspace(3)* %t.1564 to float addrspace(3)*
  %t.1568 = load float, float addrspace(3)* %t.1565, align 4
  %t.1590 = mul i64 %out_n1, %t.1579
  %t.1591 = add i64 %out_off, %t.1540
  %t.1593 = add i64 %t.1591, %t.1590
  %t.1594 = shl i64 %t.1593, 2
  %t.1595 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1594
  %t.1596 = bitcast i8 addrspace(1)* %t.1595 to float addrspace(1)*
  store float %t.1568, float addrspace(1)* %t.1596, align 4
  br label %choose.end.1465

choose.end.1465:                                  ; preds = %guard.skip.1545, %guard.taken.1588, %choose.taken.1463
  %t.1625 = and i1 %t.1266, %t.914
  %t.1632 = and i1 %t.1273, %t.921
  %t.1634 = and i1 %t.1249, %t.900
  %t.1635 = and i1 %t.1259, %t.1634
  %t.1636 = and i1 %t.910, %t.1635
  %t.1637 = and i1 %t.1636, %t.1625
  %t.1638 = and i1 %t.1632, %t.1637
  br i1 %t.1638, label %choose.taken.1640, label %choose.missed.1641

choose.taken.1640:                                ; preds = %choose.end.1465
  %t.1653 = mul i64 %out_n1, %t.1248
  %t.1654 = add i64 %out_off, %t.899
  %t.1656 = add i64 %t.1654, %t.1653
  %t.1657 = shl i64 %t.1656, 2
  %t.1658 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1657
  %t.1659 = bitcast i8 addrspace(1)* %t.1658 to float addrspace(1)*
  %t.1661 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1662 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.6.slot.0.lcssa, float addrspace(1)* %t.1659, <2 x i64> %t.1661, <2 x i64> %t.1662, <2 x i64> zeroinitializer)
  br label %choose.end.1642

choose.missed.1641:                               ; preds = %choose.end.1465
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1667 = shl nuw nsw i64 %t.515, 5
  %t.1671 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1667
  %t.1672 = bitcast i8 addrspace(3)* %t.1671 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.6.slot.0.lcssa, float addrspace(3)* %t.1672, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1684 = lshr i64 %t.512.pre-phi, 3
  %t.1687 = and i64 %t.1684, 3
  %t.1688 = and i64 %t.512.pre-phi, 7
  %t.1699 = or i64 %t.1687, 16
  %t.1700 = or i64 %t.534, %t.1688
  %t.1703 = icmp slt i64 %t.1699, %acc.box0.high.slot.0.lcssa
  %t.1705 = icmp slt i64 %t.1700, %acc.box1.high.slot.0.lcssa
  %t.1708 = and i1 %t.1703, %t.1705
  %t.1712 = or i64 %t.1699, %t.539.pre-phi
  %t.1713 = icmp ult i64 %t.1712, %out_n0
  %t.1717 = add nuw nsw i64 %t.1700, %t.544.pre-phi
  %t.1718 = icmp ult i64 %t.1717, %out_n1
  %t.1719 = and i1 %t.1713, %t.1708
  %t.1720 = and i1 %t.1718, %t.1719
  br i1 %t.1720, label %guard.taken.1721, label %guard.skip.1722

guard.taken.1721:                                 ; preds = %choose.missed.1641
  %t.1689 = or i64 %t.515, %t.1687
  %t.1690 = shl nuw nsw i64 %t.1689, 5
  %t.1691 = shl nuw nsw i64 %t.1688, 2
  %t.1692 = or i64 %t.1690, %t.1691
  %t.1697 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1692
  %t.1698 = bitcast i8 addrspace(3)* %t.1697 to float addrspace(3)*
  %t.1701 = load float, float addrspace(3)* %t.1698, align 4
  %t.1723 = mul i64 %out_n1, %t.1712
  %t.1724 = add i64 %out_off, %t.1717
  %t.1726 = add i64 %t.1724, %t.1723
  %t.1727 = shl i64 %t.1726, 2
  %t.1728 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1727
  %t.1729 = bitcast i8 addrspace(1)* %t.1728 to float addrspace(1)*
  store float %t.1701, float addrspace(1)* %t.1729, align 4
  br label %guard.skip.1722

guard.skip.1722:                                  ; preds = %guard.taken.1721, %choose.missed.1641
  %t.1743 = or i64 %t.1687, 20
  %t.1747 = icmp slt i64 %t.1743, %acc.box0.high.slot.0.lcssa
  %t.1752 = and i1 %t.1747, %t.1705
  %t.1756 = or i64 %t.1743, %t.539.pre-phi
  %t.1757 = icmp ult i64 %t.1756, %out_n0
  %t.1763 = and i1 %t.1757, %t.1752
  %t.1764 = and i1 %t.1718, %t.1763
  br i1 %t.1764, label %guard.taken.1765, label %choose.end.1642

guard.taken.1765:                                 ; preds = %guard.skip.1722
  %t.1731 = or i64 %t.1687, %t.515
  %t.1733 = shl nuw nsw i64 %t.1731, 5
  %t.1735 = shl nuw nsw i64 %t.1688, 2
  %t.1734 = or i64 %t.1733, %t.1735
  %t.1736 = or i64 %t.1734, 128
  %t.1741 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1736
  %t.1742 = bitcast i8 addrspace(3)* %t.1741 to float addrspace(3)*
  %t.1745 = load float, float addrspace(3)* %t.1742, align 4
  %t.1767 = mul i64 %out_n1, %t.1756
  %t.1768 = add i64 %out_off, %t.1717
  %t.1770 = add i64 %t.1768, %t.1767
  %t.1771 = shl i64 %t.1770, 2
  %t.1772 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1771
  %t.1773 = bitcast i8 addrspace(1)* %t.1772 to float addrspace(1)*
  store float %t.1745, float addrspace(1)* %t.1773, align 4
  br label %choose.end.1642

choose.end.1642:                                  ; preds = %guard.skip.1722, %guard.taken.1765, %choose.taken.1640
  %t.1802 = and i1 %t.1443, %t.914
  %t.1809 = and i1 %t.1450, %t.921
  %t.1811 = and i1 %t.1426, %t.900
  %t.1812 = and i1 %t.1436, %t.1811
  %t.1813 = and i1 %t.910, %t.1812
  %t.1814 = and i1 %t.1813, %t.1802
  %t.1815 = and i1 %t.1809, %t.1814
  br i1 %t.1815, label %choose.taken.1817, label %choose.missed.1818

choose.taken.1817:                                ; preds = %choose.end.1642
  %t.1830 = mul i64 %out_n1, %t.1425
  %t.1831 = add i64 %out_off, %t.899
  %t.1833 = add i64 %t.1831, %t.1830
  %t.1834 = shl i64 %t.1833, 2
  %t.1835 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1834
  %t.1836 = bitcast i8 addrspace(1)* %t.1835 to float addrspace(1)*
  %t.1838 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.1839 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.7.slot.0.lcssa, float addrspace(1)* %t.1836, <2 x i64> %t.1838, <2 x i64> %t.1839, <2 x i64> zeroinitializer)
  br label %choose.end.1819

choose.missed.1818:                               ; preds = %choose.end.1642
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1844 = shl nuw nsw i64 %t.515, 5
  %t.1848 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1844
  %t.1849 = bitcast i8 addrspace(3)* %t.1848 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.7.slot.0.lcssa, float addrspace(3)* %t.1849, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.1861 = lshr i64 %t.512.pre-phi, 3
  %t.1864 = and i64 %t.1861, 3
  %t.1865 = and i64 %t.512.pre-phi, 7
  %t.1876 = or i64 %t.1864, 24
  %t.1877 = or i64 %t.534, %t.1865
  %t.1880 = icmp slt i64 %t.1876, %acc.box0.high.slot.0.lcssa
  %t.1882 = icmp slt i64 %t.1877, %acc.box1.high.slot.0.lcssa
  %t.1885 = and i1 %t.1880, %t.1882
  %t.1889 = or i64 %t.1876, %t.539.pre-phi
  %t.1890 = icmp ult i64 %t.1889, %out_n0
  %t.1894 = add nuw nsw i64 %t.1877, %t.544.pre-phi
  %t.1895 = icmp ult i64 %t.1894, %out_n1
  %t.1896 = and i1 %t.1890, %t.1885
  %t.1897 = and i1 %t.1895, %t.1896
  br i1 %t.1897, label %guard.taken.1898, label %guard.skip.1899

guard.taken.1898:                                 ; preds = %choose.missed.1818
  %t.1866 = or i64 %t.515, %t.1864
  %t.1867 = shl nuw nsw i64 %t.1866, 5
  %t.1868 = shl nuw nsw i64 %t.1865, 2
  %t.1869 = or i64 %t.1867, %t.1868
  %t.1874 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1869
  %t.1875 = bitcast i8 addrspace(3)* %t.1874 to float addrspace(3)*
  %t.1878 = load float, float addrspace(3)* %t.1875, align 4
  %t.1900 = mul i64 %out_n1, %t.1889
  %t.1901 = add i64 %out_off, %t.1894
  %t.1903 = add i64 %t.1901, %t.1900
  %t.1904 = shl i64 %t.1903, 2
  %t.1905 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1904
  %t.1906 = bitcast i8 addrspace(1)* %t.1905 to float addrspace(1)*
  store float %t.1878, float addrspace(1)* %t.1906, align 4
  br label %guard.skip.1899

guard.skip.1899:                                  ; preds = %guard.taken.1898, %choose.missed.1818
  %t.1920 = or i64 %t.1864, 28
  %t.1924 = icmp slt i64 %t.1920, %acc.box0.high.slot.0.lcssa
  %t.1929 = and i1 %t.1924, %t.1882
  %t.1933 = or i64 %t.1920, %t.539.pre-phi
  %t.1934 = icmp ult i64 %t.1933, %out_n0
  %t.1940 = and i1 %t.1934, %t.1929
  %t.1941 = and i1 %t.1895, %t.1940
  br i1 %t.1941, label %guard.taken.1942, label %choose.end.1819

guard.taken.1942:                                 ; preds = %guard.skip.1899
  %t.1908 = or i64 %t.1864, %t.515
  %t.1910 = shl nuw nsw i64 %t.1908, 5
  %t.1912 = shl nuw nsw i64 %t.1865, 2
  %t.1911 = or i64 %t.1910, %t.1912
  %t.1913 = or i64 %t.1911, 128
  %t.1918 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.1913
  %t.1919 = bitcast i8 addrspace(3)* %t.1918 to float addrspace(3)*
  %t.1922 = load float, float addrspace(3)* %t.1919, align 4
  %t.1944 = mul i64 %out_n1, %t.1933
  %t.1945 = add i64 %out_off, %t.1894
  %t.1947 = add i64 %t.1945, %t.1944
  %t.1948 = shl i64 %t.1947, 2
  %t.1949 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1948
  %t.1950 = bitcast i8 addrspace(1)* %t.1949 to float addrspace(1)*
  store float %t.1922, float addrspace(1)* %t.1950, align 4
  br label %choose.end.1819

choose.end.1819:                                  ; preds = %guard.skip.1899, %guard.taken.1942, %choose.taken.1817
  %t.1956 = or i64 %t.539.pre-phi, 32
  %t.1957 = icmp ult i64 %t.1956, %out_n0
  %t.1966 = or i64 %t.539.pre-phi, 39
  %t.1967 = icmp ult i64 %t.1966, %out_n0
  %t.1974 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 32
  %t.1979 = and i1 %t.1974, %t.560
  %t.1981 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 39
  %t.1986 = and i1 %t.1981, %t.567
  %t.1988 = and i1 %t.1957, %t.546
  %t.1989 = and i1 %t.1967, %t.1988
  %t.1990 = and i1 %t.556, %t.1989
  %t.1991 = and i1 %t.1990, %t.1979
  %t.1992 = and i1 %t.1986, %t.1991
  br i1 %t.1992, label %choose.taken.1994, label %choose.missed.1995

choose.taken.1994:                                ; preds = %choose.end.1819
  %t.2007 = mul i64 %out_n1, %t.1956
  %t.2008 = add i64 %out_off, %t.545
  %t.2010 = add i64 %t.2008, %t.2007
  %t.2011 = shl i64 %t.2010, 2
  %t.2012 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2011
  %t.2013 = bitcast i8 addrspace(1)* %t.2012 to float addrspace(1)*
  %t.2015 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2016 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.8.slot.0.lcssa, float addrspace(1)* %t.2013, <2 x i64> %t.2015, <2 x i64> %t.2016, <2 x i64> zeroinitializer)
  br label %choose.end.1996

choose.missed.1995:                               ; preds = %choose.end.1819
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2021 = shl nuw nsw i64 %t.515, 5
  %t.2025 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2021
  %t.2026 = bitcast i8 addrspace(3)* %t.2025 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.8.slot.0.lcssa, float addrspace(3)* %t.2026, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2038 = lshr i64 %t.512.pre-phi, 3
  %t.2041 = and i64 %t.2038, 3
  %t.2042 = and i64 %t.512.pre-phi, 7
  %t.2053 = or i64 %t.2041, 32
  %t.2054 = or i64 %t.515, %t.2042
  %t.2057 = icmp slt i64 %t.2053, %acc.box0.high.slot.0.lcssa
  %t.2059 = icmp slt i64 %t.2054, %acc.box1.high.slot.0.lcssa
  %t.2062 = and i1 %t.2057, %t.2059
  %t.2066 = or i64 %t.2053, %t.539.pre-phi
  %t.2067 = icmp ult i64 %t.2066, %out_n0
  %t.2071 = add nuw nsw i64 %t.2054, %t.544.pre-phi
  %t.2072 = icmp ult i64 %t.2071, %out_n1
  %t.2073 = and i1 %t.2067, %t.2062
  %t.2074 = and i1 %t.2072, %t.2073
  br i1 %t.2074, label %guard.taken.2075, label %guard.skip.2076

guard.taken.2075:                                 ; preds = %choose.missed.1995
  %t.2043 = or i64 %t.515, %t.2041
  %t.2044 = shl nuw nsw i64 %t.2043, 5
  %t.2045 = shl nuw nsw i64 %t.2042, 2
  %t.2046 = or i64 %t.2044, %t.2045
  %t.2051 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2046
  %t.2052 = bitcast i8 addrspace(3)* %t.2051 to float addrspace(3)*
  %t.2055 = load float, float addrspace(3)* %t.2052, align 4
  %t.2077 = mul i64 %out_n1, %t.2066
  %t.2078 = add i64 %out_off, %t.2071
  %t.2080 = add i64 %t.2078, %t.2077
  %t.2081 = shl i64 %t.2080, 2
  %t.2082 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2081
  %t.2083 = bitcast i8 addrspace(1)* %t.2082 to float addrspace(1)*
  store float %t.2055, float addrspace(1)* %t.2083, align 4
  br label %guard.skip.2076

guard.skip.2076:                                  ; preds = %guard.taken.2075, %choose.missed.1995
  %t.2097 = or i64 %t.2041, 36
  %t.2101 = icmp slt i64 %t.2097, %acc.box0.high.slot.0.lcssa
  %t.2106 = and i1 %t.2101, %t.2059
  %t.2110 = or i64 %t.2097, %t.539.pre-phi
  %t.2111 = icmp ult i64 %t.2110, %out_n0
  %t.2117 = and i1 %t.2111, %t.2106
  %t.2118 = and i1 %t.2072, %t.2117
  br i1 %t.2118, label %guard.taken.2119, label %choose.end.1996

guard.taken.2119:                                 ; preds = %guard.skip.2076
  %t.2085 = or i64 %t.2041, %t.515
  %t.2087 = shl nuw nsw i64 %t.2085, 5
  %t.2089 = shl nuw nsw i64 %t.2042, 2
  %t.2088 = or i64 %t.2087, %t.2089
  %t.2090 = or i64 %t.2088, 128
  %t.2095 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2090
  %t.2096 = bitcast i8 addrspace(3)* %t.2095 to float addrspace(3)*
  %t.2099 = load float, float addrspace(3)* %t.2096, align 4
  %t.2121 = mul i64 %out_n1, %t.2110
  %t.2122 = add i64 %out_off, %t.2071
  %t.2124 = add i64 %t.2122, %t.2121
  %t.2125 = shl i64 %t.2124, 2
  %t.2126 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2125
  %t.2127 = bitcast i8 addrspace(1)* %t.2126 to float addrspace(1)*
  store float %t.2099, float addrspace(1)* %t.2127, align 4
  br label %choose.end.1996

choose.end.1996:                                  ; preds = %guard.skip.2076, %guard.taken.2119, %choose.taken.1994
  %t.2133 = or i64 %t.539.pre-phi, 40
  %t.2134 = icmp ult i64 %t.2133, %out_n0
  %t.2143 = or i64 %t.539.pre-phi, 47
  %t.2144 = icmp ult i64 %t.2143, %out_n0
  %t.2151 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 40
  %t.2156 = and i1 %t.2151, %t.560
  %t.2158 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 47
  %t.2163 = and i1 %t.2158, %t.567
  %t.2165 = and i1 %t.2134, %t.546
  %t.2166 = and i1 %t.2144, %t.2165
  %t.2167 = and i1 %t.556, %t.2166
  %t.2168 = and i1 %t.2167, %t.2156
  %t.2169 = and i1 %t.2163, %t.2168
  br i1 %t.2169, label %choose.taken.2171, label %choose.missed.2172

choose.taken.2171:                                ; preds = %choose.end.1996
  %t.2184 = mul i64 %out_n1, %t.2133
  %t.2185 = add i64 %out_off, %t.545
  %t.2187 = add i64 %t.2185, %t.2184
  %t.2188 = shl i64 %t.2187, 2
  %t.2189 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2188
  %t.2190 = bitcast i8 addrspace(1)* %t.2189 to float addrspace(1)*
  %t.2192 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2193 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.9.slot.0.lcssa, float addrspace(1)* %t.2190, <2 x i64> %t.2192, <2 x i64> %t.2193, <2 x i64> zeroinitializer)
  br label %choose.end.2173

choose.missed.2172:                               ; preds = %choose.end.1996
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2198 = shl nuw nsw i64 %t.515, 5
  %t.2202 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2198
  %t.2203 = bitcast i8 addrspace(3)* %t.2202 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.9.slot.0.lcssa, float addrspace(3)* %t.2203, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2215 = lshr i64 %t.512.pre-phi, 3
  %t.2218 = and i64 %t.2215, 3
  %t.2219 = and i64 %t.512.pre-phi, 7
  %t.2230 = or i64 %t.2218, 40
  %t.2231 = or i64 %t.515, %t.2219
  %t.2234 = icmp slt i64 %t.2230, %acc.box0.high.slot.0.lcssa
  %t.2236 = icmp slt i64 %t.2231, %acc.box1.high.slot.0.lcssa
  %t.2239 = and i1 %t.2234, %t.2236
  %t.2243 = or i64 %t.2230, %t.539.pre-phi
  %t.2244 = icmp ult i64 %t.2243, %out_n0
  %t.2248 = add nuw nsw i64 %t.2231, %t.544.pre-phi
  %t.2249 = icmp ult i64 %t.2248, %out_n1
  %t.2250 = and i1 %t.2244, %t.2239
  %t.2251 = and i1 %t.2249, %t.2250
  br i1 %t.2251, label %guard.taken.2252, label %guard.skip.2253

guard.taken.2252:                                 ; preds = %choose.missed.2172
  %t.2220 = or i64 %t.515, %t.2218
  %t.2221 = shl nuw nsw i64 %t.2220, 5
  %t.2222 = shl nuw nsw i64 %t.2219, 2
  %t.2223 = or i64 %t.2221, %t.2222
  %t.2228 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2223
  %t.2229 = bitcast i8 addrspace(3)* %t.2228 to float addrspace(3)*
  %t.2232 = load float, float addrspace(3)* %t.2229, align 4
  %t.2254 = mul i64 %out_n1, %t.2243
  %t.2255 = add i64 %out_off, %t.2248
  %t.2257 = add i64 %t.2255, %t.2254
  %t.2258 = shl i64 %t.2257, 2
  %t.2259 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2258
  %t.2260 = bitcast i8 addrspace(1)* %t.2259 to float addrspace(1)*
  store float %t.2232, float addrspace(1)* %t.2260, align 4
  br label %guard.skip.2253

guard.skip.2253:                                  ; preds = %guard.taken.2252, %choose.missed.2172
  %t.2274 = or i64 %t.2218, 44
  %t.2278 = icmp slt i64 %t.2274, %acc.box0.high.slot.0.lcssa
  %t.2283 = and i1 %t.2278, %t.2236
  %t.2287 = or i64 %t.2274, %t.539.pre-phi
  %t.2288 = icmp ult i64 %t.2287, %out_n0
  %t.2294 = and i1 %t.2288, %t.2283
  %t.2295 = and i1 %t.2249, %t.2294
  br i1 %t.2295, label %guard.taken.2296, label %choose.end.2173

guard.taken.2296:                                 ; preds = %guard.skip.2253
  %t.2262 = or i64 %t.2218, %t.515
  %t.2264 = shl nuw nsw i64 %t.2262, 5
  %t.2266 = shl nuw nsw i64 %t.2219, 2
  %t.2265 = or i64 %t.2264, %t.2266
  %t.2267 = or i64 %t.2265, 128
  %t.2272 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2267
  %t.2273 = bitcast i8 addrspace(3)* %t.2272 to float addrspace(3)*
  %t.2276 = load float, float addrspace(3)* %t.2273, align 4
  %t.2298 = mul i64 %out_n1, %t.2287
  %t.2299 = add i64 %out_off, %t.2248
  %t.2301 = add i64 %t.2299, %t.2298
  %t.2302 = shl i64 %t.2301, 2
  %t.2303 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2302
  %t.2304 = bitcast i8 addrspace(1)* %t.2303 to float addrspace(1)*
  store float %t.2276, float addrspace(1)* %t.2304, align 4
  br label %choose.end.2173

choose.end.2173:                                  ; preds = %guard.skip.2253, %guard.taken.2296, %choose.taken.2171
  %t.2333 = and i1 %t.1974, %t.914
  %t.2340 = and i1 %t.1981, %t.921
  %t.2342 = and i1 %t.1957, %t.900
  %t.2343 = and i1 %t.1967, %t.2342
  %t.2344 = and i1 %t.910, %t.2343
  %t.2345 = and i1 %t.2344, %t.2333
  %t.2346 = and i1 %t.2340, %t.2345
  br i1 %t.2346, label %choose.taken.2348, label %choose.missed.2349

choose.taken.2348:                                ; preds = %choose.end.2173
  %t.2361 = mul i64 %out_n1, %t.1956
  %t.2362 = add i64 %out_off, %t.899
  %t.2364 = add i64 %t.2362, %t.2361
  %t.2365 = shl i64 %t.2364, 2
  %t.2366 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2365
  %t.2367 = bitcast i8 addrspace(1)* %t.2366 to float addrspace(1)*
  %t.2369 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2370 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.10.slot.0.lcssa, float addrspace(1)* %t.2367, <2 x i64> %t.2369, <2 x i64> %t.2370, <2 x i64> zeroinitializer)
  br label %choose.end.2350

choose.missed.2349:                               ; preds = %choose.end.2173
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2375 = shl nuw nsw i64 %t.515, 5
  %t.2379 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2375
  %t.2380 = bitcast i8 addrspace(3)* %t.2379 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.10.slot.0.lcssa, float addrspace(3)* %t.2380, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2392 = lshr i64 %t.512.pre-phi, 3
  %t.2395 = and i64 %t.2392, 3
  %t.2396 = and i64 %t.512.pre-phi, 7
  %t.2407 = or i64 %t.2395, 32
  %t.2408 = or i64 %t.534, %t.2396
  %t.2411 = icmp slt i64 %t.2407, %acc.box0.high.slot.0.lcssa
  %t.2413 = icmp slt i64 %t.2408, %acc.box1.high.slot.0.lcssa
  %t.2416 = and i1 %t.2411, %t.2413
  %t.2420 = or i64 %t.2407, %t.539.pre-phi
  %t.2421 = icmp ult i64 %t.2420, %out_n0
  %t.2425 = add nuw nsw i64 %t.2408, %t.544.pre-phi
  %t.2426 = icmp ult i64 %t.2425, %out_n1
  %t.2427 = and i1 %t.2421, %t.2416
  %t.2428 = and i1 %t.2426, %t.2427
  br i1 %t.2428, label %guard.taken.2429, label %guard.skip.2430

guard.taken.2429:                                 ; preds = %choose.missed.2349
  %t.2397 = or i64 %t.515, %t.2395
  %t.2398 = shl nuw nsw i64 %t.2397, 5
  %t.2399 = shl nuw nsw i64 %t.2396, 2
  %t.2400 = or i64 %t.2398, %t.2399
  %t.2405 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2400
  %t.2406 = bitcast i8 addrspace(3)* %t.2405 to float addrspace(3)*
  %t.2409 = load float, float addrspace(3)* %t.2406, align 4
  %t.2431 = mul i64 %out_n1, %t.2420
  %t.2432 = add i64 %out_off, %t.2425
  %t.2434 = add i64 %t.2432, %t.2431
  %t.2435 = shl i64 %t.2434, 2
  %t.2436 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2435
  %t.2437 = bitcast i8 addrspace(1)* %t.2436 to float addrspace(1)*
  store float %t.2409, float addrspace(1)* %t.2437, align 4
  br label %guard.skip.2430

guard.skip.2430:                                  ; preds = %guard.taken.2429, %choose.missed.2349
  %t.2451 = or i64 %t.2395, 36
  %t.2455 = icmp slt i64 %t.2451, %acc.box0.high.slot.0.lcssa
  %t.2460 = and i1 %t.2455, %t.2413
  %t.2464 = or i64 %t.2451, %t.539.pre-phi
  %t.2465 = icmp ult i64 %t.2464, %out_n0
  %t.2471 = and i1 %t.2465, %t.2460
  %t.2472 = and i1 %t.2426, %t.2471
  br i1 %t.2472, label %guard.taken.2473, label %choose.end.2350

guard.taken.2473:                                 ; preds = %guard.skip.2430
  %t.2439 = or i64 %t.2395, %t.515
  %t.2441 = shl nuw nsw i64 %t.2439, 5
  %t.2443 = shl nuw nsw i64 %t.2396, 2
  %t.2442 = or i64 %t.2441, %t.2443
  %t.2444 = or i64 %t.2442, 128
  %t.2449 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2444
  %t.2450 = bitcast i8 addrspace(3)* %t.2449 to float addrspace(3)*
  %t.2453 = load float, float addrspace(3)* %t.2450, align 4
  %t.2475 = mul i64 %out_n1, %t.2464
  %t.2476 = add i64 %out_off, %t.2425
  %t.2478 = add i64 %t.2476, %t.2475
  %t.2479 = shl i64 %t.2478, 2
  %t.2480 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2479
  %t.2481 = bitcast i8 addrspace(1)* %t.2480 to float addrspace(1)*
  store float %t.2453, float addrspace(1)* %t.2481, align 4
  br label %choose.end.2350

choose.end.2350:                                  ; preds = %guard.skip.2430, %guard.taken.2473, %choose.taken.2348
  %t.2510 = and i1 %t.2151, %t.914
  %t.2517 = and i1 %t.2158, %t.921
  %t.2519 = and i1 %t.2134, %t.900
  %t.2520 = and i1 %t.2144, %t.2519
  %t.2521 = and i1 %t.910, %t.2520
  %t.2522 = and i1 %t.2521, %t.2510
  %t.2523 = and i1 %t.2517, %t.2522
  br i1 %t.2523, label %choose.taken.2525, label %choose.missed.2526

choose.taken.2525:                                ; preds = %choose.end.2350
  %t.2538 = mul i64 %out_n1, %t.2133
  %t.2539 = add i64 %out_off, %t.899
  %t.2541 = add i64 %t.2539, %t.2538
  %t.2542 = shl i64 %t.2541, 2
  %t.2543 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2542
  %t.2544 = bitcast i8 addrspace(1)* %t.2543 to float addrspace(1)*
  %t.2546 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2547 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.11.slot.0.lcssa, float addrspace(1)* %t.2544, <2 x i64> %t.2546, <2 x i64> %t.2547, <2 x i64> zeroinitializer)
  br label %choose.end.2527

choose.missed.2526:                               ; preds = %choose.end.2350
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2552 = shl nuw nsw i64 %t.515, 5
  %t.2556 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2552
  %t.2557 = bitcast i8 addrspace(3)* %t.2556 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.11.slot.0.lcssa, float addrspace(3)* %t.2557, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2569 = lshr i64 %t.512.pre-phi, 3
  %t.2572 = and i64 %t.2569, 3
  %t.2573 = and i64 %t.512.pre-phi, 7
  %t.2584 = or i64 %t.2572, 40
  %t.2585 = or i64 %t.534, %t.2573
  %t.2588 = icmp slt i64 %t.2584, %acc.box0.high.slot.0.lcssa
  %t.2590 = icmp slt i64 %t.2585, %acc.box1.high.slot.0.lcssa
  %t.2593 = and i1 %t.2588, %t.2590
  %t.2597 = or i64 %t.2584, %t.539.pre-phi
  %t.2598 = icmp ult i64 %t.2597, %out_n0
  %t.2602 = add nuw nsw i64 %t.2585, %t.544.pre-phi
  %t.2603 = icmp ult i64 %t.2602, %out_n1
  %t.2604 = and i1 %t.2598, %t.2593
  %t.2605 = and i1 %t.2603, %t.2604
  br i1 %t.2605, label %guard.taken.2606, label %guard.skip.2607

guard.taken.2606:                                 ; preds = %choose.missed.2526
  %t.2574 = or i64 %t.515, %t.2572
  %t.2575 = shl nuw nsw i64 %t.2574, 5
  %t.2576 = shl nuw nsw i64 %t.2573, 2
  %t.2577 = or i64 %t.2575, %t.2576
  %t.2582 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2577
  %t.2583 = bitcast i8 addrspace(3)* %t.2582 to float addrspace(3)*
  %t.2586 = load float, float addrspace(3)* %t.2583, align 4
  %t.2608 = mul i64 %out_n1, %t.2597
  %t.2609 = add i64 %out_off, %t.2602
  %t.2611 = add i64 %t.2609, %t.2608
  %t.2612 = shl i64 %t.2611, 2
  %t.2613 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2612
  %t.2614 = bitcast i8 addrspace(1)* %t.2613 to float addrspace(1)*
  store float %t.2586, float addrspace(1)* %t.2614, align 4
  br label %guard.skip.2607

guard.skip.2607:                                  ; preds = %guard.taken.2606, %choose.missed.2526
  %t.2628 = or i64 %t.2572, 44
  %t.2632 = icmp slt i64 %t.2628, %acc.box0.high.slot.0.lcssa
  %t.2637 = and i1 %t.2632, %t.2590
  %t.2641 = or i64 %t.2628, %t.539.pre-phi
  %t.2642 = icmp ult i64 %t.2641, %out_n0
  %t.2648 = and i1 %t.2642, %t.2637
  %t.2649 = and i1 %t.2603, %t.2648
  br i1 %t.2649, label %guard.taken.2650, label %choose.end.2527

guard.taken.2650:                                 ; preds = %guard.skip.2607
  %t.2616 = or i64 %t.2572, %t.515
  %t.2618 = shl nuw nsw i64 %t.2616, 5
  %t.2620 = shl nuw nsw i64 %t.2573, 2
  %t.2619 = or i64 %t.2618, %t.2620
  %t.2621 = or i64 %t.2619, 128
  %t.2626 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2621
  %t.2627 = bitcast i8 addrspace(3)* %t.2626 to float addrspace(3)*
  %t.2630 = load float, float addrspace(3)* %t.2627, align 4
  %t.2652 = mul i64 %out_n1, %t.2641
  %t.2653 = add i64 %out_off, %t.2602
  %t.2655 = add i64 %t.2653, %t.2652
  %t.2656 = shl i64 %t.2655, 2
  %t.2657 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2656
  %t.2658 = bitcast i8 addrspace(1)* %t.2657 to float addrspace(1)*
  store float %t.2630, float addrspace(1)* %t.2658, align 4
  br label %choose.end.2527

choose.end.2527:                                  ; preds = %guard.skip.2607, %guard.taken.2650, %choose.taken.2525
  %t.2664 = or i64 %t.539.pre-phi, 48
  %t.2665 = icmp ult i64 %t.2664, %out_n0
  %t.2674 = or i64 %t.539.pre-phi, 55
  %t.2675 = icmp ult i64 %t.2674, %out_n0
  %t.2682 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 48
  %t.2687 = and i1 %t.2682, %t.560
  %t.2689 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 55
  %t.2694 = and i1 %t.2689, %t.567
  %t.2696 = and i1 %t.2665, %t.546
  %t.2697 = and i1 %t.2675, %t.2696
  %t.2698 = and i1 %t.556, %t.2697
  %t.2699 = and i1 %t.2698, %t.2687
  %t.2700 = and i1 %t.2694, %t.2699
  br i1 %t.2700, label %choose.taken.2702, label %choose.missed.2703

choose.taken.2702:                                ; preds = %choose.end.2527
  %t.2715 = mul i64 %out_n1, %t.2664
  %t.2716 = add i64 %out_off, %t.545
  %t.2718 = add i64 %t.2716, %t.2715
  %t.2719 = shl i64 %t.2718, 2
  %t.2720 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2719
  %t.2721 = bitcast i8 addrspace(1)* %t.2720 to float addrspace(1)*
  %t.2723 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2724 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.12.slot.0.lcssa, float addrspace(1)* %t.2721, <2 x i64> %t.2723, <2 x i64> %t.2724, <2 x i64> zeroinitializer)
  br label %choose.end.2704

choose.missed.2703:                               ; preds = %choose.end.2527
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2729 = shl nuw nsw i64 %t.515, 5
  %t.2733 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2729
  %t.2734 = bitcast i8 addrspace(3)* %t.2733 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.12.slot.0.lcssa, float addrspace(3)* %t.2734, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2746 = lshr i64 %t.512.pre-phi, 3
  %t.2749 = and i64 %t.2746, 3
  %t.2750 = and i64 %t.512.pre-phi, 7
  %t.2761 = or i64 %t.2749, 48
  %t.2762 = or i64 %t.515, %t.2750
  %t.2765 = icmp slt i64 %t.2761, %acc.box0.high.slot.0.lcssa
  %t.2767 = icmp slt i64 %t.2762, %acc.box1.high.slot.0.lcssa
  %t.2770 = and i1 %t.2765, %t.2767
  %t.2774 = or i64 %t.2761, %t.539.pre-phi
  %t.2775 = icmp ult i64 %t.2774, %out_n0
  %t.2779 = add nuw nsw i64 %t.2762, %t.544.pre-phi
  %t.2780 = icmp ult i64 %t.2779, %out_n1
  %t.2781 = and i1 %t.2775, %t.2770
  %t.2782 = and i1 %t.2780, %t.2781
  br i1 %t.2782, label %guard.taken.2783, label %guard.skip.2784

guard.taken.2783:                                 ; preds = %choose.missed.2703
  %t.2751 = or i64 %t.515, %t.2749
  %t.2752 = shl nuw nsw i64 %t.2751, 5
  %t.2753 = shl nuw nsw i64 %t.2750, 2
  %t.2754 = or i64 %t.2752, %t.2753
  %t.2759 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2754
  %t.2760 = bitcast i8 addrspace(3)* %t.2759 to float addrspace(3)*
  %t.2763 = load float, float addrspace(3)* %t.2760, align 4
  %t.2785 = mul i64 %out_n1, %t.2774
  %t.2786 = add i64 %out_off, %t.2779
  %t.2788 = add i64 %t.2786, %t.2785
  %t.2789 = shl i64 %t.2788, 2
  %t.2790 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2789
  %t.2791 = bitcast i8 addrspace(1)* %t.2790 to float addrspace(1)*
  store float %t.2763, float addrspace(1)* %t.2791, align 4
  br label %guard.skip.2784

guard.skip.2784:                                  ; preds = %guard.taken.2783, %choose.missed.2703
  %t.2805 = or i64 %t.2749, 52
  %t.2809 = icmp slt i64 %t.2805, %acc.box0.high.slot.0.lcssa
  %t.2814 = and i1 %t.2809, %t.2767
  %t.2818 = or i64 %t.2805, %t.539.pre-phi
  %t.2819 = icmp ult i64 %t.2818, %out_n0
  %t.2825 = and i1 %t.2819, %t.2814
  %t.2826 = and i1 %t.2780, %t.2825
  br i1 %t.2826, label %guard.taken.2827, label %choose.end.2704

guard.taken.2827:                                 ; preds = %guard.skip.2784
  %t.2793 = or i64 %t.2749, %t.515
  %t.2795 = shl nuw nsw i64 %t.2793, 5
  %t.2797 = shl nuw nsw i64 %t.2750, 2
  %t.2796 = or i64 %t.2795, %t.2797
  %t.2798 = or i64 %t.2796, 128
  %t.2803 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2798
  %t.2804 = bitcast i8 addrspace(3)* %t.2803 to float addrspace(3)*
  %t.2807 = load float, float addrspace(3)* %t.2804, align 4
  %t.2829 = mul i64 %out_n1, %t.2818
  %t.2830 = add i64 %out_off, %t.2779
  %t.2832 = add i64 %t.2830, %t.2829
  %t.2833 = shl i64 %t.2832, 2
  %t.2834 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2833
  %t.2835 = bitcast i8 addrspace(1)* %t.2834 to float addrspace(1)*
  store float %t.2807, float addrspace(1)* %t.2835, align 4
  br label %choose.end.2704

choose.end.2704:                                  ; preds = %guard.skip.2784, %guard.taken.2827, %choose.taken.2702
  %t.2841 = or i64 %t.539.pre-phi, 56
  %t.2842 = icmp ult i64 %t.2841, %out_n0
  %t.2851 = or i64 %t.539.pre-phi, 63
  %t.2852 = icmp ult i64 %t.2851, %out_n0
  %t.2859 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 56
  %t.2864 = and i1 %t.2859, %t.560
  %t.2866 = icmp sgt i64 %acc.box0.high.slot.0.lcssa, 63
  %t.2871 = and i1 %t.2866, %t.567
  %t.2873 = and i1 %t.2842, %t.546
  %t.2874 = and i1 %t.2852, %t.2873
  %t.2875 = and i1 %t.556, %t.2874
  %t.2876 = and i1 %t.2875, %t.2864
  %t.2877 = and i1 %t.2871, %t.2876
  br i1 %t.2877, label %choose.taken.2879, label %choose.missed.2880

choose.taken.2879:                                ; preds = %choose.end.2704
  %t.2892 = mul i64 %out_n1, %t.2841
  %t.2893 = add i64 %out_off, %t.545
  %t.2895 = add i64 %t.2893, %t.2892
  %t.2896 = shl i64 %t.2895, 2
  %t.2897 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2896
  %t.2898 = bitcast i8 addrspace(1)* %t.2897 to float addrspace(1)*
  %t.2900 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.2901 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.13.slot.0.lcssa, float addrspace(1)* %t.2898, <2 x i64> %t.2900, <2 x i64> %t.2901, <2 x i64> zeroinitializer)
  br label %choose.end.2881

choose.missed.2880:                               ; preds = %choose.end.2704
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2906 = shl nuw nsw i64 %t.515, 5
  %t.2910 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2906
  %t.2911 = bitcast i8 addrspace(3)* %t.2910 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.13.slot.0.lcssa, float addrspace(3)* %t.2911, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.2923 = lshr i64 %t.512.pre-phi, 3
  %t.2926 = and i64 %t.2923, 3
  %t.2927 = and i64 %t.512.pre-phi, 7
  %t.2938 = or i64 %t.2926, 56
  %t.2939 = or i64 %t.515, %t.2927
  %t.2942 = icmp slt i64 %t.2938, %acc.box0.high.slot.0.lcssa
  %t.2944 = icmp slt i64 %t.2939, %acc.box1.high.slot.0.lcssa
  %t.2947 = and i1 %t.2942, %t.2944
  %t.2951 = or i64 %t.2938, %t.539.pre-phi
  %t.2952 = icmp ult i64 %t.2951, %out_n0
  %t.2956 = add nuw nsw i64 %t.2939, %t.544.pre-phi
  %t.2957 = icmp ult i64 %t.2956, %out_n1
  %t.2958 = and i1 %t.2952, %t.2947
  %t.2959 = and i1 %t.2957, %t.2958
  br i1 %t.2959, label %guard.taken.2960, label %guard.skip.2961

guard.taken.2960:                                 ; preds = %choose.missed.2880
  %t.2928 = or i64 %t.515, %t.2926
  %t.2929 = shl nuw nsw i64 %t.2928, 5
  %t.2930 = shl nuw nsw i64 %t.2927, 2
  %t.2931 = or i64 %t.2929, %t.2930
  %t.2936 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2931
  %t.2937 = bitcast i8 addrspace(3)* %t.2936 to float addrspace(3)*
  %t.2940 = load float, float addrspace(3)* %t.2937, align 4
  %t.2962 = mul i64 %out_n1, %t.2951
  %t.2963 = add i64 %out_off, %t.2956
  %t.2965 = add i64 %t.2963, %t.2962
  %t.2966 = shl i64 %t.2965, 2
  %t.2967 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2966
  %t.2968 = bitcast i8 addrspace(1)* %t.2967 to float addrspace(1)*
  store float %t.2940, float addrspace(1)* %t.2968, align 4
  br label %guard.skip.2961

guard.skip.2961:                                  ; preds = %guard.taken.2960, %choose.missed.2880
  %t.2982 = or i64 %t.2926, 60
  %t.2986 = icmp slt i64 %t.2982, %acc.box0.high.slot.0.lcssa
  %t.2991 = and i1 %t.2986, %t.2944
  %t.2995 = or i64 %t.2982, %t.539.pre-phi
  %t.2996 = icmp ult i64 %t.2995, %out_n0
  %t.3002 = and i1 %t.2996, %t.2991
  %t.3003 = and i1 %t.2957, %t.3002
  br i1 %t.3003, label %guard.taken.3004, label %choose.end.2881

guard.taken.3004:                                 ; preds = %guard.skip.2961
  %t.2970 = or i64 %t.2926, %t.515
  %t.2972 = shl nuw nsw i64 %t.2970, 5
  %t.2974 = shl nuw nsw i64 %t.2927, 2
  %t.2973 = or i64 %t.2972, %t.2974
  %t.2975 = or i64 %t.2973, 128
  %t.2980 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.2975
  %t.2981 = bitcast i8 addrspace(3)* %t.2980 to float addrspace(3)*
  %t.2984 = load float, float addrspace(3)* %t.2981, align 4
  %t.3006 = mul i64 %out_n1, %t.2995
  %t.3007 = add i64 %out_off, %t.2956
  %t.3009 = add i64 %t.3007, %t.3006
  %t.3010 = shl i64 %t.3009, 2
  %t.3011 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3010
  %t.3012 = bitcast i8 addrspace(1)* %t.3011 to float addrspace(1)*
  store float %t.2984, float addrspace(1)* %t.3012, align 4
  br label %choose.end.2881

choose.end.2881:                                  ; preds = %guard.skip.2961, %guard.taken.3004, %choose.taken.2879
  %t.3041 = and i1 %t.2682, %t.914
  %t.3048 = and i1 %t.2689, %t.921
  %t.3050 = and i1 %t.2665, %t.900
  %t.3051 = and i1 %t.2675, %t.3050
  %t.3052 = and i1 %t.910, %t.3051
  %t.3053 = and i1 %t.3052, %t.3041
  %t.3054 = and i1 %t.3048, %t.3053
  br i1 %t.3054, label %choose.taken.3056, label %choose.missed.3057

choose.taken.3056:                                ; preds = %choose.end.2881
  %t.3069 = mul i64 %out_n1, %t.2664
  %t.3070 = add i64 %out_off, %t.899
  %t.3072 = add i64 %t.3070, %t.3069
  %t.3073 = shl i64 %t.3072, 2
  %t.3074 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3073
  %t.3075 = bitcast i8 addrspace(1)* %t.3074 to float addrspace(1)*
  %t.3077 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3078 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.14.slot.0.lcssa, float addrspace(1)* %t.3075, <2 x i64> %t.3077, <2 x i64> %t.3078, <2 x i64> zeroinitializer)
  br label %choose.end.3058

choose.missed.3057:                               ; preds = %choose.end.2881
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3083 = shl nuw nsw i64 %t.515, 5
  %t.3087 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.3083
  %t.3088 = bitcast i8 addrspace(3)* %t.3087 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.14.slot.0.lcssa, float addrspace(3)* %t.3088, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3100 = lshr i64 %t.512.pre-phi, 3
  %t.3103 = and i64 %t.3100, 3
  %t.3104 = and i64 %t.512.pre-phi, 7
  %t.3115 = or i64 %t.3103, 48
  %t.3116 = or i64 %t.534, %t.3104
  %t.3119 = icmp slt i64 %t.3115, %acc.box0.high.slot.0.lcssa
  %t.3121 = icmp slt i64 %t.3116, %acc.box1.high.slot.0.lcssa
  %t.3124 = and i1 %t.3119, %t.3121
  %t.3128 = or i64 %t.3115, %t.539.pre-phi
  %t.3129 = icmp ult i64 %t.3128, %out_n0
  %t.3133 = add nuw nsw i64 %t.3116, %t.544.pre-phi
  %t.3134 = icmp ult i64 %t.3133, %out_n1
  %t.3135 = and i1 %t.3129, %t.3124
  %t.3136 = and i1 %t.3134, %t.3135
  br i1 %t.3136, label %guard.taken.3137, label %guard.skip.3138

guard.taken.3137:                                 ; preds = %choose.missed.3057
  %t.3105 = or i64 %t.515, %t.3103
  %t.3106 = shl nuw nsw i64 %t.3105, 5
  %t.3107 = shl nuw nsw i64 %t.3104, 2
  %t.3108 = or i64 %t.3106, %t.3107
  %t.3113 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.3108
  %t.3114 = bitcast i8 addrspace(3)* %t.3113 to float addrspace(3)*
  %t.3117 = load float, float addrspace(3)* %t.3114, align 4
  %t.3139 = mul i64 %out_n1, %t.3128
  %t.3140 = add i64 %out_off, %t.3133
  %t.3142 = add i64 %t.3140, %t.3139
  %t.3143 = shl i64 %t.3142, 2
  %t.3144 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3143
  %t.3145 = bitcast i8 addrspace(1)* %t.3144 to float addrspace(1)*
  store float %t.3117, float addrspace(1)* %t.3145, align 4
  br label %guard.skip.3138

guard.skip.3138:                                  ; preds = %guard.taken.3137, %choose.missed.3057
  %t.3159 = or i64 %t.3103, 52
  %t.3163 = icmp slt i64 %t.3159, %acc.box0.high.slot.0.lcssa
  %t.3168 = and i1 %t.3163, %t.3121
  %t.3172 = or i64 %t.3159, %t.539.pre-phi
  %t.3173 = icmp ult i64 %t.3172, %out_n0
  %t.3179 = and i1 %t.3173, %t.3168
  %t.3180 = and i1 %t.3134, %t.3179
  br i1 %t.3180, label %guard.taken.3181, label %choose.end.3058

guard.taken.3181:                                 ; preds = %guard.skip.3138
  %t.3147 = or i64 %t.3103, %t.515
  %t.3149 = shl nuw nsw i64 %t.3147, 5
  %t.3151 = shl nuw nsw i64 %t.3104, 2
  %t.3150 = or i64 %t.3149, %t.3151
  %t.3152 = or i64 %t.3150, 128
  %t.3157 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.3152
  %t.3158 = bitcast i8 addrspace(3)* %t.3157 to float addrspace(3)*
  %t.3161 = load float, float addrspace(3)* %t.3158, align 4
  %t.3183 = mul i64 %out_n1, %t.3172
  %t.3184 = add i64 %out_off, %t.3133
  %t.3186 = add i64 %t.3184, %t.3183
  %t.3187 = shl i64 %t.3186, 2
  %t.3188 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3187
  %t.3189 = bitcast i8 addrspace(1)* %t.3188 to float addrspace(1)*
  store float %t.3161, float addrspace(1)* %t.3189, align 4
  br label %choose.end.3058

choose.end.3058:                                  ; preds = %guard.skip.3138, %guard.taken.3181, %choose.taken.3056
  %t.3218 = and i1 %t.2859, %t.914
  %t.3225 = and i1 %t.2866, %t.921
  %t.3227 = and i1 %t.2842, %t.900
  %t.3228 = and i1 %t.2852, %t.3227
  %t.3229 = and i1 %t.910, %t.3228
  %t.3230 = and i1 %t.3229, %t.3218
  %t.3231 = and i1 %t.3225, %t.3230
  br i1 %t.3231, label %choose.taken.3233, label %choose.missed.3234

choose.taken.3233:                                ; preds = %choose.end.3058
  %t.3246 = mul i64 %out_n1, %t.2841
  %t.3247 = add i64 %out_off, %t.899
  %t.3249 = add i64 %t.3247, %t.3246
  %t.3250 = shl i64 %t.3249, 2
  %t.3251 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3250
  %t.3252 = bitcast i8 addrspace(1)* %t.3251 to float addrspace(1)*
  %t.3254 = insertelement <2 x i64> <i64 poison, i64 8>, i64 %out_n1, i64 0
  %t.3255 = insertelement <2 x i64> <i64 1, i64 poison>, i64 %out_n1, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %acc.simd.15.slot.0.lcssa, float addrspace(1)* %t.3252, <2 x i64> %t.3254, <2 x i64> %t.3255, <2 x i64> zeroinitializer)
  br label %choose.end.3235

choose.missed.3234:                               ; preds = %choose.end.3058
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3260 = shl nuw nsw i64 %t.515, 5
  %t.3264 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.3260
  %t.3265 = bitcast i8 addrspace(3)* %t.3264 to float addrspace(3)*
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %acc.simd.15.slot.0.lcssa, float addrspace(3)* %t.3265, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  tail call void @air.simdgroup.barrier(i32 3, i32 5, i32 3)
  %t.3277 = lshr i64 %t.512.pre-phi, 3
  %t.3280 = and i64 %t.3277, 3
  %t.3281 = and i64 %t.512.pre-phi, 7
  %t.3292 = or i64 %t.3280, 56
  %t.3293 = or i64 %t.534, %t.3281
  %t.3296 = icmp slt i64 %t.3292, %acc.box0.high.slot.0.lcssa
  %t.3298 = icmp slt i64 %t.3293, %acc.box1.high.slot.0.lcssa
  %t.3301 = and i1 %t.3296, %t.3298
  %t.3305 = or i64 %t.3292, %t.539.pre-phi
  %t.3306 = icmp ult i64 %t.3305, %out_n0
  %t.3310 = add nuw nsw i64 %t.3293, %t.544.pre-phi
  %t.3311 = icmp ult i64 %t.3310, %out_n1
  %t.3312 = and i1 %t.3306, %t.3301
  %t.3313 = and i1 %t.3311, %t.3312
  br i1 %t.3313, label %guard.taken.3314, label %guard.skip.3315

guard.taken.3314:                                 ; preds = %choose.missed.3234
  %t.3282 = or i64 %t.515, %t.3280
  %t.3283 = shl nuw nsw i64 %t.3282, 5
  %t.3284 = shl nuw nsw i64 %t.3281, 2
  %t.3285 = or i64 %t.3283, %t.3284
  %t.3290 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.3285
  %t.3291 = bitcast i8 addrspace(3)* %t.3290 to float addrspace(3)*
  %t.3294 = load float, float addrspace(3)* %t.3291, align 4
  %t.3316 = mul i64 %out_n1, %t.3305
  %t.3317 = add i64 %out_off, %t.3310
  %t.3319 = add i64 %t.3317, %t.3316
  %t.3320 = shl i64 %t.3319, 2
  %t.3321 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3320
  %t.3322 = bitcast i8 addrspace(1)* %t.3321 to float addrspace(1)*
  store float %t.3294, float addrspace(1)* %t.3322, align 4
  br label %guard.skip.3315

guard.skip.3315:                                  ; preds = %guard.taken.3314, %choose.missed.3234
  %t.3336 = or i64 %t.3280, 60
  %t.3340 = icmp slt i64 %t.3336, %acc.box0.high.slot.0.lcssa
  %t.3345 = and i1 %t.3340, %t.3298
  %t.3349 = or i64 %t.3336, %t.539.pre-phi
  %t.3350 = icmp ult i64 %t.3349, %out_n0
  %t.3356 = and i1 %t.3350, %t.3345
  %t.3357 = and i1 %t.3311, %t.3356
  br i1 %t.3357, label %guard.taken.3358, label %choose.end.3235

guard.taken.3358:                                 ; preds = %guard.skip.3315
  %t.3324 = or i64 %t.3280, %t.515
  %t.3326 = shl nuw nsw i64 %t.3324, 5
  %t.3328 = shl nuw nsw i64 %t.3281, 2
  %t.3327 = or i64 %t.3326, %t.3328
  %t.3329 = or i64 %t.3327, 128
  %t.3334 = getelementptr [1024 x i8], [1024 x i8] addrspace(3)* @krn.scratch.501, i64 0, i64 %t.3329
  %t.3335 = bitcast i8 addrspace(3)* %t.3334 to float addrspace(3)*
  %t.3338 = load float, float addrspace(3)* %t.3335, align 4
  %t.3360 = mul i64 %out_n1, %t.3349
  %t.3361 = add i64 %out_off, %t.3310
  %t.3363 = add i64 %t.3361, %t.3360
  %t.3364 = shl i64 %t.3363, 2
  %t.3365 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3364
  %t.3366 = bitcast i8 addrspace(1)* %t.3365 to float addrspace(1)*
  store float %t.3338, float addrspace(1)* %t.3366, align 4
  br label %choose.end.3235

choose.end.3235:                                  ; preds = %guard.skip.3315, %guard.taken.3358, %choose.taken.3233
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
