; krn 0.0.1, kernel matmul_epilogue, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.stage.36 = internal unnamed_addr addrspace(3) global [512 x i8] undef, align 16
@krn.stage.179 = internal unnamed_addr addrspace(3) global [512 x i8] undef, align 16

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

; Function Attrs: mustprogress nocallback nofree nosync nounwind readnone speculatable willreturn
declare float @llvm.fma.f32(float, float, float) #0

define void @matmul_epilogue(i8 addrspace(1)* nocapture readonly %a, i8 addrspace(1)* nocapture readonly %b, i8 addrspace(1)* nocapture readonly %bias, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroup_position_in_grid) local_unnamed_addr {
krn.entry:
  %a_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %a_n1.slot to i64 addrspace(2)*
  %a_n1 = load i64, i64 addrspace(2)* %0, align 8
  %a_s1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 24
  %1 = bitcast i8 addrspace(2)* %a_s1.slot to i64 addrspace(2)*
  %a_s1 = load i64, i64 addrspace(2)* %1, align 8
  %b_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %2 = bitcast i8 addrspace(2)* %b_n0.slot to i64 addrspace(2)*
  %b_n0 = load i64, i64 addrspace(2)* %2, align 8
  %b_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %3 = bitcast i8 addrspace(2)* %b_n1.slot to i64 addrspace(2)*
  %b_n1 = load i64, i64 addrspace(2)* %3, align 8
  %out_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 104
  %4 = bitcast i8 addrspace(2)* %out_n0.slot to i64 addrspace(2)*
  %out_n0 = load i64, i64 addrspace(2)* %4, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 112
  %5 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %5, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 136
  %6 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %6, align 8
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
  %t.3441 = icmp sgt i64 %a_n1, 0
  br i1 %t.3441, label %for.body.31.lr.ph, label %krn.entry.count.head.494.preheader_crit_edge

krn.entry.count.head.494.preheader_crit_edge:     ; preds = %krn.entry
  %.pre = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %.pre56 = zext i32 %.pre to i64
  %.pre57 = shl nuw nsw i64 %.pre56, 4
  %.pre58 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %.pre59 = zext i32 %.pre58 to i64
  %.pre60 = shl nuw nsw i64 %.pre59, 4
  br label %count.head.494.preheader

for.body.31.lr.ph:                                ; preds = %krn.entry
  %b_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %7 = bitcast i8 addrspace(2)* %b_off.slot to i64 addrspace(2)*
  %b_off = load i64, i64 addrspace(2)* %7, align 8
  %a_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %8 = bitcast i8 addrspace(2)* %a_off.slot to i64 addrspace(2)*
  %a_off = load i64, i64 addrspace(2)* %8, align 8
  %a_s0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %9 = bitcast i8 addrspace(2)* %a_s0.slot to i64 addrspace(2)*
  %a_s0 = load i64, i64 addrspace(2)* %9, align 8
  %a_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_n0 = load i64, i64 addrspace(2)* %a_n0.base, align 8
  %t.37 = icmp eq i64 %a_s1, 1
  %t.38 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.39 = zext i32 %t.38 to i64
  %t.40 = shl nuw nsw i64 %t.39, 4
  %t.44 = sub i64 %a_n0, %t.40
  %10 = tail call i64 @llvm.smin.i64(i64 %t.44, i64 16)
  %t.55 = icmp sgt i64 %t.44, 15
  %t.140 = icmp ult i32 %t.10, 128
  %t.141 = select i1 %t.140, i64 %t.11, i64 127
  %t.142 = and i64 %t.141, 7
  %t.14334 = lshr i64 %t.141, 3
  %t.147 = add nuw nsw i64 %t.14334, %t.40
  %t.148 = icmp ult i64 %t.147, %a_n0
  %t.156 = mul i64 %a_s0, %t.147
  %t.157 = add i64 %a_off, %t.156
  %t.168 = shl nuw nsw i64 %t.14334, 5
  %t.169 = shl nuw nsw i64 %t.142, 2
  %t.170 = or i64 %t.168, %t.169
  %t.175 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.170
  %t.176 = bitcast i8 addrspace(3)* %t.175 to float addrspace(3)*
  %t.85 = icmp ult i32 %t.10, 16
  %t.93 = add nuw nsw i64 %t.40, %t.11
  %t.98 = mul i64 %a_s0, %t.93
  %t.99 = add i64 %a_off, %t.98
  %t.109 = shl nuw nsw i64 %t.11, 5
  %t.113 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.109
  %t.114 = bitcast i8 addrspace(3)* %t.113 to <8 x float> addrspace(3)*
  %t.188 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.189 = zext i32 %t.188 to i64
  %t.190 = shl nuw nsw i64 %t.189, 4
  %t.194 = sub i64 %b_n1, %t.190
  %11 = tail call i64 @llvm.smin.i64(i64 %t.194, i64 16)
  %t.200 = icmp sgt i64 %t.194, 15
  %t.285 = and i64 %t.141, 15
  %t.28632 = lshr i64 %t.141, 4
  %t.293 = or i64 %t.285, %t.190
  %t.294 = icmp ult i64 %t.293, %b_n1
  %t.311 = shl nuw nsw i64 %t.28632, 6
  %t.312 = shl nuw nsw i64 %t.285, 2
  %t.313 = or i64 %t.311, %t.312
  %t.318 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.313
  %t.319 = bitcast i8 addrspace(3)* %t.318 to float addrspace(3)*
  %t.23133 = lshr i64 %t.11, 1
  %t.249 = shl nuw nsw i64 %t.23133, 6
  %t.230 = shl nuw nsw i64 %t.11, 3
  %t.232 = and i64 %t.230, 8
  %t.250 = shl nuw nsw i64 %t.232, 2
  %t.251 = or i64 %t.250, %t.249
  %t.256 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.251
  %t.257 = bitcast i8 addrspace(3)* %t.256 to <8 x float> addrspace(3)*
  %t.377.1 = add nuw nsw i64 %t.11, 128
  %t.378.1 = icmp ult i32 %t.10, 128
  %t.379.1 = select i1 %t.378.1, i64 %t.377.1, i64 255
  %t.38131.1 = lshr i64 %t.379.1, 4
  %t.402.1 = shl nuw nsw i64 %t.38131.1, 5
  %t.409.149 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.402.1
  %t.410.150 = bitcast i8 addrspace(3)* %t.409.149 to float addrspace(3)*
  %t.300 = add i64 %b_off, %t.293
  %t.242 = or i64 %t.232, %t.190
  %t.239 = add i64 %t.242, %b_off
  %t.378 = icmp ult i32 %t.10, 256
  %t.379 = select i1 %t.378, i64 %t.11, i64 255
  %t.380 = and i64 %t.379, 15
  %t.38131 = lshr i64 %t.379, 4
  %t.402 = shl nuw nsw i64 %t.38131, 5
  %t.413 = shl nuw nsw i64 %t.380, 2
  %t.409 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.402
  %t.410 = bitcast i8 addrspace(3)* %t.409 to float addrspace(3)*
  %t.419 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.413
  %t.420 = bitcast i8 addrspace(3)* %t.419 to float addrspace(3)*
  %t.404.1 = or i64 %t.402, 4
  %t.409.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.1
  %t.410.1 = bitcast i8 addrspace(3)* %t.409.1 to float addrspace(3)*
  %t.414.1 = or i64 %t.413, 64
  %t.419.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.1
  %t.420.1 = bitcast i8 addrspace(3)* %t.419.1 to float addrspace(3)*
  %t.404.2 = or i64 %t.402, 8
  %t.409.2 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.2
  %t.410.2 = bitcast i8 addrspace(3)* %t.409.2 to float addrspace(3)*
  %t.414.2 = or i64 %t.413, 128
  %t.419.2 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.2
  %t.420.2 = bitcast i8 addrspace(3)* %t.419.2 to float addrspace(3)*
  %t.404.3 = or i64 %t.402, 12
  %t.409.3 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.3
  %t.410.3 = bitcast i8 addrspace(3)* %t.409.3 to float addrspace(3)*
  %t.414.3 = or i64 %t.413, 192
  %t.419.3 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.3
  %t.420.3 = bitcast i8 addrspace(3)* %t.419.3 to float addrspace(3)*
  %t.404.4 = or i64 %t.402, 16
  %t.409.4 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.4
  %t.410.4 = bitcast i8 addrspace(3)* %t.409.4 to float addrspace(3)*
  %t.414.4 = or i64 %t.413, 256
  %t.419.4 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.4
  %t.420.4 = bitcast i8 addrspace(3)* %t.419.4 to float addrspace(3)*
  %t.404.5 = or i64 %t.402, 20
  %t.409.5 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.5
  %t.410.5 = bitcast i8 addrspace(3)* %t.409.5 to float addrspace(3)*
  %t.414.5 = or i64 %t.413, 320
  %t.419.5 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.5
  %t.420.5 = bitcast i8 addrspace(3)* %t.419.5 to float addrspace(3)*
  %t.404.6 = or i64 %t.402, 24
  %t.409.6 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.6
  %t.410.6 = bitcast i8 addrspace(3)* %t.409.6 to float addrspace(3)*
  %t.414.6 = or i64 %t.413, 384
  %t.419.6 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.6
  %t.420.6 = bitcast i8 addrspace(3)* %t.419.6 to float addrspace(3)*
  %t.404.7 = or i64 %t.402, 28
  %t.409.7 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.7
  %t.410.7 = bitcast i8 addrspace(3)* %t.409.7 to float addrspace(3)*
  %t.414.7 = or i64 %t.413, 448
  %t.419.7 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.7
  %t.420.7 = bitcast i8 addrspace(3)* %t.419.7 to float addrspace(3)*
  %t.380.1 = and i64 %t.379.1, 15
  %t.413.1 = shl nuw nsw i64 %t.380.1, 2
  %t.419.152 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.413.1
  %t.420.153 = bitcast i8 addrspace(3)* %t.419.152 to float addrspace(3)*
  %t.404.1.1 = or i64 %t.402.1, 4
  %t.409.1.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.1.1
  %t.410.1.1 = bitcast i8 addrspace(3)* %t.409.1.1 to float addrspace(3)*
  %t.414.1.1 = or i64 %t.413.1, 64
  %t.419.1.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.1.1
  %t.420.1.1 = bitcast i8 addrspace(3)* %t.419.1.1 to float addrspace(3)*
  %t.404.2.1 = or i64 %t.402.1, 8
  %t.409.2.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.2.1
  %t.410.2.1 = bitcast i8 addrspace(3)* %t.409.2.1 to float addrspace(3)*
  %t.414.2.1 = or i64 %t.413.1, 128
  %t.419.2.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.2.1
  %t.420.2.1 = bitcast i8 addrspace(3)* %t.419.2.1 to float addrspace(3)*
  %t.404.3.1 = or i64 %t.402.1, 12
  %t.409.3.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.3.1
  %t.410.3.1 = bitcast i8 addrspace(3)* %t.409.3.1 to float addrspace(3)*
  %t.414.3.1 = or i64 %t.413.1, 192
  %t.419.3.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.3.1
  %t.420.3.1 = bitcast i8 addrspace(3)* %t.419.3.1 to float addrspace(3)*
  %t.404.4.1 = or i64 %t.402.1, 16
  %t.409.4.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.4.1
  %t.410.4.1 = bitcast i8 addrspace(3)* %t.409.4.1 to float addrspace(3)*
  %t.414.4.1 = or i64 %t.413.1, 256
  %t.419.4.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.4.1
  %t.420.4.1 = bitcast i8 addrspace(3)* %t.419.4.1 to float addrspace(3)*
  %t.404.5.1 = or i64 %t.402.1, 20
  %t.409.5.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.5.1
  %t.410.5.1 = bitcast i8 addrspace(3)* %t.409.5.1 to float addrspace(3)*
  %t.414.5.1 = or i64 %t.413.1, 320
  %t.419.5.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.5.1
  %t.420.5.1 = bitcast i8 addrspace(3)* %t.419.5.1 to float addrspace(3)*
  %t.404.6.1 = or i64 %t.402.1, 24
  %t.409.6.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.6.1
  %t.410.6.1 = bitcast i8 addrspace(3)* %t.409.6.1 to float addrspace(3)*
  %t.414.6.1 = or i64 %t.413.1, 384
  %t.419.6.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.6.1
  %t.420.6.1 = bitcast i8 addrspace(3)* %t.419.6.1 to float addrspace(3)*
  %t.404.7.1 = or i64 %t.402.1, 28
  %t.409.7.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.36, i64 0, i64 %t.404.7.1
  %t.410.7.1 = bitcast i8 addrspace(3)* %t.409.7.1 to float addrspace(3)*
  %t.414.7.1 = or i64 %t.413.1, 448
  %t.419.7.1 = getelementptr [512 x i8], [512 x i8] addrspace(3)* @krn.stage.179, i64 0, i64 %t.414.7.1
  %t.420.7.1 = bitcast i8 addrspace(3)* %t.419.7.1 to float addrspace(3)*
  br label %for.body.31

count.head.494.preheader:                         ; preds = %choose.end.207, %krn.entry.count.head.494.preheader_crit_edge
  %t.517.pre-phi = phi i64 [ %.pre60, %krn.entry.count.head.494.preheader_crit_edge ], [ %t.190, %choose.end.207 ]
  %t.512.pre-phi = phi i64 [ %.pre57, %krn.entry.count.head.494.preheader_crit_edge ], [ %t.40, %choose.end.207 ]
  %acc.slot28.sroa.4.0 = phi float [ 0.000000e+00, %krn.entry.count.head.494.preheader_crit_edge ], [ %t.423.7.1, %choose.end.207 ]
  %acc.slot28.sroa.0.0 = phi float [ 0.000000e+00, %krn.entry.count.head.494.preheader_crit_edge ], [ %t.423.7, %choose.end.207 ]
  %acc.valid.slot29.sroa.4.0 = phi i1 [ true, %krn.entry.count.head.494.preheader_crit_edge ], [ %t.427.1, %choose.end.207 ]
  %acc.valid.slot29.sroa.0.0 = phi i1 [ true, %krn.entry.count.head.494.preheader_crit_edge ], [ %t.427, %choose.end.207 ]
  %t.502 = icmp ult i32 %t.10, 256
  %t.503 = select i1 %t.502, i64 %t.11, i64 255
  %t.504 = and i64 %t.503, 15
  %t.50530 = lshr i64 %t.503, 4
  %t.513 = add nuw nsw i64 %t.50530, %t.512.pre-phi
  %t.514 = icmp ult i64 %t.513, %out_n0
  %t.518 = or i64 %t.504, %t.517.pre-phi
  %t.519 = icmp ult i64 %t.518, %out_n1
  %t.520 = and i1 %t.502, %acc.valid.slot29.sroa.0.0
  %t.521 = and i1 %t.514, %t.520
  %t.522 = and i1 %t.519, %t.521
  br i1 %t.522, label %guard.taken.523, label %guard.skip.524

for.body.31:                                      ; preds = %for.body.31.lr.ph, %choose.end.207
  %acc.slot28.sroa.4.1 = phi float [ 0.000000e+00, %for.body.31.lr.ph ], [ %t.423.7.1, %choose.end.207 ]
  %acc.slot28.sroa.0.1 = phi float [ 0.000000e+00, %for.body.31.lr.ph ], [ %t.423.7, %choose.end.207 ]
  %acc.valid.slot29.sroa.4.1 = phi i1 [ true, %for.body.31.lr.ph ], [ %t.427.1, %choose.end.207 ]
  %acc.valid.slot29.sroa.0.1 = phi i1 [ true, %for.body.31.lr.ph ], [ %t.427, %choose.end.207 ]
  %krn.count.29.slot.044 = phi i64 [ 0, %for.body.31.lr.ph ], [ %t.481, %choose.end.207 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.48 = icmp slt i64 %krn.count.29.slot.044, 0
  %t.49 = sub i64 0, %krn.count.29.slot.044
  %t.50 = select i1 %t.48, i64 %t.49, i64 0
  %t.51 = sub i64 %a_n1, %krn.count.29.slot.044
  %12 = tail call i64 @llvm.smin.i64(i64 %t.51, i64 8)
  %t.56 = icmp eq i64 %t.50, 0
  %t.57 = icmp sgt i64 %t.51, 7
  %t.59 = and i1 %t.55, %t.56
  %t.60 = and i1 %t.57, %t.59
  %t.61 = and i1 %t.37, %t.60
  br i1 %t.61, label %count.body.78, label %count.body.133

count.body.78:                                    ; preds = %for.body.31
  br i1 %t.85, label %guard.taken.115, label %choose.end.64

guard.taken.115:                                  ; preds = %count.body.78
  %t.101 = add i64 %t.99, %krn.count.29.slot.044
  %t.102 = shl i64 %t.101, 2
  %t.103 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.102
  %t.105 = bitcast i8 addrspace(1)* %t.103 to <8 x float> addrspace(1)*
  %t.117 = load <8 x float>, <8 x float> addrspace(1)* %t.105, align 4
  store <8 x float> %t.117, <8 x float> addrspace(3)* %t.114, align 16
  br label %choose.end.64

count.body.133:                                   ; preds = %for.body.31
  %t.150 = or i64 %krn.count.29.slot.044, %t.142
  %t.151 = icmp ult i64 %t.150, %a_n1
  %t.152 = and i1 %t.148, %t.151
  br i1 %t.152, label %tile.load.153, label %tile.end.155

tile.load.153:                                    ; preds = %count.body.133
  %t.158 = mul i64 %t.150, %a_s1
  %t.159 = add i64 %t.157, %t.158
  %t.160 = shl i64 %t.159, 2
  %t.161 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.160
  %t.162 = bitcast i8 addrspace(1)* %t.161 to float addrspace(1)*
  %t.163 = load float, float addrspace(1)* %t.162, align 4
  br label %tile.end.155

tile.end.155:                                     ; preds = %count.body.133, %tile.load.153
  %t.165 = phi float [ 0.000000e+00, %count.body.133 ], [ %t.163, %tile.load.153 ]
  br i1 %t.140, label %stage.store.166, label %choose.end.64

stage.store.166:                                  ; preds = %tile.end.155
  store float %t.165, float addrspace(3)* %t.176, align 4
  br label %choose.end.64

choose.end.64:                                    ; preds = %stage.store.166, %tile.end.155, %guard.taken.115, %count.body.78
  %t.185 = sub i64 %b_n0, %krn.count.29.slot.044
  %13 = tail call i64 @llvm.smin.i64(i64 %t.185, i64 8)
  %t.198 = icmp sgt i64 %t.185, 7
  %t.201 = and i1 %t.198, %t.56
  %t.203 = and i1 %t.200, %t.201
  br i1 %t.203, label %count.body.221, label %count.body.276

count.body.221:                                   ; preds = %choose.end.64
  br i1 %t.85, label %guard.taken.258, label %choose.end.207

guard.taken.258:                                  ; preds = %count.body.221
  %t.234 = add i64 %krn.count.29.slot.044, %t.23133
  %t.241 = mul i64 %t.234, %b_n1
  %t.244 = add i64 %t.239, %t.241
  %t.245 = shl i64 %t.244, 2
  %t.246 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.245
  %t.248 = bitcast i8 addrspace(1)* %t.246 to <8 x float> addrspace(1)*
  %t.260 = load <8 x float>, <8 x float> addrspace(1)* %t.248, align 4
  store <8 x float> %t.260, <8 x float> addrspace(3)* %t.257, align 16
  br label %choose.end.207

count.body.276:                                   ; preds = %choose.end.64
  %t.288 = add i64 %krn.count.29.slot.044, %t.28632
  %t.289 = icmp ult i64 %t.288, %b_n0
  %t.295 = and i1 %t.294, %t.289
  br i1 %t.295, label %tile.load.296, label %tile.end.298

tile.load.296:                                    ; preds = %count.body.276
  %t.299 = mul i64 %t.288, %b_n1
  %t.302 = add i64 %t.300, %t.299
  %t.303 = shl i64 %t.302, 2
  %t.304 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.303
  %t.305 = bitcast i8 addrspace(1)* %t.304 to float addrspace(1)*
  %t.306 = load float, float addrspace(1)* %t.305, align 4
  br label %tile.end.298

tile.end.298:                                     ; preds = %count.body.276, %tile.load.296
  %t.308 = phi float [ 0.000000e+00, %count.body.276 ], [ %t.306, %tile.load.296 ]
  br i1 %t.140, label %stage.store.309, label %choose.end.207

stage.store.309:                                  ; preds = %tile.end.298
  store float %t.308, float addrspace(3)* %t.319, align 4
  br label %choose.end.207

choose.end.207:                                   ; preds = %stage.store.309, %tile.end.298, %guard.taken.258, %count.body.221
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.354 = icmp slt i64 %t.50, %12
  %t.355 = select i1 %t.354, i64 %10, i64 0
  %t.356 = icmp slt i64 %t.50, %13
  %t.357 = select i1 %t.356, i64 %11, i64 0
  %t.383 = icmp slt i64 %t.38131, %t.355
  %t.385 = icmp slt i64 %t.380, %t.357
  %t.388 = and i1 %t.383, %t.385
  %t.411 = load float, float addrspace(3)* %t.410, align 16
  %t.421 = load float, float addrspace(3)* %t.420, align 4
  %t.423 = tail call float @llvm.fma.f32(float %t.411, float %t.421, float %acc.slot28.sroa.0.1)
  %t.411.1 = load float, float addrspace(3)* %t.410.1, align 4
  %t.421.1 = load float, float addrspace(3)* %t.420.1, align 4
  %t.423.1 = tail call float @llvm.fma.f32(float %t.411.1, float %t.421.1, float %t.423)
  %t.411.2 = load float, float addrspace(3)* %t.410.2, align 8
  %t.421.2 = load float, float addrspace(3)* %t.420.2, align 4
  %t.423.2 = tail call float @llvm.fma.f32(float %t.411.2, float %t.421.2, float %t.423.1)
  %t.411.3 = load float, float addrspace(3)* %t.410.3, align 4
  %t.421.3 = load float, float addrspace(3)* %t.420.3, align 4
  %t.423.3 = tail call float @llvm.fma.f32(float %t.411.3, float %t.421.3, float %t.423.2)
  %t.411.4 = load float, float addrspace(3)* %t.410.4, align 16
  %t.421.4 = load float, float addrspace(3)* %t.420.4, align 4
  %t.423.4 = tail call float @llvm.fma.f32(float %t.411.4, float %t.421.4, float %t.423.3)
  %t.411.5 = load float, float addrspace(3)* %t.410.5, align 4
  %t.421.5 = load float, float addrspace(3)* %t.420.5, align 4
  %t.423.5 = tail call float @llvm.fma.f32(float %t.411.5, float %t.421.5, float %t.423.4)
  %t.411.6 = load float, float addrspace(3)* %t.410.6, align 8
  %t.421.6 = load float, float addrspace(3)* %t.420.6, align 4
  %t.423.6 = tail call float @llvm.fma.f32(float %t.411.6, float %t.421.6, float %t.423.5)
  %t.411.7 = load float, float addrspace(3)* %t.410.7, align 4
  %t.421.7 = load float, float addrspace(3)* %t.420.7, align 4
  %t.423.7 = tail call float @llvm.fma.f32(float %t.411.7, float %t.421.7, float %t.423.6)
  %t.389 = and i1 %t.378, %t.388
  %t.427 = and i1 %acc.valid.slot29.sroa.0.1, %t.389
  %t.383.1 = icmp slt i64 %t.38131.1, %t.355
  %t.385.1 = icmp slt i64 %t.380.1, %t.357
  %t.388.1 = and i1 %t.383.1, %t.385.1
  %t.411.151 = load float, float addrspace(3)* %t.410.150, align 16
  %t.421.154 = load float, float addrspace(3)* %t.420.153, align 4
  %t.423.155 = tail call float @llvm.fma.f32(float %t.411.151, float %t.421.154, float %acc.slot28.sroa.4.1)
  %t.411.1.1 = load float, float addrspace(3)* %t.410.1.1, align 4
  %t.421.1.1 = load float, float addrspace(3)* %t.420.1.1, align 4
  %t.423.1.1 = tail call float @llvm.fma.f32(float %t.411.1.1, float %t.421.1.1, float %t.423.155)
  %t.411.2.1 = load float, float addrspace(3)* %t.410.2.1, align 8
  %t.421.2.1 = load float, float addrspace(3)* %t.420.2.1, align 4
  %t.423.2.1 = tail call float @llvm.fma.f32(float %t.411.2.1, float %t.421.2.1, float %t.423.1.1)
  %t.411.3.1 = load float, float addrspace(3)* %t.410.3.1, align 4
  %t.421.3.1 = load float, float addrspace(3)* %t.420.3.1, align 4
  %t.423.3.1 = tail call float @llvm.fma.f32(float %t.411.3.1, float %t.421.3.1, float %t.423.2.1)
  %t.411.4.1 = load float, float addrspace(3)* %t.410.4.1, align 16
  %t.421.4.1 = load float, float addrspace(3)* %t.420.4.1, align 4
  %t.423.4.1 = tail call float @llvm.fma.f32(float %t.411.4.1, float %t.421.4.1, float %t.423.3.1)
  %t.411.5.1 = load float, float addrspace(3)* %t.410.5.1, align 4
  %t.421.5.1 = load float, float addrspace(3)* %t.420.5.1, align 4
  %t.423.5.1 = tail call float @llvm.fma.f32(float %t.411.5.1, float %t.421.5.1, float %t.423.4.1)
  %t.411.6.1 = load float, float addrspace(3)* %t.410.6.1, align 8
  %t.421.6.1 = load float, float addrspace(3)* %t.420.6.1, align 4
  %t.423.6.1 = tail call float @llvm.fma.f32(float %t.411.6.1, float %t.421.6.1, float %t.423.5.1)
  %t.411.7.1 = load float, float addrspace(3)* %t.410.7.1, align 4
  %t.421.7.1 = load float, float addrspace(3)* %t.420.7.1, align 4
  %t.423.7.1 = tail call float @llvm.fma.f32(float %t.411.7.1, float %t.421.7.1, float %t.423.6.1)
  %t.389.1 = and i1 %t.378.1, %t.388.1
  %t.427.1 = and i1 %acc.valid.slot29.sroa.4.1, %t.389.1
  %t.481 = add i64 %krn.count.29.slot.044, 8
  %t.34 = icmp sgt i64 %a_n1, %t.481
  br i1 %t.34, label %for.body.31, label %count.head.494.preheader

guard.taken.523:                                  ; preds = %count.head.494.preheader
  %t.525 = mul i64 %out_n1, %t.513
  %t.526 = add i64 %t.525, %t.518
  %t.528 = add i64 %t.526, %out_off
  %t.529 = shl i64 %t.528, 2
  %t.530 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.529
  %t.531 = bitcast i8 addrspace(1)* %t.530 to float addrspace(1)*
  store float %acc.slot28.sroa.0.0, float addrspace(1)* %t.531, align 4
  br label %guard.skip.524

guard.skip.524:                                   ; preds = %guard.taken.523, %count.head.494.preheader
  %t.501.1 = add nuw nsw i64 %t.11, 128
  %t.502.1 = icmp ult i32 %t.10, 128
  %t.503.1 = select i1 %t.502.1, i64 %t.501.1, i64 255
  %t.504.1 = and i64 %t.503.1, 15
  %t.50530.1 = lshr i64 %t.503.1, 4
  %t.513.1 = add nuw nsw i64 %t.50530.1, %t.512.pre-phi
  %t.514.1 = icmp ult i64 %t.513.1, %out_n0
  %t.518.1 = or i64 %t.504.1, %t.517.pre-phi
  %t.519.1 = icmp ult i64 %t.518.1, %out_n1
  %t.520.1 = and i1 %t.502.1, %acc.valid.slot29.sroa.4.0
  %t.521.1 = and i1 %t.514.1, %t.520.1
  %t.522.1 = and i1 %t.519.1, %t.521.1
  br i1 %t.522.1, label %guard.taken.523.1, label %guard.skip.524.1

guard.taken.523.1:                                ; preds = %guard.skip.524
  %t.525.1 = mul i64 %out_n1, %t.513.1
  %t.526.1 = add i64 %t.525.1, %t.518.1
  %t.528.1 = add i64 %t.526.1, %out_off
  %t.529.1 = shl i64 %t.528.1, 2
  %t.530.1 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.529.1
  %t.531.1 = bitcast i8 addrspace(1)* %t.530.1 to float addrspace(1)*
  store float %acc.slot28.sroa.4.0, float addrspace(1)* %t.531.1, align 4
  br label %guard.skip.524.1

guard.skip.524.1:                                 ; preds = %guard.taken.523.1, %guard.skip.524
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.smin.i64(i64, i64) #1

attributes #0 = { mustprogress nocallback nofree nosync nounwind readnone speculatable willreturn }
attributes #1 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!11}
!air.language_version = !{!12}
!air.compile_options = !{!13, !14, !15}
!llvm.module.flags = !{!16, !17, !18, !19, !20, !21, !22}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @matmul_epilogue, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_unused"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!7 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 144, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!8 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!9 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!10 = !{i32 7, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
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
