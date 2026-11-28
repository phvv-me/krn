; krn 0.0.1, kernel cumsum_rows-97164da5, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@shared.shared0 = internal unnamed_addr addrspace(3) global [32 x float] undef, align 16
@shared.shared1 = internal unnamed_addr addrspace(3) global [32 x float] undef, align 16

declare i32 @air.simd_shuffle_up.i32(i32, i16) local_unnamed_addr

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

declare i32 @air.simd_shuffle_xor.i32(i32, i16) local_unnamed_addr

define void @cumsum_rows(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(1)* nocapture readnone %krn.err, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) local_unnamed_addr {
krn.entry:
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %t.17121 = icmp sgt i64 %x_n1, 0
  br i1 %t.17121, label %for.body.14.lr.ph, label %done.602

for.body.14.lr.ph:                                ; preds = %krn.entry
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.2 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.4 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0
  %t.3 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2
  %t.5 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1
  %t.8 = mul i32 %t.5, %t.3
  %reass.add = add i32 %t.8, %t.2
  %reass.mul = mul i32 %reass.add, %t.4
  %t.10 = add i32 %reass.mul, %t.1
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %1 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %1, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %2 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %2, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %3 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %3, align 8
  %t.21 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.22 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.23 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.24 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.25 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.28 = mul i32 %t.25, %t.23
  %reass.add124 = add i32 %t.28, %t.22
  %reass.mul125 = mul i32 %reass.add124, %t.24
  %t.30 = add i32 %reass.mul125, %t.21
  %t.33 = trunc i64 %x_n1 to i32
  %t.39 = zext i32 %t.10 to i64
  %t.48 = mul i64 %x_n1, %t.39
  %t.49 = add i64 %x_off, %t.48
  %t.99 = and i32 %t.30, 31
  %t.103.not = icmp eq i32 %t.99, 0
  %t.151 = icmp ugt i32 %t.99, 1
  %t.199 = icmp ugt i32 %t.99, 3
  %t.247 = icmp ugt i32 %t.99, 7
  %t.295 = icmp ugt i32 %t.99, 15
  %t.316 = icmp eq i32 %t.99, 31
  %4 = lshr i32 %t.30, 3
  %5 = and i32 %4, 536870908
  %t.338 = zext i32 %5 to i64
  %t.339 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.338
  %t.340 = bitcast i8 addrspace(3)* %t.339 to float addrspace(3)*
  %t.351111 = lshr i32 %t.30, 5
  %t.352.not = icmp ult i32 %t.30, 32
  %t.381 = zext i32 %t.351111 to i64
  %t.386114 = icmp ugt i32 %t.30, 63
  %t.432 = mul i64 %out_n1, %t.39
  %t.433 = add i64 %t.432, %out_off
  %6 = shl nuw nsw i32 %t.351111, 2
  %t.525 = zext i32 %6 to i64
  %t.526 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared1 to i8 addrspace(3)*), i64 %t.525
  %t.527 = bitcast i8 addrspace(3)* %t.526 to float addrspace(3)*
  %t.560 = mul i32 %t.24, %t.25
  %t.561 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2
  %t.562 = mul i32 %t.560, %t.561
  %t.565112 = lshr i32 %t.562, 5
  %t.569 = zext i32 %t.565112 to i64
  %t.574117 = icmp ugt i32 %t.562, 63
  br label %for.body.14

for.body.14:                                      ; preds = %for.body.14.lr.ph, %for.end.572
  %carry.slot.0123 = phi float [ 0.000000e+00, %for.body.14.lr.ph ], [ %t.598, %for.end.572 ]
  %krn.count.11.slot.0122 = phi i64 [ 0, %for.body.14.lr.ph ], [ %t.600, %for.end.572 ]
  %t.20 = trunc i64 %krn.count.11.slot.0122 to i32
  %t.31 = add i32 %t.30, %t.20
  %t.34 = icmp ult i32 %t.31, %t.33
  br i1 %t.34, label %unfailed.42, label %select.end.37

unfailed.42:                                      ; preds = %for.body.14
  %t.41 = zext i32 %t.31 to i64
  %t.51 = add i64 %t.49, %t.41
  %t.52 = shl i64 %t.51, 2
  %t.53 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.52
  %t.54 = bitcast i8 addrspace(1)* %t.53 to float addrspace(1)*
  %t.55 = load float, float addrspace(1)* %t.54, align 4
  br label %select.end.37

select.end.37:                                    ; preds = %for.body.14, %unfailed.42
  %t.57 = phi float [ %t.55, %unfailed.42 ], [ 0.000000e+00, %for.body.14 ]
  %t.66 = bitcast float %t.57 to i32
  %t.68 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.66, i16 1)
  %t.69 = bitcast i32 %t.68 to float
  %t.111 = fadd float %t.57, %t.69
  %x_4.slot.0 = select i1 %t.103.not, float %t.57, float %t.111
  %t.114 = bitcast float %x_4.slot.0 to i32
  %t.116 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.114, i16 2)
  %t.117 = bitcast i32 %t.116 to float
  %t.159 = fadd float %x_4.slot.0, %t.117
  %x_4.slot.1 = select i1 %t.151, float %t.159, float %x_4.slot.0
  %t.162 = bitcast float %x_4.slot.1 to i32
  %t.164 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.162, i16 4)
  %t.165 = bitcast i32 %t.164 to float
  %t.207 = fadd float %x_4.slot.1, %t.165
  %x_4.slot.2 = select i1 %t.199, float %t.207, float %x_4.slot.1
  %t.210 = bitcast float %x_4.slot.2 to i32
  %t.212 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.210, i16 8)
  %t.213 = bitcast i32 %t.212 to float
  %t.255 = fadd float %x_4.slot.2, %t.213
  %x_4.slot.3 = select i1 %t.247, float %t.255, float %x_4.slot.2
  %t.258 = bitcast float %x_4.slot.3 to i32
  %t.260 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.258, i16 16)
  %t.261 = bitcast i32 %t.260 to float
  %t.303 = fadd float %x_4.slot.3, %t.261
  %x_4.slot.4 = select i1 %t.295, float %t.303, float %x_4.slot.3
  br i1 %t.316, label %unfailed.333, label %if.end.319

unfailed.333:                                     ; preds = %select.end.37
  store float %x_4.slot.4, float addrspace(3)* %t.340, align 4
  br label %if.end.319

if.end.319:                                       ; preds = %select.end.37, %unfailed.333
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.352.not, label %if.end.355, label %joined.358

joined.358:                                       ; preds = %if.end.319
  %t.365 = load float, float addrspace(3)* getelementptr inbounds ([32 x float], [32 x float] addrspace(3)* @shared.shared0, i64 0, i64 0), align 16
  br i1 %t.386114, label %joined.394, label %for.end.384

joined.394:                                       ; preds = %joined.358, %joined.394
  %carry_2.slot.0116 = phi float [ %t.405, %joined.394 ], [ %t.365, %joined.358 ]
  %krn.count.378.slot.0115 = phi i64 [ %t.407, %joined.394 ], [ 1, %joined.358 ]
  %t.399127 = getelementptr [32 x float], [32 x float] addrspace(3)* @shared.shared0, i64 0, i64 %krn.count.378.slot.0115
  %t.401 = load float, float addrspace(3)* %t.399127, align 4
  %t.405 = fadd float %carry_2.slot.0116, %t.401
  %t.407 = add nuw nsw i64 %krn.count.378.slot.0115, 1
  %t.386 = icmp ult i64 %t.407, %t.381
  br i1 %t.386, label %joined.394, label %for.end.384

for.end.384:                                      ; preds = %joined.394, %joined.358
  %carry_2.slot.0.lcssa = phi float [ %t.365, %joined.358 ], [ %t.405, %joined.394 ]
  %t.412 = fadd float %x_4.slot.4, %carry_2.slot.0.lcssa
  br label %if.end.355

if.end.355:                                       ; preds = %if.end.319, %for.end.384
  %x_2.slot.0 = phi float [ %t.412, %for.end.384 ], [ %x_4.slot.4, %if.end.319 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.34, label %unfailed.427, label %if.end.419

unfailed.427:                                     ; preds = %if.end.355
  %t.423 = zext i32 %t.31 to i64
  %t.435 = add i64 %t.433, %t.423
  %t.436 = shl i64 %t.435, 2
  %t.437 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.436
  %t.438 = bitcast i8 addrspace(1)* %t.437 to float addrspace(1)*
  %t.426 = fadd float %carry.slot.0123, %x_2.slot.0
  store float %t.426, float addrspace(1)* %t.438, align 4
  br label %if.end.419

if.end.419:                                       ; preds = %if.end.355, %unfailed.427
  %t.446 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.66, i16 16)
  %t.447 = bitcast i32 %t.446 to float
  %t.450 = fadd float %t.57, %t.447
  %t.454 = bitcast float %t.450 to i32
  %t.456 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.454, i16 8)
  %t.457 = bitcast i32 %t.456 to float
  %t.460 = fadd float %t.450, %t.457
  %t.464 = bitcast float %t.460 to i32
  %t.466 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.464, i16 4)
  %t.467 = bitcast i32 %t.466 to float
  %t.470 = fadd float %t.460, %t.467
  %t.474 = bitcast float %t.470 to i32
  %t.476 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.474, i16 2)
  %t.477 = bitcast i32 %t.476 to float
  %t.480 = fadd float %t.470, %t.477
  %t.484 = bitcast float %t.480 to i32
  %t.486 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.484, i16 1)
  br i1 %t.103.not, label %unfailed.520, label %if.end.506

unfailed.520:                                     ; preds = %if.end.419
  %t.487 = bitcast i32 %t.486 to float
  %t.490 = fadd float %t.480, %t.487
  store float %t.490, float addrspace(3)* %t.527, align 4
  br label %if.end.506

if.end.506:                                       ; preds = %if.end.419, %unfailed.520
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.537 = load float, float addrspace(3)* getelementptr inbounds ([32 x float], [32 x float] addrspace(3)* @shared.shared1, i64 0, i64 0), align 16
  br i1 %t.574117, label %joined.582, label %for.end.572

joined.582:                                       ; preds = %if.end.506, %joined.582
  %krn.count.566.slot.0119 = phi i64 [ %t.595, %joined.582 ], [ 1, %if.end.506 ]
  %x_11.slot.0118 = phi float [ %t.593, %joined.582 ], [ %t.537, %if.end.506 ]
  %t.587126 = getelementptr [32 x float], [32 x float] addrspace(3)* @shared.shared1, i64 0, i64 %krn.count.566.slot.0119
  %t.589 = load float, float addrspace(3)* %t.587126, align 4
  %t.593 = fadd float %x_11.slot.0118, %t.589
  %t.595 = add nuw nsw i64 %krn.count.566.slot.0119, 1
  %t.574 = icmp ult i64 %t.595, %t.569
  br i1 %t.574, label %joined.582, label %for.end.572

for.end.572:                                      ; preds = %joined.582, %if.end.506
  %x_11.slot.0.lcssa = phi float [ %t.537, %if.end.506 ], [ %t.593, %joined.582 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.598 = fadd float %carry.slot.0123, %x_11.slot.0.lcssa
  %t.600 = add i64 %krn.count.11.slot.0122, 256
  %t.17 = icmp slt i64 %t.600, %x_n1
  br i1 %t.17, label %for.body.14, label %done.602

done.602:                                         ; preds = %for.end.572, %krn.entry
  ret void
}

!air.kernel = !{!0}
!air.version = !{!11}
!air.language_version = !{!12}
!air.compile_options = !{!13, !14, !15}
!llvm.module.flags = !{!16, !17, !18, !19, !20, !21, !22}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @cumsum_rows, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_unused"}
!6 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!7 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!8 = !{i32 5, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!9 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!10 = !{i32 7, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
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
