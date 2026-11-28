; krn 0.0.1, kernel block_scan, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@shared.shared0 = internal unnamed_addr addrspace(3) global [32 x float] undef, align 16

declare i32 @air.simd_shuffle_up.i32(i32, i16) local_unnamed_addr

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

define void @block_scan(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(1)* noalias nocapture writeonly %totals, i8 addrspace(1)* nocapture readnone %krn.err, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %0 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %0, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %1 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %1, align 8
  %totals_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %2 = bitcast i8 addrspace(2)* %totals_off.slot to i64 addrspace(2)*
  %totals_off = load i64, i64 addrspace(2)* %2, align 8
  %identity.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %3 = bitcast i8 addrspace(2)* %identity.slot to float addrspace(2)*
  %identity = load float, float addrspace(2)* %3, align 4
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.2 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.3 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2
  %t.4 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0
  %t.5 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1
  %t.8 = mul i32 %t.5, %t.3
  %reass.add = add i32 %t.8, %t.2
  %reass.mul = mul i32 %reass.add, %t.4
  %t.10 = add i32 %reass.mul, %t.1
  %t.11 = zext i32 %t.10 to i64
  %t.12 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.13 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.14 = mul i32 %t.12, %t.13
  %t.15 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2
  %t.16 = mul i32 %t.14, %t.15
  %t.17 = zext i32 %t.16 to i64
  %t.18 = mul nuw i64 %t.11, %t.17
  %t.19 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.20 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.21 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.26 = mul i32 %t.21, %t.13
  %reass.add91 = add i32 %t.26, %t.20
  %reass.mul92 = mul i32 %reass.add91, %t.12
  %t.28 = add i32 %reass.mul92, %t.19
  %t.29 = zext i32 %t.28 to i64
  %t.30 = add nuw i64 %t.18, %t.29
  %t.32 = icmp ult i64 %t.30, %x_n0
  %t.44 = select i1 %t.32, i64 %t.30, i64 0
  %t.45.pn.in = add i64 %t.44, %x_off
  %t.45.pn = shl i64 %t.45.pn.in, 2
  %t.63.in.in = getelementptr i8, i8 addrspace(1)* %x, i64 %t.45.pn
  %t.63.in = bitcast i8 addrspace(1)* %t.63.in.in to float addrspace(1)*
  %t.63 = load float, float addrspace(1)* %t.63.in, align 4
  %t.70 = bitcast float %t.63 to i32
  %t.72 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.70, i16 1)
  %t.73 = bitcast i32 %t.72 to float
  %t.103 = and i32 %t.28, 31
  %t.107.not = icmp eq i32 %t.103, 0
  %t.115 = fadd float %t.63, %t.73
  %x_3.slot.0 = select i1 %t.107.not, float %t.63, float %t.115
  %t.118 = bitcast float %x_3.slot.0 to i32
  %t.120 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.118, i16 2)
  %t.121 = bitcast i32 %t.120 to float
  %t.155 = icmp ugt i32 %t.103, 1
  %t.163 = fadd float %x_3.slot.0, %t.121
  %x_3.slot.1 = select i1 %t.155, float %t.163, float %x_3.slot.0
  %t.166 = bitcast float %x_3.slot.1 to i32
  %t.168 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.166, i16 4)
  %t.169 = bitcast i32 %t.168 to float
  %t.203 = icmp ugt i32 %t.103, 3
  %t.211 = fadd float %x_3.slot.1, %t.169
  %x_3.slot.2 = select i1 %t.203, float %t.211, float %x_3.slot.1
  %t.214 = bitcast float %x_3.slot.2 to i32
  %t.216 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.214, i16 8)
  %t.217 = bitcast i32 %t.216 to float
  %t.251 = icmp ugt i32 %t.103, 7
  %t.259 = fadd float %x_3.slot.2, %t.217
  %x_3.slot.3 = select i1 %t.251, float %t.259, float %x_3.slot.2
  %t.262 = bitcast float %x_3.slot.3 to i32
  %t.264 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.262, i16 16)
  %t.265 = bitcast i32 %t.264 to float
  %t.299 = icmp ugt i32 %t.103, 15
  %t.307 = fadd float %x_3.slot.3, %t.265
  %x_3.slot.4 = select i1 %t.299, float %t.307, float %x_3.slot.3
  %t.320 = icmp eq i32 %t.103, 31
  br i1 %t.320, label %unfailed.337, label %if.end.323

unfailed.337:                                     ; preds = %krn.entry
  %4 = lshr i32 %t.28, 3
  %5 = and i32 %4, 536870908
  %t.342 = zext i32 %5 to i64
  %t.343 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.342
  %t.344 = bitcast i8 addrspace(3)* %t.343 to float addrspace(3)*
  store float %x_3.slot.4, float addrspace(3)* %t.344, align 4
  br label %if.end.323

if.end.323:                                       ; preds = %krn.entry, %unfailed.337
  %t.347 = bitcast float %x_3.slot.4 to i32
  %t.349 = tail call i32 @air.simd_shuffle_up.i32(i32 %t.347, i16 1)
  %t.350 = bitcast i32 %t.349 to float
  %spec.select = select i1 %t.107.not, float %identity, float %t.350
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.378.not = icmp ult i32 %t.28, 32
  br i1 %t.378.not, label %if.end.381, label %joined.384

joined.384:                                       ; preds = %if.end.323
  %t.37786 = lshr i32 %t.28, 5
  %t.391 = load float, float addrspace(3)* getelementptr inbounds ([32 x float], [32 x float] addrspace(3)* @shared.shared0, i64 0, i64 0), align 16
  %t.407 = zext i32 %t.37786 to i64
  %t.41288 = icmp ugt i32 %t.28, 63
  br i1 %t.41288, label %joined.420, label %for.end.410

joined.420:                                       ; preds = %joined.384, %joined.420
  %carry.slot.090 = phi float [ %t.431, %joined.420 ], [ %t.391, %joined.384 ]
  %krn.count.404.slot.089 = phi i64 [ %t.433, %joined.420 ], [ 1, %joined.384 ]
  %t.42593 = getelementptr [32 x float], [32 x float] addrspace(3)* @shared.shared0, i64 0, i64 %krn.count.404.slot.089
  %t.427 = load float, float addrspace(3)* %t.42593, align 4
  %t.431 = fadd float %carry.slot.090, %t.427
  %t.433 = add nuw nsw i64 %krn.count.404.slot.089, 1
  %t.412 = icmp ult i64 %t.433, %t.407
  br i1 %t.412, label %joined.420, label %for.end.410

for.end.410:                                      ; preds = %joined.420, %joined.384
  %carry.slot.0.lcssa = phi float [ %t.391, %joined.384 ], [ %t.431, %joined.420 ]
  %t.454 = fadd float %carry.slot.0.lcssa, %t.350
  %conditional_2.slot.0 = select i1 %t.107.not, float %carry.slot.0.lcssa, float %t.454
  br label %if.end.381

if.end.381:                                       ; preds = %if.end.323, %for.end.410
  %x_2.slot.1 = phi float [ %conditional_2.slot.0, %for.end.410 ], [ %spec.select, %if.end.323 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.461 = fadd float %t.63, %x_2.slot.1
  br i1 %t.32, label %unfailed.469, label %if.end.466

unfailed.469:                                     ; preds = %if.end.381
  %t.475 = add i64 %out_off, %t.30
  %t.476 = shl i64 %t.475, 2
  %t.477 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.476
  %t.478 = bitcast i8 addrspace(1)* %t.477 to float addrspace(1)*
  store float %t.461, float addrspace(1)* %t.478, align 4
  br label %if.end.466

if.end.466:                                       ; preds = %if.end.381, %unfailed.469
  %t.494 = add i32 %t.16, -1
  %t.495 = icmp eq i32 %t.28, %t.494
  br i1 %t.495, label %unfailed.511, label %done.522

unfailed.511:                                     ; preds = %if.end.466
  %t.517 = add i64 %totals_off, %t.11
  %t.518 = shl i64 %t.517, 2
  %t.519 = getelementptr i8, i8 addrspace(1)* %totals, i64 %t.518
  %t.520 = bitcast i8 addrspace(1)* %t.519 to float addrspace(1)*
  store float %t.461, float addrspace(1)* %t.520, align 4
  br label %done.522

done.522:                                         ; preds = %if.end.466, %unfailed.511
  ret void
}

!air.kernel = !{!0}
!air.version = !{!12}
!air.language_version = !{!13}
!air.compile_options = !{!14, !15, !16}
!llvm.module.flags = !{!17, !18, !19, !20, !21, !22, !23}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @block_scan, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10, !11}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_unused"}
!7 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 96, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!8 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!9 = !{i32 6, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!10 = !{i32 7, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!11 = !{i32 8, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!12 = !{i32 2, i32 9, i32 0}
!13 = !{!"Metal", i32 4, i32 1, i32 0}
!14 = !{!"air.compile.denorms_disable"}
!15 = !{!"air.compile.fast_math_disable"}
!16 = !{!"air.compile.framebuffer_fetch_disable"}
!17 = !{i32 1, !"wchar_size", i32 4}
!18 = !{i32 7, !"air.max_device_buffers", i32 31}
!19 = !{i32 7, !"air.max_constant_buffers", i32 31}
!20 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!21 = !{i32 7, !"air.max_textures", i32 128}
!22 = !{i32 7, !"air.max_read_write_textures", i32 8}
!23 = !{i32 7, !"air.max_samplers", i32 16}
