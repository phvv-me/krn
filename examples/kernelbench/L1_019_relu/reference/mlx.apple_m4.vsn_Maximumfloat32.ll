; MLX 0.32.4.dist (MIT license), function vsn_Maximumfloat32 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "vsn_Maximumfloat32"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"

@llvm.global_ctors = appending global [0 x { i32, void ()*, i8* }] zeroinitializer

; Function Attrs: mustprogress nounwind
define weak_odr void @vsn_Maximumfloat32(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, float addrspace(1)* noundef "air-buffer-no-alias" %2, i32 addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4) local_unnamed_addr #0 {
  %6 = shl i32 %4, 1
  %7 = add i32 %6, 2
  %8 = load i32, i32 addrspace(2)* %3, align 4, !tbaa !23, !alias.scope !27, !noalias !30
  %9 = icmp ugt i32 %7, %8
  br i1 %9, label %12, label %10

10:                                               ; preds = %5
  %11 = load float, float addrspace(1)* %1, align 4, !tbaa !34, !alias.scope !36, !noalias !37
  br label %26

12:                                               ; preds = %5
  %13 = icmp ugt i32 %8, %6
  br i1 %13, label %14, label %40

14:                                               ; preds = %12
  %15 = load float, float addrspace(1)* %1, align 4, !tbaa !34, !alias.scope !36, !noalias !37
  %16 = zext i32 %6 to i64
  %17 = getelementptr inbounds float, float addrspace(1)* %0, i64 %16
  %18 = load float, float addrspace(1)* %17, align 4, !tbaa !34, !alias.scope !38, !noalias !39
  %19 = bitcast float %18 to i32
  %20 = and i32 %19, 2147483647
  %21 = icmp ugt i32 %20, 2139095040
  %22 = fcmp ogt float %18, %15
  %23 = or i1 %22, %21
  %24 = select i1 %23, float %18, float %15
  %25 = getelementptr inbounds float, float addrspace(1)* %2, i64 %16
  store float %24, float addrspace(1)* %25, align 4, !tbaa !34, !alias.scope !40, !noalias !41
  br label %40

26:                                               ; preds = %26, %10
  %27 = phi i1 [ true, %10 ], [ false, %26 ]
  %28 = phi i32 [ 0, %10 ], [ 1, %26 ]
  %29 = or i32 %28, %6
  %30 = zext i32 %29 to i64
  %31 = getelementptr inbounds float, float addrspace(1)* %0, i64 %30
  %32 = load float, float addrspace(1)* %31, align 4, !tbaa !34, !alias.scope !38, !noalias !39
  %33 = bitcast float %32 to i32
  %34 = and i32 %33, 2147483647
  %35 = icmp ugt i32 %34, 2139095040
  %36 = fcmp ogt float %32, %11
  %37 = or i1 %36, %35
  %38 = select i1 %37, float %32, float %11
  %39 = getelementptr inbounds float, float addrspace(1)* %2, i64 %30
  store float %38, float addrspace(1)* %39, align 4, !tbaa !34, !alias.scope !40, !noalias !41
  br i1 %27, label %26, label %40, !llvm.loop !42

40:                                               ; preds = %26, %14, %12
  ret void
}

attributes #0 = { mustprogress nounwind "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!llvm.ident = !{!9}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!air.kernel = !{!15}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!10 = !{i32 2, i32 6, i32 0}
!11 = !{!"Metal", i32 3, i32 1, i32 0}
!12 = !{!"air.compile.denorms_disable"}
!13 = !{!"air.compile.fast_math_disable"}
!14 = !{!"air.compile.framebuffer_fetch_enable"}
!15 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32)* @vsn_Maximumfloat32, !16, !17}
!16 = !{}
!17 = !{!18, !19, !20, !21, !22}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!19 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!20 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!21 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"size"}
!22 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"index"}
!23 = !{!24, !24, i64 0}
!24 = !{!"int", !25, i64 0}
!25 = !{!"omnipotent char", !26, i64 0}
!26 = !{!"Simple C++ TBAA"}
!27 = !{!28}
!28 = distinct !{!28, !29, !"air-alias-scope-arg(3)"}
!29 = distinct !{!29, !"air-alias-scopes(vsn_Maximumfloat32)"}
!30 = !{!31, !32, !33}
!31 = distinct !{!31, !29, !"air-alias-scope-arg(0)"}
!32 = distinct !{!32, !29, !"air-alias-scope-arg(1)"}
!33 = distinct !{!33, !29, !"air-alias-scope-arg(2)"}
!34 = !{!35, !35, i64 0}
!35 = !{!"float", !25, i64 0}
!36 = !{!32}
!37 = !{!31, !33, !28}
!38 = !{!31}
!39 = !{!32, !33, !28}
!40 = !{!33}
!41 = !{!31, !32, !28}
!42 = distinct !{!42, !43}
!43 = !{!"llvm.loop.mustprogress"}

