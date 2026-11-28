; MLX 0.32.4.dist (MIT license), function all_reduce_sumfloat32 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "all_reduce_sumfloat32"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"

@_ZZ10all_reduceIff3SumIfElLi4EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmS9_Dv3_jSA_SA_jjjE11shared_vals = internal unnamed_addr addrspace(3) global [32 x float] undef, align 4
@llvm.global_ctors = appending global [0 x { i32, void ()*, i8* }] zeroinitializer

; Function Attrs: convergent mustprogress nounwind
define weak_odr void @all_reduce_sumfloat32(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, i64 addrspace(2)* noundef align 8 dereferenceable(8) "air-buffer-no-alias" %2, i64 addrspace(2)* noundef align 8 dereferenceable(8) "air-buffer-no-alias" %3, <3 x i32> noundef %4, <3 x i32> noundef %5, <3 x i32> noundef %6, i32 noundef %7, i32 noundef %8, i32 noundef %9) local_unnamed_addr #0 {
  %11 = extractelement <3 x i32> %4, i64 1
  %12 = zext i32 %11 to i64
  %13 = load i64, i64 addrspace(2)* %3, align 8, !tbaa !28, !alias.scope !32, !noalias !35
  %14 = mul nsw i64 %13, %12
  %15 = add i64 %14, %13
  %16 = load i64, i64 addrspace(2)* %2, align 8, !tbaa !28, !alias.scope !39, !noalias !40
  %17 = icmp ugt i64 %15, %16
  %18 = sub i64 %16, %14
  %19 = select i1 %17, i64 %18, i64 %13
  %20 = extractelement <3 x i32> %6, i64 0
  %21 = shl i32 %20, 2
  %22 = zext i32 %21 to i64
  %23 = sdiv i64 %19, %22
  %24 = mul nsw i64 %23, %22
  %25 = sub nsw i64 %19, %24
  %26 = trunc i64 %25 to i32
  %27 = extractelement <3 x i32> %5, i64 0
  %28 = shl i32 %27, 2
  %29 = sub i32 %26, %28
  %30 = zext i32 %28 to i64
  %31 = add nsw i64 %14, %30
  %32 = getelementptr inbounds float, float addrspace(1)* %0, i64 %31
  %33 = icmp sgt i32 %29, 3
  %34 = zext i1 %33 to i64
  %35 = add nsw i64 %23, %34
  %36 = select i1 %33, i32 0, i32 %29
  %37 = icmp sgt i64 %35, 0
  br i1 %37, label %38, label %42

38:                                               ; preds = %46, %10
  %39 = phi i64 [ %48, %46 ], [ 0, %10 ]
  %40 = phi float addrspace(1)* [ %47, %46 ], [ %32, %10 ]
  %41 = phi float [ %56, %46 ], [ 0.000000e+00, %10 ]
  br label %50

42:                                               ; preds = %46, %10
  %43 = phi float [ 0.000000e+00, %10 ], [ %56, %46 ]
  %44 = phi float addrspace(1)* [ %32, %10 ], [ %47, %46 ]
  %45 = icmp sgt i32 %36, 0
  br i1 %45, label %59, label %68

46:                                               ; preds = %50
  %47 = getelementptr inbounds float, float addrspace(1)* %40, i64 %22
  %48 = add nuw nsw i64 %39, 1
  %49 = icmp slt i64 %48, %35
  br i1 %49, label %38, label %42, !llvm.loop !41

50:                                               ; preds = %50, %38
  %51 = phi i32 [ 0, %38 ], [ %57, %50 ]
  %52 = phi float [ %41, %38 ], [ %56, %50 ]
  %53 = zext i32 %51 to i64
  %54 = getelementptr inbounds float, float addrspace(1)* %40, i64 %53
  %55 = load float, float addrspace(1)* %54, align 4, !tbaa !43, !alias.scope !45, !noalias !46
  %56 = fadd float %52, %55
  %57 = add nuw nsw i32 %51, 1
  %58 = icmp eq i32 %57, 4
  br i1 %58, label %46, label %50, !llvm.loop !47

59:                                               ; preds = %59, %42
  %60 = phi i32 [ %66, %59 ], [ 0, %42 ]
  %61 = phi float [ %65, %59 ], [ %43, %42 ]
  %62 = zext i32 %60 to i64
  %63 = getelementptr inbounds float, float addrspace(1)* %44, i64 %62
  %64 = load float, float addrspace(1)* %63, align 4, !tbaa !43, !alias.scope !45, !noalias !46
  %65 = fadd float %61, %64
  %66 = add nuw nsw i32 %60, 1
  %67 = icmp eq i32 %66, %36
  br i1 %67, label %68, label %59, !llvm.loop !48

68:                                               ; preds = %59, %42
  %69 = phi float [ %43, %42 ], [ %65, %59 ]
  %70 = tail call float @air.simd_sum.f32(float %69) #2
  %71 = icmp ugt i32 %7, 1
  br i1 %71, label %72, label %86

72:                                               ; preds = %68
  %73 = icmp eq i32 %8, 0
  br i1 %73, label %74, label %77

74:                                               ; preds = %72
  %75 = zext i32 %9 to i64
  %76 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ10all_reduceIff3SumIfElLi4EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmS9_Dv3_jSA_SA_jjjE11shared_vals, i64 0, i64 %75
  store float %70, float addrspace(3)* %76, align 4, !tbaa !43
  br label %77

77:                                               ; preds = %74, %72
  tail call void @air.wg.barrier(i32 2, i32 1) #2
  %78 = icmp ult i32 %27, %7
  br i1 %78, label %79, label %83

79:                                               ; preds = %77
  %80 = zext i32 %27 to i64
  %81 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ10all_reduceIff3SumIfElLi4EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmS9_Dv3_jSA_SA_jjjE11shared_vals, i64 0, i64 %80
  %82 = load float, float addrspace(3)* %81, align 4, !tbaa !43
  br label %83

83:                                               ; preds = %79, %77
  %84 = phi float [ %82, %79 ], [ 0.000000e+00, %77 ]
  %85 = tail call float @air.simd_sum.f32(float %84) #2
  br label %86

86:                                               ; preds = %83, %68
  %87 = phi float [ %85, %83 ], [ %70, %68 ]
  %88 = icmp eq i32 %27, 0
  br i1 %88, label %89, label %91

89:                                               ; preds = %86
  %90 = getelementptr inbounds float, float addrspace(1)* %1, i64 %12
  store float %87, float addrspace(1)* %90, align 4, !tbaa !43, !alias.scope !49, !noalias !50
  br label %91

91:                                               ; preds = %89, %86
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare float @air.simd_sum.f32(float) local_unnamed_addr #1

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #1

attributes #0 = { convergent mustprogress nounwind "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { convergent mustprogress nounwind willreturn }
attributes #2 = { convergent nounwind willreturn }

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
!15 = !{void (float addrspace(1)*, float addrspace(1)*, i64 addrspace(2)*, i64 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, i32, i32, i32)* @all_reduce_sumfloat32, !16, !17}
!16 = !{}
!17 = !{!18, !19, !20, !21, !22, !23, !24, !25, !26, !27}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!19 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!20 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"in_size"}
!21 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"row_size"}
!22 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"gid"}
!23 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"lid"}
!24 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"lsize"}
!25 = !{i32 7, !"air.simdgroups_per_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_per_group"}
!26 = !{i32 8, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_lane_id"}
!27 = !{i32 9, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_group_id"}
!28 = !{!29, !29, i64 0}
!29 = !{!"long", !30, i64 0}
!30 = !{!"omnipotent char", !31, i64 0}
!31 = !{!"Simple C++ TBAA"}
!32 = !{!33}
!33 = distinct !{!33, !34, !"air-alias-scope-arg(3)"}
!34 = distinct !{!34, !"air-alias-scopes(all_reduce_sumfloat32)"}
!35 = !{!36, !37, !38}
!36 = distinct !{!36, !34, !"air-alias-scope-arg(0)"}
!37 = distinct !{!37, !34, !"air-alias-scope-arg(1)"}
!38 = distinct !{!38, !34, !"air-alias-scope-arg(2)"}
!39 = !{!38}
!40 = !{!36, !37, !33}
!41 = distinct !{!41, !42}
!42 = !{!"llvm.loop.mustprogress"}
!43 = !{!44, !44, i64 0}
!44 = !{!"float", !30, i64 0}
!45 = !{!36}
!46 = !{!37, !38, !33}
!47 = distinct !{!47, !42}
!48 = distinct !{!48, !42}
!49 = !{!37}
!50 = !{!36, !38, !33}

