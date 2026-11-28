; MLX 0.32.4.dist (MIT license), function looped_softmax_float32 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "looped_softmax_float32"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"

@_ZZ14softmax_loopedIffLi4EEvPU9MTLdeviceKT_PU9MTLdeviceS0_RU11MTLconstantKijjjjjE16local_normalizer = internal unnamed_addr addrspace(3) global [32 x float] undef, align 4
@_ZZ14softmax_loopedIffLi4EEvPU9MTLdeviceKT_PU9MTLdeviceS0_RU11MTLconstantKijjjjjE9local_max = internal unnamed_addr addrspace(3) global [32 x float] undef, align 4
@llvm.global_ctors = appending global [0 x { i32, void ()*, i8* }] zeroinitializer

; Function Attrs: convergent mustprogress nounwind
define weak_odr void @looped_softmax_float32(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, i32 addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %2, i32 noundef %3, i32 noundef %4, i32 noundef %5, i32 noundef %6, i32 noundef %7) local_unnamed_addr #0 {
  %9 = alloca [4 x float], align 4
  %10 = zext i32 %3 to i64
  %11 = load i32, i32 addrspace(2)* %2, align 4, !tbaa !26, !alias.scope !30, !noalias !33
  %12 = sext i32 %11 to i64
  %13 = mul nsw i64 %12, %10
  %14 = getelementptr inbounds float, float addrspace(1)* %0, i64 %13
  %15 = shl i32 %5, 2
  %16 = add i32 %15, -1
  %17 = add i32 %16, %11
  %18 = udiv i32 %17, %15
  %19 = icmp sgt i32 %18, 0
  br i1 %19, label %20, label %22

20:                                               ; preds = %8
  %21 = bitcast [4 x float]* %9 to i8*
  br label %31

22:                                               ; preds = %79, %8
  %23 = phi float [ 0xC7EFFFFFE0000000, %8 ], [ %76, %79 ]
  %24 = phi float [ 0.000000e+00, %8 ], [ %90, %79 ]
  %25 = tail call float @air.simd_max.f32(float %23) #4
  %26 = fsub float %23, %25
  %27 = tail call float @air.fast_exp.f32(float %26) #5
  %28 = fmul float %24, %27
  %29 = tail call float @air.simd_sum.f32(float %28) #4
  %30 = icmp eq i32 %6, 0
  br i1 %30, label %93, label %96

31:                                               ; preds = %79, %20
  %32 = phi i32 [ 0, %20 ], [ %80, %79 ]
  %33 = phi float [ 0.000000e+00, %20 ], [ %90, %79 ]
  %34 = phi float [ 0xC7EFFFFFE0000000, %20 ], [ %76, %79 ]
  %35 = mul i32 %32, %5
  %36 = add i32 %35, %4
  %37 = shl i32 %36, 2
  call void @llvm.lifetime.start.p0i8(i64 16, i8* nonnull %21) #6
  %38 = add nsw i32 %37, 4
  %39 = icmp sgt i32 %38, %11
  br i1 %39, label %50, label %40

40:                                               ; preds = %40, %31
  %41 = phi i32 [ %48, %40 ], [ 0, %31 ]
  %42 = add nsw i32 %41, %37
  %43 = sext i32 %42 to i64
  %44 = getelementptr inbounds float, float addrspace(1)* %14, i64 %43
  %45 = load float, float addrspace(1)* %44, align 4, !tbaa !36, !alias.scope !38, !noalias !39
  %46 = zext i32 %41 to i64
  %47 = getelementptr inbounds [4 x float], [4 x float]* %9, i64 0, i64 %46
  store float %45, float* %47, align 4, !tbaa !36
  %48 = add nuw nsw i32 %41, 1
  %49 = icmp eq i32 %48, 4
  br i1 %49, label %64, label %40, !llvm.loop !40

50:                                               ; preds = %58, %31
  %51 = phi i32 [ %62, %58 ], [ 0, %31 ]
  %52 = add nsw i32 %51, %37
  %53 = icmp slt i32 %52, %11
  br i1 %53, label %54, label %58

54:                                               ; preds = %50
  %55 = sext i32 %52 to i64
  %56 = getelementptr inbounds float, float addrspace(1)* %14, i64 %55
  %57 = load float, float addrspace(1)* %56, align 4, !tbaa !36, !alias.scope !38, !noalias !39
  br label %58

58:                                               ; preds = %54, %50
  %59 = phi float [ %57, %54 ], [ 0xFFF0000000000000, %50 ]
  %60 = zext i32 %51 to i64
  %61 = getelementptr inbounds [4 x float], [4 x float]* %9, i64 0, i64 %60
  store float %59, float* %61, align 4, !tbaa !36
  %62 = add nuw nsw i32 %51, 1
  %63 = icmp eq i32 %62, 4
  br i1 %63, label %64, label %50, !llvm.loop !42

64:                                               ; preds = %58, %40
  br label %69

65:                                               ; preds = %69
  %66 = fsub float %34, %76
  %67 = tail call float @air.fast_exp.f32(float %66) #5
  %68 = fmul float %33, %67
  br label %82

69:                                               ; preds = %69, %64
  %70 = phi i32 [ 0, %64 ], [ %77, %69 ]
  %71 = phi float [ %34, %64 ], [ %76, %69 ]
  %72 = zext i32 %70 to i64
  %73 = getelementptr inbounds [4 x float], [4 x float]* %9, i64 0, i64 %72
  %74 = load float, float* %73, align 4, !tbaa !36
  %75 = fcmp olt float %71, %74
  %76 = select i1 %75, float %74, float %71
  %77 = add nuw nsw i32 %70, 1
  %78 = icmp eq i32 %77, 4
  br i1 %78, label %65, label %69, !llvm.loop !43

79:                                               ; preds = %82
  call void @llvm.lifetime.end.p0i8(i64 16, i8* nonnull %21) #6
  %80 = add nuw nsw i32 %32, 1
  %81 = icmp eq i32 %80, %18
  br i1 %81, label %22, label %31, !llvm.loop !44

82:                                               ; preds = %82, %65
  %83 = phi i32 [ 0, %65 ], [ %91, %82 ]
  %84 = phi float [ %68, %65 ], [ %90, %82 ]
  %85 = zext i32 %83 to i64
  %86 = getelementptr inbounds [4 x float], [4 x float]* %9, i64 0, i64 %85
  %87 = load float, float* %86, align 4, !tbaa !36
  %88 = fsub float %87, %76
  %89 = tail call float @air.fast_exp.f32(float %88) #5
  %90 = fadd float %84, %89
  %91 = add nuw nsw i32 %83, 1
  %92 = icmp eq i32 %91, 4
  br i1 %92, label %79, label %82, !llvm.loop !45

93:                                               ; preds = %22
  %94 = zext i32 %7 to i64
  %95 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ14softmax_loopedIffLi4EEvPU9MTLdeviceKT_PU9MTLdeviceS0_RU11MTLconstantKijjjjjE9local_max, i64 0, i64 %94
  store float %25, float addrspace(3)* %95, align 4, !tbaa !36
  br label %96

96:                                               ; preds = %93, %22
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %97 = zext i32 %6 to i64
  %98 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ14softmax_loopedIffLi4EEvPU9MTLdeviceKT_PU9MTLdeviceS0_RU11MTLconstantKijjjjjE9local_max, i64 0, i64 %97
  %99 = load float, float addrspace(3)* %98, align 4, !tbaa !36
  %100 = tail call float @air.simd_max.f32(float %99) #4
  br i1 %30, label %101, label %107

101:                                              ; preds = %96
  %102 = zext i32 %7 to i64
  %103 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ14softmax_loopedIffLi4EEvPU9MTLdeviceKT_PU9MTLdeviceS0_RU11MTLconstantKijjjjjE16local_normalizer, i64 0, i64 %102
  %104 = fsub float %25, %100
  %105 = tail call float @air.fast_exp.f32(float %104) #5
  %106 = fmul float %29, %105
  store float %106, float addrspace(3)* %103, align 4, !tbaa !36
  br label %107

107:                                              ; preds = %101, %96
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %108 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ14softmax_loopedIffLi4EEvPU9MTLdeviceKT_PU9MTLdeviceS0_RU11MTLconstantKijjjjjE16local_normalizer, i64 0, i64 %97
  %109 = load float, float addrspace(3)* %108, align 4, !tbaa !36
  %110 = tail call float @air.simd_sum.f32(float %109) #4
  %111 = fdiv float 1.000000e+00, %110
  %112 = getelementptr inbounds float, float addrspace(1)* %1, i64 %13
  br i1 %19, label %114, label %113

113:                                              ; preds = %148, %107
  ret void

114:                                              ; preds = %148, %107
  %115 = phi i32 [ %149, %148 ], [ 0, %107 ]
  %116 = mul i32 %115, %5
  %117 = add i32 %116, %4
  %118 = shl i32 %117, 2
  %119 = add nsw i32 %118, 4
  %120 = icmp sgt i32 %119, %11
  br i1 %120, label %133, label %121

121:                                              ; preds = %121, %114
  %122 = phi i32 [ %131, %121 ], [ 0, %114 ]
  %123 = add nsw i32 %122, %118
  %124 = sext i32 %123 to i64
  %125 = getelementptr inbounds float, float addrspace(1)* %14, i64 %124
  %126 = load float, float addrspace(1)* %125, align 4, !tbaa !36, !alias.scope !38, !noalias !39
  %127 = fsub float %126, %100
  %128 = tail call float @air.fast_exp.f32(float %127) #5
  %129 = fmul float %111, %128
  %130 = getelementptr inbounds float, float addrspace(1)* %112, i64 %124
  store float %129, float addrspace(1)* %130, align 4, !tbaa !36, !alias.scope !46, !noalias !47
  %131 = add nuw nsw i32 %122, 1
  %132 = icmp eq i32 %131, 4
  br i1 %132, label %148, label %121, !llvm.loop !48

133:                                              ; preds = %145, %114
  %134 = phi i32 [ %146, %145 ], [ 0, %114 ]
  %135 = add nsw i32 %134, %118
  %136 = icmp slt i32 %135, %11
  br i1 %136, label %137, label %145

137:                                              ; preds = %133
  %138 = sext i32 %135 to i64
  %139 = getelementptr inbounds float, float addrspace(1)* %14, i64 %138
  %140 = load float, float addrspace(1)* %139, align 4, !tbaa !36, !alias.scope !38, !noalias !39
  %141 = fsub float %140, %100
  %142 = tail call float @air.fast_exp.f32(float %141) #5
  %143 = fmul float %111, %142
  %144 = getelementptr inbounds float, float addrspace(1)* %112, i64 %138
  store float %143, float addrspace(1)* %144, align 4, !tbaa !36, !alias.scope !46, !noalias !47
  br label %145

145:                                              ; preds = %137, %133
  %146 = add nuw nsw i32 %134, 1
  %147 = icmp eq i32 %146, 4
  br i1 %147, label %148, label %133, !llvm.loop !49

148:                                              ; preds = %145, %121
  %149 = add nuw nsw i32 %115, 1
  %150 = icmp eq i32 %149, %18
  br i1 %150, label %113, label %114, !llvm.loop !50
}

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
declare float @air.fast_exp.f32(float) local_unnamed_addr #1

; Function Attrs: convergent mustprogress nounwind willreturn
declare float @air.simd_sum.f32(float) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
declare float @air.simd_max.f32(float) local_unnamed_addr #2

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.end.p0i8(i64 immarg, i8* nocapture) #3

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.start.p0i8(i64 immarg, i8* nocapture) #3

attributes #0 = { convergent mustprogress nounwind "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { mustprogress nofree nosync nounwind readnone willreturn }
attributes #2 = { convergent mustprogress nounwind willreturn }
attributes #3 = { argmemonly nocallback nofree nosync nounwind willreturn }
attributes #4 = { convergent nounwind willreturn }
attributes #5 = { nounwind readnone willreturn }
attributes #6 = { nounwind }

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
!15 = !{void (float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32, i32, i32, i32, i32)* @looped_softmax_float32, !16, !17}
!16 = !{}
!17 = !{!18, !19, !20, !21, !22, !23, !24, !25}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!19 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!20 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"axis_size"}
!21 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!22 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lid"}
!23 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lsize"}
!24 = !{i32 6, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_lane_id"}
!25 = !{i32 7, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_group_id"}
!26 = !{!27, !27, i64 0}
!27 = !{!"int", !28, i64 0}
!28 = !{!"omnipotent char", !29, i64 0}
!29 = !{!"Simple C++ TBAA"}
!30 = !{!31}
!31 = distinct !{!31, !32, !"air-alias-scope-arg(2)"}
!32 = distinct !{!32, !"air-alias-scopes(looped_softmax_float32)"}
!33 = !{!34, !35}
!34 = distinct !{!34, !32, !"air-alias-scope-arg(0)"}
!35 = distinct !{!35, !32, !"air-alias-scope-arg(1)"}
!36 = !{!37, !37, i64 0}
!37 = !{!"float", !28, i64 0}
!38 = !{!34}
!39 = !{!35, !31}
!40 = distinct !{!40, !41}
!41 = !{!"llvm.loop.mustprogress"}
!42 = distinct !{!42, !41}
!43 = distinct !{!43, !41}
!44 = distinct !{!44, !41}
!45 = distinct !{!45, !41}
!46 = !{!35}
!47 = !{!34, !31}
!48 = distinct !{!48, !41}
!49 = distinct !{!49, !41}
!50 = distinct !{!50, !41}

