; MLX 0.32.4.dist (MIT license), function contig_scan_inclusive_sum_float32_float32 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "contig_scan_inclusive_sum_float32_float32"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"

@_ZZ15contiguous_scanIff6CumSumIfELi4ELb1ELb0EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmDv3_jSA_SA_SA_jjE14simdgroup_sums = internal unnamed_addr addrspace(3) global [32 x float] undef, align 4
@llvm.global_ctors = appending global [0 x { i32, void ()*, i8* }] zeroinitializer

; Function Attrs: convergent mustprogress nounwind
define weak_odr void @contig_scan_inclusive_sum_float32_float32(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, i64 addrspace(2)* noundef align 8 dereferenceable(8) "air-buffer-no-alias" %2, <3 x i32> noundef %3, <3 x i32> noundef %4, <3 x i32> noundef %5, <3 x i32> noundef %6, i32 noundef %7, i32 noundef %8) local_unnamed_addr #0 {
  %10 = alloca [4 x float], align 4
  %11 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 0
  %12 = extractelement <3 x i32> %3, i64 1
  %13 = zext i32 %12 to i64
  %14 = extractelement <3 x i32> %4, i64 1
  %15 = zext i32 %14 to i64
  %16 = extractelement <3 x i32> %3, i64 2
  %17 = zext i32 %16 to i64
  %18 = mul nuw i64 %15, %17
  %19 = add nuw i64 %18, %13
  %20 = load i64, i64 addrspace(2)* %2, align 8, !tbaa !27, !alias.scope !31, !noalias !34
  %21 = mul i64 %20, %19
  %22 = getelementptr inbounds float, float addrspace(1)* %0, i64 %21
  %23 = getelementptr inbounds float, float addrspace(1)* %1, i64 %21
  %24 = extractelement <3 x i32> %6, i64 0
  %25 = bitcast [4 x float]* %10 to i8*
  call void @llvm.lifetime.start.p0i8(i64 16, i8* nonnull %25) #3
  %26 = shl i32 %24, 2
  %27 = zext i32 %26 to i64
  %28 = add nsw i64 %27, -1
  %29 = add i64 %28, %20
  %30 = udiv i64 %29, %27
  %31 = icmp ult i64 %29, %27
  br i1 %31, label %46, label %32

32:                                               ; preds = %9
  %33 = lshr i32 %24, 5
  %34 = extractelement <3 x i32> %5, i64 0
  %35 = trunc i64 %20 to i32
  %36 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 3
  %37 = icmp eq i32 %7, 31
  %38 = zext i32 %8 to i64
  %39 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ15contiguous_scanIff6CumSumIfELi4ELb1ELb0EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmDv3_jSA_SA_SA_jjE14simdgroup_sums, i64 0, i64 %38
  %40 = icmp eq i32 %8, 0
  %41 = zext i32 %7 to i64
  %42 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ15contiguous_scanIff6CumSumIfELi4ELb1ELb0EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmDv3_jSA_SA_SA_jjE14simdgroup_sums, i64 0, i64 %41
  %43 = add nsw i32 %33, -1
  %44 = icmp eq i32 %43, %8
  %45 = and i1 %37, %44
  br label %47

46:                                               ; preds = %137, %9
  call void @llvm.lifetime.end.p0i8(i64 16, i8* nonnull %25) #3
  ret void

47:                                               ; preds = %137, %32
  %48 = phi float [ 0.000000e+00, %32 ], [ %138, %137 ]
  %49 = phi i32 [ 0, %32 ], [ %139, %137 ]
  %50 = mul i32 %49, %24
  %51 = add i32 %50, %34
  %52 = shl i32 %51, 2
  %53 = add i32 %52, 4
  %54 = zext i32 %53 to i64
  %55 = icmp ugt i64 %20, %54
  %56 = zext i32 %52 to i64
  %57 = getelementptr inbounds float, float addrspace(1)* %22, i64 %56
  br i1 %55, label %58, label %66

58:                                               ; preds = %58, %47
  %59 = phi i32 [ %64, %58 ], [ 0, %47 ]
  %60 = zext i32 %59 to i64
  %61 = getelementptr inbounds float, float addrspace(1)* %57, i64 %60
  %62 = load float, float addrspace(1)* %61, align 4, !tbaa !37, !alias.scope !39, !noalias !40
  %63 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 %60
  store float %62, float* %63, align 4, !tbaa !37
  %64 = add nuw nsw i32 %59, 1
  %65 = icmp eq i32 %64, 4
  br i1 %65, label %79, label %58, !llvm.loop !41

66:                                               ; preds = %74, %47
  %67 = phi i32 [ %77, %74 ], [ 0, %47 ]
  %68 = add nsw i32 %67, %52
  %69 = icmp slt i32 %68, %35
  %70 = zext i32 %67 to i64
  br i1 %69, label %71, label %74

71:                                               ; preds = %66
  %72 = getelementptr inbounds float, float addrspace(1)* %57, i64 %70
  %73 = load float, float addrspace(1)* %72, align 4, !tbaa !37, !alias.scope !39, !noalias !40
  br label %74

74:                                               ; preds = %71, %66
  %75 = phi float [ %73, %71 ], [ 0.000000e+00, %66 ]
  %76 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 %70
  store float %75, float* %76, align 4, !tbaa !37
  %77 = add nuw nsw i32 %67, 1
  %78 = icmp eq i32 %77, 4
  br i1 %78, label %79, label %66, !llvm.loop !43

79:                                               ; preds = %74, %58
  %80 = load float, float* %11, align 4
  br label %84

81:                                               ; preds = %84
  %82 = load float, float* %36, align 4, !tbaa !37
  %83 = tail call float @air.simd_prefix_exclusive_sum.f32(float %82) #4
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  br i1 %37, label %93, label %95

84:                                               ; preds = %84, %79
  %85 = phi float [ %80, %79 ], [ %90, %84 ]
  %86 = phi i32 [ 1, %79 ], [ %91, %84 ]
  %87 = zext i32 %86 to i64
  %88 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 %87
  %89 = load float, float* %88, align 4, !tbaa !37
  %90 = fadd float %89, %85
  store float %90, float* %88, align 4, !tbaa !37
  %91 = add nuw nsw i32 %86, 1
  %92 = icmp eq i32 %91, 4
  br i1 %92, label %81, label %84, !llvm.loop !44

93:                                               ; preds = %81
  %94 = fadd float %82, %83
  store float %94, float addrspace(3)* %39, align 4, !tbaa !37
  br label %95

95:                                               ; preds = %93, %81
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  br i1 %40, label %96, label %99

96:                                               ; preds = %95
  %97 = load float, float addrspace(3)* %42, align 4, !tbaa !37
  %98 = tail call float @air.simd_prefix_exclusive_sum.f32(float %97) #4
  store float %98, float addrspace(3)* %42, align 4, !tbaa !37
  br label %99

99:                                               ; preds = %96, %95
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %100 = load float, float addrspace(3)* %39, align 4, !tbaa !37
  br label %104

101:                                              ; preds = %104
  %102 = zext i32 %52 to i64
  %103 = getelementptr inbounds float, float addrspace(1)* %23, i64 %102
  br i1 %55, label %114, label %122

104:                                              ; preds = %104, %99
  %105 = phi i32 [ 0, %99 ], [ %112, %104 ]
  %106 = zext i32 %105 to i64
  %107 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 %106
  %108 = load float, float* %107, align 4, !tbaa !37
  %109 = fadd float %48, %108
  %110 = fadd float %100, %109
  %111 = fadd float %83, %110
  store float %111, float* %107, align 4, !tbaa !37
  %112 = add nuw nsw i32 %105, 1
  %113 = icmp eq i32 %112, 4
  br i1 %113, label %101, label %104, !llvm.loop !45

114:                                              ; preds = %114, %101
  %115 = phi i32 [ %120, %114 ], [ 0, %101 ]
  %116 = zext i32 %115 to i64
  %117 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 %116
  %118 = load float, float* %117, align 4, !tbaa !37
  %119 = getelementptr inbounds float, float addrspace(1)* %103, i64 %116
  store float %118, float addrspace(1)* %119, align 4, !tbaa !37, !alias.scope !46, !noalias !47
  %120 = add nuw nsw i32 %115, 1
  %121 = icmp eq i32 %120, 4
  br i1 %121, label %134, label %114, !llvm.loop !48

122:                                              ; preds = %131, %101
  %123 = phi i32 [ %132, %131 ], [ 0, %101 ]
  %124 = add nsw i32 %123, %52
  %125 = icmp slt i32 %124, %35
  br i1 %125, label %126, label %131

126:                                              ; preds = %122
  %127 = zext i32 %123 to i64
  %128 = getelementptr inbounds [4 x float], [4 x float]* %10, i64 0, i64 %127
  %129 = getelementptr inbounds float, float addrspace(1)* %103, i64 %127
  %130 = load float, float* %128, align 4, !tbaa !37
  store float %130, float addrspace(1)* %129, align 4, !tbaa !37, !alias.scope !46, !noalias !47
  br label %131

131:                                              ; preds = %126, %122
  %132 = add nuw nsw i32 %123, 1
  %133 = icmp eq i32 %132, 4
  br i1 %133, label %134, label %122, !llvm.loop !49

134:                                              ; preds = %131, %114
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  br i1 %45, label %135, label %137

135:                                              ; preds = %134
  %136 = load float, float* %36, align 4, !tbaa !37
  store float %136, float addrspace(3)* getelementptr inbounds ([32 x float], [32 x float] addrspace(3)* @_ZZ15contiguous_scanIff6CumSumIfELi4ELb1ELb0EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmDv3_jSA_SA_SA_jjE14simdgroup_sums, i64 0, i64 0), align 4, !tbaa !37
  br label %137

137:                                              ; preds = %135, %134
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %138 = load float, float addrspace(3)* getelementptr inbounds ([32 x float], [32 x float] addrspace(3)* @_ZZ15contiguous_scanIff6CumSumIfELi4ELb1ELb0EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmDv3_jSA_SA_SA_jjE14simdgroup_sums, i64 0, i64 0), align 4, !tbaa !37
  %139 = add i32 %49, 1
  %140 = zext i32 %139 to i64
  %141 = icmp ugt i64 %30, %140
  br i1 %141, label %47, label %46, !llvm.loop !50
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #1

; Function Attrs: convergent mustprogress nounwind willreturn
declare float @air.simd_prefix_exclusive_sum.f32(float) local_unnamed_addr #1

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.end.p0i8(i64 immarg, i8* nocapture) #2

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.start.p0i8(i64 immarg, i8* nocapture) #2

attributes #0 = { convergent mustprogress nounwind "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { convergent mustprogress nounwind willreturn }
attributes #2 = { argmemonly nocallback nofree nosync nounwind willreturn }
attributes #3 = { nounwind }
attributes #4 = { convergent nounwind willreturn }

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
!15 = !{void (float addrspace(1)*, float addrspace(1)*, i64 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>, i32, i32)* @contig_scan_inclusive_sum_float32_float32, !16, !17}
!16 = !{}
!17 = !{!18, !19, !20, !21, !22, !23, !24, !25, !26}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!19 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!20 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"axis_size"}
!21 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"gid"}
!22 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"gsize"}
!23 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"lid"}
!24 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"lsize"}
!25 = !{i32 7, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_lane_id"}
!26 = !{i32 8, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_group_id"}
!27 = !{!28, !28, i64 0}
!28 = !{!"long", !29, i64 0}
!29 = !{!"omnipotent char", !30, i64 0}
!30 = !{!"Simple C++ TBAA"}
!31 = !{!32}
!32 = distinct !{!32, !33, !"air-alias-scope-arg(2)"}
!33 = distinct !{!33, !"air-alias-scopes(contig_scan_inclusive_sum_float32_float32)"}
!34 = !{!35, !36}
!35 = distinct !{!35, !33, !"air-alias-scope-arg(0)"}
!36 = distinct !{!36, !33, !"air-alias-scope-arg(1)"}
!37 = !{!38, !38, i64 0}
!38 = !{!"float", !29, i64 0}
!39 = !{!35}
!40 = !{!36, !32}
!41 = distinct !{!41, !42}
!42 = !{!"llvm.loop.mustprogress"}
!43 = distinct !{!43, !42}
!44 = distinct !{!44, !42}
!45 = distinct !{!45, !42}
!46 = !{!36}
!47 = !{!35, !32}
!48 = distinct !{!48, !42}
!49 = distinct !{!49, !42}
!50 = distinct !{!50, !42}

