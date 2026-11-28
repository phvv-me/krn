; MLX 0.32.4.dist (MIT license), function col_reduce_looped_1_32_32_reduce_sumfloat32 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "col_reduce_looped_1_32_32_reduce_sumfloat32"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"

@_ZZ17col_reduce_loopedIff3SumIfEiLi1ELi32ELi32EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmRU11MTLconstantKlPU11MTLconstantKiPSA_RSC_SD_SE_SF_S9_SB_Dv3_jSG_jjE11shared_vals = internal unnamed_addr addrspace(3) global [1024 x float] undef, align 4
@llvm.global_ctors = appending global [0 x { i32, void ()*, i8* }] zeroinitializer

; Function Attrs: convergent nounwind
define weak_odr void @col_reduce_looped_1_32_32_reduce_sumfloat32(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, i64 addrspace(2)* noundef align 8 dereferenceable(8) "air-buffer-no-alias" %2, i64 addrspace(2)* noundef align 8 dereferenceable(8) "air-buffer-no-alias" %3, i32 addrspace(2)* noundef "air-buffer-no-alias" %4, i64 addrspace(2)* noundef "air-buffer-no-alias" %5, i32 addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %6, i32 addrspace(2)* noundef "air-buffer-no-alias" %7, i64 addrspace(2)* noundef "air-buffer-no-alias" %8, i32 addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %9, i64 addrspace(2)* noundef align 8 dereferenceable(8) "air-buffer-no-alias" %10, i64 addrspace(2)* noundef align 8 dereferenceable(8) "air-buffer-no-alias" %11, <3 x i32> noundef %12, <3 x i32> noundef %13, i32 noundef %14, i32 noundef %15) local_unnamed_addr #0 {
  %17 = alloca [4 x float], align 4
  %18 = alloca [4 x float], align 4
  %19 = bitcast [4 x float]* %17 to i8*
  call void @llvm.lifetime.start.p0i8(i64 16, i8* nonnull %19) #3
  br label %83

20:                                               ; preds = %83
  %21 = shl i32 %15, 5
  %22 = add i32 %21, %14
  %23 = trunc i32 %22 to i16
  %24 = srem i16 %23, 8
  %25 = shl nsw i16 %24, 2
  %26 = sdiv i16 %23, 8
  %27 = sext i16 %26 to i32
  %28 = extractelement <3 x i32> %12, i64 0
  %29 = shl i32 %28, 5
  %30 = load i64, i64 addrspace(2)* %11, align 8, !tbaa !34, !alias.scope !38, !noalias !41
  %31 = trunc i64 %30 to i32
  %32 = add i32 %29, %31
  %33 = sext i16 %25 to i32
  %34 = add i32 %32, %33
  %35 = add nsw i32 %34, 4
  %36 = sext i32 %35 to i64
  %37 = load i64, i64 addrspace(2)* %3, align 8, !tbaa !34, !alias.scope !51, !noalias !52
  %38 = icmp slt i64 %37, %36
  %39 = extractelement <3 x i32> %12, i64 1
  %40 = extractelement <3 x i32> %13, i64 1
  %41 = extractelement <3 x i32> %12, i64 2
  %42 = mul i32 %40, %41
  %43 = add i32 %42, %39
  %44 = load i32, i32 addrspace(2)* %6, align 4, !tbaa !53, !alias.scope !55, !noalias !56
  %45 = icmp sgt i32 %44, 0
  %46 = icmp sgt i32 %43, 0
  %47 = and i1 %46, %45
  br i1 %47, label %48, label %66

48:                                               ; preds = %48, %20
  %49 = phi i32 [ %52, %48 ], [ %44, %20 ]
  %50 = phi i32 [ %61, %48 ], [ 0, %20 ]
  %51 = phi i32 [ %62, %48 ], [ %43, %20 ]
  %52 = add nsw i32 %49, -1
  %53 = zext i32 %52 to i64
  %54 = getelementptr inbounds i32, i32 addrspace(2)* %4, i64 %53
  %55 = load i32, i32 addrspace(2)* %54, align 4, !tbaa !53, !alias.scope !57, !noalias !58
  %56 = srem i32 %51, %55
  %57 = getelementptr inbounds i64, i64 addrspace(2)* %5, i64 %53
  %58 = load i64, i64 addrspace(2)* %57, align 8, !tbaa !34, !alias.scope !59, !noalias !60
  %59 = trunc i64 %58 to i32
  %60 = mul nsw i32 %56, %59
  %61 = add nsw i32 %60, %50
  %62 = sdiv i32 %51, %55
  %63 = icmp ugt i32 %49, 1
  %64 = icmp sgt i32 %62, 0
  %65 = select i1 %63, i1 %64, i1 false
  br i1 %65, label %48, label %66, !llvm.loop !61

66:                                               ; preds = %48, %20
  %67 = phi i32 [ 0, %20 ], [ %61, %48 ]
  %68 = add nsw i32 %67, %34
  %69 = sext i32 %68 to i64
  %70 = getelementptr inbounds float, float addrspace(1)* %0, i64 %69
  %71 = load i64, i64 addrspace(2)* %10, align 8, !tbaa !34, !alias.scope !63, !noalias !64
  %72 = trunc i64 %71 to i32
  %73 = load i64, i64 addrspace(2)* %2, align 8, !tbaa !34, !alias.scope !65, !noalias !66
  %74 = trunc i64 %73 to i32
  %75 = mul nsw i32 %74, %72
  %76 = icmp sgt i32 %75, %27
  br i1 %76, label %77, label %89

77:                                               ; preds = %66
  %78 = load i64, i64 addrspace(2)* %8, align 8, !tbaa !34, !alias.scope !67, !noalias !68
  %79 = trunc i64 %78 to i32
  %80 = mul nsw i32 %79, %27
  %81 = bitcast [4 x float]* %18 to i8*
  %82 = shl nsw i32 %79, 5
  br label %92

83:                                               ; preds = %83, %16
  %84 = phi i32 [ 0, %16 ], [ %87, %83 ]
  %85 = zext i32 %84 to i64
  %86 = getelementptr inbounds [4 x float], [4 x float]* %17, i64 0, i64 %85
  store float 0.000000e+00, float* %86, align 4, !tbaa !69
  %87 = add nuw nsw i32 %84, 1
  %88 = icmp eq i32 %87, 4
  br i1 %88, label %20, label %83, !llvm.loop !71

89:                                               ; preds = %133, %66
  %90 = shl nsw i32 %27, 5
  %91 = add nsw i32 %90, %33
  br label %144

92:                                               ; preds = %133, %77
  %93 = phi i32 [ %27, %77 ], [ %135, %133 ]
  %94 = phi i32 [ %80, %77 ], [ %134, %133 ]
  %95 = sext i32 %94 to i64
  %96 = getelementptr inbounds float, float addrspace(1)* %70, i64 %95
  br i1 %38, label %107, label %97

97:                                               ; preds = %97, %92
  %98 = phi i32 [ %105, %97 ], [ 0, %92 ]
  %99 = zext i32 %98 to i64
  %100 = getelementptr inbounds float, float addrspace(1)* %96, i64 %99
  %101 = load float, float addrspace(1)* %100, align 4, !tbaa !69, !alias.scope !72, !noalias !73
  %102 = getelementptr inbounds [4 x float], [4 x float]* %17, i64 0, i64 %99
  %103 = load float, float* %102, align 4, !tbaa !69
  %104 = fadd float %101, %103
  store float %104, float* %102, align 4, !tbaa !69
  %105 = add nuw nsw i32 %98, 1
  %106 = icmp eq i32 %105, 4
  br i1 %106, label %133, label %97, !llvm.loop !74

107:                                              ; preds = %92
  call void @llvm.lifetime.start.p0i8(i64 16, i8* nonnull %81) #3
  br label %108

108:                                              ; preds = %117, %107
  %109 = phi i32 [ 0, %107 ], [ %120, %117 ]
  %110 = add nsw i32 %109, %34
  %111 = sext i32 %110 to i64
  %112 = icmp sgt i64 %37, %111
  %113 = zext i32 %109 to i64
  br i1 %112, label %114, label %117

114:                                              ; preds = %108
  %115 = getelementptr inbounds float, float addrspace(1)* %96, i64 %113
  %116 = load float, float addrspace(1)* %115, align 4, !tbaa !69, !alias.scope !72, !noalias !73
  br label %117

117:                                              ; preds = %114, %108
  %118 = phi float [ %116, %114 ], [ 0.000000e+00, %108 ]
  %119 = getelementptr inbounds [4 x float], [4 x float]* %18, i64 0, i64 %113
  store float %118, float* %119, align 4, !tbaa !69
  %120 = add nuw nsw i32 %109, 1
  %121 = icmp eq i32 %120, 4
  br i1 %121, label %123, label %108, !llvm.loop !75

122:                                              ; preds = %123
  call void @llvm.lifetime.end.p0i8(i64 16, i8* nonnull %81) #3
  br label %133

123:                                              ; preds = %123, %117
  %124 = phi i32 [ %131, %123 ], [ 0, %117 ]
  %125 = zext i32 %124 to i64
  %126 = getelementptr inbounds [4 x float], [4 x float]* %18, i64 0, i64 %125
  %127 = load float, float* %126, align 4, !tbaa !69
  %128 = getelementptr inbounds [4 x float], [4 x float]* %17, i64 0, i64 %125
  %129 = load float, float* %128, align 4, !tbaa !69
  %130 = fadd float %127, %129
  store float %130, float* %128, align 4, !tbaa !69
  %131 = add nuw nsw i32 %124, 1
  %132 = icmp eq i32 %131, 4
  br i1 %132, label %122, label %123, !llvm.loop !76

133:                                              ; preds = %122, %97
  %134 = add nsw i32 %94, %82
  %135 = add nsw i32 %93, 32
  %136 = icmp slt i32 %135, %75
  br i1 %136, label %92, label %89, !llvm.loop !77

137:                                              ; preds = %144
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %138 = trunc i32 %15 to i16
  %139 = shl i16 %138, 2
  %140 = shl i32 %14, 16
  %141 = ashr exact i32 %140, 11
  %142 = sext i16 %139 to i32
  %143 = add nsw i32 %141, %142
  br label %156

144:                                              ; preds = %144, %89
  %145 = phi i32 [ 0, %89 ], [ %152, %144 ]
  %146 = zext i32 %145 to i64
  %147 = getelementptr inbounds [4 x float], [4 x float]* %17, i64 0, i64 %146
  %148 = load float, float* %147, align 4, !tbaa !69
  %149 = add nuw nsw i32 %91, %145
  %150 = sext i32 %149 to i64
  %151 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ17col_reduce_loopedIff3SumIfEiLi1ELi32ELi32EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmRU11MTLconstantKlPU11MTLconstantKiPSA_RSC_SD_SE_SF_S9_SB_Dv3_jSG_jjE11shared_vals, i64 0, i64 %150
  store float %148, float addrspace(3)* %151, align 4, !tbaa !69
  %152 = add nuw nsw i32 %145, 1
  %153 = icmp eq i32 %152, 4
  br i1 %153, label %137, label %144, !llvm.loop !78

154:                                              ; preds = %156
  %155 = icmp eq i32 %14, 0
  br i1 %155, label %167, label %198

156:                                              ; preds = %156, %137
  %157 = phi i32 [ 0, %137 ], [ %165, %156 ]
  %158 = add nuw nsw i32 %143, %157
  %159 = sext i32 %158 to i64
  %160 = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* @_ZZ17col_reduce_loopedIff3SumIfEiLi1ELi32ELi32EEvPU9MTLdeviceKT_PU9MTLdeviceT0_RU11MTLconstantKmRU11MTLconstantKlPU11MTLconstantKiPSA_RSC_SD_SE_SF_S9_SB_Dv3_jSG_jjE11shared_vals, i64 0, i64 %159
  %161 = load float, float addrspace(3)* %160, align 4, !tbaa !69
  %162 = tail call float @air.simd_sum.f32(float %161) #4
  %163 = zext i32 %157 to i64
  %164 = getelementptr inbounds [4 x float], [4 x float]* %17, i64 0, i64 %163
  store float %162, float* %164, align 4, !tbaa !69
  %165 = add nuw nsw i32 %157, 1
  %166 = icmp eq i32 %165, 4
  br i1 %166, label %154, label %156, !llvm.loop !79

167:                                              ; preds = %154
  %168 = add i32 %32, %142
  %169 = trunc i64 %37 to i32
  %170 = mul nsw i32 %43, %169
  %171 = add nsw i32 %170, %168
  %172 = sext i32 %171 to i64
  %173 = getelementptr inbounds float, float addrspace(1)* %1, i64 %172
  %174 = add nsw i32 %168, 4
  %175 = sext i32 %174 to i64
  %176 = icmp slt i64 %37, %175
  br i1 %176, label %177, label %180

177:                                              ; preds = %167
  %178 = sext i32 %168 to i64
  %179 = icmp sgt i64 %37, %178
  br i1 %179, label %188, label %198

180:                                              ; preds = %180, %167
  %181 = phi i32 [ %186, %180 ], [ 0, %167 ]
  %182 = zext i32 %181 to i64
  %183 = getelementptr inbounds [4 x float], [4 x float]* %17, i64 0, i64 %182
  %184 = load float, float* %183, align 4, !tbaa !69
  %185 = getelementptr inbounds float, float addrspace(1)* %173, i64 %182
  store float %184, float addrspace(1)* %185, align 4, !tbaa !69, !alias.scope !80, !noalias !81
  %186 = add nuw nsw i32 %181, 1
  %187 = icmp eq i32 %186, 4
  br i1 %187, label %198, label %180, !llvm.loop !82

188:                                              ; preds = %188, %177
  %189 = phi i32 [ %194, %188 ], [ 0, %177 ]
  %190 = zext i32 %189 to i64
  %191 = getelementptr inbounds [4 x float], [4 x float]* %17, i64 0, i64 %190
  %192 = load float, float* %191, align 4, !tbaa !69
  %193 = getelementptr inbounds float, float addrspace(1)* %173, i64 %190
  store float %192, float addrspace(1)* %193, align 4, !tbaa !69, !alias.scope !80, !noalias !81
  %194 = add nuw nsw i32 %189, 1
  %195 = add nsw i32 %194, %168
  %196 = sext i32 %195 to i64
  %197 = icmp sgt i64 %37, %196
  br i1 %197, label %188, label %198, !llvm.loop !83

198:                                              ; preds = %188, %180, %177, %154
  call void @llvm.lifetime.end.p0i8(i64 16, i8* nonnull %19) #3
  ret void
}

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.end.p0i8(i64 immarg, i8* nocapture) #1

; Function Attrs: convergent mustprogress nounwind willreturn
declare float @air.simd_sum.f32(float) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #2

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.start.p0i8(i64 immarg, i8* nocapture) #1

attributes #0 = { convergent nounwind "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { argmemonly nocallback nofree nosync nounwind willreturn }
attributes #2 = { convergent mustprogress nounwind willreturn }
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
!15 = !{void (float addrspace(1)*, float addrspace(1)*, i64 addrspace(2)*, i64 addrspace(2)*, i32 addrspace(2)*, i64 addrspace(2)*, i32 addrspace(2)*, i32 addrspace(2)*, i64 addrspace(2)*, i32 addrspace(2)*, i64 addrspace(2)*, i64 addrspace(2)*, <3 x i32>, <3 x i32>, i32, i32)* @col_reduce_looped_1_32_32_reduce_sumfloat32, !16, !17}
!16 = !{}
!17 = !{!18, !19, !20, !21, !22, !23, !24, !25, !26, !27, !28, !29, !30, !31, !32, !33}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!19 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!20 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"reduction_size"}
!21 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"long", !"air.arg_name", !"reduction_stride"}
!22 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"shape"}
!23 = !{i32 5, !"air.buffer", !"air.location_index", i32 5, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"long", !"air.arg_name", !"strides"}
!24 = !{i32 6, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 6, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"ndim"}
!25 = !{i32 7, !"air.buffer", !"air.location_index", i32 7, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"reduce_shape", !"air.arg_unused"}
!26 = !{i32 8, !"air.buffer", !"air.location_index", i32 8, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"long", !"air.arg_name", !"reduce_strides"}
!27 = !{i32 9, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 9, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"reduce_ndim", !"air.arg_unused"}
!28 = !{i32 10, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 10, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"non_col_reductions"}
!29 = !{i32 11, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 11, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"long", !"air.arg_name", !"column_offset"}
!30 = !{i32 12, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"gid"}
!31 = !{i32 13, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"gsize"}
!32 = !{i32 14, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_lane_id"}
!33 = !{i32 15, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_group_id"}
!34 = !{!35, !35, i64 0}
!35 = !{!"long", !36, i64 0}
!36 = !{!"omnipotent char", !37, i64 0}
!37 = !{!"Simple C++ TBAA"}
!38 = !{!39}
!39 = distinct !{!39, !40, !"air-alias-scope-arg(11)"}
!40 = distinct !{!40, !"air-alias-scopes(col_reduce_looped_1_32_32_reduce_sumfloat32)"}
!41 = !{!42, !43, !44, !45, !46, !47, !48, !49, !50}
!42 = distinct !{!42, !40, !"air-alias-scope-arg(0)"}
!43 = distinct !{!43, !40, !"air-alias-scope-arg(1)"}
!44 = distinct !{!44, !40, !"air-alias-scope-arg(2)"}
!45 = distinct !{!45, !40, !"air-alias-scope-arg(3)"}
!46 = distinct !{!46, !40, !"air-alias-scope-arg(4)"}
!47 = distinct !{!47, !40, !"air-alias-scope-arg(5)"}
!48 = distinct !{!48, !40, !"air-alias-scope-arg(6)"}
!49 = distinct !{!49, !40, !"air-alias-scope-arg(8)"}
!50 = distinct !{!50, !40, !"air-alias-scope-arg(10)"}
!51 = !{!45}
!52 = !{!42, !43, !44, !46, !47, !48, !49, !50, !39}
!53 = !{!54, !54, i64 0}
!54 = !{!"int", !36, i64 0}
!55 = !{!48}
!56 = !{!42, !43, !44, !45, !46, !47, !49, !50, !39}
!57 = !{!46}
!58 = !{!42, !43, !44, !45, !47, !48, !49, !50, !39}
!59 = !{!47}
!60 = !{!42, !43, !44, !45, !46, !48, !49, !50, !39}
!61 = distinct !{!61, !62}
!62 = !{!"llvm.loop.mustprogress"}
!63 = !{!50}
!64 = !{!42, !43, !44, !45, !46, !47, !48, !49, !39}
!65 = !{!44}
!66 = !{!42, !43, !45, !46, !47, !48, !49, !50, !39}
!67 = !{!49}
!68 = !{!42, !43, !44, !45, !46, !47, !48, !50, !39}
!69 = !{!70, !70, i64 0}
!70 = !{!"float", !36, i64 0}
!71 = distinct !{!71, !62}
!72 = !{!42}
!73 = !{!43, !44, !45, !46, !47, !48, !49, !50, !39}
!74 = distinct !{!74, !62}
!75 = distinct !{!75, !62}
!76 = distinct !{!76, !62}
!77 = distinct !{!77, !62}
!78 = distinct !{!78, !62}
!79 = distinct !{!79, !62}
!80 = !{!43}
!81 = !{!42, !44, !45, !46, !47, !48, !49, !50, !39}
!82 = distinct !{!82, !62}
!83 = distinct !{!83, !62}

