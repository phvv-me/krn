; MLX 0.32.4.dist (MIT license), function steel_gemm_fused_tn_float32_float32_bm64_bn64_bk16_wm2_wn2 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "steel_gemm_fused_tn_float32_float32_bm64_bn64_bk16_wm2_wn2"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"

%"struct.mlx::steel::GEMMParams.38" = type { i32, i32, i32, i32, i32, i32, i32, i32, i64, i64, i64, i32, i32, i32 }
%"struct.mlx::steel::GEMMAddMMParams" = type { i32, i32, i64, float, float }
%"struct.mlx::steel::BlockMMA.7" = type { %"struct.mlx::steel::MMATile.21", %"struct.mlx::steel::MMATile.21", %"struct.mlx::steel::MMATile.10.50", i16, i16, i16, i16 }
%"struct.mlx::steel::MMATile.21" = type { [4 x <2 x float>] }
%"struct.mlx::steel::MMATile.10.50" = type { [16 x <2 x float>] }

@__metal_implicit_fc_pred_0.4 = internal addrspace(2) global i8 0, align 1
@__metal_implicit_fc_pred_1.5 = internal addrspace(2) global i8 0, align 1
@_Z7align_K.MTL_FC_INIT_202_b = internal unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@_Z7align_N.MTL_FC_INIT_201_b = internal unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@_Z7align_M.MTL_FC_INIT_200_b = internal unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@_Z9has_batch.MTL_FC_INIT_10_b = internal unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@_ZL7align_K.27 = internal unnamed_addr addrspace(2) global i8 undef, align 1
@_ZL7align_N.28 = internal unnamed_addr addrspace(2) global i8 undef, align 1
@_ZL7align_M.29 = internal unnamed_addr addrspace(2) global i8 undef, align 1
@_ZL8do_axpby = internal unnamed_addr addrspace(2) global i8 undef, align 1
@_Z8do_axpby.MTL_FC_INIT_110_b = internal unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@_ZL14use_out_source = internal unnamed_addr addrspace(2) global i8 undef, align 1
@_Z14use_out_source.MTL_FC_INIT_100_b = internal unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@_ZL9has_batch.30 = internal unnamed_addr addrspace(2) global i8 undef, align 1
@_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs = internal unnamed_addr addrspace(3) global [1088 x float] undef, align 4
@_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As = internal unnamed_addr addrspace(3) global [1088 x float] undef, align 4
@llvm.global_ctors = appending global [1 x { i32, void ()*, i8* }] [{ i32, void ()*, i8* } { i32 65535, void ()* @_GLOBAL__sub_I_steel_gemm_fused.metal, i8* null }]
@llvm.compiler.used = appending global [2 x i8*] [i8* addrspacecast (i8 addrspace(2)* @__metal_implicit_fc_pred_0.4 to i8*), i8* addrspacecast (i8 addrspace(2)* @__metal_implicit_fc_pred_1.5 to i8*)], section "llvm.metadata"

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
declare i8 @air.normalize_function_constant_predicate.i8(i8) local_unnamed_addr #0

; Function Attrs: mustprogress nofree nosync nounwind willreturn
define internal void @_GLOBAL__sub_I_steel_gemm_fused.metal() #1 section "air.static_init" {
  %1 = load i8, i8 addrspace(2)* @_Z9has_batch.MTL_FC_INIT_10_b, align 1, !tbaa !41, !range !45
  store i8 %1, i8 addrspace(2)* @_ZL9has_batch.30, align 1, !tbaa !41
  %2 = load i8, i8 addrspace(2)* @_Z14use_out_source.MTL_FC_INIT_100_b, align 1, !tbaa !41, !range !45
  store i8 %2, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41
  %3 = load i8, i8 addrspace(2)* @_Z8do_axpby.MTL_FC_INIT_110_b, align 1, !tbaa !41, !range !45
  store i8 %3, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41
  %4 = load i8, i8 addrspace(2)* @_Z7align_M.MTL_FC_INIT_200_b, align 1, !tbaa !41, !range !45
  store i8 %4, i8 addrspace(2)* @_ZL7align_M.29, align 1, !tbaa !41
  %5 = load i8, i8 addrspace(2)* @_Z7align_N.MTL_FC_INIT_201_b, align 1, !tbaa !41, !range !45
  store i8 %5, i8 addrspace(2)* @_ZL7align_N.28, align 1, !tbaa !41
  %6 = load i8, i8 addrspace(2)* @_Z7align_K.MTL_FC_INIT_202_b, align 1, !tbaa !41, !range !45
  store i8 %6, i8 addrspace(2)* @_ZL7align_K.27, align 1, !tbaa !41
  %7 = tail call i8 @air.normalize_function_constant_predicate.i8(i8 %2) #7
  store i8 %7, i8 addrspace(2)* @__metal_implicit_fc_pred_0.4, align 1
  %8 = tail call i8 @air.normalize_function_constant_predicate.i8(i8 %1) #7
  store i8 %8, i8 addrspace(2)* @__metal_implicit_fc_pred_1.5, align 1
  ret void
}

; Function Attrs: convergent nounwind
define weak_odr void @steel_gemm_fused_tn_float32_float32_bm64_bn64_bk16_wm2_wn2(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, float addrspace(1)* noundef "air-buffer-no-alias" %2, float addrspace(1)* noundef "air-buffer-no-alias" %3, %"struct.mlx::steel::GEMMParams.38" addrspace(2)* noundef "air-buffer-no-alias" %4, %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* noundef "air-buffer-no-alias" %5, i32 addrspace(2)* noundef "air-buffer-no-alias" %6, i64 addrspace(2)* noundef "air-buffer-no-alias" %7, i32 noundef %8, i32 noundef %9, <3 x i32> noundef %10, <3 x i32> noundef %11) local_unnamed_addr #2 {
  %13 = alloca [8 x i8], align 1
  %14 = alloca [8 x float], align 4
  %15 = alloca [8 x i8], align 1
  %16 = alloca [8 x float], align 4
  %17 = alloca [8 x i8], align 1
  %18 = alloca [8 x float], align 4
  %19 = alloca i64, align 8
  %20 = bitcast i64* %19 to [2 x float]*
  %21 = alloca i64, align 8
  %22 = bitcast i64* %21 to [2 x float]*
  %23 = alloca i64, align 8
  %24 = bitcast i64* %23 to [2 x float]*
  %25 = alloca i64, align 8
  %26 = bitcast i64* %25 to [2 x float]*
  %27 = alloca i64, align 8
  %28 = bitcast i64* %27 to [2 x float]*
  %29 = alloca i64, align 8
  %30 = bitcast i64* %29 to [2 x float]*
  %31 = alloca [8 x i8], align 1
  %32 = alloca [8 x float], align 4
  %33 = alloca [8 x i8], align 1
  %34 = alloca [8 x float], align 4
  %35 = alloca [8 x i8], align 1
  %36 = alloca [8 x float], align 4
  %37 = alloca %"struct.mlx::steel::BlockMMA.7", align 8
  %38 = extractelement <3 x i32> %10, i64 1
  %39 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 11
  %40 = load i32, i32 addrspace(2)* %39, align 8, !tbaa !46, !alias.scope !50, !noalias !53
  %41 = and i32 %40, 31
  %42 = shl i32 %38, %41
  %43 = extractelement <3 x i32> %10, i64 0
  %44 = shl nsw i32 -1, %41
  %45 = xor i32 %44, -1
  %46 = and i32 %43, %45
  %47 = add i32 %46, %42
  %48 = lshr i32 %43, %41
  %49 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 6
  %50 = load i32, i32 addrspace(2)* %49, align 8, !tbaa !61, !alias.scope !50, !noalias !53
  %51 = icmp sgt i32 %50, %48
  br i1 %51, label %52, label %2177

52:                                               ; preds = %12
  %53 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 7
  %54 = load i32, i32 addrspace(2)* %53, align 4, !tbaa !62, !alias.scope !50, !noalias !53
  %55 = icmp sgt i32 %54, %47
  br i1 %55, label %56, label %2177

56:                                               ; preds = %52
  %57 = load i8, i8 addrspace(2)* @_ZL9has_batch.30, align 1, !tbaa !41, !range !45
  %58 = icmp eq i8 %57, 0
  br i1 %58, label %122, label %59

59:                                               ; preds = %56
  %60 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 13
  %61 = load i32, i32 addrspace(2)* %60, align 8, !tbaa !63, !alias.scope !50, !noalias !53
  %62 = sext i32 %61 to i64
  %63 = getelementptr inbounds i64, i64 addrspace(2)* %7, i64 %62
  %64 = extractelement <3 x i32> %10, i64 2
  %65 = icmp sgt i32 %61, 0
  %66 = icmp ne i32 %64, 0
  %67 = and i1 %66, %65
  br i1 %67, label %68, label %91

68:                                               ; preds = %68, %59
  %69 = phi i32 [ %78, %68 ], [ %64, %59 ]
  %70 = phi i32 [ %73, %68 ], [ %61, %59 ]
  %71 = phi i64 [ %87, %68 ], [ 0, %59 ]
  %72 = phi i64 [ %83, %68 ], [ 0, %59 ]
  %73 = add nsw i32 %70, -1
  %74 = zext i32 %73 to i64
  %75 = getelementptr inbounds i32, i32 addrspace(2)* %6, i64 %74
  %76 = load i32, i32 addrspace(2)* %75, align 4, !tbaa !64, !alias.scope !65, !noalias !66
  %77 = urem i32 %69, %76
  %78 = udiv i32 %69, %76
  %79 = sext i32 %77 to i64
  %80 = getelementptr inbounds i64, i64 addrspace(2)* %7, i64 %74
  %81 = load i64, i64 addrspace(2)* %80, align 8, !tbaa !67, !alias.scope !68, !noalias !69
  %82 = mul nsw i64 %81, %79
  %83 = add i64 %82, %72
  %84 = getelementptr inbounds i64, i64 addrspace(2)* %63, i64 %74
  %85 = load i64, i64 addrspace(2)* %84, align 8, !tbaa !67, !alias.scope !68, !noalias !69
  %86 = mul nsw i64 %85, %79
  %87 = add i64 %86, %71
  %88 = icmp ugt i32 %70, 1
  %89 = icmp ule i32 %76, %69
  %90 = select i1 %88, i1 %89, i1 false
  br i1 %90, label %68, label %91, !llvm.loop !70

91:                                               ; preds = %68, %59
  %92 = phi i64 [ 0, %59 ], [ %83, %68 ]
  %93 = phi i64 [ 0, %59 ], [ %87, %68 ]
  %94 = getelementptr inbounds float, float addrspace(1)* %0, i64 %92
  %95 = getelementptr inbounds float, float addrspace(1)* %1, i64 %93
  %96 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %97 = icmp eq i8 %96, 0
  br i1 %97, label %140, label %98

98:                                               ; preds = %91
  %99 = getelementptr inbounds i64, i64 addrspace(2)* %63, i64 %62
  br i1 %67, label %100, label %118

100:                                              ; preds = %100, %98
  %101 = phi i32 [ %104, %100 ], [ %61, %98 ]
  %102 = phi i32 [ %113, %100 ], [ 0, %98 ]
  %103 = phi i32 [ %114, %100 ], [ %64, %98 ]
  %104 = add nsw i32 %101, -1
  %105 = zext i32 %104 to i64
  %106 = getelementptr inbounds i32, i32 addrspace(2)* %6, i64 %105
  %107 = load i32, i32 addrspace(2)* %106, align 4, !tbaa !64, !alias.scope !65, !noalias !66
  %108 = urem i32 %103, %107
  %109 = getelementptr inbounds i64, i64 addrspace(2)* %99, i64 %105
  %110 = load i64, i64 addrspace(2)* %109, align 8, !tbaa !67, !alias.scope !68, !noalias !69
  %111 = trunc i64 %110 to i32
  %112 = mul i32 %108, %111
  %113 = add i32 %112, %102
  %114 = udiv i32 %103, %107
  %115 = icmp ugt i32 %101, 1
  %116 = icmp ule i32 %107, %103
  %117 = select i1 %115, i1 %116, i1 false
  br i1 %117, label %100, label %118, !llvm.loop !72

118:                                              ; preds = %100, %98
  %119 = phi i32 [ 0, %98 ], [ %113, %100 ]
  %120 = zext i32 %119 to i64
  %121 = getelementptr inbounds float, float addrspace(1)* %2, i64 %120
  br label %140

122:                                              ; preds = %56
  %123 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 8
  %124 = load i64, i64 addrspace(2)* %123, align 8, !tbaa !73, !alias.scope !50, !noalias !53
  %125 = extractelement <3 x i32> %10, i64 2
  %126 = zext i32 %125 to i64
  %127 = mul nsw i64 %124, %126
  %128 = getelementptr inbounds float, float addrspace(1)* %0, i64 %127
  %129 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 9
  %130 = load i64, i64 addrspace(2)* %129, align 8, !tbaa !74, !alias.scope !50, !noalias !53
  %131 = mul nsw i64 %130, %126
  %132 = getelementptr inbounds float, float addrspace(1)* %1, i64 %131
  %133 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %134 = icmp eq i8 %133, 0
  br i1 %134, label %140, label %135

135:                                              ; preds = %122
  %136 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 2
  %137 = load i64, i64 addrspace(2)* %136, align 8, !tbaa !75, !alias.scope !78, !noalias !79
  %138 = mul nsw i64 %137, %126
  %139 = getelementptr inbounds float, float addrspace(1)* %2, i64 %138
  br label %140

140:                                              ; preds = %135, %122, %118, %91
  %141 = phi i32 [ %64, %91 ], [ %64, %118 ], [ %125, %122 ], [ %125, %135 ]
  %142 = phi float addrspace(1)* [ %2, %91 ], [ %121, %118 ], [ %2, %122 ], [ %139, %135 ]
  %143 = phi float addrspace(1)* [ %95, %91 ], [ %95, %118 ], [ %132, %122 ], [ %132, %135 ]
  %144 = phi float addrspace(1)* [ %94, %91 ], [ %94, %118 ], [ %128, %122 ], [ %128, %135 ]
  %145 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 10
  %146 = load i64, i64 addrspace(2)* %145, align 8, !tbaa !80, !alias.scope !50, !noalias !53
  %147 = zext i32 %141 to i64
  %148 = mul nsw i64 %146, %147
  %149 = getelementptr inbounds float, float addrspace(1)* %3, i64 %148
  tail call void @air.wg.barrier(i32 0, i32 1) #8
  %150 = shl nsw i32 %47, 6
  %151 = shl nsw i32 %48, 6
  %152 = sext i32 %150 to i64
  %153 = sext i32 %151 to i64
  %154 = getelementptr inbounds float, float addrspace(1)* %144, i64 %152
  %155 = getelementptr inbounds float, float addrspace(1)* %143, i64 %153
  %156 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 5
  %157 = load i32, i32 addrspace(2)* %156, align 4, !tbaa !81, !alias.scope !50, !noalias !53
  %158 = sext i32 %157 to i64
  %159 = mul nsw i64 %158, %152
  %160 = add nsw i64 %159, %153
  %161 = getelementptr inbounds float, float addrspace(1)* %149, i64 %160
  %162 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %163 = icmp eq i8 %162, 0
  br i1 %163, label %175, label %164

164:                                              ; preds = %140
  %165 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %166 = load i32, i32 addrspace(2)* %165, align 8, !tbaa !82, !alias.scope !78, !noalias !79
  %167 = sext i32 %166 to i64
  %168 = mul nsw i64 %167, %152
  %169 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %170 = load i32, i32 addrspace(2)* %169, align 4, !tbaa !83, !alias.scope !78, !noalias !79
  %171 = sext i32 %170 to i64
  %172 = mul nsw i64 %171, %153
  %173 = add i64 %172, %168
  %174 = getelementptr inbounds float, float addrspace(1)* %142, i64 %173
  br label %175

175:                                              ; preds = %164, %140
  %176 = phi float addrspace(1)* [ %174, %164 ], [ %142, %140 ]
  %177 = bitcast %"struct.mlx::steel::BlockMMA.7"* %37 to i8*
  call void @llvm.lifetime.start.p0i8(i64 200, i8* nonnull %177) #9
  %178 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 0
  store <2 x float> zeroinitializer, <2 x float>* %178, align 8, !tbaa !84
  %179 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 1
  %180 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 4
  br label %181

181:                                              ; preds = %181, %175
  %182 = phi <2 x float>* [ %179, %175 ], [ %183, %181 ]
  store <2 x float> zeroinitializer, <2 x float>* %182, align 8, !tbaa !84
  %183 = getelementptr inbounds <2 x float>, <2 x float>* %182, i64 1
  %184 = icmp eq <2 x float>* %183, %180
  br i1 %184, label %185, label %181

185:                                              ; preds = %181
  %186 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 0
  store <2 x float> zeroinitializer, <2 x float>* %186, align 8, !tbaa !84
  %187 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 1
  %188 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 4
  br label %189

189:                                              ; preds = %189, %185
  %190 = phi <2 x float>* [ %187, %185 ], [ %191, %189 ]
  store <2 x float> zeroinitializer, <2 x float>* %190, align 8, !tbaa !84
  %191 = getelementptr inbounds <2 x float>, <2 x float>* %190, i64 1
  %192 = icmp eq <2 x float>* %191, %188
  br i1 %192, label %193, label %189

193:                                              ; preds = %189
  %194 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 0
  store <2 x float> zeroinitializer, <2 x float>* %194, align 8, !tbaa !84
  %195 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 1
  %196 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 16
  br label %197

197:                                              ; preds = %197, %193
  %198 = phi <2 x float>* [ %195, %193 ], [ %199, %197 ]
  store <2 x float> zeroinitializer, <2 x float>* %198, align 8, !tbaa !84
  %199 = getelementptr inbounds <2 x float>, <2 x float>* %198, i64 1
  %200 = icmp eq <2 x float>* %199, %196
  br i1 %200, label %201, label %197

201:                                              ; preds = %197
  %202 = trunc i32 %9 to i16
  %203 = shl i16 %202, 2
  %204 = and i16 %203, -8
  %205 = shl i32 %9, 3
  %206 = and i32 %205, 8
  %207 = lshr i32 %8, 2
  %208 = and i32 %207, 4
  %209 = lshr i32 %8, 1
  %210 = and i32 %209, 3
  %211 = or i32 %208, %210
  %212 = trunc i32 %211 to i16
  %213 = shl nuw nsw i32 %207, 1
  %214 = and i32 %213, 4
  %215 = shl i32 %8, 1
  %216 = and i32 %215, 2
  %217 = or i32 %214, %216
  %218 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 3
  %219 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 4
  %220 = zext i16 %204 to i32
  %221 = or i32 %211, %220
  %222 = mul nuw nsw i32 %217, 68
  %223 = add nuw nsw i32 %221, %222
  %224 = trunc i32 %223 to i16
  %225 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 5
  store i16 %224, i16* %225, align 4, !tbaa !85
  %226 = mul nuw nsw i32 %211, 68
  %227 = or i32 %217, %206
  %228 = add nuw nsw i32 %227, %226
  %229 = trunc i32 %228 to i16
  %230 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 6
  store i16 %229, i16* %230, align 2, !tbaa !91
  %231 = or i16 %204, %212
  store i16 %231, i16* %218, align 8, !tbaa !92
  %232 = or i32 %217, %206
  %233 = trunc i32 %232 to i16
  store i16 %233, i16* %219, align 2, !tbaa !93
  %234 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 3
  %235 = load i32, i32 addrspace(2)* %234, align 4, !tbaa !94, !alias.scope !50, !noalias !53
  %236 = shl nsw i32 %235, 4
  %237 = shl i32 %9, 5
  %238 = add i32 %237, %8
  %239 = trunc i32 %238 to i16
  %240 = sdiv i16 %239, 8
  %241 = srem i16 %239, 8
  %242 = shl nsw i16 %241, 3
  %243 = sext i16 %240 to i32
  %244 = mul nsw i32 %243, 68
  %245 = sext i32 %244 to i64
  %246 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %245
  %247 = sext i16 %242 to i64
  %248 = getelementptr inbounds float, float addrspace(3)* %246, i64 %247
  %249 = mul nsw i32 %235, %243
  %250 = sext i32 %249 to i64
  %251 = getelementptr inbounds float, float addrspace(1)* %154, i64 %250
  %252 = getelementptr inbounds float, float addrspace(1)* %251, i64 %247
  %253 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 4
  %254 = load i32, i32 addrspace(2)* %253, align 8, !tbaa !95, !alias.scope !50, !noalias !53
  %255 = shl nsw i32 %254, 4
  %256 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %245
  %257 = getelementptr inbounds float, float addrspace(3)* %256, i64 %247
  %258 = mul nsw i32 %254, %243
  %259 = sext i32 %258 to i64
  %260 = getelementptr inbounds float, float addrspace(1)* %155, i64 %259
  %261 = getelementptr inbounds float, float addrspace(1)* %260, i64 %247
  %262 = load i8, i8 addrspace(2)* @_ZL7align_M.29, align 1, !tbaa !41, !range !45
  %263 = icmp eq i8 %262, 0
  br i1 %263, label %264, label %271

264:                                              ; preds = %201
  %265 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 0
  %266 = load i32, i32 addrspace(2)* %265, align 8, !tbaa !96, !alias.scope !50, !noalias !53
  %267 = sub nsw i32 %266, %150
  %268 = call i32 @air.min.s.i32(i32 64, i32 %267) #7
  %269 = shl i32 %268, 16
  %270 = ashr exact i32 %269, 16
  br label %271

271:                                              ; preds = %264, %201
  %272 = phi i32 [ %270, %264 ], [ 64, %201 ]
  %273 = trunc i32 %272 to i16
  %274 = load i8, i8 addrspace(2)* @_ZL7align_N.28, align 1, !tbaa !41, !range !45
  %275 = icmp eq i8 %274, 0
  br i1 %275, label %276, label %283

276:                                              ; preds = %271
  %277 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 1
  %278 = load i32, i32 addrspace(2)* %277, align 4, !tbaa !97, !alias.scope !50, !noalias !53
  %279 = sub nsw i32 %278, %151
  %280 = call i32 @air.min.s.i32(i32 64, i32 %279) #7
  %281 = shl i32 %280, 16
  %282 = ashr exact i32 %281, 16
  br label %283

283:                                              ; preds = %276, %271
  %284 = phi i32 [ %282, %276 ], [ 64, %271 ]
  %285 = trunc i32 %284 to i16
  %286 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 12
  %287 = load i32, i32 addrspace(2)* %286, align 4, !tbaa !98, !alias.scope !50, !noalias !53
  %288 = load i8, i8 addrspace(2)* @_ZL7align_K.27, align 1, !tbaa !41, !range !45
  %289 = icmp eq i8 %288, 0
  br i1 %289, label %290, label %536

290:                                              ; preds = %283
  %291 = shl nsw i32 %287, 4
  %292 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 2
  %293 = load i32, i32 addrspace(2)* %292, align 8, !tbaa !99, !alias.scope !50, !noalias !53
  %294 = sub nsw i32 %293, %291
  %295 = sext i32 %235 to i64
  %296 = sext i32 %291 to i64
  %297 = mul nsw i64 %296, %295
  %298 = sext i32 %254 to i64
  %299 = mul nsw i64 %296, %298
  %300 = getelementptr inbounds float, float addrspace(1)* %252, i64 %297
  %301 = getelementptr inbounds float, float addrspace(1)* %261, i64 %299
  %302 = insertelement <2 x i16> undef, i16 %273, i64 0
  %303 = trunc i32 %294 to i16
  %304 = insertelement <2 x i16> %302, i16 %303, i64 1
  %305 = insertelement <2 x i16> undef, i16 %285, i64 0
  %306 = insertelement <2 x i16> %305, i16 %303, i64 1
  %307 = insertelement <2 x i16> undef, i16 %242, i64 0
  %308 = insertelement <2 x i16> %307, i16 %240, i64 1
  %309 = sub <2 x i16> %304, %308
  %310 = extractelement <2 x i16> %309, i64 0
  %311 = icmp slt i16 %310, 1
  %312 = extractelement <2 x i16> %309, i64 1
  %313 = icmp slt i16 %312, 1
  %314 = select i1 %311, i1 true, i1 %313
  br i1 %314, label %315, label %321

315:                                              ; preds = %315, %290
  %316 = phi i32 [ %319, %315 ], [ 0, %290 ]
  %317 = zext i32 %316 to i64
  %318 = getelementptr inbounds float, float addrspace(3)* %248, i64 %317
  store float 0.000000e+00, float addrspace(3)* %318, align 4, !tbaa !100
  %319 = add nuw nsw i32 %316, 1
  %320 = icmp eq i32 %319, 8
  br i1 %320, label %368, label %315, !llvm.loop !101

321:                                              ; preds = %290
  %322 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 0
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %322) #9
  %323 = bitcast [8 x float]* %34 to i8*
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %323) #9
  br label %324

324:                                              ; preds = %324, %321
  %325 = phi i16 [ 0, %321 ], [ %330, %324 ]
  %326 = icmp slt i16 %325, %310
  %327 = zext i16 %325 to i64
  %328 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 %327
  %329 = zext i1 %326 to i8
  store i8 %329, i8* %328, align 1, !tbaa !41
  %330 = add nuw nsw i16 %325, 1
  %331 = icmp eq i16 %330, 8
  br i1 %331, label %332, label %324, !llvm.loop !103

332:                                              ; preds = %332, %324
  %333 = phi i32 [ %343, %332 ], [ 0, %324 ]
  %334 = zext i32 %333 to i64
  %335 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 %334
  %336 = load i8, i8* %335, align 1, !tbaa !41, !range !45
  %337 = icmp eq i8 %336, 0
  %338 = zext i32 %333 to i64
  %339 = select i1 %337, i64 0, i64 %338
  %340 = getelementptr inbounds float, float addrspace(1)* %300, i64 %339
  %341 = load float, float addrspace(1)* %340, align 4, !tbaa !100, !alias.scope !104, !noalias !105
  %342 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %334
  store float %341, float* %342, align 4, !tbaa !100
  %343 = add nuw nsw i32 %333, 1
  %344 = icmp eq i32 %343, 8
  br i1 %344, label %345, label %332, !llvm.loop !106

345:                                              ; preds = %354, %332
  %346 = phi i16 [ %357, %354 ], [ 0, %332 ]
  %347 = zext i16 %346 to i64
  %348 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 %347
  %349 = load i8, i8* %348, align 1, !tbaa !41, !range !45
  %350 = icmp eq i8 %349, 0
  br i1 %350, label %354, label %351

351:                                              ; preds = %345
  %352 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %347
  %353 = load float, float* %352, align 4, !tbaa !100
  br label %354

354:                                              ; preds = %351, %345
  %355 = phi float [ %353, %351 ], [ 0.000000e+00, %345 ]
  %356 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %347
  store float %355, float* %356, align 4, !tbaa !100
  %357 = add nuw nsw i16 %346, 1
  %358 = icmp eq i16 %357, 8
  br i1 %358, label %360, label %345, !llvm.loop !107

359:                                              ; preds = %360
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %323) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %322) #9
  br label %368

360:                                              ; preds = %360, %354
  %361 = phi i32 [ %366, %360 ], [ 0, %354 ]
  %362 = zext i32 %361 to i64
  %363 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %362
  %364 = load float, float* %363, align 4, !tbaa !100
  %365 = getelementptr inbounds float, float addrspace(3)* %248, i64 %362
  store float %364, float addrspace(3)* %365, align 4, !tbaa !100
  %366 = add nuw nsw i32 %361, 1
  %367 = icmp eq i32 %366, 8
  br i1 %367, label %359, label %360, !llvm.loop !108

368:                                              ; preds = %359, %315
  %369 = sub <2 x i16> %306, %308
  %370 = extractelement <2 x i16> %369, i64 0
  %371 = icmp slt i16 %370, 1
  %372 = extractelement <2 x i16> %369, i64 1
  %373 = icmp slt i16 %372, 1
  %374 = select i1 %371, i1 true, i1 %373
  br i1 %374, label %375, label %381

375:                                              ; preds = %375, %368
  %376 = phi i32 [ %379, %375 ], [ 0, %368 ]
  %377 = zext i32 %376 to i64
  %378 = getelementptr inbounds float, float addrspace(3)* %257, i64 %377
  store float 0.000000e+00, float addrspace(3)* %378, align 4, !tbaa !100
  %379 = add nuw nsw i32 %376, 1
  %380 = icmp eq i32 %379, 8
  br i1 %380, label %428, label %375, !llvm.loop !101

381:                                              ; preds = %368
  %382 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 0
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %382) #9
  %383 = bitcast [8 x float]* %36 to i8*
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %383) #9
  br label %384

384:                                              ; preds = %384, %381
  %385 = phi i16 [ 0, %381 ], [ %390, %384 ]
  %386 = icmp slt i16 %385, %370
  %387 = zext i16 %385 to i64
  %388 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 %387
  %389 = zext i1 %386 to i8
  store i8 %389, i8* %388, align 1, !tbaa !41
  %390 = add nuw nsw i16 %385, 1
  %391 = icmp eq i16 %390, 8
  br i1 %391, label %392, label %384, !llvm.loop !103

392:                                              ; preds = %392, %384
  %393 = phi i32 [ %403, %392 ], [ 0, %384 ]
  %394 = zext i32 %393 to i64
  %395 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 %394
  %396 = load i8, i8* %395, align 1, !tbaa !41, !range !45
  %397 = icmp eq i8 %396, 0
  %398 = zext i32 %393 to i64
  %399 = select i1 %397, i64 0, i64 %398
  %400 = getelementptr inbounds float, float addrspace(1)* %301, i64 %399
  %401 = load float, float addrspace(1)* %400, align 4, !tbaa !100, !alias.scope !109, !noalias !110
  %402 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %394
  store float %401, float* %402, align 4, !tbaa !100
  %403 = add nuw nsw i32 %393, 1
  %404 = icmp eq i32 %403, 8
  br i1 %404, label %405, label %392, !llvm.loop !106

405:                                              ; preds = %414, %392
  %406 = phi i16 [ %417, %414 ], [ 0, %392 ]
  %407 = zext i16 %406 to i64
  %408 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 %407
  %409 = load i8, i8* %408, align 1, !tbaa !41, !range !45
  %410 = icmp eq i8 %409, 0
  br i1 %410, label %414, label %411

411:                                              ; preds = %405
  %412 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %407
  %413 = load float, float* %412, align 4, !tbaa !100
  br label %414

414:                                              ; preds = %411, %405
  %415 = phi float [ %413, %411 ], [ 0.000000e+00, %405 ]
  %416 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %407
  store float %415, float* %416, align 4, !tbaa !100
  %417 = add nuw nsw i16 %406, 1
  %418 = icmp eq i16 %417, 8
  br i1 %418, label %420, label %405, !llvm.loop !107

419:                                              ; preds = %420
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %383) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %382) #9
  br label %428

420:                                              ; preds = %420, %414
  %421 = phi i32 [ %426, %420 ], [ 0, %414 ]
  %422 = zext i32 %421 to i64
  %423 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %422
  %424 = load float, float* %423, align 4, !tbaa !100
  %425 = getelementptr inbounds float, float addrspace(3)* %257, i64 %422
  store float %424, float addrspace(3)* %425, align 4, !tbaa !100
  %426 = add nuw nsw i32 %421, 1
  %427 = icmp eq i32 %426, 8
  br i1 %427, label %419, label %420, !llvm.loop !108

428:                                              ; preds = %419, %375
  call void @air.wg.barrier(i32 2, i32 1) #8
  %429 = load i16, i16* %225, align 4, !tbaa !85
  %430 = sext i16 %429 to i64
  %431 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %430
  %432 = load i16, i16* %230, align 2, !tbaa !91
  %433 = sext i16 %432 to i64
  %434 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %433
  br label %435

435:                                              ; preds = %522, %428
  %436 = phi i32 [ 0, %428 ], [ %527, %522 ]
  %437 = phi float addrspace(3)* [ %434, %428 ], [ %524, %522 ]
  %438 = phi float addrspace(3)* [ %431, %428 ], [ %523, %522 ]
  %439 = phi <64 x float> [ undef, %428 ], [ %511, %522 ]
  %440 = phi <64 x float> [ undef, %428 ], [ %514, %522 ]
  %441 = phi <64 x float> [ undef, %428 ], [ %517, %522 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %442

442:                                              ; preds = %450, %435
  %443 = phi i32 [ 0, %435 ], [ %451, %450 ]
  %444 = shl nsw i32 %443, 4
  %445 = zext i32 %443 to i64
  %446 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %445
  %447 = zext i32 %444 to i64
  %448 = getelementptr inbounds float, float addrspace(3)* %438, i64 %447
  %449 = load <2 x float>, <2 x float>* %446, align 8
  br label %453

450:                                              ; preds = %453
  store <2 x float> %461, <2 x float>* %446, align 8
  %451 = add nuw nsw i32 %443, 1
  %452 = icmp eq i32 %451, 4
  br i1 %452, label %462, label %442, !llvm.loop !111

453:                                              ; preds = %453, %442
  %454 = phi i1 [ true, %442 ], [ false, %453 ]
  %455 = phi i32 [ 0, %442 ], [ 1, %453 ]
  %456 = phi <2 x float> [ %449, %442 ], [ %461, %453 ]
  %457 = mul nuw nsw i32 %455, 68
  %458 = zext i32 %457 to i64
  %459 = getelementptr inbounds float, float addrspace(3)* %448, i64 %458
  %460 = load float, float addrspace(3)* %459, align 4, !tbaa !100
  %461 = insertelement <2 x float> %456, float %460, i32 %455
  br i1 %454, label %453, label %450, !llvm.loop !112

462:                                              ; preds = %450
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %464

463:                                              ; preds = %472
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %483

464:                                              ; preds = %472, %462
  %465 = phi i32 [ 0, %462 ], [ %473, %472 ]
  %466 = zext i32 %465 to i64
  %467 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %466
  %468 = shl nsw i32 %465, 4
  %469 = zext i32 %468 to i64
  %470 = getelementptr inbounds float, float addrspace(3)* %437, i64 %469
  %471 = load <2 x float>, <2 x float>* %467, align 8
  br label %475

472:                                              ; preds = %475
  store <2 x float> %482, <2 x float>* %467, align 8
  %473 = add nuw nsw i32 %465, 1
  %474 = icmp eq i32 %473, 4
  br i1 %474, label %463, label %464, !llvm.loop !113

475:                                              ; preds = %475, %464
  %476 = phi i1 [ true, %464 ], [ false, %475 ]
  %477 = phi i32 [ 0, %464 ], [ 1, %475 ]
  %478 = phi <2 x float> [ %471, %464 ], [ %482, %475 ]
  %479 = zext i32 %477 to i64
  %480 = getelementptr inbounds float, float addrspace(3)* %470, i64 %479
  %481 = load float, float addrspace(3)* %480, align 4, !tbaa !100
  %482 = insertelement <2 x float> %478, float %481, i32 %477
  br i1 %476, label %475, label %472, !llvm.loop !114

483:                                              ; preds = %493, %463
  %484 = phi i32 [ 0, %463 ], [ %494, %493 ]
  %485 = phi <64 x float> [ %439, %463 ], [ %511, %493 ]
  %486 = phi <64 x float> [ %440, %463 ], [ %514, %493 ]
  %487 = phi <64 x float> [ %441, %463 ], [ %517, %493 ]
  %488 = and i32 %484, 1
  %489 = icmp eq i32 %488, 0
  %490 = shl nsw i32 %484, 2
  %491 = zext i32 %484 to i64
  %492 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %491
  br label %496

493:                                              ; preds = %496
  %494 = add nuw nsw i32 %484, 1
  %495 = icmp eq i32 %494, 4
  br i1 %495, label %522, label %483, !llvm.loop !115

496:                                              ; preds = %496, %483
  %497 = phi i16 [ 0, %483 ], [ %520, %496 ]
  %498 = phi <64 x float> [ %485, %483 ], [ %511, %496 ]
  %499 = phi <64 x float> [ %486, %483 ], [ %514, %496 ]
  %500 = phi <64 x float> [ %487, %483 ], [ %517, %496 ]
  %501 = sub nuw nsw i16 3, %497
  %502 = select i1 %489, i16 %497, i16 %501
  %503 = sext i16 %502 to i32
  %504 = add nsw i32 %490, %503
  %505 = sext i32 %504 to i64
  %506 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %505
  %507 = sext i16 %502 to i64
  %508 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %507
  %509 = load <2 x float>, <2 x float>* %492, align 8, !tbaa !84
  %510 = shufflevector <2 x float> %509, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %511 = shufflevector <64 x float> %510, <64 x float> %498, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %512 = load <2 x float>, <2 x float>* %508, align 8, !tbaa !84
  %513 = shufflevector <2 x float> %512, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %514 = shufflevector <64 x float> %513, <64 x float> %499, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %515 = load <2 x float>, <2 x float>* %506, align 8, !tbaa !84
  %516 = shufflevector <2 x float> %515, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %517 = shufflevector <64 x float> %516, <64 x float> %500, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %518 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %511, <64 x float> %514, <64 x float> %517) #8
  %519 = shufflevector <64 x float> %518, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %519, <2 x float>* %506, align 8, !tbaa !84
  %520 = add nuw nsw i16 %497, 1
  %521 = icmp eq i16 %520, 4
  br i1 %521, label %493, label %496, !llvm.loop !116

522:                                              ; preds = %493
  %523 = getelementptr inbounds float, float addrspace(3)* %438, i64 544
  %524 = getelementptr inbounds float, float addrspace(3)* %437, i64 544
  %525 = shl nsw i32 %436, 16
  %526 = add i32 %525, 524288
  %527 = ashr exact i32 %526, 16
  %528 = icmp slt i32 %526, 1048576
  br i1 %528, label %435, label %529, !llvm.loop !117

529:                                              ; preds = %522
  %530 = sub i64 0, %297
  %531 = getelementptr inbounds float, float addrspace(1)* %300, i64 %530
  %532 = sub i64 0, %299
  %533 = getelementptr inbounds float, float addrspace(1)* %301, i64 %532
  %534 = load i8, i8 addrspace(2)* @_ZL7align_M.29, align 1, !tbaa !41, !range !45
  %535 = load i8, i8 addrspace(2)* @_ZL7align_N.28, align 1
  br label %536

536:                                              ; preds = %529, %283
  %537 = phi i8 [ %535, %529 ], [ %274, %283 ]
  %538 = phi i8 [ %534, %529 ], [ %262, %283 ]
  %539 = phi float addrspace(1)* [ %531, %529 ], [ %252, %283 ]
  %540 = phi float addrspace(1)* [ %533, %529 ], [ %261, %283 ]
  %541 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 3
  %542 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 4
  %543 = load float, float addrspace(2)* %541, align 8, !tbaa !118, !alias.scope !78, !noalias !79
  %544 = load float, float addrspace(2)* %542, align 4, !tbaa !119, !alias.scope !78, !noalias !79
  %545 = icmp eq i8 %538, 0
  %546 = icmp eq i8 %537, 0
  %547 = select i1 %545, i1 true, i1 %546
  br i1 %547, label %784, label %548

548:                                              ; preds = %536
  %549 = icmp sgt i32 %287, 0
  br i1 %549, label %550, label %555

550:                                              ; preds = %548
  %551 = sext i32 %236 to i64
  %552 = sext i32 %255 to i64
  %553 = bitcast float addrspace(3)* %248 to i8 addrspace(3)*
  %554 = bitcast float addrspace(3)* %257 to i8 addrspace(3)*
  br label %558

555:                                              ; preds = %667, %548
  call void @air.wg.barrier(i32 0, i32 1) #8
  %556 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %557 = icmp eq i8 %556, 0
  br i1 %557, label %752, label %672

558:                                              ; preds = %667, %550
  %559 = phi i32 [ 0, %550 ], [ %670, %667 ]
  %560 = phi float addrspace(1)* [ %540, %550 ], [ %669, %667 ]
  %561 = phi <64 x float> [ undef, %550 ], [ %649, %667 ]
  %562 = phi <64 x float> [ undef, %550 ], [ %652, %667 ]
  %563 = phi float addrspace(1)* [ %539, %550 ], [ %668, %667 ]
  %564 = phi <64 x float> [ undef, %550 ], [ %655, %667 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  %565 = bitcast float addrspace(1)* %563 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %553, i8 addrspace(1)* noundef align 4 dereferenceable(32) %565, i64 32, i1 false) #9, !tbaa.struct !120
  %566 = bitcast float addrspace(1)* %560 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %554, i8 addrspace(1)* noundef align 4 dereferenceable(32) %566, i64 32, i1 false) #9, !tbaa.struct !120
  call void @air.wg.barrier(i32 2, i32 1) #8
  %567 = load i16, i16* %225, align 4, !tbaa !85
  %568 = sext i16 %567 to i64
  %569 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %568
  %570 = load i16, i16* %230, align 2, !tbaa !91
  %571 = sext i16 %570 to i64
  %572 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %571
  br label %573

573:                                              ; preds = %660, %558
  %574 = phi i32 [ 0, %558 ], [ %665, %660 ]
  %575 = phi float addrspace(3)* [ %572, %558 ], [ %662, %660 ]
  %576 = phi float addrspace(3)* [ %569, %558 ], [ %661, %660 ]
  %577 = phi <64 x float> [ %561, %558 ], [ %649, %660 ]
  %578 = phi <64 x float> [ %562, %558 ], [ %652, %660 ]
  %579 = phi <64 x float> [ %564, %558 ], [ %655, %660 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %580

580:                                              ; preds = %588, %573
  %581 = phi i32 [ 0, %573 ], [ %589, %588 ]
  %582 = shl nsw i32 %581, 4
  %583 = zext i32 %581 to i64
  %584 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %583
  %585 = zext i32 %582 to i64
  %586 = getelementptr inbounds float, float addrspace(3)* %576, i64 %585
  %587 = load <2 x float>, <2 x float>* %584, align 8
  br label %591

588:                                              ; preds = %591
  store <2 x float> %599, <2 x float>* %584, align 8
  %589 = add nuw nsw i32 %581, 1
  %590 = icmp eq i32 %589, 4
  br i1 %590, label %600, label %580, !llvm.loop !111

591:                                              ; preds = %591, %580
  %592 = phi i1 [ true, %580 ], [ false, %591 ]
  %593 = phi i32 [ 0, %580 ], [ 1, %591 ]
  %594 = phi <2 x float> [ %587, %580 ], [ %599, %591 ]
  %595 = mul nuw nsw i32 %593, 68
  %596 = zext i32 %595 to i64
  %597 = getelementptr inbounds float, float addrspace(3)* %586, i64 %596
  %598 = load float, float addrspace(3)* %597, align 4, !tbaa !100
  %599 = insertelement <2 x float> %594, float %598, i32 %593
  br i1 %592, label %591, label %588, !llvm.loop !112

600:                                              ; preds = %588
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %602

601:                                              ; preds = %610
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %621

602:                                              ; preds = %610, %600
  %603 = phi i32 [ 0, %600 ], [ %611, %610 ]
  %604 = zext i32 %603 to i64
  %605 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %604
  %606 = shl nsw i32 %603, 4
  %607 = zext i32 %606 to i64
  %608 = getelementptr inbounds float, float addrspace(3)* %575, i64 %607
  %609 = load <2 x float>, <2 x float>* %605, align 8
  br label %613

610:                                              ; preds = %613
  store <2 x float> %620, <2 x float>* %605, align 8
  %611 = add nuw nsw i32 %603, 1
  %612 = icmp eq i32 %611, 4
  br i1 %612, label %601, label %602, !llvm.loop !113

613:                                              ; preds = %613, %602
  %614 = phi i1 [ true, %602 ], [ false, %613 ]
  %615 = phi i32 [ 0, %602 ], [ 1, %613 ]
  %616 = phi <2 x float> [ %609, %602 ], [ %620, %613 ]
  %617 = zext i32 %615 to i64
  %618 = getelementptr inbounds float, float addrspace(3)* %608, i64 %617
  %619 = load float, float addrspace(3)* %618, align 4, !tbaa !100
  %620 = insertelement <2 x float> %616, float %619, i32 %615
  br i1 %614, label %613, label %610, !llvm.loop !114

621:                                              ; preds = %631, %601
  %622 = phi i32 [ 0, %601 ], [ %632, %631 ]
  %623 = phi <64 x float> [ %577, %601 ], [ %649, %631 ]
  %624 = phi <64 x float> [ %578, %601 ], [ %652, %631 ]
  %625 = phi <64 x float> [ %579, %601 ], [ %655, %631 ]
  %626 = and i32 %622, 1
  %627 = icmp eq i32 %626, 0
  %628 = shl nsw i32 %622, 2
  %629 = zext i32 %622 to i64
  %630 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %629
  br label %634

631:                                              ; preds = %634
  %632 = add nuw nsw i32 %622, 1
  %633 = icmp eq i32 %632, 4
  br i1 %633, label %660, label %621, !llvm.loop !115

634:                                              ; preds = %634, %621
  %635 = phi i16 [ 0, %621 ], [ %658, %634 ]
  %636 = phi <64 x float> [ %623, %621 ], [ %649, %634 ]
  %637 = phi <64 x float> [ %624, %621 ], [ %652, %634 ]
  %638 = phi <64 x float> [ %625, %621 ], [ %655, %634 ]
  %639 = sub nuw nsw i16 3, %635
  %640 = select i1 %627, i16 %635, i16 %639
  %641 = sext i16 %640 to i32
  %642 = add nsw i32 %628, %641
  %643 = sext i32 %642 to i64
  %644 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %643
  %645 = sext i16 %640 to i64
  %646 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %645
  %647 = load <2 x float>, <2 x float>* %630, align 8, !tbaa !84
  %648 = shufflevector <2 x float> %647, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %649 = shufflevector <64 x float> %648, <64 x float> %636, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %650 = load <2 x float>, <2 x float>* %646, align 8, !tbaa !84
  %651 = shufflevector <2 x float> %650, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %652 = shufflevector <64 x float> %651, <64 x float> %637, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %653 = load <2 x float>, <2 x float>* %644, align 8, !tbaa !84
  %654 = shufflevector <2 x float> %653, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %655 = shufflevector <64 x float> %654, <64 x float> %638, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %656 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %649, <64 x float> %652, <64 x float> %655) #8
  %657 = shufflevector <64 x float> %656, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %657, <2 x float>* %644, align 8, !tbaa !84
  %658 = add nuw nsw i16 %635, 1
  %659 = icmp eq i16 %658, 4
  br i1 %659, label %631, label %634, !llvm.loop !116

660:                                              ; preds = %631
  %661 = getelementptr inbounds float, float addrspace(3)* %576, i64 544
  %662 = getelementptr inbounds float, float addrspace(3)* %575, i64 544
  %663 = shl nsw i32 %574, 16
  %664 = add i32 %663, 524288
  %665 = ashr exact i32 %664, 16
  %666 = icmp slt i32 %664, 1048576
  br i1 %666, label %573, label %667, !llvm.loop !117

667:                                              ; preds = %660
  %668 = getelementptr inbounds float, float addrspace(1)* %563, i64 %551
  %669 = getelementptr inbounds float, float addrspace(1)* %560, i64 %552
  %670 = add nuw nsw i32 %559, 1
  %671 = icmp eq i32 %670, %287
  br i1 %671, label %555, label %558, !llvm.loop !121

672:                                              ; preds = %555
  %673 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %674 = icmp eq i8 %673, 0
  %675 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %676 = load i32, i32 addrspace(2)* %675, align 8, !tbaa !82
  %677 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %678 = load i32, i32 addrspace(2)* %677, align 4, !tbaa !83
  %679 = load i16, i16* %218, align 8, !tbaa !92
  %680 = sext i16 %679 to i32
  %681 = mul nsw i32 %676, %680
  %682 = load i16, i16* %219, align 2, !tbaa !93
  %683 = sext i16 %682 to i32
  %684 = mul nsw i32 %678, %683
  %685 = add nsw i32 %684, %681
  %686 = sext i32 %685 to i64
  %687 = getelementptr inbounds float, float addrspace(1)* %176, i64 %686
  %688 = shl i32 %676, 4
  br i1 %674, label %721, label %689

689:                                              ; preds = %693, %672
  %690 = phi i32 [ %694, %693 ], [ 0, %672 ]
  %691 = shl nsw i32 %690, 2
  %692 = mul i32 %688, %690
  br label %696

693:                                              ; preds = %703
  %694 = add nuw nsw i32 %690, 1
  %695 = icmp eq i32 %694, 4
  br i1 %695, label %752, label %689, !llvm.loop !122

696:                                              ; preds = %703, %689
  %697 = phi i32 [ 0, %689 ], [ %704, %703 ]
  %698 = add nuw nsw i32 %697, %691
  %699 = zext i32 %698 to i64
  %700 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %699
  %701 = shl i32 %697, 4
  %702 = load <2 x float>, <2 x float>* %700, align 8
  br label %706

703:                                              ; preds = %706
  store <2 x float> %720, <2 x float>* %700, align 8
  %704 = add nuw nsw i32 %697, 1
  %705 = icmp eq i32 %704, 4
  br i1 %705, label %693, label %696, !llvm.loop !123

706:                                              ; preds = %706, %696
  %707 = phi i1 [ true, %696 ], [ false, %706 ]
  %708 = phi i32 [ 0, %696 ], [ 1, %706 ]
  %709 = phi <2 x float> [ %702, %696 ], [ %720, %706 ]
  %710 = trunc i32 %708 to i16
  %711 = extractelement <2 x float> %709, i16 %710
  %712 = or i32 %708, %701
  %713 = mul i32 %712, %678
  %714 = add i32 %713, %692
  %715 = sext i32 %714 to i64
  %716 = getelementptr inbounds float, float addrspace(1)* %687, i64 %715
  %717 = load float, float addrspace(1)* %716, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  %718 = fmul float %544, %717
  %719 = call float @llvm.fmuladd.f32(float %711, float %543, float %718) #9
  %720 = insertelement <2 x float> %709, float %719, i16 %710
  br i1 %707, label %706, label %703, !llvm.loop !126

721:                                              ; preds = %725, %672
  %722 = phi i32 [ %726, %725 ], [ 0, %672 ]
  %723 = shl nsw i32 %722, 2
  %724 = mul i32 %688, %722
  br label %728

725:                                              ; preds = %735
  %726 = add nuw nsw i32 %722, 1
  %727 = icmp eq i32 %726, 4
  br i1 %727, label %752, label %721, !llvm.loop !127

728:                                              ; preds = %735, %721
  %729 = phi i32 [ 0, %721 ], [ %736, %735 ]
  %730 = add nuw nsw i32 %729, %723
  %731 = zext i32 %730 to i64
  %732 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %731
  %733 = shl i32 %729, 4
  %734 = load <2 x float>, <2 x float>* %732, align 8
  br label %738

735:                                              ; preds = %738
  store <2 x float> %751, <2 x float>* %732, align 8
  %736 = add nuw nsw i32 %729, 1
  %737 = icmp eq i32 %736, 4
  br i1 %737, label %725, label %728, !llvm.loop !128

738:                                              ; preds = %738, %728
  %739 = phi i1 [ true, %728 ], [ false, %738 ]
  %740 = phi i32 [ 0, %728 ], [ 1, %738 ]
  %741 = phi <2 x float> [ %734, %728 ], [ %751, %738 ]
  %742 = trunc i32 %740 to i16
  %743 = extractelement <2 x float> %741, i16 %742
  %744 = or i32 %740, %733
  %745 = mul i32 %744, %678
  %746 = add i32 %745, %724
  %747 = sext i32 %746 to i64
  %748 = getelementptr inbounds float, float addrspace(1)* %687, i64 %747
  %749 = load float, float addrspace(1)* %748, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  %750 = fadd float %743, %749
  %751 = insertelement <2 x float> %741, float %750, i16 %742
  br i1 %739, label %738, label %735, !llvm.loop !129

752:                                              ; preds = %725, %693, %555
  %753 = load i32, i32 addrspace(2)* %156, align 4, !tbaa !81, !alias.scope !50, !noalias !53
  %754 = load i16, i16* %218, align 8, !tbaa !92
  %755 = sext i16 %754 to i32
  %756 = mul nsw i32 %753, %755
  %757 = load i16, i16* %219, align 2, !tbaa !93
  %758 = sext i16 %757 to i32
  %759 = add nsw i32 %756, %758
  %760 = sext i32 %759 to i64
  %761 = getelementptr inbounds float, float addrspace(1)* %161, i64 %760
  br label %762

762:                                              ; preds = %766, %752
  %763 = phi i32 [ 0, %752 ], [ %767, %766 ]
  %764 = shl nsw i32 %763, 2
  %765 = mul i32 %763, %753
  br label %769

766:                                              ; preds = %769
  %767 = add nuw nsw i32 %763, 1
  %768 = icmp eq i32 %767, 4
  br i1 %768, label %2176, label %762, !llvm.loop !130

769:                                              ; preds = %769, %762
  %770 = phi i32 [ 0, %762 ], [ %782, %769 ]
  %771 = add nuw nsw i32 %770, %764
  %772 = zext i32 %771 to i64
  %773 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %772
  %774 = add i32 %770, %765
  %775 = shl i32 %774, 4
  %776 = sext i32 %775 to i64
  %777 = getelementptr inbounds float, float addrspace(1)* %761, i64 %776
  %778 = load <2 x float>, <2 x float>* %773, align 8, !tbaa !84
  %779 = extractelement <2 x float> %778, i64 0
  store float %779, float addrspace(1)* %777, align 4, !tbaa !100, !alias.scope !131, !noalias !132
  %780 = extractelement <2 x float> %778, i64 1
  %781 = getelementptr inbounds float, float addrspace(1)* %777, i64 1
  store float %780, float addrspace(1)* %781, align 4, !tbaa !100, !alias.scope !131, !noalias !132
  %782 = add nuw nsw i32 %770, 1
  %783 = icmp eq i32 %782, 4
  br i1 %783, label %766, label %769, !llvm.loop !133

784:                                              ; preds = %536
  %785 = icmp ne i8 %538, 0
  %786 = icmp eq i32 %272, 64
  %787 = select i1 %785, i1 true, i1 %786
  br i1 %787, label %788, label %1028

788:                                              ; preds = %784
  %789 = icmp ne i8 %537, 0
  %790 = icmp eq i32 %284, 64
  %791 = select i1 %789, i1 true, i1 %790
  br i1 %791, label %792, label %1028

792:                                              ; preds = %788
  %793 = icmp sgt i32 %287, 0
  br i1 %793, label %794, label %913

794:                                              ; preds = %792
  %795 = sext i32 %236 to i64
  %796 = sext i32 %255 to i64
  %797 = bitcast float addrspace(3)* %248 to i8 addrspace(3)*
  %798 = bitcast float addrspace(3)* %257 to i8 addrspace(3)*
  br label %799

799:                                              ; preds = %908, %794
  %800 = phi i32 [ 0, %794 ], [ %911, %908 ]
  %801 = phi <64 x float> [ undef, %794 ], [ %890, %908 ]
  %802 = phi float addrspace(1)* [ %540, %794 ], [ %910, %908 ]
  %803 = phi <64 x float> [ undef, %794 ], [ %893, %908 ]
  %804 = phi <64 x float> [ undef, %794 ], [ %896, %908 ]
  %805 = phi float addrspace(1)* [ %539, %794 ], [ %909, %908 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  %806 = bitcast float addrspace(1)* %805 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %797, i8 addrspace(1)* noundef align 4 dereferenceable(32) %806, i64 32, i1 false) #9, !tbaa.struct !120
  %807 = bitcast float addrspace(1)* %802 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %798, i8 addrspace(1)* noundef align 4 dereferenceable(32) %807, i64 32, i1 false) #9, !tbaa.struct !120
  call void @air.wg.barrier(i32 2, i32 1) #8
  %808 = load i16, i16* %225, align 4, !tbaa !85
  %809 = sext i16 %808 to i64
  %810 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %809
  %811 = load i16, i16* %230, align 2, !tbaa !91
  %812 = sext i16 %811 to i64
  %813 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %812
  br label %814

814:                                              ; preds = %901, %799
  %815 = phi i32 [ 0, %799 ], [ %906, %901 ]
  %816 = phi float addrspace(3)* [ %813, %799 ], [ %903, %901 ]
  %817 = phi float addrspace(3)* [ %810, %799 ], [ %902, %901 ]
  %818 = phi <64 x float> [ %801, %799 ], [ %890, %901 ]
  %819 = phi <64 x float> [ %803, %799 ], [ %893, %901 ]
  %820 = phi <64 x float> [ %804, %799 ], [ %896, %901 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %821

821:                                              ; preds = %829, %814
  %822 = phi i32 [ 0, %814 ], [ %830, %829 ]
  %823 = shl nsw i32 %822, 4
  %824 = zext i32 %822 to i64
  %825 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %824
  %826 = zext i32 %823 to i64
  %827 = getelementptr inbounds float, float addrspace(3)* %817, i64 %826
  %828 = load <2 x float>, <2 x float>* %825, align 8
  br label %832

829:                                              ; preds = %832
  store <2 x float> %840, <2 x float>* %825, align 8
  %830 = add nuw nsw i32 %822, 1
  %831 = icmp eq i32 %830, 4
  br i1 %831, label %841, label %821, !llvm.loop !111

832:                                              ; preds = %832, %821
  %833 = phi i1 [ true, %821 ], [ false, %832 ]
  %834 = phi i32 [ 0, %821 ], [ 1, %832 ]
  %835 = phi <2 x float> [ %828, %821 ], [ %840, %832 ]
  %836 = mul nuw nsw i32 %834, 68
  %837 = zext i32 %836 to i64
  %838 = getelementptr inbounds float, float addrspace(3)* %827, i64 %837
  %839 = load float, float addrspace(3)* %838, align 4, !tbaa !100
  %840 = insertelement <2 x float> %835, float %839, i32 %834
  br i1 %833, label %832, label %829, !llvm.loop !112

841:                                              ; preds = %829
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %843

842:                                              ; preds = %851
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %862

843:                                              ; preds = %851, %841
  %844 = phi i32 [ 0, %841 ], [ %852, %851 ]
  %845 = zext i32 %844 to i64
  %846 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %845
  %847 = shl nsw i32 %844, 4
  %848 = zext i32 %847 to i64
  %849 = getelementptr inbounds float, float addrspace(3)* %816, i64 %848
  %850 = load <2 x float>, <2 x float>* %846, align 8
  br label %854

851:                                              ; preds = %854
  store <2 x float> %861, <2 x float>* %846, align 8
  %852 = add nuw nsw i32 %844, 1
  %853 = icmp eq i32 %852, 4
  br i1 %853, label %842, label %843, !llvm.loop !113

854:                                              ; preds = %854, %843
  %855 = phi i1 [ true, %843 ], [ false, %854 ]
  %856 = phi i32 [ 0, %843 ], [ 1, %854 ]
  %857 = phi <2 x float> [ %850, %843 ], [ %861, %854 ]
  %858 = zext i32 %856 to i64
  %859 = getelementptr inbounds float, float addrspace(3)* %849, i64 %858
  %860 = load float, float addrspace(3)* %859, align 4, !tbaa !100
  %861 = insertelement <2 x float> %857, float %860, i32 %856
  br i1 %855, label %854, label %851, !llvm.loop !114

862:                                              ; preds = %872, %842
  %863 = phi i32 [ 0, %842 ], [ %873, %872 ]
  %864 = phi <64 x float> [ %818, %842 ], [ %890, %872 ]
  %865 = phi <64 x float> [ %819, %842 ], [ %893, %872 ]
  %866 = phi <64 x float> [ %820, %842 ], [ %896, %872 ]
  %867 = and i32 %863, 1
  %868 = icmp eq i32 %867, 0
  %869 = shl nsw i32 %863, 2
  %870 = zext i32 %863 to i64
  %871 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %870
  br label %875

872:                                              ; preds = %875
  %873 = add nuw nsw i32 %863, 1
  %874 = icmp eq i32 %873, 4
  br i1 %874, label %901, label %862, !llvm.loop !115

875:                                              ; preds = %875, %862
  %876 = phi i16 [ 0, %862 ], [ %899, %875 ]
  %877 = phi <64 x float> [ %864, %862 ], [ %890, %875 ]
  %878 = phi <64 x float> [ %865, %862 ], [ %893, %875 ]
  %879 = phi <64 x float> [ %866, %862 ], [ %896, %875 ]
  %880 = sub nuw nsw i16 3, %876
  %881 = select i1 %868, i16 %876, i16 %880
  %882 = sext i16 %881 to i32
  %883 = add nsw i32 %869, %882
  %884 = sext i32 %883 to i64
  %885 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %884
  %886 = sext i16 %881 to i64
  %887 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %886
  %888 = load <2 x float>, <2 x float>* %871, align 8, !tbaa !84
  %889 = shufflevector <2 x float> %888, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %890 = shufflevector <64 x float> %889, <64 x float> %877, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %891 = load <2 x float>, <2 x float>* %887, align 8, !tbaa !84
  %892 = shufflevector <2 x float> %891, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %893 = shufflevector <64 x float> %892, <64 x float> %878, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %894 = load <2 x float>, <2 x float>* %885, align 8, !tbaa !84
  %895 = shufflevector <2 x float> %894, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %896 = shufflevector <64 x float> %895, <64 x float> %879, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %897 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %890, <64 x float> %893, <64 x float> %896) #8
  %898 = shufflevector <64 x float> %897, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %898, <2 x float>* %885, align 8, !tbaa !84
  %899 = add nuw nsw i16 %876, 1
  %900 = icmp eq i16 %899, 4
  br i1 %900, label %872, label %875, !llvm.loop !116

901:                                              ; preds = %872
  %902 = getelementptr inbounds float, float addrspace(3)* %817, i64 544
  %903 = getelementptr inbounds float, float addrspace(3)* %816, i64 544
  %904 = shl nsw i32 %815, 16
  %905 = add i32 %904, 524288
  %906 = ashr exact i32 %905, 16
  %907 = icmp slt i32 %905, 1048576
  br i1 %907, label %814, label %908, !llvm.loop !117

908:                                              ; preds = %901
  %909 = getelementptr inbounds float, float addrspace(1)* %805, i64 %795
  %910 = getelementptr inbounds float, float addrspace(1)* %802, i64 %796
  %911 = add nuw nsw i32 %800, 1
  %912 = icmp eq i32 %911, %287
  br i1 %912, label %913, label %799, !llvm.loop !134

913:                                              ; preds = %908, %792
  %914 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %915 = icmp eq i8 %914, 0
  br i1 %915, label %996, label %916

916:                                              ; preds = %913
  %917 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %918 = icmp eq i8 %917, 0
  %919 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %920 = load i32, i32 addrspace(2)* %919, align 8, !tbaa !82
  %921 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %922 = load i32, i32 addrspace(2)* %921, align 4, !tbaa !83
  %923 = load i16, i16* %218, align 8, !tbaa !92
  %924 = sext i16 %923 to i32
  %925 = mul nsw i32 %920, %924
  %926 = load i16, i16* %219, align 2, !tbaa !93
  %927 = sext i16 %926 to i32
  %928 = mul nsw i32 %922, %927
  %929 = add nsw i32 %928, %925
  %930 = sext i32 %929 to i64
  %931 = getelementptr inbounds float, float addrspace(1)* %176, i64 %930
  %932 = shl i32 %920, 4
  br i1 %918, label %965, label %933

933:                                              ; preds = %937, %916
  %934 = phi i32 [ %938, %937 ], [ 0, %916 ]
  %935 = shl nsw i32 %934, 2
  %936 = mul i32 %932, %934
  br label %940

937:                                              ; preds = %947
  %938 = add nuw nsw i32 %934, 1
  %939 = icmp eq i32 %938, 4
  br i1 %939, label %996, label %933, !llvm.loop !122

940:                                              ; preds = %947, %933
  %941 = phi i32 [ 0, %933 ], [ %948, %947 ]
  %942 = add nuw nsw i32 %941, %935
  %943 = zext i32 %942 to i64
  %944 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %943
  %945 = shl i32 %941, 4
  %946 = load <2 x float>, <2 x float>* %944, align 8
  br label %950

947:                                              ; preds = %950
  store <2 x float> %964, <2 x float>* %944, align 8
  %948 = add nuw nsw i32 %941, 1
  %949 = icmp eq i32 %948, 4
  br i1 %949, label %937, label %940, !llvm.loop !123

950:                                              ; preds = %950, %940
  %951 = phi i1 [ true, %940 ], [ false, %950 ]
  %952 = phi i32 [ 0, %940 ], [ 1, %950 ]
  %953 = phi <2 x float> [ %946, %940 ], [ %964, %950 ]
  %954 = trunc i32 %952 to i16
  %955 = extractelement <2 x float> %953, i16 %954
  %956 = or i32 %952, %945
  %957 = mul i32 %956, %922
  %958 = add i32 %957, %936
  %959 = sext i32 %958 to i64
  %960 = getelementptr inbounds float, float addrspace(1)* %931, i64 %959
  %961 = load float, float addrspace(1)* %960, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  %962 = fmul float %544, %961
  %963 = call float @llvm.fmuladd.f32(float %955, float %543, float %962) #9
  %964 = insertelement <2 x float> %953, float %963, i16 %954
  br i1 %951, label %950, label %947, !llvm.loop !126

965:                                              ; preds = %969, %916
  %966 = phi i32 [ %970, %969 ], [ 0, %916 ]
  %967 = shl nsw i32 %966, 2
  %968 = mul i32 %932, %966
  br label %972

969:                                              ; preds = %979
  %970 = add nuw nsw i32 %966, 1
  %971 = icmp eq i32 %970, 4
  br i1 %971, label %996, label %965, !llvm.loop !127

972:                                              ; preds = %979, %965
  %973 = phi i32 [ 0, %965 ], [ %980, %979 ]
  %974 = add nuw nsw i32 %973, %967
  %975 = zext i32 %974 to i64
  %976 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %975
  %977 = shl i32 %973, 4
  %978 = load <2 x float>, <2 x float>* %976, align 8
  br label %982

979:                                              ; preds = %982
  store <2 x float> %995, <2 x float>* %976, align 8
  %980 = add nuw nsw i32 %973, 1
  %981 = icmp eq i32 %980, 4
  br i1 %981, label %969, label %972, !llvm.loop !128

982:                                              ; preds = %982, %972
  %983 = phi i1 [ true, %972 ], [ false, %982 ]
  %984 = phi i32 [ 0, %972 ], [ 1, %982 ]
  %985 = phi <2 x float> [ %978, %972 ], [ %995, %982 ]
  %986 = trunc i32 %984 to i16
  %987 = extractelement <2 x float> %985, i16 %986
  %988 = or i32 %984, %977
  %989 = mul i32 %988, %922
  %990 = add i32 %989, %968
  %991 = sext i32 %990 to i64
  %992 = getelementptr inbounds float, float addrspace(1)* %931, i64 %991
  %993 = load float, float addrspace(1)* %992, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  %994 = fadd float %987, %993
  %995 = insertelement <2 x float> %985, float %994, i16 %986
  br i1 %983, label %982, label %979, !llvm.loop !129

996:                                              ; preds = %969, %937, %913
  %997 = load i32, i32 addrspace(2)* %156, align 4, !tbaa !81, !alias.scope !50, !noalias !53
  %998 = load i16, i16* %218, align 8, !tbaa !92
  %999 = sext i16 %998 to i32
  %1000 = mul nsw i32 %997, %999
  %1001 = load i16, i16* %219, align 2, !tbaa !93
  %1002 = sext i16 %1001 to i32
  %1003 = add nsw i32 %1000, %1002
  %1004 = sext i32 %1003 to i64
  %1005 = getelementptr inbounds float, float addrspace(1)* %161, i64 %1004
  br label %1006

1006:                                             ; preds = %1010, %996
  %1007 = phi i32 [ 0, %996 ], [ %1011, %1010 ]
  %1008 = shl nsw i32 %1007, 2
  %1009 = mul i32 %1007, %997
  br label %1013

1010:                                             ; preds = %1013
  %1011 = add nuw nsw i32 %1007, 1
  %1012 = icmp eq i32 %1011, 4
  br i1 %1012, label %2176, label %1006, !llvm.loop !130

1013:                                             ; preds = %1013, %1006
  %1014 = phi i32 [ 0, %1006 ], [ %1026, %1013 ]
  %1015 = add nuw nsw i32 %1014, %1008
  %1016 = zext i32 %1015 to i64
  %1017 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1016
  %1018 = add i32 %1014, %1009
  %1019 = shl i32 %1018, 4
  %1020 = sext i32 %1019 to i64
  %1021 = getelementptr inbounds float, float addrspace(1)* %1005, i64 %1020
  %1022 = load <2 x float>, <2 x float>* %1017, align 8, !tbaa !84
  %1023 = extractelement <2 x float> %1022, i64 0
  store float %1023, float addrspace(1)* %1021, align 4, !tbaa !100, !alias.scope !131, !noalias !132
  %1024 = extractelement <2 x float> %1022, i64 1
  %1025 = getelementptr inbounds float, float addrspace(1)* %1021, i64 1
  store float %1024, float addrspace(1)* %1025, align 4, !tbaa !100, !alias.scope !131, !noalias !132
  %1026 = add nuw nsw i32 %1014, 1
  %1027 = icmp eq i32 %1026, 4
  br i1 %1027, label %1010, label %1013, !llvm.loop !133

1028:                                             ; preds = %788, %784
  %1029 = icmp ne i8 %537, 0
  %1030 = icmp eq i32 %284, 64
  %1031 = select i1 %1029, i1 true, i1 %1030
  %1032 = icmp sgt i32 %287, 0
  br i1 %1031, label %1033, label %1394

1033:                                             ; preds = %1028
  br i1 %1032, label %1034, label %1214

1034:                                             ; preds = %1033
  %1035 = insertelement <2 x i16> <i16 poison, i16 16>, i16 %273, i64 0
  %1036 = insertelement <2 x i16> undef, i16 %242, i64 0
  %1037 = insertelement <2 x i16> %1036, i16 %240, i64 1
  %1038 = sub <2 x i16> %1035, %1037
  %1039 = extractelement <2 x i16> %1038, i64 0
  %1040 = icmp slt i16 %1039, 1
  %1041 = extractelement <2 x i16> %1038, i64 1
  %1042 = icmp slt i16 %1041, 1
  %1043 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 0
  %1044 = bitcast [8 x float]* %32 to i8*
  %1045 = sext i32 %236 to i64
  %1046 = sext i32 %255 to i64
  %1047 = select i1 %1040, i1 true, i1 %1042
  %1048 = bitcast float addrspace(3)* %257 to i8 addrspace(3)*
  br label %1049

1049:                                             ; preds = %1209, %1034
  %1050 = phi i32 [ 0, %1034 ], [ %1212, %1209 ]
  %1051 = phi <64 x float> [ undef, %1034 ], [ %1191, %1209 ]
  %1052 = phi <64 x float> [ undef, %1034 ], [ %1194, %1209 ]
  %1053 = phi <64 x float> [ undef, %1034 ], [ %1197, %1209 ]
  %1054 = phi float addrspace(1)* [ %540, %1034 ], [ %1211, %1209 ]
  %1055 = phi float addrspace(1)* [ %539, %1034 ], [ %1210, %1209 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  br i1 %1047, label %1056, label %1062

1056:                                             ; preds = %1056, %1049
  %1057 = phi i32 [ %1060, %1056 ], [ 0, %1049 ]
  %1058 = zext i32 %1057 to i64
  %1059 = getelementptr inbounds float, float addrspace(3)* %248, i64 %1058
  store float 0.000000e+00, float addrspace(3)* %1059, align 4, !tbaa !100
  %1060 = add nuw nsw i32 %1057, 1
  %1061 = icmp eq i32 %1060, 8
  br i1 %1061, label %1107, label %1056, !llvm.loop !101

1062:                                             ; preds = %1049
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1043) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1044) #9
  br label %1063

1063:                                             ; preds = %1063, %1062
  %1064 = phi i16 [ 0, %1062 ], [ %1069, %1063 ]
  %1065 = icmp slt i16 %1064, %1039
  %1066 = zext i16 %1064 to i64
  %1067 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 %1066
  %1068 = zext i1 %1065 to i8
  store i8 %1068, i8* %1067, align 1, !tbaa !41
  %1069 = add nuw nsw i16 %1064, 1
  %1070 = icmp eq i16 %1069, 8
  br i1 %1070, label %1071, label %1063, !llvm.loop !103

1071:                                             ; preds = %1071, %1063
  %1072 = phi i32 [ %1082, %1071 ], [ 0, %1063 ]
  %1073 = zext i32 %1072 to i64
  %1074 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 %1073
  %1075 = load i8, i8* %1074, align 1, !tbaa !41, !range !45
  %1076 = icmp eq i8 %1075, 0
  %1077 = zext i32 %1072 to i64
  %1078 = select i1 %1076, i64 0, i64 %1077
  %1079 = getelementptr inbounds float, float addrspace(1)* %1055, i64 %1078
  %1080 = load float, float addrspace(1)* %1079, align 4, !tbaa !100, !alias.scope !104, !noalias !105
  %1081 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1073
  store float %1080, float* %1081, align 4, !tbaa !100
  %1082 = add nuw nsw i32 %1072, 1
  %1083 = icmp eq i32 %1082, 8
  br i1 %1083, label %1084, label %1071, !llvm.loop !106

1084:                                             ; preds = %1093, %1071
  %1085 = phi i16 [ %1096, %1093 ], [ 0, %1071 ]
  %1086 = zext i16 %1085 to i64
  %1087 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 %1086
  %1088 = load i8, i8* %1087, align 1, !tbaa !41, !range !45
  %1089 = icmp eq i8 %1088, 0
  br i1 %1089, label %1093, label %1090

1090:                                             ; preds = %1084
  %1091 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1086
  %1092 = load float, float* %1091, align 4, !tbaa !100
  br label %1093

1093:                                             ; preds = %1090, %1084
  %1094 = phi float [ %1092, %1090 ], [ 0.000000e+00, %1084 ]
  %1095 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1086
  store float %1094, float* %1095, align 4, !tbaa !100
  %1096 = add nuw nsw i16 %1085, 1
  %1097 = icmp eq i16 %1096, 8
  br i1 %1097, label %1099, label %1084, !llvm.loop !107

1098:                                             ; preds = %1099
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1044) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1043) #9
  br label %1107

1099:                                             ; preds = %1099, %1093
  %1100 = phi i32 [ %1105, %1099 ], [ 0, %1093 ]
  %1101 = zext i32 %1100 to i64
  %1102 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1101
  %1103 = load float, float* %1102, align 4, !tbaa !100
  %1104 = getelementptr inbounds float, float addrspace(3)* %248, i64 %1101
  store float %1103, float addrspace(3)* %1104, align 4, !tbaa !100
  %1105 = add nuw nsw i32 %1100, 1
  %1106 = icmp eq i32 %1105, 8
  br i1 %1106, label %1098, label %1099, !llvm.loop !108

1107:                                             ; preds = %1098, %1056
  %1108 = bitcast float addrspace(1)* %1054 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %1048, i8 addrspace(1)* noundef align 4 dereferenceable(32) %1108, i64 32, i1 false) #9, !tbaa.struct !120
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1109 = load i16, i16* %225, align 4, !tbaa !85
  %1110 = sext i16 %1109 to i64
  %1111 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %1110
  %1112 = load i16, i16* %230, align 2, !tbaa !91
  %1113 = sext i16 %1112 to i64
  %1114 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %1113
  br label %1115

1115:                                             ; preds = %1202, %1107
  %1116 = phi i32 [ 0, %1107 ], [ %1207, %1202 ]
  %1117 = phi float addrspace(3)* [ %1114, %1107 ], [ %1204, %1202 ]
  %1118 = phi float addrspace(3)* [ %1111, %1107 ], [ %1203, %1202 ]
  %1119 = phi <64 x float> [ %1051, %1107 ], [ %1191, %1202 ]
  %1120 = phi <64 x float> [ %1052, %1107 ], [ %1194, %1202 ]
  %1121 = phi <64 x float> [ %1053, %1107 ], [ %1197, %1202 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1122

1122:                                             ; preds = %1130, %1115
  %1123 = phi i32 [ 0, %1115 ], [ %1131, %1130 ]
  %1124 = shl nsw i32 %1123, 4
  %1125 = zext i32 %1123 to i64
  %1126 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1125
  %1127 = zext i32 %1124 to i64
  %1128 = getelementptr inbounds float, float addrspace(3)* %1118, i64 %1127
  %1129 = load <2 x float>, <2 x float>* %1126, align 8
  br label %1133

1130:                                             ; preds = %1133
  store <2 x float> %1141, <2 x float>* %1126, align 8
  %1131 = add nuw nsw i32 %1123, 1
  %1132 = icmp eq i32 %1131, 4
  br i1 %1132, label %1142, label %1122, !llvm.loop !111

1133:                                             ; preds = %1133, %1122
  %1134 = phi i1 [ true, %1122 ], [ false, %1133 ]
  %1135 = phi i32 [ 0, %1122 ], [ 1, %1133 ]
  %1136 = phi <2 x float> [ %1129, %1122 ], [ %1141, %1133 ]
  %1137 = mul nuw nsw i32 %1135, 68
  %1138 = zext i32 %1137 to i64
  %1139 = getelementptr inbounds float, float addrspace(3)* %1128, i64 %1138
  %1140 = load float, float addrspace(3)* %1139, align 4, !tbaa !100
  %1141 = insertelement <2 x float> %1136, float %1140, i32 %1135
  br i1 %1134, label %1133, label %1130, !llvm.loop !112

1142:                                             ; preds = %1130
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1144

1143:                                             ; preds = %1152
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1163

1144:                                             ; preds = %1152, %1142
  %1145 = phi i32 [ 0, %1142 ], [ %1153, %1152 ]
  %1146 = zext i32 %1145 to i64
  %1147 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1146
  %1148 = shl nsw i32 %1145, 4
  %1149 = zext i32 %1148 to i64
  %1150 = getelementptr inbounds float, float addrspace(3)* %1117, i64 %1149
  %1151 = load <2 x float>, <2 x float>* %1147, align 8
  br label %1155

1152:                                             ; preds = %1155
  store <2 x float> %1162, <2 x float>* %1147, align 8
  %1153 = add nuw nsw i32 %1145, 1
  %1154 = icmp eq i32 %1153, 4
  br i1 %1154, label %1143, label %1144, !llvm.loop !113

1155:                                             ; preds = %1155, %1144
  %1156 = phi i1 [ true, %1144 ], [ false, %1155 ]
  %1157 = phi i32 [ 0, %1144 ], [ 1, %1155 ]
  %1158 = phi <2 x float> [ %1151, %1144 ], [ %1162, %1155 ]
  %1159 = zext i32 %1157 to i64
  %1160 = getelementptr inbounds float, float addrspace(3)* %1150, i64 %1159
  %1161 = load float, float addrspace(3)* %1160, align 4, !tbaa !100
  %1162 = insertelement <2 x float> %1158, float %1161, i32 %1157
  br i1 %1156, label %1155, label %1152, !llvm.loop !114

1163:                                             ; preds = %1173, %1143
  %1164 = phi i32 [ 0, %1143 ], [ %1174, %1173 ]
  %1165 = phi <64 x float> [ %1119, %1143 ], [ %1191, %1173 ]
  %1166 = phi <64 x float> [ %1120, %1143 ], [ %1194, %1173 ]
  %1167 = phi <64 x float> [ %1121, %1143 ], [ %1197, %1173 ]
  %1168 = and i32 %1164, 1
  %1169 = icmp eq i32 %1168, 0
  %1170 = shl nsw i32 %1164, 2
  %1171 = zext i32 %1164 to i64
  %1172 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1171
  br label %1176

1173:                                             ; preds = %1176
  %1174 = add nuw nsw i32 %1164, 1
  %1175 = icmp eq i32 %1174, 4
  br i1 %1175, label %1202, label %1163, !llvm.loop !115

1176:                                             ; preds = %1176, %1163
  %1177 = phi i16 [ 0, %1163 ], [ %1200, %1176 ]
  %1178 = phi <64 x float> [ %1165, %1163 ], [ %1191, %1176 ]
  %1179 = phi <64 x float> [ %1166, %1163 ], [ %1194, %1176 ]
  %1180 = phi <64 x float> [ %1167, %1163 ], [ %1197, %1176 ]
  %1181 = sub nuw nsw i16 3, %1177
  %1182 = select i1 %1169, i16 %1177, i16 %1181
  %1183 = sext i16 %1182 to i32
  %1184 = add nsw i32 %1170, %1183
  %1185 = sext i32 %1184 to i64
  %1186 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1185
  %1187 = sext i16 %1182 to i64
  %1188 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1187
  %1189 = load <2 x float>, <2 x float>* %1172, align 8, !tbaa !84
  %1190 = shufflevector <2 x float> %1189, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1191 = shufflevector <64 x float> %1190, <64 x float> %1178, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1192 = load <2 x float>, <2 x float>* %1188, align 8, !tbaa !84
  %1193 = shufflevector <2 x float> %1192, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1194 = shufflevector <64 x float> %1193, <64 x float> %1179, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1195 = load <2 x float>, <2 x float>* %1186, align 8, !tbaa !84
  %1196 = shufflevector <2 x float> %1195, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1197 = shufflevector <64 x float> %1196, <64 x float> %1180, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1198 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %1191, <64 x float> %1194, <64 x float> %1197) #8
  %1199 = shufflevector <64 x float> %1198, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %1199, <2 x float>* %1186, align 8, !tbaa !84
  %1200 = add nuw nsw i16 %1177, 1
  %1201 = icmp eq i16 %1200, 4
  br i1 %1201, label %1173, label %1176, !llvm.loop !116

1202:                                             ; preds = %1173
  %1203 = getelementptr inbounds float, float addrspace(3)* %1118, i64 544
  %1204 = getelementptr inbounds float, float addrspace(3)* %1117, i64 544
  %1205 = shl nsw i32 %1116, 16
  %1206 = add i32 %1205, 524288
  %1207 = ashr exact i32 %1206, 16
  %1208 = icmp slt i32 %1206, 1048576
  br i1 %1208, label %1115, label %1209, !llvm.loop !117

1209:                                             ; preds = %1202
  %1210 = getelementptr inbounds float, float addrspace(1)* %1055, i64 %1045
  %1211 = getelementptr inbounds float, float addrspace(1)* %1054, i64 %1046
  %1212 = add nuw nsw i32 %1050, 1
  %1213 = icmp eq i32 %1212, %287
  br i1 %1213, label %1214, label %1049, !llvm.loop !135

1214:                                             ; preds = %1209, %1033
  %1215 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %1216 = icmp eq i8 %1215, 0
  br i1 %1216, label %1217, label %1220

1217:                                             ; preds = %1214
  %1218 = insertelement <2 x i16> undef, i16 %285, i64 0
  %1219 = insertelement <2 x i16> %1218, i16 %273, i64 1
  br label %1340

1220:                                             ; preds = %1214
  %1221 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %1222 = icmp eq i8 %1221, 0
  %1223 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %1224 = load i32, i32 addrspace(2)* %1223, align 8, !tbaa !82
  %1225 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %1226 = load i32, i32 addrspace(2)* %1225, align 4, !tbaa !83
  %1227 = insertelement <2 x i16> undef, i16 %285, i64 0
  %1228 = insertelement <2 x i16> %1227, i16 %273, i64 1
  %1229 = load i16, i16* %218, align 8, !tbaa !92
  %1230 = sext i16 %1229 to i32
  %1231 = mul nsw i32 %1224, %1230
  %1232 = load i16, i16* %219, align 2, !tbaa !93
  %1233 = sext i16 %1232 to i32
  %1234 = mul nsw i32 %1226, %1233
  %1235 = add nsw i32 %1234, %1231
  %1236 = sext i32 %1235 to i64
  %1237 = getelementptr inbounds float, float addrspace(1)* %176, i64 %1236
  %1238 = insertelement <2 x i16> undef, i16 %1232, i64 0
  %1239 = insertelement <2 x i16> %1238, i16 %1229, i64 1
  %1240 = sub <2 x i16> %1228, %1239
  %1241 = extractelement <2 x i16> %1240, i64 0
  %1242 = sext i16 %1241 to i32
  %1243 = icmp slt i16 %1241, 1
  %1244 = extractelement <2 x i16> %1240, i64 1
  %1245 = icmp slt i16 %1244, 1
  %1246 = select i1 %1243, i1 true, i1 %1245
  br i1 %1222, label %1294, label %1247

1247:                                             ; preds = %1220
  br i1 %1246, label %1340, label %1248

1248:                                             ; preds = %1247
  %1249 = bitcast i64* %25 to i8*
  %1250 = shl i32 %1224, 4
  br label %1251

1251:                                             ; preds = %1255, %1248
  %1252 = phi i32 [ 0, %1248 ], [ %1256, %1255 ]
  %1253 = shl nsw i32 %1252, 2
  %1254 = mul i32 %1250, %1252
  br label %1258

1255:                                             ; preds = %1280
  %1256 = add nuw nsw i32 %1252, 1
  %1257 = icmp eq i32 %1256, 4
  br i1 %1257, label %1340, label %1251, !llvm.loop !136

1258:                                             ; preds = %1280, %1251
  %1259 = phi i32 [ 0, %1251 ], [ %1281, %1280 ]
  %1260 = add nuw nsw i32 %1259, %1253
  %1261 = zext i32 %1260 to i64
  %1262 = shl nsw i32 %1259, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1249) #9
  store i64 0, i64* %25, align 8
  br label %1266

1263:                                             ; preds = %1279
  %1264 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1261
  %1265 = load <2 x float>, <2 x float>* %1264, align 8
  br label %1283

1266:                                             ; preds = %1279, %1258
  %1267 = phi i1 [ true, %1258 ], [ false, %1279 ]
  %1268 = phi i32 [ 0, %1258 ], [ 1, %1279 ]
  %1269 = or i32 %1268, %1262
  %1270 = icmp slt i32 %1269, %1242
  br i1 %1270, label %1271, label %1279

1271:                                             ; preds = %1266
  %1272 = zext i32 %1268 to i64
  %1273 = getelementptr inbounds [2 x float], [2 x float]* %26, i64 0, i64 %1272
  %1274 = mul i32 %1269, %1226
  %1275 = add i32 %1274, %1254
  %1276 = sext i32 %1275 to i64
  %1277 = getelementptr inbounds float, float addrspace(1)* %1237, i64 %1276
  %1278 = load float, float addrspace(1)* %1277, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  store float %1278, float* %1273, align 4, !tbaa !100
  br label %1279

1279:                                             ; preds = %1271, %1266
  br i1 %1267, label %1266, label %1263, !llvm.loop !137

1280:                                             ; preds = %1283
  store <2 x float> %1293, <2 x float>* %1264, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1249) #9
  %1281 = add nuw nsw i32 %1259, 1
  %1282 = icmp eq i32 %1281, 4
  br i1 %1282, label %1255, label %1258, !llvm.loop !138

1283:                                             ; preds = %1283, %1263
  %1284 = phi i1 [ true, %1263 ], [ false, %1283 ]
  %1285 = phi i16 [ 0, %1263 ], [ 1, %1283 ]
  %1286 = phi <2 x float> [ %1265, %1263 ], [ %1293, %1283 ]
  %1287 = extractelement <2 x float> %1286, i16 %1285
  %1288 = zext i16 %1285 to i64
  %1289 = getelementptr inbounds [2 x float], [2 x float]* %26, i64 0, i64 %1288
  %1290 = load float, float* %1289, align 4, !tbaa !100
  %1291 = fmul float %544, %1290
  %1292 = call float @llvm.fmuladd.f32(float %1287, float %543, float %1291) #9
  %1293 = insertelement <2 x float> %1286, float %1292, i16 %1285
  br i1 %1284, label %1283, label %1280, !llvm.loop !139

1294:                                             ; preds = %1220
  br i1 %1246, label %1340, label %1295

1295:                                             ; preds = %1294
  %1296 = bitcast i64* %19 to i8*
  %1297 = shl i32 %1224, 4
  br label %1298

1298:                                             ; preds = %1302, %1295
  %1299 = phi i32 [ 0, %1295 ], [ %1303, %1302 ]
  %1300 = shl nsw i32 %1299, 2
  %1301 = mul i32 %1297, %1299
  br label %1305

1302:                                             ; preds = %1327
  %1303 = add nuw nsw i32 %1299, 1
  %1304 = icmp eq i32 %1303, 4
  br i1 %1304, label %1340, label %1298, !llvm.loop !140

1305:                                             ; preds = %1327, %1298
  %1306 = phi i32 [ 0, %1298 ], [ %1328, %1327 ]
  %1307 = add nuw nsw i32 %1306, %1300
  %1308 = zext i32 %1307 to i64
  %1309 = shl nsw i32 %1306, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1296) #9
  store i64 0, i64* %19, align 8
  br label %1313

1310:                                             ; preds = %1326
  %1311 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1308
  %1312 = load <2 x float>, <2 x float>* %1311, align 8
  br label %1330

1313:                                             ; preds = %1326, %1305
  %1314 = phi i1 [ true, %1305 ], [ false, %1326 ]
  %1315 = phi i32 [ 0, %1305 ], [ 1, %1326 ]
  %1316 = or i32 %1315, %1309
  %1317 = icmp slt i32 %1316, %1242
  br i1 %1317, label %1318, label %1326

1318:                                             ; preds = %1313
  %1319 = zext i32 %1315 to i64
  %1320 = getelementptr inbounds [2 x float], [2 x float]* %20, i64 0, i64 %1319
  %1321 = mul i32 %1316, %1226
  %1322 = add i32 %1321, %1301
  %1323 = sext i32 %1322 to i64
  %1324 = getelementptr inbounds float, float addrspace(1)* %1237, i64 %1323
  %1325 = load float, float addrspace(1)* %1324, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  store float %1325, float* %1320, align 4, !tbaa !100
  br label %1326

1326:                                             ; preds = %1318, %1313
  br i1 %1314, label %1313, label %1310, !llvm.loop !141

1327:                                             ; preds = %1330
  store <2 x float> %1339, <2 x float>* %1311, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1296) #9
  %1328 = add nuw nsw i32 %1306, 1
  %1329 = icmp eq i32 %1328, 4
  br i1 %1329, label %1302, label %1305, !llvm.loop !142

1330:                                             ; preds = %1330, %1310
  %1331 = phi i1 [ true, %1310 ], [ false, %1330 ]
  %1332 = phi i16 [ 0, %1310 ], [ 1, %1330 ]
  %1333 = phi <2 x float> [ %1312, %1310 ], [ %1339, %1330 ]
  %1334 = extractelement <2 x float> %1333, i16 %1332
  %1335 = zext i16 %1332 to i64
  %1336 = getelementptr inbounds [2 x float], [2 x float]* %20, i64 0, i64 %1335
  %1337 = load float, float* %1336, align 4, !tbaa !100
  %1338 = fadd float %1334, %1337
  %1339 = insertelement <2 x float> %1333, float %1338, i16 %1332
  br i1 %1331, label %1330, label %1327, !llvm.loop !143

1340:                                             ; preds = %1302, %1294, %1255, %1247, %1217
  %1341 = phi <2 x i16> [ %1219, %1217 ], [ %1228, %1294 ], [ %1228, %1247 ], [ %1228, %1302 ], [ %1228, %1255 ]
  %1342 = load i32, i32 addrspace(2)* %156, align 4, !tbaa !81, !alias.scope !50, !noalias !53
  %1343 = load i16, i16* %218, align 8, !tbaa !92
  %1344 = sext i16 %1343 to i32
  %1345 = mul nsw i32 %1342, %1344
  %1346 = load i16, i16* %219, align 2, !tbaa !93
  %1347 = sext i16 %1346 to i32
  %1348 = add nsw i32 %1345, %1347
  %1349 = sext i32 %1348 to i64
  %1350 = getelementptr inbounds float, float addrspace(1)* %161, i64 %1349
  %1351 = insertelement <2 x i16> undef, i16 %1346, i64 0
  %1352 = insertelement <2 x i16> %1351, i16 %1343, i64 1
  %1353 = sub <2 x i16> %1341, %1352
  %1354 = extractelement <2 x i16> %1353, i64 0
  %1355 = icmp slt i16 %1354, 1
  %1356 = extractelement <2 x i16> %1353, i64 1
  %1357 = icmp slt i16 %1356, 1
  %1358 = select i1 %1355, i1 true, i1 %1357
  br i1 %1358, label %2176, label %1359

1359:                                             ; preds = %1340
  %1360 = zext i16 %1356 to i32
  %1361 = zext i16 %1354 to i32
  br label %1362

1362:                                             ; preds = %1369, %1359
  %1363 = phi i32 [ 0, %1359 ], [ %1370, %1369 ]
  %1364 = shl i32 %1363, 16
  %1365 = ashr exact i32 %1364, 14
  %1366 = shl nsw i32 %1363, 4
  %1367 = icmp ult i32 %1366, %1360
  %1368 = mul nsw i32 %1366, %1342
  br label %1372

1369:                                             ; preds = %1378
  %1370 = add nuw nsw i32 %1363, 1
  %1371 = icmp eq i32 %1370, 4
  br i1 %1371, label %2176, label %1362, !llvm.loop !144

1372:                                             ; preds = %1378, %1362
  %1373 = phi i32 [ 0, %1362 ], [ %1379, %1378 ]
  %1374 = add nuw nsw i32 %1373, %1365
  %1375 = sext i32 %1374 to i64
  %1376 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1375
  %1377 = shl nuw nsw i32 %1373, 4
  br label %1381

1378:                                             ; preds = %1393
  %1379 = add nuw nsw i32 %1373, 1
  %1380 = icmp eq i32 %1379, 4
  br i1 %1380, label %1369, label %1372, !llvm.loop !145

1381:                                             ; preds = %1393, %1372
  %1382 = phi i1 [ true, %1372 ], [ false, %1393 ]
  %1383 = phi i32 [ 0, %1372 ], [ 1, %1393 ]
  br i1 %1367, label %1384, label %1393

1384:                                             ; preds = %1381
  %1385 = or i32 %1383, %1377
  %1386 = icmp ult i32 %1385, %1361
  br i1 %1386, label %1387, label %1393

1387:                                             ; preds = %1384
  %1388 = add nsw i32 %1385, %1368
  %1389 = sext i32 %1388 to i64
  %1390 = getelementptr inbounds float, float addrspace(1)* %1350, i64 %1389
  %1391 = load <2 x float>, <2 x float>* %1376, align 8, !tbaa !84
  %1392 = extractelement <2 x float> %1391, i32 %1383
  store float %1392, float addrspace(1)* %1390, align 4, !tbaa !100, !alias.scope !131, !noalias !132
  br label %1393

1393:                                             ; preds = %1387, %1384, %1381
  br i1 %1382, label %1381, label %1378, !llvm.loop !146

1394:                                             ; preds = %1028
  br i1 %787, label %1395, label %1756

1395:                                             ; preds = %1394
  br i1 %1032, label %1396, label %1576

1396:                                             ; preds = %1395
  %1397 = insertelement <2 x i16> <i16 poison, i16 16>, i16 %285, i64 0
  %1398 = insertelement <2 x i16> undef, i16 %242, i64 0
  %1399 = insertelement <2 x i16> %1398, i16 %240, i64 1
  %1400 = sub <2 x i16> %1397, %1399
  %1401 = extractelement <2 x i16> %1400, i64 0
  %1402 = icmp slt i16 %1401, 1
  %1403 = extractelement <2 x i16> %1400, i64 1
  %1404 = icmp slt i16 %1403, 1
  %1405 = getelementptr inbounds [8 x i8], [8 x i8]* %17, i64 0, i64 0
  %1406 = bitcast [8 x float]* %18 to i8*
  %1407 = sext i32 %236 to i64
  %1408 = sext i32 %255 to i64
  %1409 = bitcast float addrspace(3)* %248 to i8 addrspace(3)*
  %1410 = select i1 %1402, i1 true, i1 %1404
  br label %1411

1411:                                             ; preds = %1571, %1396
  %1412 = phi i32 [ 0, %1396 ], [ %1574, %1571 ]
  %1413 = phi <64 x float> [ undef, %1396 ], [ %1553, %1571 ]
  %1414 = phi <64 x float> [ undef, %1396 ], [ %1556, %1571 ]
  %1415 = phi <64 x float> [ undef, %1396 ], [ %1559, %1571 ]
  %1416 = phi float addrspace(1)* [ %540, %1396 ], [ %1573, %1571 ]
  %1417 = phi float addrspace(1)* [ %539, %1396 ], [ %1572, %1571 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1418 = bitcast float addrspace(1)* %1417 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %1409, i8 addrspace(1)* noundef align 4 dereferenceable(32) %1418, i64 32, i1 false) #9, !tbaa.struct !120
  br i1 %1410, label %1419, label %1425

1419:                                             ; preds = %1419, %1411
  %1420 = phi i32 [ %1423, %1419 ], [ 0, %1411 ]
  %1421 = zext i32 %1420 to i64
  %1422 = getelementptr inbounds float, float addrspace(3)* %257, i64 %1421
  store float 0.000000e+00, float addrspace(3)* %1422, align 4, !tbaa !100
  %1423 = add nuw nsw i32 %1420, 1
  %1424 = icmp eq i32 %1423, 8
  br i1 %1424, label %1470, label %1419, !llvm.loop !101

1425:                                             ; preds = %1411
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1405) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1406) #9
  br label %1426

1426:                                             ; preds = %1426, %1425
  %1427 = phi i16 [ 0, %1425 ], [ %1432, %1426 ]
  %1428 = icmp slt i16 %1427, %1401
  %1429 = zext i16 %1427 to i64
  %1430 = getelementptr inbounds [8 x i8], [8 x i8]* %17, i64 0, i64 %1429
  %1431 = zext i1 %1428 to i8
  store i8 %1431, i8* %1430, align 1, !tbaa !41
  %1432 = add nuw nsw i16 %1427, 1
  %1433 = icmp eq i16 %1432, 8
  br i1 %1433, label %1434, label %1426, !llvm.loop !103

1434:                                             ; preds = %1434, %1426
  %1435 = phi i32 [ %1445, %1434 ], [ 0, %1426 ]
  %1436 = zext i32 %1435 to i64
  %1437 = getelementptr inbounds [8 x i8], [8 x i8]* %17, i64 0, i64 %1436
  %1438 = load i8, i8* %1437, align 1, !tbaa !41, !range !45
  %1439 = icmp eq i8 %1438, 0
  %1440 = zext i32 %1435 to i64
  %1441 = select i1 %1439, i64 0, i64 %1440
  %1442 = getelementptr inbounds float, float addrspace(1)* %1416, i64 %1441
  %1443 = load float, float addrspace(1)* %1442, align 4, !tbaa !100, !alias.scope !109, !noalias !110
  %1444 = getelementptr inbounds [8 x float], [8 x float]* %18, i64 0, i64 %1436
  store float %1443, float* %1444, align 4, !tbaa !100
  %1445 = add nuw nsw i32 %1435, 1
  %1446 = icmp eq i32 %1445, 8
  br i1 %1446, label %1447, label %1434, !llvm.loop !106

1447:                                             ; preds = %1456, %1434
  %1448 = phi i16 [ %1459, %1456 ], [ 0, %1434 ]
  %1449 = zext i16 %1448 to i64
  %1450 = getelementptr inbounds [8 x i8], [8 x i8]* %17, i64 0, i64 %1449
  %1451 = load i8, i8* %1450, align 1, !tbaa !41, !range !45
  %1452 = icmp eq i8 %1451, 0
  br i1 %1452, label %1456, label %1453

1453:                                             ; preds = %1447
  %1454 = getelementptr inbounds [8 x float], [8 x float]* %18, i64 0, i64 %1449
  %1455 = load float, float* %1454, align 4, !tbaa !100
  br label %1456

1456:                                             ; preds = %1453, %1447
  %1457 = phi float [ %1455, %1453 ], [ 0.000000e+00, %1447 ]
  %1458 = getelementptr inbounds [8 x float], [8 x float]* %18, i64 0, i64 %1449
  store float %1457, float* %1458, align 4, !tbaa !100
  %1459 = add nuw nsw i16 %1448, 1
  %1460 = icmp eq i16 %1459, 8
  br i1 %1460, label %1462, label %1447, !llvm.loop !107

1461:                                             ; preds = %1462
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1406) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1405) #9
  br label %1470

1462:                                             ; preds = %1462, %1456
  %1463 = phi i32 [ %1468, %1462 ], [ 0, %1456 ]
  %1464 = zext i32 %1463 to i64
  %1465 = getelementptr inbounds [8 x float], [8 x float]* %18, i64 0, i64 %1464
  %1466 = load float, float* %1465, align 4, !tbaa !100
  %1467 = getelementptr inbounds float, float addrspace(3)* %257, i64 %1464
  store float %1466, float addrspace(3)* %1467, align 4, !tbaa !100
  %1468 = add nuw nsw i32 %1463, 1
  %1469 = icmp eq i32 %1468, 8
  br i1 %1469, label %1461, label %1462, !llvm.loop !108

1470:                                             ; preds = %1461, %1419
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1471 = load i16, i16* %225, align 4, !tbaa !85
  %1472 = sext i16 %1471 to i64
  %1473 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %1472
  %1474 = load i16, i16* %230, align 2, !tbaa !91
  %1475 = sext i16 %1474 to i64
  %1476 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %1475
  br label %1477

1477:                                             ; preds = %1564, %1470
  %1478 = phi i32 [ 0, %1470 ], [ %1569, %1564 ]
  %1479 = phi float addrspace(3)* [ %1476, %1470 ], [ %1566, %1564 ]
  %1480 = phi float addrspace(3)* [ %1473, %1470 ], [ %1565, %1564 ]
  %1481 = phi <64 x float> [ %1413, %1470 ], [ %1553, %1564 ]
  %1482 = phi <64 x float> [ %1414, %1470 ], [ %1556, %1564 ]
  %1483 = phi <64 x float> [ %1415, %1470 ], [ %1559, %1564 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1484

1484:                                             ; preds = %1492, %1477
  %1485 = phi i32 [ 0, %1477 ], [ %1493, %1492 ]
  %1486 = shl nsw i32 %1485, 4
  %1487 = zext i32 %1485 to i64
  %1488 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1487
  %1489 = zext i32 %1486 to i64
  %1490 = getelementptr inbounds float, float addrspace(3)* %1480, i64 %1489
  %1491 = load <2 x float>, <2 x float>* %1488, align 8
  br label %1495

1492:                                             ; preds = %1495
  store <2 x float> %1503, <2 x float>* %1488, align 8
  %1493 = add nuw nsw i32 %1485, 1
  %1494 = icmp eq i32 %1493, 4
  br i1 %1494, label %1504, label %1484, !llvm.loop !111

1495:                                             ; preds = %1495, %1484
  %1496 = phi i1 [ true, %1484 ], [ false, %1495 ]
  %1497 = phi i32 [ 0, %1484 ], [ 1, %1495 ]
  %1498 = phi <2 x float> [ %1491, %1484 ], [ %1503, %1495 ]
  %1499 = mul nuw nsw i32 %1497, 68
  %1500 = zext i32 %1499 to i64
  %1501 = getelementptr inbounds float, float addrspace(3)* %1490, i64 %1500
  %1502 = load float, float addrspace(3)* %1501, align 4, !tbaa !100
  %1503 = insertelement <2 x float> %1498, float %1502, i32 %1497
  br i1 %1496, label %1495, label %1492, !llvm.loop !112

1504:                                             ; preds = %1492
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1506

1505:                                             ; preds = %1514
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1525

1506:                                             ; preds = %1514, %1504
  %1507 = phi i32 [ 0, %1504 ], [ %1515, %1514 ]
  %1508 = zext i32 %1507 to i64
  %1509 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1508
  %1510 = shl nsw i32 %1507, 4
  %1511 = zext i32 %1510 to i64
  %1512 = getelementptr inbounds float, float addrspace(3)* %1479, i64 %1511
  %1513 = load <2 x float>, <2 x float>* %1509, align 8
  br label %1517

1514:                                             ; preds = %1517
  store <2 x float> %1524, <2 x float>* %1509, align 8
  %1515 = add nuw nsw i32 %1507, 1
  %1516 = icmp eq i32 %1515, 4
  br i1 %1516, label %1505, label %1506, !llvm.loop !113

1517:                                             ; preds = %1517, %1506
  %1518 = phi i1 [ true, %1506 ], [ false, %1517 ]
  %1519 = phi i32 [ 0, %1506 ], [ 1, %1517 ]
  %1520 = phi <2 x float> [ %1513, %1506 ], [ %1524, %1517 ]
  %1521 = zext i32 %1519 to i64
  %1522 = getelementptr inbounds float, float addrspace(3)* %1512, i64 %1521
  %1523 = load float, float addrspace(3)* %1522, align 4, !tbaa !100
  %1524 = insertelement <2 x float> %1520, float %1523, i32 %1519
  br i1 %1518, label %1517, label %1514, !llvm.loop !114

1525:                                             ; preds = %1535, %1505
  %1526 = phi i32 [ 0, %1505 ], [ %1536, %1535 ]
  %1527 = phi <64 x float> [ %1481, %1505 ], [ %1553, %1535 ]
  %1528 = phi <64 x float> [ %1482, %1505 ], [ %1556, %1535 ]
  %1529 = phi <64 x float> [ %1483, %1505 ], [ %1559, %1535 ]
  %1530 = and i32 %1526, 1
  %1531 = icmp eq i32 %1530, 0
  %1532 = shl nsw i32 %1526, 2
  %1533 = zext i32 %1526 to i64
  %1534 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1533
  br label %1538

1535:                                             ; preds = %1538
  %1536 = add nuw nsw i32 %1526, 1
  %1537 = icmp eq i32 %1536, 4
  br i1 %1537, label %1564, label %1525, !llvm.loop !115

1538:                                             ; preds = %1538, %1525
  %1539 = phi i16 [ 0, %1525 ], [ %1562, %1538 ]
  %1540 = phi <64 x float> [ %1527, %1525 ], [ %1553, %1538 ]
  %1541 = phi <64 x float> [ %1528, %1525 ], [ %1556, %1538 ]
  %1542 = phi <64 x float> [ %1529, %1525 ], [ %1559, %1538 ]
  %1543 = sub nuw nsw i16 3, %1539
  %1544 = select i1 %1531, i16 %1539, i16 %1543
  %1545 = sext i16 %1544 to i32
  %1546 = add nsw i32 %1532, %1545
  %1547 = sext i32 %1546 to i64
  %1548 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1547
  %1549 = sext i16 %1544 to i64
  %1550 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1549
  %1551 = load <2 x float>, <2 x float>* %1534, align 8, !tbaa !84
  %1552 = shufflevector <2 x float> %1551, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1553 = shufflevector <64 x float> %1552, <64 x float> %1540, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1554 = load <2 x float>, <2 x float>* %1550, align 8, !tbaa !84
  %1555 = shufflevector <2 x float> %1554, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1556 = shufflevector <64 x float> %1555, <64 x float> %1541, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1557 = load <2 x float>, <2 x float>* %1548, align 8, !tbaa !84
  %1558 = shufflevector <2 x float> %1557, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1559 = shufflevector <64 x float> %1558, <64 x float> %1542, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1560 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %1553, <64 x float> %1556, <64 x float> %1559) #8
  %1561 = shufflevector <64 x float> %1560, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %1561, <2 x float>* %1548, align 8, !tbaa !84
  %1562 = add nuw nsw i16 %1539, 1
  %1563 = icmp eq i16 %1562, 4
  br i1 %1563, label %1535, label %1538, !llvm.loop !116

1564:                                             ; preds = %1535
  %1565 = getelementptr inbounds float, float addrspace(3)* %1480, i64 544
  %1566 = getelementptr inbounds float, float addrspace(3)* %1479, i64 544
  %1567 = shl nsw i32 %1478, 16
  %1568 = add i32 %1567, 524288
  %1569 = ashr exact i32 %1568, 16
  %1570 = icmp slt i32 %1568, 1048576
  br i1 %1570, label %1477, label %1571, !llvm.loop !117

1571:                                             ; preds = %1564
  %1572 = getelementptr inbounds float, float addrspace(1)* %1417, i64 %1407
  %1573 = getelementptr inbounds float, float addrspace(1)* %1416, i64 %1408
  %1574 = add nuw nsw i32 %1412, 1
  %1575 = icmp eq i32 %1574, %287
  br i1 %1575, label %1576, label %1411, !llvm.loop !147

1576:                                             ; preds = %1571, %1395
  %1577 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %1578 = icmp eq i8 %1577, 0
  br i1 %1578, label %1579, label %1582

1579:                                             ; preds = %1576
  %1580 = insertelement <2 x i16> undef, i16 %285, i64 0
  %1581 = insertelement <2 x i16> %1580, i16 %273, i64 1
  br label %1702

1582:                                             ; preds = %1576
  %1583 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %1584 = icmp eq i8 %1583, 0
  %1585 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %1586 = load i32, i32 addrspace(2)* %1585, align 8, !tbaa !82
  %1587 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %1588 = load i32, i32 addrspace(2)* %1587, align 4, !tbaa !83
  %1589 = insertelement <2 x i16> undef, i16 %285, i64 0
  %1590 = insertelement <2 x i16> %1589, i16 %273, i64 1
  %1591 = load i16, i16* %218, align 8, !tbaa !92
  %1592 = sext i16 %1591 to i32
  %1593 = mul nsw i32 %1586, %1592
  %1594 = load i16, i16* %219, align 2, !tbaa !93
  %1595 = sext i16 %1594 to i32
  %1596 = mul nsw i32 %1588, %1595
  %1597 = add nsw i32 %1596, %1593
  %1598 = sext i32 %1597 to i64
  %1599 = getelementptr inbounds float, float addrspace(1)* %176, i64 %1598
  %1600 = insertelement <2 x i16> undef, i16 %1594, i64 0
  %1601 = insertelement <2 x i16> %1600, i16 %1591, i64 1
  %1602 = sub <2 x i16> %1590, %1601
  %1603 = extractelement <2 x i16> %1602, i64 0
  %1604 = sext i16 %1603 to i32
  %1605 = icmp slt i16 %1603, 1
  %1606 = extractelement <2 x i16> %1602, i64 1
  %1607 = icmp slt i16 %1606, 1
  %1608 = select i1 %1605, i1 true, i1 %1607
  br i1 %1584, label %1656, label %1609

1609:                                             ; preds = %1582
  br i1 %1608, label %1702, label %1610

1610:                                             ; preds = %1609
  %1611 = bitcast i64* %27 to i8*
  %1612 = shl i32 %1586, 4
  br label %1613

1613:                                             ; preds = %1617, %1610
  %1614 = phi i32 [ 0, %1610 ], [ %1618, %1617 ]
  %1615 = shl nsw i32 %1614, 2
  %1616 = mul i32 %1612, %1614
  br label %1620

1617:                                             ; preds = %1642
  %1618 = add nuw nsw i32 %1614, 1
  %1619 = icmp eq i32 %1618, 4
  br i1 %1619, label %1702, label %1613, !llvm.loop !136

1620:                                             ; preds = %1642, %1613
  %1621 = phi i32 [ 0, %1613 ], [ %1643, %1642 ]
  %1622 = add nuw nsw i32 %1621, %1615
  %1623 = zext i32 %1622 to i64
  %1624 = shl nsw i32 %1621, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1611) #9
  store i64 0, i64* %27, align 8
  br label %1628

1625:                                             ; preds = %1641
  %1626 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1623
  %1627 = load <2 x float>, <2 x float>* %1626, align 8
  br label %1645

1628:                                             ; preds = %1641, %1620
  %1629 = phi i1 [ true, %1620 ], [ false, %1641 ]
  %1630 = phi i32 [ 0, %1620 ], [ 1, %1641 ]
  %1631 = or i32 %1630, %1624
  %1632 = icmp slt i32 %1631, %1604
  br i1 %1632, label %1633, label %1641

1633:                                             ; preds = %1628
  %1634 = zext i32 %1630 to i64
  %1635 = getelementptr inbounds [2 x float], [2 x float]* %28, i64 0, i64 %1634
  %1636 = mul i32 %1631, %1588
  %1637 = add i32 %1636, %1616
  %1638 = sext i32 %1637 to i64
  %1639 = getelementptr inbounds float, float addrspace(1)* %1599, i64 %1638
  %1640 = load float, float addrspace(1)* %1639, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  store float %1640, float* %1635, align 4, !tbaa !100
  br label %1641

1641:                                             ; preds = %1633, %1628
  br i1 %1629, label %1628, label %1625, !llvm.loop !137

1642:                                             ; preds = %1645
  store <2 x float> %1655, <2 x float>* %1626, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1611) #9
  %1643 = add nuw nsw i32 %1621, 1
  %1644 = icmp eq i32 %1643, 4
  br i1 %1644, label %1617, label %1620, !llvm.loop !138

1645:                                             ; preds = %1645, %1625
  %1646 = phi i1 [ true, %1625 ], [ false, %1645 ]
  %1647 = phi i16 [ 0, %1625 ], [ 1, %1645 ]
  %1648 = phi <2 x float> [ %1627, %1625 ], [ %1655, %1645 ]
  %1649 = extractelement <2 x float> %1648, i16 %1647
  %1650 = zext i16 %1647 to i64
  %1651 = getelementptr inbounds [2 x float], [2 x float]* %28, i64 0, i64 %1650
  %1652 = load float, float* %1651, align 4, !tbaa !100
  %1653 = fmul float %544, %1652
  %1654 = call float @llvm.fmuladd.f32(float %1649, float %543, float %1653) #9
  %1655 = insertelement <2 x float> %1648, float %1654, i16 %1647
  br i1 %1646, label %1645, label %1642, !llvm.loop !139

1656:                                             ; preds = %1582
  br i1 %1608, label %1702, label %1657

1657:                                             ; preds = %1656
  %1658 = bitcast i64* %21 to i8*
  %1659 = shl i32 %1586, 4
  br label %1660

1660:                                             ; preds = %1664, %1657
  %1661 = phi i32 [ 0, %1657 ], [ %1665, %1664 ]
  %1662 = shl nsw i32 %1661, 2
  %1663 = mul i32 %1659, %1661
  br label %1667

1664:                                             ; preds = %1689
  %1665 = add nuw nsw i32 %1661, 1
  %1666 = icmp eq i32 %1665, 4
  br i1 %1666, label %1702, label %1660, !llvm.loop !140

1667:                                             ; preds = %1689, %1660
  %1668 = phi i32 [ 0, %1660 ], [ %1690, %1689 ]
  %1669 = add nuw nsw i32 %1668, %1662
  %1670 = zext i32 %1669 to i64
  %1671 = shl nsw i32 %1668, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1658) #9
  store i64 0, i64* %21, align 8
  br label %1675

1672:                                             ; preds = %1688
  %1673 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1670
  %1674 = load <2 x float>, <2 x float>* %1673, align 8
  br label %1692

1675:                                             ; preds = %1688, %1667
  %1676 = phi i1 [ true, %1667 ], [ false, %1688 ]
  %1677 = phi i32 [ 0, %1667 ], [ 1, %1688 ]
  %1678 = or i32 %1677, %1671
  %1679 = icmp slt i32 %1678, %1604
  br i1 %1679, label %1680, label %1688

1680:                                             ; preds = %1675
  %1681 = zext i32 %1677 to i64
  %1682 = getelementptr inbounds [2 x float], [2 x float]* %22, i64 0, i64 %1681
  %1683 = mul i32 %1678, %1588
  %1684 = add i32 %1683, %1663
  %1685 = sext i32 %1684 to i64
  %1686 = getelementptr inbounds float, float addrspace(1)* %1599, i64 %1685
  %1687 = load float, float addrspace(1)* %1686, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  store float %1687, float* %1682, align 4, !tbaa !100
  br label %1688

1688:                                             ; preds = %1680, %1675
  br i1 %1676, label %1675, label %1672, !llvm.loop !141

1689:                                             ; preds = %1692
  store <2 x float> %1701, <2 x float>* %1673, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1658) #9
  %1690 = add nuw nsw i32 %1668, 1
  %1691 = icmp eq i32 %1690, 4
  br i1 %1691, label %1664, label %1667, !llvm.loop !142

1692:                                             ; preds = %1692, %1672
  %1693 = phi i1 [ true, %1672 ], [ false, %1692 ]
  %1694 = phi i16 [ 0, %1672 ], [ 1, %1692 ]
  %1695 = phi <2 x float> [ %1674, %1672 ], [ %1701, %1692 ]
  %1696 = extractelement <2 x float> %1695, i16 %1694
  %1697 = zext i16 %1694 to i64
  %1698 = getelementptr inbounds [2 x float], [2 x float]* %22, i64 0, i64 %1697
  %1699 = load float, float* %1698, align 4, !tbaa !100
  %1700 = fadd float %1696, %1699
  %1701 = insertelement <2 x float> %1695, float %1700, i16 %1694
  br i1 %1693, label %1692, label %1689, !llvm.loop !143

1702:                                             ; preds = %1664, %1656, %1617, %1609, %1579
  %1703 = phi <2 x i16> [ %1581, %1579 ], [ %1590, %1656 ], [ %1590, %1609 ], [ %1590, %1664 ], [ %1590, %1617 ]
  %1704 = load i32, i32 addrspace(2)* %156, align 4, !tbaa !81, !alias.scope !50, !noalias !53
  %1705 = load i16, i16* %218, align 8, !tbaa !92
  %1706 = sext i16 %1705 to i32
  %1707 = mul nsw i32 %1704, %1706
  %1708 = load i16, i16* %219, align 2, !tbaa !93
  %1709 = sext i16 %1708 to i32
  %1710 = add nsw i32 %1707, %1709
  %1711 = sext i32 %1710 to i64
  %1712 = getelementptr inbounds float, float addrspace(1)* %161, i64 %1711
  %1713 = insertelement <2 x i16> undef, i16 %1708, i64 0
  %1714 = insertelement <2 x i16> %1713, i16 %1705, i64 1
  %1715 = sub <2 x i16> %1703, %1714
  %1716 = extractelement <2 x i16> %1715, i64 0
  %1717 = icmp slt i16 %1716, 1
  %1718 = extractelement <2 x i16> %1715, i64 1
  %1719 = icmp slt i16 %1718, 1
  %1720 = select i1 %1717, i1 true, i1 %1719
  br i1 %1720, label %2176, label %1721

1721:                                             ; preds = %1702
  %1722 = zext i16 %1718 to i32
  %1723 = zext i16 %1716 to i32
  br label %1724

1724:                                             ; preds = %1731, %1721
  %1725 = phi i32 [ 0, %1721 ], [ %1732, %1731 ]
  %1726 = shl i32 %1725, 16
  %1727 = ashr exact i32 %1726, 14
  %1728 = shl nsw i32 %1725, 4
  %1729 = icmp ult i32 %1728, %1722
  %1730 = mul nsw i32 %1728, %1704
  br label %1734

1731:                                             ; preds = %1740
  %1732 = add nuw nsw i32 %1725, 1
  %1733 = icmp eq i32 %1732, 4
  br i1 %1733, label %2176, label %1724, !llvm.loop !144

1734:                                             ; preds = %1740, %1724
  %1735 = phi i32 [ 0, %1724 ], [ %1741, %1740 ]
  %1736 = add nuw nsw i32 %1735, %1727
  %1737 = sext i32 %1736 to i64
  %1738 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1737
  %1739 = shl nuw nsw i32 %1735, 4
  br label %1743

1740:                                             ; preds = %1755
  %1741 = add nuw nsw i32 %1735, 1
  %1742 = icmp eq i32 %1741, 4
  br i1 %1742, label %1731, label %1734, !llvm.loop !145

1743:                                             ; preds = %1755, %1734
  %1744 = phi i1 [ true, %1734 ], [ false, %1755 ]
  %1745 = phi i32 [ 0, %1734 ], [ 1, %1755 ]
  br i1 %1729, label %1746, label %1755

1746:                                             ; preds = %1743
  %1747 = or i32 %1745, %1739
  %1748 = icmp ult i32 %1747, %1723
  br i1 %1748, label %1749, label %1755

1749:                                             ; preds = %1746
  %1750 = add nsw i32 %1747, %1730
  %1751 = sext i32 %1750 to i64
  %1752 = getelementptr inbounds float, float addrspace(1)* %1712, i64 %1751
  %1753 = load <2 x float>, <2 x float>* %1738, align 8, !tbaa !84
  %1754 = extractelement <2 x float> %1753, i32 %1745
  store float %1754, float addrspace(1)* %1752, align 4, !tbaa !100, !alias.scope !131, !noalias !132
  br label %1755

1755:                                             ; preds = %1749, %1746, %1743
  br i1 %1744, label %1743, label %1740, !llvm.loop !146

1756:                                             ; preds = %1394
  br i1 %1032, label %1757, label %1996

1757:                                             ; preds = %1756
  %1758 = insertelement <2 x i16> <i16 poison, i16 16>, i16 %285, i64 0
  %1759 = insertelement <2 x i16> <i16 poison, i16 16>, i16 %273, i64 0
  %1760 = insertelement <2 x i16> undef, i16 %242, i64 0
  %1761 = insertelement <2 x i16> %1760, i16 %240, i64 1
  %1762 = sub <2 x i16> %1759, %1761
  %1763 = extractelement <2 x i16> %1762, i64 0
  %1764 = icmp slt i16 %1763, 1
  %1765 = extractelement <2 x i16> %1762, i64 1
  %1766 = icmp slt i16 %1765, 1
  %1767 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 0
  %1768 = bitcast [8 x float]* %14 to i8*
  %1769 = sub <2 x i16> %1758, %1761
  %1770 = extractelement <2 x i16> %1769, i64 0
  %1771 = icmp slt i16 %1770, 1
  %1772 = extractelement <2 x i16> %1769, i64 1
  %1773 = icmp slt i16 %1772, 1
  %1774 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 0
  %1775 = bitcast [8 x float]* %16 to i8*
  %1776 = sext i32 %236 to i64
  %1777 = sext i32 %255 to i64
  %1778 = select i1 %1764, i1 true, i1 %1766
  %1779 = select i1 %1771, i1 true, i1 %1773
  br label %1780

1780:                                             ; preds = %1991, %1757
  %1781 = phi i32 [ 0, %1757 ], [ %1994, %1991 ]
  %1782 = phi <64 x float> [ undef, %1757 ], [ %1973, %1991 ]
  %1783 = phi <64 x float> [ undef, %1757 ], [ %1976, %1991 ]
  %1784 = phi <64 x float> [ undef, %1757 ], [ %1979, %1991 ]
  %1785 = phi float addrspace(1)* [ %540, %1757 ], [ %1993, %1991 ]
  %1786 = phi float addrspace(1)* [ %539, %1757 ], [ %1992, %1991 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  br i1 %1778, label %1787, label %1793

1787:                                             ; preds = %1787, %1780
  %1788 = phi i32 [ %1791, %1787 ], [ 0, %1780 ]
  %1789 = zext i32 %1788 to i64
  %1790 = getelementptr inbounds float, float addrspace(3)* %248, i64 %1789
  store float 0.000000e+00, float addrspace(3)* %1790, align 4, !tbaa !100
  %1791 = add nuw nsw i32 %1788, 1
  %1792 = icmp eq i32 %1791, 8
  br i1 %1792, label %1838, label %1787, !llvm.loop !101

1793:                                             ; preds = %1780
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1767) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1768) #9
  br label %1794

1794:                                             ; preds = %1794, %1793
  %1795 = phi i16 [ 0, %1793 ], [ %1800, %1794 ]
  %1796 = icmp slt i16 %1795, %1763
  %1797 = zext i16 %1795 to i64
  %1798 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 %1797
  %1799 = zext i1 %1796 to i8
  store i8 %1799, i8* %1798, align 1, !tbaa !41
  %1800 = add nuw nsw i16 %1795, 1
  %1801 = icmp eq i16 %1800, 8
  br i1 %1801, label %1802, label %1794, !llvm.loop !103

1802:                                             ; preds = %1802, %1794
  %1803 = phi i32 [ %1813, %1802 ], [ 0, %1794 ]
  %1804 = zext i32 %1803 to i64
  %1805 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 %1804
  %1806 = load i8, i8* %1805, align 1, !tbaa !41, !range !45
  %1807 = icmp eq i8 %1806, 0
  %1808 = zext i32 %1803 to i64
  %1809 = select i1 %1807, i64 0, i64 %1808
  %1810 = getelementptr inbounds float, float addrspace(1)* %1786, i64 %1809
  %1811 = load float, float addrspace(1)* %1810, align 4, !tbaa !100, !alias.scope !104, !noalias !105
  %1812 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1804
  store float %1811, float* %1812, align 4, !tbaa !100
  %1813 = add nuw nsw i32 %1803, 1
  %1814 = icmp eq i32 %1813, 8
  br i1 %1814, label %1815, label %1802, !llvm.loop !106

1815:                                             ; preds = %1824, %1802
  %1816 = phi i16 [ %1827, %1824 ], [ 0, %1802 ]
  %1817 = zext i16 %1816 to i64
  %1818 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 %1817
  %1819 = load i8, i8* %1818, align 1, !tbaa !41, !range !45
  %1820 = icmp eq i8 %1819, 0
  br i1 %1820, label %1824, label %1821

1821:                                             ; preds = %1815
  %1822 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1817
  %1823 = load float, float* %1822, align 4, !tbaa !100
  br label %1824

1824:                                             ; preds = %1821, %1815
  %1825 = phi float [ %1823, %1821 ], [ 0.000000e+00, %1815 ]
  %1826 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1817
  store float %1825, float* %1826, align 4, !tbaa !100
  %1827 = add nuw nsw i16 %1816, 1
  %1828 = icmp eq i16 %1827, 8
  br i1 %1828, label %1830, label %1815, !llvm.loop !107

1829:                                             ; preds = %1830
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1768) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1767) #9
  br label %1838

1830:                                             ; preds = %1830, %1824
  %1831 = phi i32 [ %1836, %1830 ], [ 0, %1824 ]
  %1832 = zext i32 %1831 to i64
  %1833 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1832
  %1834 = load float, float* %1833, align 4, !tbaa !100
  %1835 = getelementptr inbounds float, float addrspace(3)* %248, i64 %1832
  store float %1834, float addrspace(3)* %1835, align 4, !tbaa !100
  %1836 = add nuw nsw i32 %1831, 1
  %1837 = icmp eq i32 %1836, 8
  br i1 %1837, label %1829, label %1830, !llvm.loop !108

1838:                                             ; preds = %1829, %1787
  br i1 %1779, label %1839, label %1845

1839:                                             ; preds = %1839, %1838
  %1840 = phi i32 [ %1843, %1839 ], [ 0, %1838 ]
  %1841 = zext i32 %1840 to i64
  %1842 = getelementptr inbounds float, float addrspace(3)* %257, i64 %1841
  store float 0.000000e+00, float addrspace(3)* %1842, align 4, !tbaa !100
  %1843 = add nuw nsw i32 %1840, 1
  %1844 = icmp eq i32 %1843, 8
  br i1 %1844, label %1890, label %1839, !llvm.loop !101

1845:                                             ; preds = %1838
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1774) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1775) #9
  br label %1846

1846:                                             ; preds = %1846, %1845
  %1847 = phi i16 [ 0, %1845 ], [ %1852, %1846 ]
  %1848 = icmp slt i16 %1847, %1770
  %1849 = zext i16 %1847 to i64
  %1850 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 %1849
  %1851 = zext i1 %1848 to i8
  store i8 %1851, i8* %1850, align 1, !tbaa !41
  %1852 = add nuw nsw i16 %1847, 1
  %1853 = icmp eq i16 %1852, 8
  br i1 %1853, label %1854, label %1846, !llvm.loop !103

1854:                                             ; preds = %1854, %1846
  %1855 = phi i32 [ %1865, %1854 ], [ 0, %1846 ]
  %1856 = zext i32 %1855 to i64
  %1857 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 %1856
  %1858 = load i8, i8* %1857, align 1, !tbaa !41, !range !45
  %1859 = icmp eq i8 %1858, 0
  %1860 = zext i32 %1855 to i64
  %1861 = select i1 %1859, i64 0, i64 %1860
  %1862 = getelementptr inbounds float, float addrspace(1)* %1785, i64 %1861
  %1863 = load float, float addrspace(1)* %1862, align 4, !tbaa !100, !alias.scope !109, !noalias !110
  %1864 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1856
  store float %1863, float* %1864, align 4, !tbaa !100
  %1865 = add nuw nsw i32 %1855, 1
  %1866 = icmp eq i32 %1865, 8
  br i1 %1866, label %1867, label %1854, !llvm.loop !106

1867:                                             ; preds = %1876, %1854
  %1868 = phi i16 [ %1879, %1876 ], [ 0, %1854 ]
  %1869 = zext i16 %1868 to i64
  %1870 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 %1869
  %1871 = load i8, i8* %1870, align 1, !tbaa !41, !range !45
  %1872 = icmp eq i8 %1871, 0
  br i1 %1872, label %1876, label %1873

1873:                                             ; preds = %1867
  %1874 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1869
  %1875 = load float, float* %1874, align 4, !tbaa !100
  br label %1876

1876:                                             ; preds = %1873, %1867
  %1877 = phi float [ %1875, %1873 ], [ 0.000000e+00, %1867 ]
  %1878 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1869
  store float %1877, float* %1878, align 4, !tbaa !100
  %1879 = add nuw nsw i16 %1868, 1
  %1880 = icmp eq i16 %1879, 8
  br i1 %1880, label %1882, label %1867, !llvm.loop !107

1881:                                             ; preds = %1882
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1775) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1774) #9
  br label %1890

1882:                                             ; preds = %1882, %1876
  %1883 = phi i32 [ %1888, %1882 ], [ 0, %1876 ]
  %1884 = zext i32 %1883 to i64
  %1885 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1884
  %1886 = load float, float* %1885, align 4, !tbaa !100
  %1887 = getelementptr inbounds float, float addrspace(3)* %257, i64 %1884
  store float %1886, float addrspace(3)* %1887, align 4, !tbaa !100
  %1888 = add nuw nsw i32 %1883, 1
  %1889 = icmp eq i32 %1888, 8
  br i1 %1889, label %1881, label %1882, !llvm.loop !108

1890:                                             ; preds = %1881, %1839
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1891 = load i16, i16* %225, align 4, !tbaa !85
  %1892 = sext i16 %1891 to i64
  %1893 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %1892
  %1894 = load i16, i16* %230, align 2, !tbaa !91
  %1895 = sext i16 %1894 to i64
  %1896 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb1ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %1895
  br label %1897

1897:                                             ; preds = %1984, %1890
  %1898 = phi i32 [ 0, %1890 ], [ %1989, %1984 ]
  %1899 = phi float addrspace(3)* [ %1896, %1890 ], [ %1986, %1984 ]
  %1900 = phi float addrspace(3)* [ %1893, %1890 ], [ %1985, %1984 ]
  %1901 = phi <64 x float> [ %1782, %1890 ], [ %1973, %1984 ]
  %1902 = phi <64 x float> [ %1783, %1890 ], [ %1976, %1984 ]
  %1903 = phi <64 x float> [ %1784, %1890 ], [ %1979, %1984 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1904

1904:                                             ; preds = %1912, %1897
  %1905 = phi i32 [ 0, %1897 ], [ %1913, %1912 ]
  %1906 = shl nsw i32 %1905, 4
  %1907 = zext i32 %1905 to i64
  %1908 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1907
  %1909 = zext i32 %1906 to i64
  %1910 = getelementptr inbounds float, float addrspace(3)* %1900, i64 %1909
  %1911 = load <2 x float>, <2 x float>* %1908, align 8
  br label %1915

1912:                                             ; preds = %1915
  store <2 x float> %1923, <2 x float>* %1908, align 8
  %1913 = add nuw nsw i32 %1905, 1
  %1914 = icmp eq i32 %1913, 4
  br i1 %1914, label %1924, label %1904, !llvm.loop !111

1915:                                             ; preds = %1915, %1904
  %1916 = phi i1 [ true, %1904 ], [ false, %1915 ]
  %1917 = phi i32 [ 0, %1904 ], [ 1, %1915 ]
  %1918 = phi <2 x float> [ %1911, %1904 ], [ %1923, %1915 ]
  %1919 = mul nuw nsw i32 %1917, 68
  %1920 = zext i32 %1919 to i64
  %1921 = getelementptr inbounds float, float addrspace(3)* %1910, i64 %1920
  %1922 = load float, float addrspace(3)* %1921, align 4, !tbaa !100
  %1923 = insertelement <2 x float> %1918, float %1922, i32 %1917
  br i1 %1916, label %1915, label %1912, !llvm.loop !112

1924:                                             ; preds = %1912
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1926

1925:                                             ; preds = %1934
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1945

1926:                                             ; preds = %1934, %1924
  %1927 = phi i32 [ 0, %1924 ], [ %1935, %1934 ]
  %1928 = zext i32 %1927 to i64
  %1929 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1928
  %1930 = shl nsw i32 %1927, 4
  %1931 = zext i32 %1930 to i64
  %1932 = getelementptr inbounds float, float addrspace(3)* %1899, i64 %1931
  %1933 = load <2 x float>, <2 x float>* %1929, align 8
  br label %1937

1934:                                             ; preds = %1937
  store <2 x float> %1944, <2 x float>* %1929, align 8
  %1935 = add nuw nsw i32 %1927, 1
  %1936 = icmp eq i32 %1935, 4
  br i1 %1936, label %1925, label %1926, !llvm.loop !113

1937:                                             ; preds = %1937, %1926
  %1938 = phi i1 [ true, %1926 ], [ false, %1937 ]
  %1939 = phi i32 [ 0, %1926 ], [ 1, %1937 ]
  %1940 = phi <2 x float> [ %1933, %1926 ], [ %1944, %1937 ]
  %1941 = zext i32 %1939 to i64
  %1942 = getelementptr inbounds float, float addrspace(3)* %1932, i64 %1941
  %1943 = load float, float addrspace(3)* %1942, align 4, !tbaa !100
  %1944 = insertelement <2 x float> %1940, float %1943, i32 %1939
  br i1 %1938, label %1937, label %1934, !llvm.loop !114

1945:                                             ; preds = %1955, %1925
  %1946 = phi i32 [ 0, %1925 ], [ %1956, %1955 ]
  %1947 = phi <64 x float> [ %1901, %1925 ], [ %1973, %1955 ]
  %1948 = phi <64 x float> [ %1902, %1925 ], [ %1976, %1955 ]
  %1949 = phi <64 x float> [ %1903, %1925 ], [ %1979, %1955 ]
  %1950 = and i32 %1946, 1
  %1951 = icmp eq i32 %1950, 0
  %1952 = shl nsw i32 %1946, 2
  %1953 = zext i32 %1946 to i64
  %1954 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1953
  br label %1958

1955:                                             ; preds = %1958
  %1956 = add nuw nsw i32 %1946, 1
  %1957 = icmp eq i32 %1956, 4
  br i1 %1957, label %1984, label %1945, !llvm.loop !115

1958:                                             ; preds = %1958, %1945
  %1959 = phi i16 [ 0, %1945 ], [ %1982, %1958 ]
  %1960 = phi <64 x float> [ %1947, %1945 ], [ %1973, %1958 ]
  %1961 = phi <64 x float> [ %1948, %1945 ], [ %1976, %1958 ]
  %1962 = phi <64 x float> [ %1949, %1945 ], [ %1979, %1958 ]
  %1963 = sub nuw nsw i16 3, %1959
  %1964 = select i1 %1951, i16 %1959, i16 %1963
  %1965 = sext i16 %1964 to i32
  %1966 = add nsw i32 %1952, %1965
  %1967 = sext i32 %1966 to i64
  %1968 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1967
  %1969 = sext i16 %1964 to i64
  %1970 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1969
  %1971 = load <2 x float>, <2 x float>* %1954, align 8, !tbaa !84
  %1972 = shufflevector <2 x float> %1971, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1973 = shufflevector <64 x float> %1972, <64 x float> %1960, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1974 = load <2 x float>, <2 x float>* %1970, align 8, !tbaa !84
  %1975 = shufflevector <2 x float> %1974, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1976 = shufflevector <64 x float> %1975, <64 x float> %1961, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1977 = load <2 x float>, <2 x float>* %1968, align 8, !tbaa !84
  %1978 = shufflevector <2 x float> %1977, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1979 = shufflevector <64 x float> %1978, <64 x float> %1962, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1980 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %1973, <64 x float> %1976, <64 x float> %1979) #8
  %1981 = shufflevector <64 x float> %1980, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %1981, <2 x float>* %1968, align 8, !tbaa !84
  %1982 = add nuw nsw i16 %1959, 1
  %1983 = icmp eq i16 %1982, 4
  br i1 %1983, label %1955, label %1958, !llvm.loop !116

1984:                                             ; preds = %1955
  %1985 = getelementptr inbounds float, float addrspace(3)* %1900, i64 544
  %1986 = getelementptr inbounds float, float addrspace(3)* %1899, i64 544
  %1987 = shl nsw i32 %1898, 16
  %1988 = add i32 %1987, 524288
  %1989 = ashr exact i32 %1988, 16
  %1990 = icmp slt i32 %1988, 1048576
  br i1 %1990, label %1897, label %1991, !llvm.loop !117

1991:                                             ; preds = %1984
  %1992 = getelementptr inbounds float, float addrspace(1)* %1786, i64 %1776
  %1993 = getelementptr inbounds float, float addrspace(1)* %1785, i64 %1777
  %1994 = add nuw nsw i32 %1781, 1
  %1995 = icmp eq i32 %1994, %287
  br i1 %1995, label %1996, label %1780, !llvm.loop !148

1996:                                             ; preds = %1991, %1756
  %1997 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %1998 = icmp eq i8 %1997, 0
  br i1 %1998, label %1999, label %2002

1999:                                             ; preds = %1996
  %2000 = insertelement <2 x i16> undef, i16 %285, i64 0
  %2001 = insertelement <2 x i16> %2000, i16 %273, i64 1
  br label %2122

2002:                                             ; preds = %1996
  %2003 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %2004 = icmp eq i8 %2003, 0
  %2005 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %2006 = load i32, i32 addrspace(2)* %2005, align 8, !tbaa !82
  %2007 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %2008 = load i32, i32 addrspace(2)* %2007, align 4, !tbaa !83
  %2009 = insertelement <2 x i16> undef, i16 %285, i64 0
  %2010 = insertelement <2 x i16> %2009, i16 %273, i64 1
  %2011 = load i16, i16* %218, align 8, !tbaa !92
  %2012 = sext i16 %2011 to i32
  %2013 = mul nsw i32 %2006, %2012
  %2014 = load i16, i16* %219, align 2, !tbaa !93
  %2015 = sext i16 %2014 to i32
  %2016 = mul nsw i32 %2008, %2015
  %2017 = add nsw i32 %2016, %2013
  %2018 = sext i32 %2017 to i64
  %2019 = getelementptr inbounds float, float addrspace(1)* %176, i64 %2018
  %2020 = insertelement <2 x i16> undef, i16 %2014, i64 0
  %2021 = insertelement <2 x i16> %2020, i16 %2011, i64 1
  %2022 = sub <2 x i16> %2010, %2021
  %2023 = extractelement <2 x i16> %2022, i64 0
  %2024 = sext i16 %2023 to i32
  %2025 = icmp slt i16 %2023, 1
  %2026 = extractelement <2 x i16> %2022, i64 1
  %2027 = icmp slt i16 %2026, 1
  %2028 = select i1 %2025, i1 true, i1 %2027
  br i1 %2004, label %2076, label %2029

2029:                                             ; preds = %2002
  br i1 %2028, label %2122, label %2030

2030:                                             ; preds = %2029
  %2031 = bitcast i64* %29 to i8*
  %2032 = shl i32 %2006, 4
  br label %2033

2033:                                             ; preds = %2037, %2030
  %2034 = phi i32 [ 0, %2030 ], [ %2038, %2037 ]
  %2035 = shl nsw i32 %2034, 2
  %2036 = mul i32 %2032, %2034
  br label %2040

2037:                                             ; preds = %2062
  %2038 = add nuw nsw i32 %2034, 1
  %2039 = icmp eq i32 %2038, 4
  br i1 %2039, label %2122, label %2033, !llvm.loop !136

2040:                                             ; preds = %2062, %2033
  %2041 = phi i32 [ 0, %2033 ], [ %2063, %2062 ]
  %2042 = add nuw nsw i32 %2041, %2035
  %2043 = zext i32 %2042 to i64
  %2044 = shl nsw i32 %2041, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %2031) #9
  store i64 0, i64* %29, align 8
  br label %2048

2045:                                             ; preds = %2061
  %2046 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %2043
  %2047 = load <2 x float>, <2 x float>* %2046, align 8
  br label %2065

2048:                                             ; preds = %2061, %2040
  %2049 = phi i1 [ true, %2040 ], [ false, %2061 ]
  %2050 = phi i32 [ 0, %2040 ], [ 1, %2061 ]
  %2051 = or i32 %2050, %2044
  %2052 = icmp slt i32 %2051, %2024
  br i1 %2052, label %2053, label %2061

2053:                                             ; preds = %2048
  %2054 = zext i32 %2050 to i64
  %2055 = getelementptr inbounds [2 x float], [2 x float]* %30, i64 0, i64 %2054
  %2056 = mul i32 %2051, %2008
  %2057 = add i32 %2056, %2036
  %2058 = sext i32 %2057 to i64
  %2059 = getelementptr inbounds float, float addrspace(1)* %2019, i64 %2058
  %2060 = load float, float addrspace(1)* %2059, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  store float %2060, float* %2055, align 4, !tbaa !100
  br label %2061

2061:                                             ; preds = %2053, %2048
  br i1 %2049, label %2048, label %2045, !llvm.loop !137

2062:                                             ; preds = %2065
  store <2 x float> %2075, <2 x float>* %2046, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %2031) #9
  %2063 = add nuw nsw i32 %2041, 1
  %2064 = icmp eq i32 %2063, 4
  br i1 %2064, label %2037, label %2040, !llvm.loop !138

2065:                                             ; preds = %2065, %2045
  %2066 = phi i1 [ true, %2045 ], [ false, %2065 ]
  %2067 = phi i16 [ 0, %2045 ], [ 1, %2065 ]
  %2068 = phi <2 x float> [ %2047, %2045 ], [ %2075, %2065 ]
  %2069 = extractelement <2 x float> %2068, i16 %2067
  %2070 = zext i16 %2067 to i64
  %2071 = getelementptr inbounds [2 x float], [2 x float]* %30, i64 0, i64 %2070
  %2072 = load float, float* %2071, align 4, !tbaa !100
  %2073 = fmul float %544, %2072
  %2074 = call float @llvm.fmuladd.f32(float %2069, float %543, float %2073) #9
  %2075 = insertelement <2 x float> %2068, float %2074, i16 %2067
  br i1 %2066, label %2065, label %2062, !llvm.loop !139

2076:                                             ; preds = %2002
  br i1 %2028, label %2122, label %2077

2077:                                             ; preds = %2076
  %2078 = bitcast i64* %23 to i8*
  %2079 = shl i32 %2006, 4
  br label %2080

2080:                                             ; preds = %2084, %2077
  %2081 = phi i32 [ 0, %2077 ], [ %2085, %2084 ]
  %2082 = shl nsw i32 %2081, 2
  %2083 = mul i32 %2079, %2081
  br label %2087

2084:                                             ; preds = %2109
  %2085 = add nuw nsw i32 %2081, 1
  %2086 = icmp eq i32 %2085, 4
  br i1 %2086, label %2122, label %2080, !llvm.loop !140

2087:                                             ; preds = %2109, %2080
  %2088 = phi i32 [ 0, %2080 ], [ %2110, %2109 ]
  %2089 = add nuw nsw i32 %2088, %2082
  %2090 = zext i32 %2089 to i64
  %2091 = shl nsw i32 %2088, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %2078) #9
  store i64 0, i64* %23, align 8
  br label %2095

2092:                                             ; preds = %2108
  %2093 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %2090
  %2094 = load <2 x float>, <2 x float>* %2093, align 8
  br label %2112

2095:                                             ; preds = %2108, %2087
  %2096 = phi i1 [ true, %2087 ], [ false, %2108 ]
  %2097 = phi i32 [ 0, %2087 ], [ 1, %2108 ]
  %2098 = or i32 %2097, %2091
  %2099 = icmp slt i32 %2098, %2024
  br i1 %2099, label %2100, label %2108

2100:                                             ; preds = %2095
  %2101 = zext i32 %2097 to i64
  %2102 = getelementptr inbounds [2 x float], [2 x float]* %24, i64 0, i64 %2101
  %2103 = mul i32 %2098, %2008
  %2104 = add i32 %2103, %2083
  %2105 = sext i32 %2104 to i64
  %2106 = getelementptr inbounds float, float addrspace(1)* %2019, i64 %2105
  %2107 = load float, float addrspace(1)* %2106, align 4, !tbaa !100, !alias.scope !124, !noalias !125
  store float %2107, float* %2102, align 4, !tbaa !100
  br label %2108

2108:                                             ; preds = %2100, %2095
  br i1 %2096, label %2095, label %2092, !llvm.loop !141

2109:                                             ; preds = %2112
  store <2 x float> %2121, <2 x float>* %2093, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %2078) #9
  %2110 = add nuw nsw i32 %2088, 1
  %2111 = icmp eq i32 %2110, 4
  br i1 %2111, label %2084, label %2087, !llvm.loop !142

2112:                                             ; preds = %2112, %2092
  %2113 = phi i1 [ true, %2092 ], [ false, %2112 ]
  %2114 = phi i16 [ 0, %2092 ], [ 1, %2112 ]
  %2115 = phi <2 x float> [ %2094, %2092 ], [ %2121, %2112 ]
  %2116 = extractelement <2 x float> %2115, i16 %2114
  %2117 = zext i16 %2114 to i64
  %2118 = getelementptr inbounds [2 x float], [2 x float]* %24, i64 0, i64 %2117
  %2119 = load float, float* %2118, align 4, !tbaa !100
  %2120 = fadd float %2116, %2119
  %2121 = insertelement <2 x float> %2115, float %2120, i16 %2114
  br i1 %2113, label %2112, label %2109, !llvm.loop !143

2122:                                             ; preds = %2084, %2076, %2037, %2029, %1999
  %2123 = phi <2 x i16> [ %2001, %1999 ], [ %2010, %2076 ], [ %2010, %2029 ], [ %2010, %2084 ], [ %2010, %2037 ]
  %2124 = load i32, i32 addrspace(2)* %156, align 4, !tbaa !81, !alias.scope !50, !noalias !53
  %2125 = load i16, i16* %218, align 8, !tbaa !92
  %2126 = sext i16 %2125 to i32
  %2127 = mul nsw i32 %2124, %2126
  %2128 = load i16, i16* %219, align 2, !tbaa !93
  %2129 = sext i16 %2128 to i32
  %2130 = add nsw i32 %2127, %2129
  %2131 = sext i32 %2130 to i64
  %2132 = getelementptr inbounds float, float addrspace(1)* %161, i64 %2131
  %2133 = insertelement <2 x i16> undef, i16 %2128, i64 0
  %2134 = insertelement <2 x i16> %2133, i16 %2125, i64 1
  %2135 = sub <2 x i16> %2123, %2134
  %2136 = extractelement <2 x i16> %2135, i64 0
  %2137 = icmp slt i16 %2136, 1
  %2138 = extractelement <2 x i16> %2135, i64 1
  %2139 = icmp slt i16 %2138, 1
  %2140 = select i1 %2137, i1 true, i1 %2139
  br i1 %2140, label %2176, label %2141

2141:                                             ; preds = %2122
  %2142 = zext i16 %2138 to i32
  %2143 = zext i16 %2136 to i32
  br label %2144

2144:                                             ; preds = %2151, %2141
  %2145 = phi i32 [ 0, %2141 ], [ %2152, %2151 ]
  %2146 = shl i32 %2145, 16
  %2147 = ashr exact i32 %2146, 14
  %2148 = shl nsw i32 %2145, 4
  %2149 = icmp ult i32 %2148, %2142
  %2150 = mul nsw i32 %2148, %2124
  br label %2154

2151:                                             ; preds = %2160
  %2152 = add nuw nsw i32 %2145, 1
  %2153 = icmp eq i32 %2152, 4
  br i1 %2153, label %2176, label %2144, !llvm.loop !144

2154:                                             ; preds = %2160, %2144
  %2155 = phi i32 [ 0, %2144 ], [ %2161, %2160 ]
  %2156 = add nuw nsw i32 %2155, %2147
  %2157 = sext i32 %2156 to i64
  %2158 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %2157
  %2159 = shl nuw nsw i32 %2155, 4
  br label %2163

2160:                                             ; preds = %2175
  %2161 = add nuw nsw i32 %2155, 1
  %2162 = icmp eq i32 %2161, 4
  br i1 %2162, label %2151, label %2154, !llvm.loop !145

2163:                                             ; preds = %2175, %2154
  %2164 = phi i1 [ true, %2154 ], [ false, %2175 ]
  %2165 = phi i32 [ 0, %2154 ], [ 1, %2175 ]
  br i1 %2149, label %2166, label %2175

2166:                                             ; preds = %2163
  %2167 = or i32 %2165, %2159
  %2168 = icmp ult i32 %2167, %2143
  br i1 %2168, label %2169, label %2175

2169:                                             ; preds = %2166
  %2170 = add nsw i32 %2167, %2150
  %2171 = sext i32 %2170 to i64
  %2172 = getelementptr inbounds float, float addrspace(1)* %2132, i64 %2171
  %2173 = load <2 x float>, <2 x float>* %2158, align 8, !tbaa !84
  %2174 = extractelement <2 x float> %2173, i32 %2165
  store float %2174, float addrspace(1)* %2172, align 4, !tbaa !100, !alias.scope !131, !noalias !132
  br label %2175

2175:                                             ; preds = %2169, %2166, %2163
  br i1 %2164, label %2163, label %2160, !llvm.loop !146

2176:                                             ; preds = %2151, %2122, %1731, %1702, %1369, %1340, %1010, %766
  call void @llvm.lifetime.end.p0i8(i64 200, i8* nonnull %177) #9
  br label %2177

2177:                                             ; preds = %2176, %52, %12
  ret void
}

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.end.p0i8(i64 immarg, i8* nocapture) #3

; Function Attrs: argmemonly nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.start.p0i8(i64 immarg, i8* nocapture) #3

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare float @llvm.fmuladd.f32(float, float, float) #4

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) local_unnamed_addr #5

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.simdgroup.barrier(i32, i32) local_unnamed_addr #5

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #5

; Function Attrs: argmemonly nofree nounwind willreturn
declare void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noalias nocapture writeonly, i8 addrspace(1)* noalias nocapture readonly, i64, i1 immarg) #6

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
declare i32 @air.min.s.i32(i32, i32) local_unnamed_addr #0

attributes #0 = { mustprogress nofree nosync nounwind readnone willreturn }
attributes #1 = { mustprogress nofree nosync nounwind willreturn "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #2 = { convergent nounwind "frame-pointer"="all" "max-work-group-size"="128" "min-legal-vector-width"="2048" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #3 = { argmemonly nocallback nofree nosync nounwind willreturn }
attributes #4 = { nocallback nofree nosync nounwind readnone speculatable willreturn }
attributes #5 = { convergent mustprogress nounwind willreturn }
attributes #6 = { argmemonly nofree nounwind willreturn }
attributes #7 = { nounwind readnone willreturn }
attributes #8 = { convergent nounwind willreturn }
attributes #9 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!llvm.ident = !{!9}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!air.kernel = !{!15}
!air.function_constants = !{!35, !36, !37, !38, !39, !40}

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
!15 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, %"struct.mlx::steel::GEMMParams.38" addrspace(2)*, %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)*, i32 addrspace(2)*, i64 addrspace(2)*, i32, i32, <3 x i32>, <3 x i32>)* @steel_gemm_fused_tn_float32_float32_bm64_bn64_bk16_wm2_wn2, !16, !17, !34}
!16 = !{}
!17 = !{!18, !19, !20, !22, !23, !25, !27, !29, !30, !31, !32, !33}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"A"}
!19 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"B"}
!20 = !{i32 2, !"air.function_constant", !21, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"C"}
!21 = !{i8 addrspace(2)* @__metal_implicit_fc_pred_0.4, !"bool", !"use_out_source"}
!22 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"D"}
!23 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !24, !"air.arg_type_size", i32 72, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"mlx::steel::GEMMParams", !"air.arg_name", !"params"}
!24 = !{i32 0, i32 4, i32 0, !"int", !"M", i32 4, i32 4, i32 0, !"int", !"N", i32 8, i32 4, i32 0, !"int", !"K", i32 12, i32 4, i32 0, !"int", !"lda", i32 16, i32 4, i32 0, !"int", !"ldb", i32 20, i32 4, i32 0, !"int", !"ldd", i32 24, i32 4, i32 0, !"int", !"tiles_n", i32 28, i32 4, i32 0, !"int", !"tiles_m", i32 32, i32 8, i32 0, !"long", !"batch_stride_a", i32 40, i32 8, i32 0, !"long", !"batch_stride_b", i32 48, i32 8, i32 0, !"long", !"batch_stride_d", i32 56, i32 4, i32 0, !"int", !"swizzle_log", i32 60, i32 4, i32 0, !"int", !"gemm_k_iterations_aligned", i32 64, i32 4, i32 0, !"int", !"batch_ndim"}
!25 = !{i32 5, !"air.function_constant", !21, !"air.buffer", !"air.location_index", i32 5, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !26, !"air.arg_type_size", i32 24, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"mlx::steel::GEMMAddMMParams", !"air.arg_name", !"addmm_params"}
!26 = !{i32 0, i32 4, i32 0, !"int", !"ldc", i32 4, i32 4, i32 0, !"int", !"fdc", i32 8, i32 8, i32 0, !"long", !"batch_stride_c", i32 16, i32 4, i32 0, !"float", !"alpha", i32 20, i32 4, i32 0, !"float", !"beta"}
!27 = !{i32 6, !"air.function_constant", !28, !"air.buffer", !"air.location_index", i32 6, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"batch_shape"}
!28 = !{i8 addrspace(2)* @__metal_implicit_fc_pred_1.5, !"bool", !"has_batch"}
!29 = !{i32 7, !"air.function_constant", !28, !"air.buffer", !"air.location_index", i32 7, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"long", !"air.arg_name", !"batch_strides"}
!30 = !{i32 8, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_lane_id"}
!31 = !{i32 9, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_group_id"}
!32 = !{i32 10, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"tid"}
!33 = !{i32 11, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"lid", !"air.arg_unused"}
!34 = !{!"air.max_work_group_size", i32 128}
!35 = !{i8 addrspace(2)* @_Z9has_batch.MTL_FC_INIT_10_b, !"bool", !"has_batch", i32 10, i1 true}
!36 = !{i8 addrspace(2)* @_Z14use_out_source.MTL_FC_INIT_100_b, !"bool", !"use_out_source", i32 100, i1 true}
!37 = !{i8 addrspace(2)* @_Z8do_axpby.MTL_FC_INIT_110_b, !"bool", !"do_axpby", i32 110, i1 true}
!38 = !{i8 addrspace(2)* @_Z7align_M.MTL_FC_INIT_200_b, !"bool", !"align_M", i32 200, i1 true}
!39 = !{i8 addrspace(2)* @_Z7align_N.MTL_FC_INIT_201_b, !"bool", !"align_N", i32 201, i1 true}
!40 = !{i8 addrspace(2)* @_Z7align_K.MTL_FC_INIT_202_b, !"bool", !"align_K", i32 202, i1 true}
!41 = !{!42, !42, i64 0}
!42 = !{!"bool", !43, i64 0}
!43 = !{!"omnipotent char", !44, i64 0}
!44 = !{!"Simple C++ TBAA"}
!45 = !{i8 0, i8 2}
!46 = !{!47, !48, i64 56}
!47 = !{!"_ZTSN3mlx5steel10GEMMParamsE", !48, i64 0, !48, i64 4, !48, i64 8, !48, i64 12, !48, i64 16, !48, i64 20, !48, i64 24, !48, i64 28, !49, i64 32, !49, i64 40, !49, i64 48, !48, i64 56, !48, i64 60, !48, i64 64}
!48 = !{!"int", !43, i64 0}
!49 = !{!"long", !43, i64 0}
!50 = !{!51}
!51 = distinct !{!51, !52, !"air-alias-scope-arg(4)"}
!52 = distinct !{!52, !"air-alias-scopes(steel_gemm_fused_tn_float32_float32_bm64_bn64_bk16_wm2_wn2)"}
!53 = !{!54, !55, !56, !57, !58, !59, !60}
!54 = distinct !{!54, !52, !"air-alias-scope-arg(0)"}
!55 = distinct !{!55, !52, !"air-alias-scope-arg(1)"}
!56 = distinct !{!56, !52, !"air-alias-scope-arg(2)"}
!57 = distinct !{!57, !52, !"air-alias-scope-arg(3)"}
!58 = distinct !{!58, !52, !"air-alias-scope-arg(5)"}
!59 = distinct !{!59, !52, !"air-alias-scope-arg(6)"}
!60 = distinct !{!60, !52, !"air-alias-scope-arg(7)"}
!61 = !{!47, !48, i64 24}
!62 = !{!47, !48, i64 28}
!63 = !{!47, !48, i64 64}
!64 = !{!48, !48, i64 0}
!65 = !{!59}
!66 = !{!54, !55, !56, !57, !51, !58, !60}
!67 = !{!49, !49, i64 0}
!68 = !{!60}
!69 = !{!54, !55, !56, !57, !51, !58, !59}
!70 = distinct !{!70, !71}
!71 = !{!"llvm.loop.mustprogress"}
!72 = distinct !{!72, !71}
!73 = !{!47, !49, i64 32}
!74 = !{!47, !49, i64 40}
!75 = !{!76, !49, i64 8}
!76 = !{!"_ZTSN3mlx5steel15GEMMAddMMParamsE", !48, i64 0, !48, i64 4, !49, i64 8, !77, i64 16, !77, i64 20}
!77 = !{!"float", !43, i64 0}
!78 = !{!58}
!79 = !{!54, !55, !56, !57, !51, !59, !60}
!80 = !{!47, !49, i64 48}
!81 = !{!47, !48, i64 20}
!82 = !{!76, !48, i64 0}
!83 = !{!76, !48, i64 4}
!84 = !{!43, !43, i64 0}
!85 = !{!86, !90, i64 196}
!86 = !{!"_ZTSN3mlx5steel8BlockMMAIffLi64ELi64ELi16ELi2ELi2ELb1ELb0ELs68ELs68EfNS0_13TransformNoneIffEEEE", !87, i64 0, !88, i64 32, !89, i64 64, !90, i64 192, !90, i64 194, !90, i64 196, !90, i64 198}
!87 = !{!"_ZTSN3mlx5steel7MMATileIfLi4ELi1ENS0_11BaseMMAFragIfLi8ELi8EEEEE", !43, i64 0}
!88 = !{!"_ZTSN3mlx5steel7MMATileIfLi1ELi4ENS0_11BaseMMAFragIfLi8ELi8EEEEE", !43, i64 0}
!89 = !{!"_ZTSN3mlx5steel7MMATileIfLi4ELi4ENS0_11BaseMMAFragIfLi8ELi8EEEEE", !43, i64 0}
!90 = !{!"short", !43, i64 0}
!91 = !{!86, !90, i64 198}
!92 = !{!86, !90, i64 192}
!93 = !{!86, !90, i64 194}
!94 = !{!47, !48, i64 12}
!95 = !{!47, !48, i64 16}
!96 = !{!47, !48, i64 0}
!97 = !{!47, !48, i64 4}
!98 = !{!47, !48, i64 60}
!99 = !{!47, !48, i64 8}
!100 = !{!77, !77, i64 0}
!101 = distinct !{!101, !71, !102}
!102 = !{!"llvm.loop.unroll.full"}
!103 = distinct !{!103, !71, !102}
!104 = !{!54}
!105 = !{!55, !56, !57, !51, !58, !59, !60}
!106 = distinct !{!106, !71, !102}
!107 = distinct !{!107, !71, !102}
!108 = distinct !{!108, !71, !102}
!109 = !{!55}
!110 = !{!54, !56, !57, !51, !58, !59, !60}
!111 = distinct !{!111, !71, !102}
!112 = distinct !{!112, !71, !102}
!113 = distinct !{!113, !71, !102}
!114 = distinct !{!114, !71, !102}
!115 = distinct !{!115, !71, !102}
!116 = distinct !{!116, !71, !102}
!117 = distinct !{!117, !71, !102}
!118 = !{!76, !77, i64 16}
!119 = !{!76, !77, i64 20}
!120 = !{i64 0, i64 32, !84}
!121 = distinct !{!121, !71}
!122 = distinct !{!122, !71, !102}
!123 = distinct !{!123, !71, !102}
!124 = !{!56}
!125 = !{!54, !55, !57, !51, !58, !59, !60}
!126 = distinct !{!126, !71, !102}
!127 = distinct !{!127, !71, !102}
!128 = distinct !{!128, !71, !102}
!129 = distinct !{!129, !71, !102}
!130 = distinct !{!130, !71, !102}
!131 = !{!57}
!132 = !{!54, !55, !56, !51, !58, !59, !60}
!133 = distinct !{!133, !71, !102}
!134 = distinct !{!134, !71}
!135 = distinct !{!135, !71}
!136 = distinct !{!136, !71, !102}
!137 = distinct !{!137, !71, !102}
!138 = distinct !{!138, !71, !102}
!139 = distinct !{!139, !71, !102}
!140 = distinct !{!140, !71, !102}
!141 = distinct !{!141, !71, !102}
!142 = distinct !{!142, !71, !102}
!143 = distinct !{!143, !71, !102}
!144 = distinct !{!144, !71, !102}
!145 = distinct !{!145, !71, !102}
!146 = distinct !{!146, !71, !102}
!147 = distinct !{!147, !71}
!148 = distinct !{!148, !71}

