; MLX 0.32.4.dist (MIT license), function steel_gemm_fused_nn_float32_float32_bm64_bn64_bk16_wm2_wn2 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "steel_gemm_fused_nn_float32_float32_bm64_bn64_bk16_wm2_wn2"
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
@_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs = internal unnamed_addr addrspace(3) global [1088 x float] undef, align 4
@_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As = internal unnamed_addr addrspace(3) global [1280 x float] undef, align 4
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
define weak_odr void @steel_gemm_fused_nn_float32_float32_bm64_bn64_bk16_wm2_wn2(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, float addrspace(1)* noundef "air-buffer-no-alias" %2, float addrspace(1)* noundef "air-buffer-no-alias" %3, %"struct.mlx::steel::GEMMParams.38" addrspace(2)* noundef "air-buffer-no-alias" %4, %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* noundef "air-buffer-no-alias" %5, i32 addrspace(2)* noundef "air-buffer-no-alias" %6, i64 addrspace(2)* noundef "air-buffer-no-alias" %7, i32 noundef %8, i32 noundef %9, <3 x i32> noundef %10, <3 x i32> noundef %11) local_unnamed_addr #2 {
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
  br i1 %51, label %52, label %2176

52:                                               ; preds = %12
  %53 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 7
  %54 = load i32, i32 addrspace(2)* %53, align 4, !tbaa !62, !alias.scope !50, !noalias !53
  %55 = icmp sgt i32 %54, %47
  br i1 %55, label %56, label %2176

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
  %154 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 3
  %155 = load i32, i32 addrspace(2)* %154, align 4, !tbaa !81, !alias.scope !50, !noalias !53
  %156 = sext i32 %155 to i64
  %157 = mul nsw i64 %156, %152
  %158 = getelementptr inbounds float, float addrspace(1)* %144, i64 %157
  %159 = getelementptr inbounds float, float addrspace(1)* %143, i64 %153
  %160 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 5
  %161 = load i32, i32 addrspace(2)* %160, align 4, !tbaa !82, !alias.scope !50, !noalias !53
  %162 = sext i32 %161 to i64
  %163 = mul nsw i64 %162, %152
  %164 = add nsw i64 %163, %153
  %165 = getelementptr inbounds float, float addrspace(1)* %149, i64 %164
  %166 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %167 = icmp eq i8 %166, 0
  br i1 %167, label %179, label %168

168:                                              ; preds = %140
  %169 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %170 = load i32, i32 addrspace(2)* %169, align 8, !tbaa !83, !alias.scope !78, !noalias !79
  %171 = sext i32 %170 to i64
  %172 = mul nsw i64 %171, %152
  %173 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %174 = load i32, i32 addrspace(2)* %173, align 4, !tbaa !84, !alias.scope !78, !noalias !79
  %175 = sext i32 %174 to i64
  %176 = mul nsw i64 %175, %153
  %177 = add i64 %176, %172
  %178 = getelementptr inbounds float, float addrspace(1)* %142, i64 %177
  br label %179

179:                                              ; preds = %168, %140
  %180 = phi float addrspace(1)* [ %178, %168 ], [ %142, %140 ]
  %181 = bitcast %"struct.mlx::steel::BlockMMA.7"* %37 to i8*
  call void @llvm.lifetime.start.p0i8(i64 200, i8* nonnull %181) #9
  %182 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 0
  store <2 x float> zeroinitializer, <2 x float>* %182, align 8, !tbaa !85
  %183 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 1
  %184 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 4
  br label %185

185:                                              ; preds = %185, %179
  %186 = phi <2 x float>* [ %183, %179 ], [ %187, %185 ]
  store <2 x float> zeroinitializer, <2 x float>* %186, align 8, !tbaa !85
  %187 = getelementptr inbounds <2 x float>, <2 x float>* %186, i64 1
  %188 = icmp eq <2 x float>* %187, %184
  br i1 %188, label %189, label %185

189:                                              ; preds = %185
  %190 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 0
  store <2 x float> zeroinitializer, <2 x float>* %190, align 8, !tbaa !85
  %191 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 1
  %192 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 4
  br label %193

193:                                              ; preds = %193, %189
  %194 = phi <2 x float>* [ %191, %189 ], [ %195, %193 ]
  store <2 x float> zeroinitializer, <2 x float>* %194, align 8, !tbaa !85
  %195 = getelementptr inbounds <2 x float>, <2 x float>* %194, i64 1
  %196 = icmp eq <2 x float>* %195, %192
  br i1 %196, label %197, label %193

197:                                              ; preds = %193
  %198 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 0
  store <2 x float> zeroinitializer, <2 x float>* %198, align 8, !tbaa !85
  %199 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 1
  %200 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 16
  br label %201

201:                                              ; preds = %201, %197
  %202 = phi <2 x float>* [ %199, %197 ], [ %203, %201 ]
  store <2 x float> zeroinitializer, <2 x float>* %202, align 8, !tbaa !85
  %203 = getelementptr inbounds <2 x float>, <2 x float>* %202, i64 1
  %204 = icmp eq <2 x float>* %203, %200
  br i1 %204, label %205, label %201

205:                                              ; preds = %201
  %206 = trunc i32 %9 to i16
  %207 = shl i16 %206, 2
  %208 = and i16 %207, -8
  %209 = shl i32 %9, 3
  %210 = and i32 %209, 8
  %211 = lshr i32 %8, 2
  %212 = and i32 %211, 4
  %213 = lshr i32 %8, 1
  %214 = and i32 %213, 3
  %215 = or i32 %212, %214
  %216 = trunc i32 %215 to i16
  %217 = shl nuw nsw i32 %211, 1
  %218 = and i32 %217, 4
  %219 = shl i32 %8, 1
  %220 = and i32 %219, 2
  %221 = or i32 %218, %220
  %222 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 3
  %223 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 4
  %224 = zext i16 %208 to i32
  %225 = or i32 %215, %224
  %226 = mul nuw nsw i32 %225, 20
  %227 = add nuw nsw i32 %226, %221
  %228 = trunc i32 %227 to i16
  %229 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 5
  store i16 %228, i16* %229, align 4, !tbaa !86
  %230 = mul nuw nsw i32 %215, 68
  %231 = or i32 %221, %210
  %232 = add nuw nsw i32 %231, %230
  %233 = trunc i32 %232 to i16
  %234 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 6
  store i16 %233, i16* %234, align 2, !tbaa !92
  %235 = or i16 %208, %216
  store i16 %235, i16* %222, align 8, !tbaa !93
  %236 = or i32 %221, %210
  %237 = trunc i32 %236 to i16
  store i16 %237, i16* %223, align 2, !tbaa !94
  %238 = shl i32 %9, 5
  %239 = add i32 %238, %8
  %240 = trunc i32 %239 to i16
  %241 = sdiv i16 %240, 2
  %242 = srem i16 %240, 2
  %243 = shl nsw i16 %242, 3
  %244 = sext i16 %241 to i32
  %245 = mul nsw i32 %244, 20
  %246 = sext i32 %245 to i64
  %247 = getelementptr inbounds [1280 x float], [1280 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %246
  %248 = sext i16 %243 to i64
  %249 = getelementptr inbounds float, float addrspace(3)* %247, i64 %248
  %250 = mul nsw i32 %155, %244
  %251 = sext i32 %250 to i64
  %252 = getelementptr inbounds float, float addrspace(1)* %158, i64 %251
  %253 = getelementptr inbounds float, float addrspace(1)* %252, i64 %248
  %254 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 4
  %255 = load i32, i32 addrspace(2)* %254, align 8, !tbaa !95, !alias.scope !50, !noalias !53
  %256 = shl nsw i32 %255, 4
  %257 = sdiv i16 %240, 8
  %258 = srem i16 %240, 8
  %259 = shl nsw i16 %258, 3
  %260 = sext i16 %257 to i32
  %261 = mul nsw i32 %260, 68
  %262 = sext i32 %261 to i64
  %263 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %262
  %264 = sext i16 %259 to i64
  %265 = getelementptr inbounds float, float addrspace(3)* %263, i64 %264
  %266 = mul nsw i32 %255, %260
  %267 = sext i32 %266 to i64
  %268 = getelementptr inbounds float, float addrspace(1)* %159, i64 %267
  %269 = getelementptr inbounds float, float addrspace(1)* %268, i64 %264
  %270 = load i8, i8 addrspace(2)* @_ZL7align_M.29, align 1, !tbaa !41, !range !45
  %271 = icmp eq i8 %270, 0
  br i1 %271, label %272, label %279

272:                                              ; preds = %205
  %273 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 0
  %274 = load i32, i32 addrspace(2)* %273, align 8, !tbaa !96, !alias.scope !50, !noalias !53
  %275 = sub nsw i32 %274, %150
  %276 = call i32 @air.min.s.i32(i32 64, i32 %275) #7
  %277 = shl i32 %276, 16
  %278 = ashr exact i32 %277, 16
  br label %279

279:                                              ; preds = %272, %205
  %280 = phi i32 [ %278, %272 ], [ 64, %205 ]
  %281 = trunc i32 %280 to i16
  %282 = load i8, i8 addrspace(2)* @_ZL7align_N.28, align 1, !tbaa !41, !range !45
  %283 = icmp eq i8 %282, 0
  br i1 %283, label %284, label %291

284:                                              ; preds = %279
  %285 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 1
  %286 = load i32, i32 addrspace(2)* %285, align 4, !tbaa !97, !alias.scope !50, !noalias !53
  %287 = sub nsw i32 %286, %151
  %288 = call i32 @air.min.s.i32(i32 64, i32 %287) #7
  %289 = shl i32 %288, 16
  %290 = ashr exact i32 %289, 16
  br label %291

291:                                              ; preds = %284, %279
  %292 = phi i32 [ %290, %284 ], [ 64, %279 ]
  %293 = trunc i32 %292 to i16
  %294 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 12
  %295 = load i32, i32 addrspace(2)* %294, align 4, !tbaa !98, !alias.scope !50, !noalias !53
  %296 = load i8, i8 addrspace(2)* @_ZL7align_K.27, align 1, !tbaa !41, !range !45
  %297 = icmp eq i8 %296, 0
  br i1 %297, label %298, label %543

298:                                              ; preds = %291
  %299 = shl nsw i32 %295, 4
  %300 = getelementptr inbounds %"struct.mlx::steel::GEMMParams.38", %"struct.mlx::steel::GEMMParams.38" addrspace(2)* %4, i64 0, i32 2
  %301 = load i32, i32 addrspace(2)* %300, align 8, !tbaa !99, !alias.scope !50, !noalias !53
  %302 = sub nsw i32 %301, %299
  %303 = sext i32 %299 to i64
  %304 = sext i32 %255 to i64
  %305 = mul nsw i64 %303, %304
  %306 = getelementptr inbounds float, float addrspace(1)* %253, i64 %303
  %307 = getelementptr inbounds float, float addrspace(1)* %269, i64 %305
  %308 = trunc i32 %302 to i16
  %309 = insertelement <2 x i16> undef, i16 %308, i64 0
  %310 = insertelement <2 x i16> %309, i16 %281, i64 1
  %311 = insertelement <2 x i16> undef, i16 %293, i64 0
  %312 = insertelement <2 x i16> %311, i16 %308, i64 1
  %313 = insertelement <2 x i16> undef, i16 %243, i64 0
  %314 = insertelement <2 x i16> %313, i16 %241, i64 1
  %315 = sub <2 x i16> %310, %314
  %316 = extractelement <2 x i16> %315, i64 0
  %317 = icmp slt i16 %316, 1
  %318 = extractelement <2 x i16> %315, i64 1
  %319 = icmp slt i16 %318, 1
  %320 = select i1 %317, i1 true, i1 %319
  br i1 %320, label %321, label %327

321:                                              ; preds = %321, %298
  %322 = phi i32 [ %325, %321 ], [ 0, %298 ]
  %323 = zext i32 %322 to i64
  %324 = getelementptr inbounds float, float addrspace(3)* %249, i64 %323
  store float 0.000000e+00, float addrspace(3)* %324, align 4, !tbaa !100
  %325 = add nuw nsw i32 %322, 1
  %326 = icmp eq i32 %325, 8
  br i1 %326, label %374, label %321, !llvm.loop !101

327:                                              ; preds = %298
  %328 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 0
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %328) #9
  %329 = bitcast [8 x float]* %36 to i8*
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %329) #9
  br label %330

330:                                              ; preds = %330, %327
  %331 = phi i16 [ 0, %327 ], [ %336, %330 ]
  %332 = icmp slt i16 %331, %316
  %333 = zext i16 %331 to i64
  %334 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 %333
  %335 = zext i1 %332 to i8
  store i8 %335, i8* %334, align 1, !tbaa !41
  %336 = add nuw nsw i16 %331, 1
  %337 = icmp eq i16 %336, 8
  br i1 %337, label %338, label %330, !llvm.loop !103

338:                                              ; preds = %338, %330
  %339 = phi i32 [ %349, %338 ], [ 0, %330 ]
  %340 = zext i32 %339 to i64
  %341 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 %340
  %342 = load i8, i8* %341, align 1, !tbaa !41, !range !45
  %343 = icmp eq i8 %342, 0
  %344 = zext i32 %339 to i64
  %345 = select i1 %343, i64 0, i64 %344
  %346 = getelementptr inbounds float, float addrspace(1)* %306, i64 %345
  %347 = load float, float addrspace(1)* %346, align 4, !tbaa !100, !alias.scope !104, !noalias !105
  %348 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %340
  store float %347, float* %348, align 4, !tbaa !100
  %349 = add nuw nsw i32 %339, 1
  %350 = icmp eq i32 %349, 8
  br i1 %350, label %351, label %338, !llvm.loop !106

351:                                              ; preds = %360, %338
  %352 = phi i16 [ %363, %360 ], [ 0, %338 ]
  %353 = zext i16 %352 to i64
  %354 = getelementptr inbounds [8 x i8], [8 x i8]* %35, i64 0, i64 %353
  %355 = load i8, i8* %354, align 1, !tbaa !41, !range !45
  %356 = icmp eq i8 %355, 0
  br i1 %356, label %360, label %357

357:                                              ; preds = %351
  %358 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %353
  %359 = load float, float* %358, align 4, !tbaa !100
  br label %360

360:                                              ; preds = %357, %351
  %361 = phi float [ %359, %357 ], [ 0.000000e+00, %351 ]
  %362 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %353
  store float %361, float* %362, align 4, !tbaa !100
  %363 = add nuw nsw i16 %352, 1
  %364 = icmp eq i16 %363, 8
  br i1 %364, label %366, label %351, !llvm.loop !107

365:                                              ; preds = %366
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %329) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %328) #9
  br label %374

366:                                              ; preds = %366, %360
  %367 = phi i32 [ %372, %366 ], [ 0, %360 ]
  %368 = zext i32 %367 to i64
  %369 = getelementptr inbounds [8 x float], [8 x float]* %36, i64 0, i64 %368
  %370 = load float, float* %369, align 4, !tbaa !100
  %371 = getelementptr inbounds float, float addrspace(3)* %249, i64 %368
  store float %370, float addrspace(3)* %371, align 4, !tbaa !100
  %372 = add nuw nsw i32 %367, 1
  %373 = icmp eq i32 %372, 8
  br i1 %373, label %365, label %366, !llvm.loop !108

374:                                              ; preds = %365, %321
  %375 = insertelement <2 x i16> undef, i16 %259, i64 0
  %376 = insertelement <2 x i16> %375, i16 %257, i64 1
  %377 = sub <2 x i16> %312, %376
  %378 = extractelement <2 x i16> %377, i64 0
  %379 = icmp slt i16 %378, 1
  %380 = extractelement <2 x i16> %377, i64 1
  %381 = icmp slt i16 %380, 1
  %382 = select i1 %379, i1 true, i1 %381
  br i1 %382, label %383, label %389

383:                                              ; preds = %383, %374
  %384 = phi i32 [ %387, %383 ], [ 0, %374 ]
  %385 = zext i32 %384 to i64
  %386 = getelementptr inbounds float, float addrspace(3)* %265, i64 %385
  store float 0.000000e+00, float addrspace(3)* %386, align 4, !tbaa !100
  %387 = add nuw nsw i32 %384, 1
  %388 = icmp eq i32 %387, 8
  br i1 %388, label %436, label %383, !llvm.loop !109

389:                                              ; preds = %374
  %390 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 0
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %390) #9
  %391 = bitcast [8 x float]* %34 to i8*
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %391) #9
  br label %392

392:                                              ; preds = %392, %389
  %393 = phi i16 [ 0, %389 ], [ %398, %392 ]
  %394 = icmp slt i16 %393, %378
  %395 = zext i16 %393 to i64
  %396 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 %395
  %397 = zext i1 %394 to i8
  store i8 %397, i8* %396, align 1, !tbaa !41
  %398 = add nuw nsw i16 %393, 1
  %399 = icmp eq i16 %398, 8
  br i1 %399, label %400, label %392, !llvm.loop !110

400:                                              ; preds = %400, %392
  %401 = phi i32 [ %411, %400 ], [ 0, %392 ]
  %402 = zext i32 %401 to i64
  %403 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 %402
  %404 = load i8, i8* %403, align 1, !tbaa !41, !range !45
  %405 = icmp eq i8 %404, 0
  %406 = zext i32 %401 to i64
  %407 = select i1 %405, i64 0, i64 %406
  %408 = getelementptr inbounds float, float addrspace(1)* %307, i64 %407
  %409 = load float, float addrspace(1)* %408, align 4, !tbaa !100, !alias.scope !111, !noalias !112
  %410 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %402
  store float %409, float* %410, align 4, !tbaa !100
  %411 = add nuw nsw i32 %401, 1
  %412 = icmp eq i32 %411, 8
  br i1 %412, label %413, label %400, !llvm.loop !113

413:                                              ; preds = %422, %400
  %414 = phi i16 [ %425, %422 ], [ 0, %400 ]
  %415 = zext i16 %414 to i64
  %416 = getelementptr inbounds [8 x i8], [8 x i8]* %33, i64 0, i64 %415
  %417 = load i8, i8* %416, align 1, !tbaa !41, !range !45
  %418 = icmp eq i8 %417, 0
  br i1 %418, label %422, label %419

419:                                              ; preds = %413
  %420 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %415
  %421 = load float, float* %420, align 4, !tbaa !100
  br label %422

422:                                              ; preds = %419, %413
  %423 = phi float [ %421, %419 ], [ 0.000000e+00, %413 ]
  %424 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %415
  store float %423, float* %424, align 4, !tbaa !100
  %425 = add nuw nsw i16 %414, 1
  %426 = icmp eq i16 %425, 8
  br i1 %426, label %428, label %413, !llvm.loop !114

427:                                              ; preds = %428
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %391) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %390) #9
  br label %436

428:                                              ; preds = %428, %422
  %429 = phi i32 [ %434, %428 ], [ 0, %422 ]
  %430 = zext i32 %429 to i64
  %431 = getelementptr inbounds [8 x float], [8 x float]* %34, i64 0, i64 %430
  %432 = load float, float* %431, align 4, !tbaa !100
  %433 = getelementptr inbounds float, float addrspace(3)* %265, i64 %430
  store float %432, float addrspace(3)* %433, align 4, !tbaa !100
  %434 = add nuw nsw i32 %429, 1
  %435 = icmp eq i32 %434, 8
  br i1 %435, label %427, label %428, !llvm.loop !115

436:                                              ; preds = %427, %383
  call void @air.wg.barrier(i32 2, i32 1) #8
  %437 = load i16, i16* %229, align 4, !tbaa !86
  %438 = sext i16 %437 to i64
  %439 = getelementptr inbounds [1280 x float], [1280 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %438
  %440 = load i16, i16* %234, align 2, !tbaa !92
  %441 = sext i16 %440 to i64
  %442 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %441
  br label %443

443:                                              ; preds = %529, %436
  %444 = phi i32 [ 0, %436 ], [ %534, %529 ]
  %445 = phi float addrspace(3)* [ %442, %436 ], [ %531, %529 ]
  %446 = phi float addrspace(3)* [ %439, %436 ], [ %530, %529 ]
  %447 = phi <64 x float> [ undef, %436 ], [ %518, %529 ]
  %448 = phi <64 x float> [ undef, %436 ], [ %521, %529 ]
  %449 = phi <64 x float> [ undef, %436 ], [ %524, %529 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %450

450:                                              ; preds = %458, %443
  %451 = phi i32 [ 0, %443 ], [ %459, %458 ]
  %452 = mul nuw nsw i32 %451, 320
  %453 = zext i32 %451 to i64
  %454 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %453
  %455 = zext i32 %452 to i64
  %456 = getelementptr inbounds float, float addrspace(3)* %446, i64 %455
  %457 = load <2 x float>, <2 x float>* %454, align 8
  br label %461

458:                                              ; preds = %461
  store <2 x float> %468, <2 x float>* %454, align 8
  %459 = add nuw nsw i32 %451, 1
  %460 = icmp eq i32 %459, 4
  br i1 %460, label %469, label %450, !llvm.loop !116

461:                                              ; preds = %461, %450
  %462 = phi i1 [ true, %450 ], [ false, %461 ]
  %463 = phi i32 [ 0, %450 ], [ 1, %461 ]
  %464 = phi <2 x float> [ %457, %450 ], [ %468, %461 ]
  %465 = zext i32 %463 to i64
  %466 = getelementptr inbounds float, float addrspace(3)* %456, i64 %465
  %467 = load float, float addrspace(3)* %466, align 4, !tbaa !100
  %468 = insertelement <2 x float> %464, float %467, i32 %463
  br i1 %462, label %461, label %458, !llvm.loop !117

469:                                              ; preds = %458
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %471

470:                                              ; preds = %479
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %490

471:                                              ; preds = %479, %469
  %472 = phi i32 [ 0, %469 ], [ %480, %479 ]
  %473 = zext i32 %472 to i64
  %474 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %473
  %475 = shl nsw i32 %472, 4
  %476 = zext i32 %475 to i64
  %477 = getelementptr inbounds float, float addrspace(3)* %445, i64 %476
  %478 = load <2 x float>, <2 x float>* %474, align 8
  br label %482

479:                                              ; preds = %482
  store <2 x float> %489, <2 x float>* %474, align 8
  %480 = add nuw nsw i32 %472, 1
  %481 = icmp eq i32 %480, 4
  br i1 %481, label %470, label %471, !llvm.loop !118

482:                                              ; preds = %482, %471
  %483 = phi i1 [ true, %471 ], [ false, %482 ]
  %484 = phi i32 [ 0, %471 ], [ 1, %482 ]
  %485 = phi <2 x float> [ %478, %471 ], [ %489, %482 ]
  %486 = zext i32 %484 to i64
  %487 = getelementptr inbounds float, float addrspace(3)* %477, i64 %486
  %488 = load float, float addrspace(3)* %487, align 4, !tbaa !100
  %489 = insertelement <2 x float> %485, float %488, i32 %484
  br i1 %483, label %482, label %479, !llvm.loop !119

490:                                              ; preds = %500, %470
  %491 = phi i32 [ 0, %470 ], [ %501, %500 ]
  %492 = phi <64 x float> [ %447, %470 ], [ %518, %500 ]
  %493 = phi <64 x float> [ %448, %470 ], [ %521, %500 ]
  %494 = phi <64 x float> [ %449, %470 ], [ %524, %500 ]
  %495 = and i32 %491, 1
  %496 = icmp eq i32 %495, 0
  %497 = shl nsw i32 %491, 2
  %498 = zext i32 %491 to i64
  %499 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %498
  br label %503

500:                                              ; preds = %503
  %501 = add nuw nsw i32 %491, 1
  %502 = icmp eq i32 %501, 4
  br i1 %502, label %529, label %490, !llvm.loop !120

503:                                              ; preds = %503, %490
  %504 = phi i16 [ 0, %490 ], [ %527, %503 ]
  %505 = phi <64 x float> [ %492, %490 ], [ %518, %503 ]
  %506 = phi <64 x float> [ %493, %490 ], [ %521, %503 ]
  %507 = phi <64 x float> [ %494, %490 ], [ %524, %503 ]
  %508 = sub nuw nsw i16 3, %504
  %509 = select i1 %496, i16 %504, i16 %508
  %510 = sext i16 %509 to i32
  %511 = add nsw i32 %497, %510
  %512 = sext i32 %511 to i64
  %513 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %512
  %514 = sext i16 %509 to i64
  %515 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %514
  %516 = load <2 x float>, <2 x float>* %499, align 8, !tbaa !85
  %517 = shufflevector <2 x float> %516, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %518 = shufflevector <64 x float> %517, <64 x float> %505, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %519 = load <2 x float>, <2 x float>* %515, align 8, !tbaa !85
  %520 = shufflevector <2 x float> %519, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %521 = shufflevector <64 x float> %520, <64 x float> %506, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %522 = load <2 x float>, <2 x float>* %513, align 8, !tbaa !85
  %523 = shufflevector <2 x float> %522, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %524 = shufflevector <64 x float> %523, <64 x float> %507, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %525 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %518, <64 x float> %521, <64 x float> %524) #8
  %526 = shufflevector <64 x float> %525, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %526, <2 x float>* %513, align 8, !tbaa !85
  %527 = add nuw nsw i16 %504, 1
  %528 = icmp eq i16 %527, 4
  br i1 %528, label %500, label %503, !llvm.loop !121

529:                                              ; preds = %500
  %530 = getelementptr inbounds float, float addrspace(3)* %446, i64 8
  %531 = getelementptr inbounds float, float addrspace(3)* %445, i64 544
  %532 = shl nsw i32 %444, 16
  %533 = add i32 %532, 524288
  %534 = ashr exact i32 %533, 16
  %535 = icmp slt i32 %533, 1048576
  br i1 %535, label %443, label %536, !llvm.loop !122

536:                                              ; preds = %529
  %537 = sub nsw i64 0, %303
  %538 = getelementptr inbounds float, float addrspace(1)* %306, i64 %537
  %539 = sub i64 0, %305
  %540 = getelementptr inbounds float, float addrspace(1)* %307, i64 %539
  %541 = load i8, i8 addrspace(2)* @_ZL7align_M.29, align 1, !tbaa !41, !range !45
  %542 = load i8, i8 addrspace(2)* @_ZL7align_N.28, align 1
  br label %543

543:                                              ; preds = %536, %291
  %544 = phi i8 [ %542, %536 ], [ %282, %291 ]
  %545 = phi i8 [ %541, %536 ], [ %270, %291 ]
  %546 = phi float addrspace(1)* [ %538, %536 ], [ %253, %291 ]
  %547 = phi float addrspace(1)* [ %540, %536 ], [ %269, %291 ]
  %548 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 3
  %549 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 4
  %550 = load float, float addrspace(2)* %548, align 8, !tbaa !123, !alias.scope !78, !noalias !79
  %551 = load float, float addrspace(2)* %549, align 4, !tbaa !124, !alias.scope !78, !noalias !79
  %552 = icmp eq i8 %545, 0
  %553 = icmp eq i8 %544, 0
  %554 = select i1 %552, i1 true, i1 %553
  br i1 %554, label %789, label %555

555:                                              ; preds = %543
  %556 = icmp sgt i32 %295, 0
  br i1 %556, label %557, label %561

557:                                              ; preds = %555
  %558 = sext i32 %256 to i64
  %559 = bitcast float addrspace(3)* %249 to i8 addrspace(3)*
  %560 = bitcast float addrspace(3)* %265 to i8 addrspace(3)*
  br label %564

561:                                              ; preds = %672, %555
  call void @air.wg.barrier(i32 0, i32 1) #8
  %562 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %563 = icmp eq i8 %562, 0
  br i1 %563, label %757, label %677

564:                                              ; preds = %672, %557
  %565 = phi i32 [ 0, %557 ], [ %675, %672 ]
  %566 = phi float addrspace(1)* [ %547, %557 ], [ %674, %672 ]
  %567 = phi <64 x float> [ undef, %557 ], [ %654, %672 ]
  %568 = phi <64 x float> [ undef, %557 ], [ %657, %672 ]
  %569 = phi float addrspace(1)* [ %546, %557 ], [ %673, %672 ]
  %570 = phi <64 x float> [ undef, %557 ], [ %660, %672 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  %571 = bitcast float addrspace(1)* %569 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %559, i8 addrspace(1)* noundef align 4 dereferenceable(32) %571, i64 32, i1 false) #9, !tbaa.struct !125
  %572 = bitcast float addrspace(1)* %566 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %560, i8 addrspace(1)* noundef align 4 dereferenceable(32) %572, i64 32, i1 false) #9, !tbaa.struct !125
  call void @air.wg.barrier(i32 2, i32 1) #8
  %573 = load i16, i16* %229, align 4, !tbaa !86
  %574 = sext i16 %573 to i64
  %575 = getelementptr inbounds [1280 x float], [1280 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %574
  %576 = load i16, i16* %234, align 2, !tbaa !92
  %577 = sext i16 %576 to i64
  %578 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %577
  br label %579

579:                                              ; preds = %665, %564
  %580 = phi i32 [ 0, %564 ], [ %670, %665 ]
  %581 = phi float addrspace(3)* [ %578, %564 ], [ %667, %665 ]
  %582 = phi float addrspace(3)* [ %575, %564 ], [ %666, %665 ]
  %583 = phi <64 x float> [ %567, %564 ], [ %654, %665 ]
  %584 = phi <64 x float> [ %568, %564 ], [ %657, %665 ]
  %585 = phi <64 x float> [ %570, %564 ], [ %660, %665 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %586

586:                                              ; preds = %594, %579
  %587 = phi i32 [ 0, %579 ], [ %595, %594 ]
  %588 = mul nuw nsw i32 %587, 320
  %589 = zext i32 %587 to i64
  %590 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %589
  %591 = zext i32 %588 to i64
  %592 = getelementptr inbounds float, float addrspace(3)* %582, i64 %591
  %593 = load <2 x float>, <2 x float>* %590, align 8
  br label %597

594:                                              ; preds = %597
  store <2 x float> %604, <2 x float>* %590, align 8
  %595 = add nuw nsw i32 %587, 1
  %596 = icmp eq i32 %595, 4
  br i1 %596, label %605, label %586, !llvm.loop !116

597:                                              ; preds = %597, %586
  %598 = phi i1 [ true, %586 ], [ false, %597 ]
  %599 = phi i32 [ 0, %586 ], [ 1, %597 ]
  %600 = phi <2 x float> [ %593, %586 ], [ %604, %597 ]
  %601 = zext i32 %599 to i64
  %602 = getelementptr inbounds float, float addrspace(3)* %592, i64 %601
  %603 = load float, float addrspace(3)* %602, align 4, !tbaa !100
  %604 = insertelement <2 x float> %600, float %603, i32 %599
  br i1 %598, label %597, label %594, !llvm.loop !117

605:                                              ; preds = %594
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %607

606:                                              ; preds = %615
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %626

607:                                              ; preds = %615, %605
  %608 = phi i32 [ 0, %605 ], [ %616, %615 ]
  %609 = zext i32 %608 to i64
  %610 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %609
  %611 = shl nsw i32 %608, 4
  %612 = zext i32 %611 to i64
  %613 = getelementptr inbounds float, float addrspace(3)* %581, i64 %612
  %614 = load <2 x float>, <2 x float>* %610, align 8
  br label %618

615:                                              ; preds = %618
  store <2 x float> %625, <2 x float>* %610, align 8
  %616 = add nuw nsw i32 %608, 1
  %617 = icmp eq i32 %616, 4
  br i1 %617, label %606, label %607, !llvm.loop !118

618:                                              ; preds = %618, %607
  %619 = phi i1 [ true, %607 ], [ false, %618 ]
  %620 = phi i32 [ 0, %607 ], [ 1, %618 ]
  %621 = phi <2 x float> [ %614, %607 ], [ %625, %618 ]
  %622 = zext i32 %620 to i64
  %623 = getelementptr inbounds float, float addrspace(3)* %613, i64 %622
  %624 = load float, float addrspace(3)* %623, align 4, !tbaa !100
  %625 = insertelement <2 x float> %621, float %624, i32 %620
  br i1 %619, label %618, label %615, !llvm.loop !119

626:                                              ; preds = %636, %606
  %627 = phi i32 [ 0, %606 ], [ %637, %636 ]
  %628 = phi <64 x float> [ %583, %606 ], [ %654, %636 ]
  %629 = phi <64 x float> [ %584, %606 ], [ %657, %636 ]
  %630 = phi <64 x float> [ %585, %606 ], [ %660, %636 ]
  %631 = and i32 %627, 1
  %632 = icmp eq i32 %631, 0
  %633 = shl nsw i32 %627, 2
  %634 = zext i32 %627 to i64
  %635 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %634
  br label %639

636:                                              ; preds = %639
  %637 = add nuw nsw i32 %627, 1
  %638 = icmp eq i32 %637, 4
  br i1 %638, label %665, label %626, !llvm.loop !120

639:                                              ; preds = %639, %626
  %640 = phi i16 [ 0, %626 ], [ %663, %639 ]
  %641 = phi <64 x float> [ %628, %626 ], [ %654, %639 ]
  %642 = phi <64 x float> [ %629, %626 ], [ %657, %639 ]
  %643 = phi <64 x float> [ %630, %626 ], [ %660, %639 ]
  %644 = sub nuw nsw i16 3, %640
  %645 = select i1 %632, i16 %640, i16 %644
  %646 = sext i16 %645 to i32
  %647 = add nsw i32 %633, %646
  %648 = sext i32 %647 to i64
  %649 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %648
  %650 = sext i16 %645 to i64
  %651 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %650
  %652 = load <2 x float>, <2 x float>* %635, align 8, !tbaa !85
  %653 = shufflevector <2 x float> %652, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %654 = shufflevector <64 x float> %653, <64 x float> %641, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %655 = load <2 x float>, <2 x float>* %651, align 8, !tbaa !85
  %656 = shufflevector <2 x float> %655, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %657 = shufflevector <64 x float> %656, <64 x float> %642, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %658 = load <2 x float>, <2 x float>* %649, align 8, !tbaa !85
  %659 = shufflevector <2 x float> %658, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %660 = shufflevector <64 x float> %659, <64 x float> %643, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %661 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %654, <64 x float> %657, <64 x float> %660) #8
  %662 = shufflevector <64 x float> %661, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %662, <2 x float>* %649, align 8, !tbaa !85
  %663 = add nuw nsw i16 %640, 1
  %664 = icmp eq i16 %663, 4
  br i1 %664, label %636, label %639, !llvm.loop !121

665:                                              ; preds = %636
  %666 = getelementptr inbounds float, float addrspace(3)* %582, i64 8
  %667 = getelementptr inbounds float, float addrspace(3)* %581, i64 544
  %668 = shl nsw i32 %580, 16
  %669 = add i32 %668, 524288
  %670 = ashr exact i32 %669, 16
  %671 = icmp slt i32 %669, 1048576
  br i1 %671, label %579, label %672, !llvm.loop !122

672:                                              ; preds = %665
  %673 = getelementptr inbounds float, float addrspace(1)* %569, i64 16
  %674 = getelementptr inbounds float, float addrspace(1)* %566, i64 %558
  %675 = add nuw nsw i32 %565, 1
  %676 = icmp eq i32 %675, %295
  br i1 %676, label %561, label %564, !llvm.loop !126

677:                                              ; preds = %561
  %678 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %679 = icmp eq i8 %678, 0
  %680 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %681 = load i32, i32 addrspace(2)* %680, align 8, !tbaa !83
  %682 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %683 = load i32, i32 addrspace(2)* %682, align 4, !tbaa !84
  %684 = load i16, i16* %222, align 8, !tbaa !93
  %685 = sext i16 %684 to i32
  %686 = mul nsw i32 %681, %685
  %687 = load i16, i16* %223, align 2, !tbaa !94
  %688 = sext i16 %687 to i32
  %689 = mul nsw i32 %683, %688
  %690 = add nsw i32 %689, %686
  %691 = sext i32 %690 to i64
  %692 = getelementptr inbounds float, float addrspace(1)* %180, i64 %691
  %693 = shl i32 %681, 4
  br i1 %679, label %726, label %694

694:                                              ; preds = %698, %677
  %695 = phi i32 [ %699, %698 ], [ 0, %677 ]
  %696 = shl nsw i32 %695, 2
  %697 = mul i32 %693, %695
  br label %701

698:                                              ; preds = %708
  %699 = add nuw nsw i32 %695, 1
  %700 = icmp eq i32 %699, 4
  br i1 %700, label %757, label %694, !llvm.loop !127

701:                                              ; preds = %708, %694
  %702 = phi i32 [ 0, %694 ], [ %709, %708 ]
  %703 = add nuw nsw i32 %702, %696
  %704 = zext i32 %703 to i64
  %705 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %704
  %706 = shl i32 %702, 4
  %707 = load <2 x float>, <2 x float>* %705, align 8
  br label %711

708:                                              ; preds = %711
  store <2 x float> %725, <2 x float>* %705, align 8
  %709 = add nuw nsw i32 %702, 1
  %710 = icmp eq i32 %709, 4
  br i1 %710, label %698, label %701, !llvm.loop !128

711:                                              ; preds = %711, %701
  %712 = phi i1 [ true, %701 ], [ false, %711 ]
  %713 = phi i32 [ 0, %701 ], [ 1, %711 ]
  %714 = phi <2 x float> [ %707, %701 ], [ %725, %711 ]
  %715 = trunc i32 %713 to i16
  %716 = extractelement <2 x float> %714, i16 %715
  %717 = or i32 %713, %706
  %718 = mul i32 %717, %683
  %719 = add i32 %718, %697
  %720 = sext i32 %719 to i64
  %721 = getelementptr inbounds float, float addrspace(1)* %692, i64 %720
  %722 = load float, float addrspace(1)* %721, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  %723 = fmul float %551, %722
  %724 = call float @llvm.fmuladd.f32(float %716, float %550, float %723) #9
  %725 = insertelement <2 x float> %714, float %724, i16 %715
  br i1 %712, label %711, label %708, !llvm.loop !131

726:                                              ; preds = %730, %677
  %727 = phi i32 [ %731, %730 ], [ 0, %677 ]
  %728 = shl nsw i32 %727, 2
  %729 = mul i32 %693, %727
  br label %733

730:                                              ; preds = %740
  %731 = add nuw nsw i32 %727, 1
  %732 = icmp eq i32 %731, 4
  br i1 %732, label %757, label %726, !llvm.loop !132

733:                                              ; preds = %740, %726
  %734 = phi i32 [ 0, %726 ], [ %741, %740 ]
  %735 = add nuw nsw i32 %734, %728
  %736 = zext i32 %735 to i64
  %737 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %736
  %738 = shl i32 %734, 4
  %739 = load <2 x float>, <2 x float>* %737, align 8
  br label %743

740:                                              ; preds = %743
  store <2 x float> %756, <2 x float>* %737, align 8
  %741 = add nuw nsw i32 %734, 1
  %742 = icmp eq i32 %741, 4
  br i1 %742, label %730, label %733, !llvm.loop !133

743:                                              ; preds = %743, %733
  %744 = phi i1 [ true, %733 ], [ false, %743 ]
  %745 = phi i32 [ 0, %733 ], [ 1, %743 ]
  %746 = phi <2 x float> [ %739, %733 ], [ %756, %743 ]
  %747 = trunc i32 %745 to i16
  %748 = extractelement <2 x float> %746, i16 %747
  %749 = or i32 %745, %738
  %750 = mul i32 %749, %683
  %751 = add i32 %750, %729
  %752 = sext i32 %751 to i64
  %753 = getelementptr inbounds float, float addrspace(1)* %692, i64 %752
  %754 = load float, float addrspace(1)* %753, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  %755 = fadd float %748, %754
  %756 = insertelement <2 x float> %746, float %755, i16 %747
  br i1 %744, label %743, label %740, !llvm.loop !134

757:                                              ; preds = %730, %698, %561
  %758 = load i32, i32 addrspace(2)* %160, align 4, !tbaa !82, !alias.scope !50, !noalias !53
  %759 = load i16, i16* %222, align 8, !tbaa !93
  %760 = sext i16 %759 to i32
  %761 = mul nsw i32 %758, %760
  %762 = load i16, i16* %223, align 2, !tbaa !94
  %763 = sext i16 %762 to i32
  %764 = add nsw i32 %761, %763
  %765 = sext i32 %764 to i64
  %766 = getelementptr inbounds float, float addrspace(1)* %165, i64 %765
  br label %767

767:                                              ; preds = %771, %757
  %768 = phi i32 [ 0, %757 ], [ %772, %771 ]
  %769 = shl nsw i32 %768, 2
  %770 = mul i32 %768, %758
  br label %774

771:                                              ; preds = %774
  %772 = add nuw nsw i32 %768, 1
  %773 = icmp eq i32 %772, 4
  br i1 %773, label %2175, label %767, !llvm.loop !135

774:                                              ; preds = %774, %767
  %775 = phi i32 [ 0, %767 ], [ %787, %774 ]
  %776 = add nuw nsw i32 %775, %769
  %777 = zext i32 %776 to i64
  %778 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %777
  %779 = add i32 %775, %770
  %780 = shl i32 %779, 4
  %781 = sext i32 %780 to i64
  %782 = getelementptr inbounds float, float addrspace(1)* %766, i64 %781
  %783 = load <2 x float>, <2 x float>* %778, align 8, !tbaa !85
  %784 = extractelement <2 x float> %783, i64 0
  store float %784, float addrspace(1)* %782, align 4, !tbaa !100, !alias.scope !136, !noalias !137
  %785 = extractelement <2 x float> %783, i64 1
  %786 = getelementptr inbounds float, float addrspace(1)* %782, i64 1
  store float %785, float addrspace(1)* %786, align 4, !tbaa !100, !alias.scope !136, !noalias !137
  %787 = add nuw nsw i32 %775, 1
  %788 = icmp eq i32 %787, 4
  br i1 %788, label %771, label %774, !llvm.loop !138

789:                                              ; preds = %543
  %790 = icmp ne i8 %545, 0
  %791 = icmp eq i32 %280, 64
  %792 = select i1 %790, i1 true, i1 %791
  br i1 %792, label %793, label %1031

793:                                              ; preds = %789
  %794 = icmp ne i8 %544, 0
  %795 = icmp eq i32 %292, 64
  %796 = select i1 %794, i1 true, i1 %795
  br i1 %796, label %797, label %1031

797:                                              ; preds = %793
  %798 = icmp sgt i32 %295, 0
  br i1 %798, label %799, label %916

799:                                              ; preds = %797
  %800 = sext i32 %256 to i64
  %801 = bitcast float addrspace(3)* %249 to i8 addrspace(3)*
  %802 = bitcast float addrspace(3)* %265 to i8 addrspace(3)*
  br label %803

803:                                              ; preds = %911, %799
  %804 = phi i32 [ 0, %799 ], [ %914, %911 ]
  %805 = phi <64 x float> [ undef, %799 ], [ %893, %911 ]
  %806 = phi float addrspace(1)* [ %547, %799 ], [ %913, %911 ]
  %807 = phi <64 x float> [ undef, %799 ], [ %896, %911 ]
  %808 = phi <64 x float> [ undef, %799 ], [ %899, %911 ]
  %809 = phi float addrspace(1)* [ %546, %799 ], [ %912, %911 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  %810 = bitcast float addrspace(1)* %809 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %801, i8 addrspace(1)* noundef align 4 dereferenceable(32) %810, i64 32, i1 false) #9, !tbaa.struct !125
  %811 = bitcast float addrspace(1)* %806 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %802, i8 addrspace(1)* noundef align 4 dereferenceable(32) %811, i64 32, i1 false) #9, !tbaa.struct !125
  call void @air.wg.barrier(i32 2, i32 1) #8
  %812 = load i16, i16* %229, align 4, !tbaa !86
  %813 = sext i16 %812 to i64
  %814 = getelementptr inbounds [1280 x float], [1280 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %813
  %815 = load i16, i16* %234, align 2, !tbaa !92
  %816 = sext i16 %815 to i64
  %817 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %816
  br label %818

818:                                              ; preds = %904, %803
  %819 = phi i32 [ 0, %803 ], [ %909, %904 ]
  %820 = phi float addrspace(3)* [ %817, %803 ], [ %906, %904 ]
  %821 = phi float addrspace(3)* [ %814, %803 ], [ %905, %904 ]
  %822 = phi <64 x float> [ %805, %803 ], [ %893, %904 ]
  %823 = phi <64 x float> [ %807, %803 ], [ %896, %904 ]
  %824 = phi <64 x float> [ %808, %803 ], [ %899, %904 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %825

825:                                              ; preds = %833, %818
  %826 = phi i32 [ 0, %818 ], [ %834, %833 ]
  %827 = mul nuw nsw i32 %826, 320
  %828 = zext i32 %826 to i64
  %829 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %828
  %830 = zext i32 %827 to i64
  %831 = getelementptr inbounds float, float addrspace(3)* %821, i64 %830
  %832 = load <2 x float>, <2 x float>* %829, align 8
  br label %836

833:                                              ; preds = %836
  store <2 x float> %843, <2 x float>* %829, align 8
  %834 = add nuw nsw i32 %826, 1
  %835 = icmp eq i32 %834, 4
  br i1 %835, label %844, label %825, !llvm.loop !116

836:                                              ; preds = %836, %825
  %837 = phi i1 [ true, %825 ], [ false, %836 ]
  %838 = phi i32 [ 0, %825 ], [ 1, %836 ]
  %839 = phi <2 x float> [ %832, %825 ], [ %843, %836 ]
  %840 = zext i32 %838 to i64
  %841 = getelementptr inbounds float, float addrspace(3)* %831, i64 %840
  %842 = load float, float addrspace(3)* %841, align 4, !tbaa !100
  %843 = insertelement <2 x float> %839, float %842, i32 %838
  br i1 %837, label %836, label %833, !llvm.loop !117

844:                                              ; preds = %833
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %846

845:                                              ; preds = %854
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %865

846:                                              ; preds = %854, %844
  %847 = phi i32 [ 0, %844 ], [ %855, %854 ]
  %848 = zext i32 %847 to i64
  %849 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %848
  %850 = shl nsw i32 %847, 4
  %851 = zext i32 %850 to i64
  %852 = getelementptr inbounds float, float addrspace(3)* %820, i64 %851
  %853 = load <2 x float>, <2 x float>* %849, align 8
  br label %857

854:                                              ; preds = %857
  store <2 x float> %864, <2 x float>* %849, align 8
  %855 = add nuw nsw i32 %847, 1
  %856 = icmp eq i32 %855, 4
  br i1 %856, label %845, label %846, !llvm.loop !118

857:                                              ; preds = %857, %846
  %858 = phi i1 [ true, %846 ], [ false, %857 ]
  %859 = phi i32 [ 0, %846 ], [ 1, %857 ]
  %860 = phi <2 x float> [ %853, %846 ], [ %864, %857 ]
  %861 = zext i32 %859 to i64
  %862 = getelementptr inbounds float, float addrspace(3)* %852, i64 %861
  %863 = load float, float addrspace(3)* %862, align 4, !tbaa !100
  %864 = insertelement <2 x float> %860, float %863, i32 %859
  br i1 %858, label %857, label %854, !llvm.loop !119

865:                                              ; preds = %875, %845
  %866 = phi i32 [ 0, %845 ], [ %876, %875 ]
  %867 = phi <64 x float> [ %822, %845 ], [ %893, %875 ]
  %868 = phi <64 x float> [ %823, %845 ], [ %896, %875 ]
  %869 = phi <64 x float> [ %824, %845 ], [ %899, %875 ]
  %870 = and i32 %866, 1
  %871 = icmp eq i32 %870, 0
  %872 = shl nsw i32 %866, 2
  %873 = zext i32 %866 to i64
  %874 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %873
  br label %878

875:                                              ; preds = %878
  %876 = add nuw nsw i32 %866, 1
  %877 = icmp eq i32 %876, 4
  br i1 %877, label %904, label %865, !llvm.loop !120

878:                                              ; preds = %878, %865
  %879 = phi i16 [ 0, %865 ], [ %902, %878 ]
  %880 = phi <64 x float> [ %867, %865 ], [ %893, %878 ]
  %881 = phi <64 x float> [ %868, %865 ], [ %896, %878 ]
  %882 = phi <64 x float> [ %869, %865 ], [ %899, %878 ]
  %883 = sub nuw nsw i16 3, %879
  %884 = select i1 %871, i16 %879, i16 %883
  %885 = sext i16 %884 to i32
  %886 = add nsw i32 %872, %885
  %887 = sext i32 %886 to i64
  %888 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %887
  %889 = sext i16 %884 to i64
  %890 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %889
  %891 = load <2 x float>, <2 x float>* %874, align 8, !tbaa !85
  %892 = shufflevector <2 x float> %891, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %893 = shufflevector <64 x float> %892, <64 x float> %880, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %894 = load <2 x float>, <2 x float>* %890, align 8, !tbaa !85
  %895 = shufflevector <2 x float> %894, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %896 = shufflevector <64 x float> %895, <64 x float> %881, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %897 = load <2 x float>, <2 x float>* %888, align 8, !tbaa !85
  %898 = shufflevector <2 x float> %897, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %899 = shufflevector <64 x float> %898, <64 x float> %882, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %900 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %893, <64 x float> %896, <64 x float> %899) #8
  %901 = shufflevector <64 x float> %900, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %901, <2 x float>* %888, align 8, !tbaa !85
  %902 = add nuw nsw i16 %879, 1
  %903 = icmp eq i16 %902, 4
  br i1 %903, label %875, label %878, !llvm.loop !121

904:                                              ; preds = %875
  %905 = getelementptr inbounds float, float addrspace(3)* %821, i64 8
  %906 = getelementptr inbounds float, float addrspace(3)* %820, i64 544
  %907 = shl nsw i32 %819, 16
  %908 = add i32 %907, 524288
  %909 = ashr exact i32 %908, 16
  %910 = icmp slt i32 %908, 1048576
  br i1 %910, label %818, label %911, !llvm.loop !122

911:                                              ; preds = %904
  %912 = getelementptr inbounds float, float addrspace(1)* %809, i64 16
  %913 = getelementptr inbounds float, float addrspace(1)* %806, i64 %800
  %914 = add nuw nsw i32 %804, 1
  %915 = icmp eq i32 %914, %295
  br i1 %915, label %916, label %803, !llvm.loop !139

916:                                              ; preds = %911, %797
  %917 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %918 = icmp eq i8 %917, 0
  br i1 %918, label %999, label %919

919:                                              ; preds = %916
  %920 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %921 = icmp eq i8 %920, 0
  %922 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %923 = load i32, i32 addrspace(2)* %922, align 8, !tbaa !83
  %924 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %925 = load i32, i32 addrspace(2)* %924, align 4, !tbaa !84
  %926 = load i16, i16* %222, align 8, !tbaa !93
  %927 = sext i16 %926 to i32
  %928 = mul nsw i32 %923, %927
  %929 = load i16, i16* %223, align 2, !tbaa !94
  %930 = sext i16 %929 to i32
  %931 = mul nsw i32 %925, %930
  %932 = add nsw i32 %931, %928
  %933 = sext i32 %932 to i64
  %934 = getelementptr inbounds float, float addrspace(1)* %180, i64 %933
  %935 = shl i32 %923, 4
  br i1 %921, label %968, label %936

936:                                              ; preds = %940, %919
  %937 = phi i32 [ %941, %940 ], [ 0, %919 ]
  %938 = shl nsw i32 %937, 2
  %939 = mul i32 %935, %937
  br label %943

940:                                              ; preds = %950
  %941 = add nuw nsw i32 %937, 1
  %942 = icmp eq i32 %941, 4
  br i1 %942, label %999, label %936, !llvm.loop !127

943:                                              ; preds = %950, %936
  %944 = phi i32 [ 0, %936 ], [ %951, %950 ]
  %945 = add nuw nsw i32 %944, %938
  %946 = zext i32 %945 to i64
  %947 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %946
  %948 = shl i32 %944, 4
  %949 = load <2 x float>, <2 x float>* %947, align 8
  br label %953

950:                                              ; preds = %953
  store <2 x float> %967, <2 x float>* %947, align 8
  %951 = add nuw nsw i32 %944, 1
  %952 = icmp eq i32 %951, 4
  br i1 %952, label %940, label %943, !llvm.loop !128

953:                                              ; preds = %953, %943
  %954 = phi i1 [ true, %943 ], [ false, %953 ]
  %955 = phi i32 [ 0, %943 ], [ 1, %953 ]
  %956 = phi <2 x float> [ %949, %943 ], [ %967, %953 ]
  %957 = trunc i32 %955 to i16
  %958 = extractelement <2 x float> %956, i16 %957
  %959 = or i32 %955, %948
  %960 = mul i32 %959, %925
  %961 = add i32 %960, %939
  %962 = sext i32 %961 to i64
  %963 = getelementptr inbounds float, float addrspace(1)* %934, i64 %962
  %964 = load float, float addrspace(1)* %963, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  %965 = fmul float %551, %964
  %966 = call float @llvm.fmuladd.f32(float %958, float %550, float %965) #9
  %967 = insertelement <2 x float> %956, float %966, i16 %957
  br i1 %954, label %953, label %950, !llvm.loop !131

968:                                              ; preds = %972, %919
  %969 = phi i32 [ %973, %972 ], [ 0, %919 ]
  %970 = shl nsw i32 %969, 2
  %971 = mul i32 %935, %969
  br label %975

972:                                              ; preds = %982
  %973 = add nuw nsw i32 %969, 1
  %974 = icmp eq i32 %973, 4
  br i1 %974, label %999, label %968, !llvm.loop !132

975:                                              ; preds = %982, %968
  %976 = phi i32 [ 0, %968 ], [ %983, %982 ]
  %977 = add nuw nsw i32 %976, %970
  %978 = zext i32 %977 to i64
  %979 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %978
  %980 = shl i32 %976, 4
  %981 = load <2 x float>, <2 x float>* %979, align 8
  br label %985

982:                                              ; preds = %985
  store <2 x float> %998, <2 x float>* %979, align 8
  %983 = add nuw nsw i32 %976, 1
  %984 = icmp eq i32 %983, 4
  br i1 %984, label %972, label %975, !llvm.loop !133

985:                                              ; preds = %985, %975
  %986 = phi i1 [ true, %975 ], [ false, %985 ]
  %987 = phi i32 [ 0, %975 ], [ 1, %985 ]
  %988 = phi <2 x float> [ %981, %975 ], [ %998, %985 ]
  %989 = trunc i32 %987 to i16
  %990 = extractelement <2 x float> %988, i16 %989
  %991 = or i32 %987, %980
  %992 = mul i32 %991, %925
  %993 = add i32 %992, %971
  %994 = sext i32 %993 to i64
  %995 = getelementptr inbounds float, float addrspace(1)* %934, i64 %994
  %996 = load float, float addrspace(1)* %995, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  %997 = fadd float %990, %996
  %998 = insertelement <2 x float> %988, float %997, i16 %989
  br i1 %986, label %985, label %982, !llvm.loop !134

999:                                              ; preds = %972, %940, %916
  %1000 = load i32, i32 addrspace(2)* %160, align 4, !tbaa !82, !alias.scope !50, !noalias !53
  %1001 = load i16, i16* %222, align 8, !tbaa !93
  %1002 = sext i16 %1001 to i32
  %1003 = mul nsw i32 %1000, %1002
  %1004 = load i16, i16* %223, align 2, !tbaa !94
  %1005 = sext i16 %1004 to i32
  %1006 = add nsw i32 %1003, %1005
  %1007 = sext i32 %1006 to i64
  %1008 = getelementptr inbounds float, float addrspace(1)* %165, i64 %1007
  br label %1009

1009:                                             ; preds = %1013, %999
  %1010 = phi i32 [ 0, %999 ], [ %1014, %1013 ]
  %1011 = shl nsw i32 %1010, 2
  %1012 = mul i32 %1010, %1000
  br label %1016

1013:                                             ; preds = %1016
  %1014 = add nuw nsw i32 %1010, 1
  %1015 = icmp eq i32 %1014, 4
  br i1 %1015, label %2175, label %1009, !llvm.loop !135

1016:                                             ; preds = %1016, %1009
  %1017 = phi i32 [ 0, %1009 ], [ %1029, %1016 ]
  %1018 = add nuw nsw i32 %1017, %1011
  %1019 = zext i32 %1018 to i64
  %1020 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1019
  %1021 = add i32 %1017, %1012
  %1022 = shl i32 %1021, 4
  %1023 = sext i32 %1022 to i64
  %1024 = getelementptr inbounds float, float addrspace(1)* %1008, i64 %1023
  %1025 = load <2 x float>, <2 x float>* %1020, align 8, !tbaa !85
  %1026 = extractelement <2 x float> %1025, i64 0
  store float %1026, float addrspace(1)* %1024, align 4, !tbaa !100, !alias.scope !136, !noalias !137
  %1027 = extractelement <2 x float> %1025, i64 1
  %1028 = getelementptr inbounds float, float addrspace(1)* %1024, i64 1
  store float %1027, float addrspace(1)* %1028, align 4, !tbaa !100, !alias.scope !136, !noalias !137
  %1029 = add nuw nsw i32 %1017, 1
  %1030 = icmp eq i32 %1029, 4
  br i1 %1030, label %1013, label %1016, !llvm.loop !138

1031:                                             ; preds = %793, %789
  %1032 = icmp ne i8 %544, 0
  %1033 = icmp eq i32 %292, 64
  %1034 = select i1 %1032, i1 true, i1 %1033
  %1035 = icmp sgt i32 %295, 0
  br i1 %1034, label %1036, label %1395

1036:                                             ; preds = %1031
  br i1 %1035, label %1037, label %1215

1037:                                             ; preds = %1036
  %1038 = insertelement <2 x i16> <i16 16, i16 poison>, i16 %281, i64 1
  %1039 = insertelement <2 x i16> undef, i16 %243, i64 0
  %1040 = insertelement <2 x i16> %1039, i16 %241, i64 1
  %1041 = sub <2 x i16> %1038, %1040
  %1042 = extractelement <2 x i16> %1041, i64 0
  %1043 = icmp slt i16 %1042, 1
  %1044 = extractelement <2 x i16> %1041, i64 1
  %1045 = icmp slt i16 %1044, 1
  %1046 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 0
  %1047 = bitcast [8 x float]* %32 to i8*
  %1048 = sext i32 %256 to i64
  %1049 = select i1 %1043, i1 true, i1 %1045
  %1050 = bitcast float addrspace(3)* %265 to i8 addrspace(3)*
  br label %1051

1051:                                             ; preds = %1210, %1037
  %1052 = phi i32 [ 0, %1037 ], [ %1213, %1210 ]
  %1053 = phi <64 x float> [ undef, %1037 ], [ %1192, %1210 ]
  %1054 = phi <64 x float> [ undef, %1037 ], [ %1195, %1210 ]
  %1055 = phi <64 x float> [ undef, %1037 ], [ %1198, %1210 ]
  %1056 = phi float addrspace(1)* [ %547, %1037 ], [ %1212, %1210 ]
  %1057 = phi float addrspace(1)* [ %546, %1037 ], [ %1211, %1210 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  br i1 %1049, label %1058, label %1064

1058:                                             ; preds = %1058, %1051
  %1059 = phi i32 [ %1062, %1058 ], [ 0, %1051 ]
  %1060 = zext i32 %1059 to i64
  %1061 = getelementptr inbounds float, float addrspace(3)* %249, i64 %1060
  store float 0.000000e+00, float addrspace(3)* %1061, align 4, !tbaa !100
  %1062 = add nuw nsw i32 %1059, 1
  %1063 = icmp eq i32 %1062, 8
  br i1 %1063, label %1109, label %1058, !llvm.loop !101

1064:                                             ; preds = %1051
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1046) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1047) #9
  br label %1065

1065:                                             ; preds = %1065, %1064
  %1066 = phi i16 [ 0, %1064 ], [ %1071, %1065 ]
  %1067 = icmp slt i16 %1066, %1042
  %1068 = zext i16 %1066 to i64
  %1069 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 %1068
  %1070 = zext i1 %1067 to i8
  store i8 %1070, i8* %1069, align 1, !tbaa !41
  %1071 = add nuw nsw i16 %1066, 1
  %1072 = icmp eq i16 %1071, 8
  br i1 %1072, label %1073, label %1065, !llvm.loop !103

1073:                                             ; preds = %1073, %1065
  %1074 = phi i32 [ %1084, %1073 ], [ 0, %1065 ]
  %1075 = zext i32 %1074 to i64
  %1076 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 %1075
  %1077 = load i8, i8* %1076, align 1, !tbaa !41, !range !45
  %1078 = icmp eq i8 %1077, 0
  %1079 = zext i32 %1074 to i64
  %1080 = select i1 %1078, i64 0, i64 %1079
  %1081 = getelementptr inbounds float, float addrspace(1)* %1057, i64 %1080
  %1082 = load float, float addrspace(1)* %1081, align 4, !tbaa !100, !alias.scope !104, !noalias !105
  %1083 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1075
  store float %1082, float* %1083, align 4, !tbaa !100
  %1084 = add nuw nsw i32 %1074, 1
  %1085 = icmp eq i32 %1084, 8
  br i1 %1085, label %1086, label %1073, !llvm.loop !106

1086:                                             ; preds = %1095, %1073
  %1087 = phi i16 [ %1098, %1095 ], [ 0, %1073 ]
  %1088 = zext i16 %1087 to i64
  %1089 = getelementptr inbounds [8 x i8], [8 x i8]* %31, i64 0, i64 %1088
  %1090 = load i8, i8* %1089, align 1, !tbaa !41, !range !45
  %1091 = icmp eq i8 %1090, 0
  br i1 %1091, label %1095, label %1092

1092:                                             ; preds = %1086
  %1093 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1088
  %1094 = load float, float* %1093, align 4, !tbaa !100
  br label %1095

1095:                                             ; preds = %1092, %1086
  %1096 = phi float [ %1094, %1092 ], [ 0.000000e+00, %1086 ]
  %1097 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1088
  store float %1096, float* %1097, align 4, !tbaa !100
  %1098 = add nuw nsw i16 %1087, 1
  %1099 = icmp eq i16 %1098, 8
  br i1 %1099, label %1101, label %1086, !llvm.loop !107

1100:                                             ; preds = %1101
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1047) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1046) #9
  br label %1109

1101:                                             ; preds = %1101, %1095
  %1102 = phi i32 [ %1107, %1101 ], [ 0, %1095 ]
  %1103 = zext i32 %1102 to i64
  %1104 = getelementptr inbounds [8 x float], [8 x float]* %32, i64 0, i64 %1103
  %1105 = load float, float* %1104, align 4, !tbaa !100
  %1106 = getelementptr inbounds float, float addrspace(3)* %249, i64 %1103
  store float %1105, float addrspace(3)* %1106, align 4, !tbaa !100
  %1107 = add nuw nsw i32 %1102, 1
  %1108 = icmp eq i32 %1107, 8
  br i1 %1108, label %1100, label %1101, !llvm.loop !108

1109:                                             ; preds = %1100, %1058
  %1110 = bitcast float addrspace(1)* %1056 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %1050, i8 addrspace(1)* noundef align 4 dereferenceable(32) %1110, i64 32, i1 false) #9, !tbaa.struct !125
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1111 = load i16, i16* %229, align 4, !tbaa !86
  %1112 = sext i16 %1111 to i64
  %1113 = getelementptr inbounds [1280 x float], [1280 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %1112
  %1114 = load i16, i16* %234, align 2, !tbaa !92
  %1115 = sext i16 %1114 to i64
  %1116 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %1115
  br label %1117

1117:                                             ; preds = %1203, %1109
  %1118 = phi i32 [ 0, %1109 ], [ %1208, %1203 ]
  %1119 = phi float addrspace(3)* [ %1116, %1109 ], [ %1205, %1203 ]
  %1120 = phi float addrspace(3)* [ %1113, %1109 ], [ %1204, %1203 ]
  %1121 = phi <64 x float> [ %1053, %1109 ], [ %1192, %1203 ]
  %1122 = phi <64 x float> [ %1054, %1109 ], [ %1195, %1203 ]
  %1123 = phi <64 x float> [ %1055, %1109 ], [ %1198, %1203 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1124

1124:                                             ; preds = %1132, %1117
  %1125 = phi i32 [ 0, %1117 ], [ %1133, %1132 ]
  %1126 = mul nuw nsw i32 %1125, 320
  %1127 = zext i32 %1125 to i64
  %1128 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1127
  %1129 = zext i32 %1126 to i64
  %1130 = getelementptr inbounds float, float addrspace(3)* %1120, i64 %1129
  %1131 = load <2 x float>, <2 x float>* %1128, align 8
  br label %1135

1132:                                             ; preds = %1135
  store <2 x float> %1142, <2 x float>* %1128, align 8
  %1133 = add nuw nsw i32 %1125, 1
  %1134 = icmp eq i32 %1133, 4
  br i1 %1134, label %1143, label %1124, !llvm.loop !116

1135:                                             ; preds = %1135, %1124
  %1136 = phi i1 [ true, %1124 ], [ false, %1135 ]
  %1137 = phi i32 [ 0, %1124 ], [ 1, %1135 ]
  %1138 = phi <2 x float> [ %1131, %1124 ], [ %1142, %1135 ]
  %1139 = zext i32 %1137 to i64
  %1140 = getelementptr inbounds float, float addrspace(3)* %1130, i64 %1139
  %1141 = load float, float addrspace(3)* %1140, align 4, !tbaa !100
  %1142 = insertelement <2 x float> %1138, float %1141, i32 %1137
  br i1 %1136, label %1135, label %1132, !llvm.loop !117

1143:                                             ; preds = %1132
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1145

1144:                                             ; preds = %1153
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1164

1145:                                             ; preds = %1153, %1143
  %1146 = phi i32 [ 0, %1143 ], [ %1154, %1153 ]
  %1147 = zext i32 %1146 to i64
  %1148 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1147
  %1149 = shl nsw i32 %1146, 4
  %1150 = zext i32 %1149 to i64
  %1151 = getelementptr inbounds float, float addrspace(3)* %1119, i64 %1150
  %1152 = load <2 x float>, <2 x float>* %1148, align 8
  br label %1156

1153:                                             ; preds = %1156
  store <2 x float> %1163, <2 x float>* %1148, align 8
  %1154 = add nuw nsw i32 %1146, 1
  %1155 = icmp eq i32 %1154, 4
  br i1 %1155, label %1144, label %1145, !llvm.loop !118

1156:                                             ; preds = %1156, %1145
  %1157 = phi i1 [ true, %1145 ], [ false, %1156 ]
  %1158 = phi i32 [ 0, %1145 ], [ 1, %1156 ]
  %1159 = phi <2 x float> [ %1152, %1145 ], [ %1163, %1156 ]
  %1160 = zext i32 %1158 to i64
  %1161 = getelementptr inbounds float, float addrspace(3)* %1151, i64 %1160
  %1162 = load float, float addrspace(3)* %1161, align 4, !tbaa !100
  %1163 = insertelement <2 x float> %1159, float %1162, i32 %1158
  br i1 %1157, label %1156, label %1153, !llvm.loop !119

1164:                                             ; preds = %1174, %1144
  %1165 = phi i32 [ 0, %1144 ], [ %1175, %1174 ]
  %1166 = phi <64 x float> [ %1121, %1144 ], [ %1192, %1174 ]
  %1167 = phi <64 x float> [ %1122, %1144 ], [ %1195, %1174 ]
  %1168 = phi <64 x float> [ %1123, %1144 ], [ %1198, %1174 ]
  %1169 = and i32 %1165, 1
  %1170 = icmp eq i32 %1169, 0
  %1171 = shl nsw i32 %1165, 2
  %1172 = zext i32 %1165 to i64
  %1173 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1172
  br label %1177

1174:                                             ; preds = %1177
  %1175 = add nuw nsw i32 %1165, 1
  %1176 = icmp eq i32 %1175, 4
  br i1 %1176, label %1203, label %1164, !llvm.loop !120

1177:                                             ; preds = %1177, %1164
  %1178 = phi i16 [ 0, %1164 ], [ %1201, %1177 ]
  %1179 = phi <64 x float> [ %1166, %1164 ], [ %1192, %1177 ]
  %1180 = phi <64 x float> [ %1167, %1164 ], [ %1195, %1177 ]
  %1181 = phi <64 x float> [ %1168, %1164 ], [ %1198, %1177 ]
  %1182 = sub nuw nsw i16 3, %1178
  %1183 = select i1 %1170, i16 %1178, i16 %1182
  %1184 = sext i16 %1183 to i32
  %1185 = add nsw i32 %1171, %1184
  %1186 = sext i32 %1185 to i64
  %1187 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1186
  %1188 = sext i16 %1183 to i64
  %1189 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1188
  %1190 = load <2 x float>, <2 x float>* %1173, align 8, !tbaa !85
  %1191 = shufflevector <2 x float> %1190, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1192 = shufflevector <64 x float> %1191, <64 x float> %1179, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1193 = load <2 x float>, <2 x float>* %1189, align 8, !tbaa !85
  %1194 = shufflevector <2 x float> %1193, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1195 = shufflevector <64 x float> %1194, <64 x float> %1180, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1196 = load <2 x float>, <2 x float>* %1187, align 8, !tbaa !85
  %1197 = shufflevector <2 x float> %1196, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1198 = shufflevector <64 x float> %1197, <64 x float> %1181, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1199 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %1192, <64 x float> %1195, <64 x float> %1198) #8
  %1200 = shufflevector <64 x float> %1199, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %1200, <2 x float>* %1187, align 8, !tbaa !85
  %1201 = add nuw nsw i16 %1178, 1
  %1202 = icmp eq i16 %1201, 4
  br i1 %1202, label %1174, label %1177, !llvm.loop !121

1203:                                             ; preds = %1174
  %1204 = getelementptr inbounds float, float addrspace(3)* %1120, i64 8
  %1205 = getelementptr inbounds float, float addrspace(3)* %1119, i64 544
  %1206 = shl nsw i32 %1118, 16
  %1207 = add i32 %1206, 524288
  %1208 = ashr exact i32 %1207, 16
  %1209 = icmp slt i32 %1207, 1048576
  br i1 %1209, label %1117, label %1210, !llvm.loop !122

1210:                                             ; preds = %1203
  %1211 = getelementptr inbounds float, float addrspace(1)* %1057, i64 16
  %1212 = getelementptr inbounds float, float addrspace(1)* %1056, i64 %1048
  %1213 = add nuw nsw i32 %1052, 1
  %1214 = icmp eq i32 %1213, %295
  br i1 %1214, label %1215, label %1051, !llvm.loop !140

1215:                                             ; preds = %1210, %1036
  %1216 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %1217 = icmp eq i8 %1216, 0
  br i1 %1217, label %1218, label %1221

1218:                                             ; preds = %1215
  %1219 = insertelement <2 x i16> undef, i16 %293, i64 0
  %1220 = insertelement <2 x i16> %1219, i16 %281, i64 1
  br label %1341

1221:                                             ; preds = %1215
  %1222 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %1223 = icmp eq i8 %1222, 0
  %1224 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %1225 = load i32, i32 addrspace(2)* %1224, align 8, !tbaa !83
  %1226 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %1227 = load i32, i32 addrspace(2)* %1226, align 4, !tbaa !84
  %1228 = insertelement <2 x i16> undef, i16 %293, i64 0
  %1229 = insertelement <2 x i16> %1228, i16 %281, i64 1
  %1230 = load i16, i16* %222, align 8, !tbaa !93
  %1231 = sext i16 %1230 to i32
  %1232 = mul nsw i32 %1225, %1231
  %1233 = load i16, i16* %223, align 2, !tbaa !94
  %1234 = sext i16 %1233 to i32
  %1235 = mul nsw i32 %1227, %1234
  %1236 = add nsw i32 %1235, %1232
  %1237 = sext i32 %1236 to i64
  %1238 = getelementptr inbounds float, float addrspace(1)* %180, i64 %1237
  %1239 = insertelement <2 x i16> undef, i16 %1233, i64 0
  %1240 = insertelement <2 x i16> %1239, i16 %1230, i64 1
  %1241 = sub <2 x i16> %1229, %1240
  %1242 = extractelement <2 x i16> %1241, i64 0
  %1243 = sext i16 %1242 to i32
  %1244 = icmp slt i16 %1242, 1
  %1245 = extractelement <2 x i16> %1241, i64 1
  %1246 = icmp slt i16 %1245, 1
  %1247 = select i1 %1244, i1 true, i1 %1246
  br i1 %1223, label %1295, label %1248

1248:                                             ; preds = %1221
  br i1 %1247, label %1341, label %1249

1249:                                             ; preds = %1248
  %1250 = bitcast i64* %25 to i8*
  %1251 = shl i32 %1225, 4
  br label %1252

1252:                                             ; preds = %1256, %1249
  %1253 = phi i32 [ 0, %1249 ], [ %1257, %1256 ]
  %1254 = shl nsw i32 %1253, 2
  %1255 = mul i32 %1251, %1253
  br label %1259

1256:                                             ; preds = %1281
  %1257 = add nuw nsw i32 %1253, 1
  %1258 = icmp eq i32 %1257, 4
  br i1 %1258, label %1341, label %1252, !llvm.loop !141

1259:                                             ; preds = %1281, %1252
  %1260 = phi i32 [ 0, %1252 ], [ %1282, %1281 ]
  %1261 = add nuw nsw i32 %1260, %1254
  %1262 = zext i32 %1261 to i64
  %1263 = shl nsw i32 %1260, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1250) #9
  store i64 0, i64* %25, align 8
  br label %1267

1264:                                             ; preds = %1280
  %1265 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1262
  %1266 = load <2 x float>, <2 x float>* %1265, align 8
  br label %1284

1267:                                             ; preds = %1280, %1259
  %1268 = phi i1 [ true, %1259 ], [ false, %1280 ]
  %1269 = phi i32 [ 0, %1259 ], [ 1, %1280 ]
  %1270 = or i32 %1269, %1263
  %1271 = icmp slt i32 %1270, %1243
  br i1 %1271, label %1272, label %1280

1272:                                             ; preds = %1267
  %1273 = zext i32 %1269 to i64
  %1274 = getelementptr inbounds [2 x float], [2 x float]* %26, i64 0, i64 %1273
  %1275 = mul i32 %1270, %1227
  %1276 = add i32 %1275, %1255
  %1277 = sext i32 %1276 to i64
  %1278 = getelementptr inbounds float, float addrspace(1)* %1238, i64 %1277
  %1279 = load float, float addrspace(1)* %1278, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  store float %1279, float* %1274, align 4, !tbaa !100
  br label %1280

1280:                                             ; preds = %1272, %1267
  br i1 %1268, label %1267, label %1264, !llvm.loop !142

1281:                                             ; preds = %1284
  store <2 x float> %1294, <2 x float>* %1265, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1250) #9
  %1282 = add nuw nsw i32 %1260, 1
  %1283 = icmp eq i32 %1282, 4
  br i1 %1283, label %1256, label %1259, !llvm.loop !143

1284:                                             ; preds = %1284, %1264
  %1285 = phi i1 [ true, %1264 ], [ false, %1284 ]
  %1286 = phi i16 [ 0, %1264 ], [ 1, %1284 ]
  %1287 = phi <2 x float> [ %1266, %1264 ], [ %1294, %1284 ]
  %1288 = extractelement <2 x float> %1287, i16 %1286
  %1289 = zext i16 %1286 to i64
  %1290 = getelementptr inbounds [2 x float], [2 x float]* %26, i64 0, i64 %1289
  %1291 = load float, float* %1290, align 4, !tbaa !100
  %1292 = fmul float %551, %1291
  %1293 = call float @llvm.fmuladd.f32(float %1288, float %550, float %1292) #9
  %1294 = insertelement <2 x float> %1287, float %1293, i16 %1286
  br i1 %1285, label %1284, label %1281, !llvm.loop !144

1295:                                             ; preds = %1221
  br i1 %1247, label %1341, label %1296

1296:                                             ; preds = %1295
  %1297 = bitcast i64* %19 to i8*
  %1298 = shl i32 %1225, 4
  br label %1299

1299:                                             ; preds = %1303, %1296
  %1300 = phi i32 [ 0, %1296 ], [ %1304, %1303 ]
  %1301 = shl nsw i32 %1300, 2
  %1302 = mul i32 %1298, %1300
  br label %1306

1303:                                             ; preds = %1328
  %1304 = add nuw nsw i32 %1300, 1
  %1305 = icmp eq i32 %1304, 4
  br i1 %1305, label %1341, label %1299, !llvm.loop !145

1306:                                             ; preds = %1328, %1299
  %1307 = phi i32 [ 0, %1299 ], [ %1329, %1328 ]
  %1308 = add nuw nsw i32 %1307, %1301
  %1309 = zext i32 %1308 to i64
  %1310 = shl nsw i32 %1307, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1297) #9
  store i64 0, i64* %19, align 8
  br label %1314

1311:                                             ; preds = %1327
  %1312 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1309
  %1313 = load <2 x float>, <2 x float>* %1312, align 8
  br label %1331

1314:                                             ; preds = %1327, %1306
  %1315 = phi i1 [ true, %1306 ], [ false, %1327 ]
  %1316 = phi i32 [ 0, %1306 ], [ 1, %1327 ]
  %1317 = or i32 %1316, %1310
  %1318 = icmp slt i32 %1317, %1243
  br i1 %1318, label %1319, label %1327

1319:                                             ; preds = %1314
  %1320 = zext i32 %1316 to i64
  %1321 = getelementptr inbounds [2 x float], [2 x float]* %20, i64 0, i64 %1320
  %1322 = mul i32 %1317, %1227
  %1323 = add i32 %1322, %1302
  %1324 = sext i32 %1323 to i64
  %1325 = getelementptr inbounds float, float addrspace(1)* %1238, i64 %1324
  %1326 = load float, float addrspace(1)* %1325, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  store float %1326, float* %1321, align 4, !tbaa !100
  br label %1327

1327:                                             ; preds = %1319, %1314
  br i1 %1315, label %1314, label %1311, !llvm.loop !146

1328:                                             ; preds = %1331
  store <2 x float> %1340, <2 x float>* %1312, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1297) #9
  %1329 = add nuw nsw i32 %1307, 1
  %1330 = icmp eq i32 %1329, 4
  br i1 %1330, label %1303, label %1306, !llvm.loop !147

1331:                                             ; preds = %1331, %1311
  %1332 = phi i1 [ true, %1311 ], [ false, %1331 ]
  %1333 = phi i16 [ 0, %1311 ], [ 1, %1331 ]
  %1334 = phi <2 x float> [ %1313, %1311 ], [ %1340, %1331 ]
  %1335 = extractelement <2 x float> %1334, i16 %1333
  %1336 = zext i16 %1333 to i64
  %1337 = getelementptr inbounds [2 x float], [2 x float]* %20, i64 0, i64 %1336
  %1338 = load float, float* %1337, align 4, !tbaa !100
  %1339 = fadd float %1335, %1338
  %1340 = insertelement <2 x float> %1334, float %1339, i16 %1333
  br i1 %1332, label %1331, label %1328, !llvm.loop !148

1341:                                             ; preds = %1303, %1295, %1256, %1248, %1218
  %1342 = phi <2 x i16> [ %1220, %1218 ], [ %1229, %1295 ], [ %1229, %1248 ], [ %1229, %1303 ], [ %1229, %1256 ]
  %1343 = load i32, i32 addrspace(2)* %160, align 4, !tbaa !82, !alias.scope !50, !noalias !53
  %1344 = load i16, i16* %222, align 8, !tbaa !93
  %1345 = sext i16 %1344 to i32
  %1346 = mul nsw i32 %1343, %1345
  %1347 = load i16, i16* %223, align 2, !tbaa !94
  %1348 = sext i16 %1347 to i32
  %1349 = add nsw i32 %1346, %1348
  %1350 = sext i32 %1349 to i64
  %1351 = getelementptr inbounds float, float addrspace(1)* %165, i64 %1350
  %1352 = insertelement <2 x i16> undef, i16 %1347, i64 0
  %1353 = insertelement <2 x i16> %1352, i16 %1344, i64 1
  %1354 = sub <2 x i16> %1342, %1353
  %1355 = extractelement <2 x i16> %1354, i64 0
  %1356 = icmp slt i16 %1355, 1
  %1357 = extractelement <2 x i16> %1354, i64 1
  %1358 = icmp slt i16 %1357, 1
  %1359 = select i1 %1356, i1 true, i1 %1358
  br i1 %1359, label %2175, label %1360

1360:                                             ; preds = %1341
  %1361 = zext i16 %1357 to i32
  %1362 = zext i16 %1355 to i32
  br label %1363

1363:                                             ; preds = %1370, %1360
  %1364 = phi i32 [ 0, %1360 ], [ %1371, %1370 ]
  %1365 = shl i32 %1364, 16
  %1366 = ashr exact i32 %1365, 14
  %1367 = shl nsw i32 %1364, 4
  %1368 = icmp ult i32 %1367, %1361
  %1369 = mul nsw i32 %1367, %1343
  br label %1373

1370:                                             ; preds = %1379
  %1371 = add nuw nsw i32 %1364, 1
  %1372 = icmp eq i32 %1371, 4
  br i1 %1372, label %2175, label %1363, !llvm.loop !149

1373:                                             ; preds = %1379, %1363
  %1374 = phi i32 [ 0, %1363 ], [ %1380, %1379 ]
  %1375 = add nuw nsw i32 %1374, %1366
  %1376 = sext i32 %1375 to i64
  %1377 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1376
  %1378 = shl nuw nsw i32 %1374, 4
  br label %1382

1379:                                             ; preds = %1394
  %1380 = add nuw nsw i32 %1374, 1
  %1381 = icmp eq i32 %1380, 4
  br i1 %1381, label %1370, label %1373, !llvm.loop !150

1382:                                             ; preds = %1394, %1373
  %1383 = phi i1 [ true, %1373 ], [ false, %1394 ]
  %1384 = phi i32 [ 0, %1373 ], [ 1, %1394 ]
  br i1 %1368, label %1385, label %1394

1385:                                             ; preds = %1382
  %1386 = or i32 %1384, %1378
  %1387 = icmp ult i32 %1386, %1362
  br i1 %1387, label %1388, label %1394

1388:                                             ; preds = %1385
  %1389 = add nsw i32 %1386, %1369
  %1390 = sext i32 %1389 to i64
  %1391 = getelementptr inbounds float, float addrspace(1)* %1351, i64 %1390
  %1392 = load <2 x float>, <2 x float>* %1377, align 8, !tbaa !85
  %1393 = extractelement <2 x float> %1392, i32 %1384
  store float %1393, float addrspace(1)* %1391, align 4, !tbaa !100, !alias.scope !136, !noalias !137
  br label %1394

1394:                                             ; preds = %1388, %1385, %1382
  br i1 %1383, label %1382, label %1379, !llvm.loop !151

1395:                                             ; preds = %1031
  br i1 %792, label %1396, label %1755

1396:                                             ; preds = %1395
  br i1 %1035, label %1397, label %1575

1397:                                             ; preds = %1396
  %1398 = insertelement <2 x i16> <i16 poison, i16 16>, i16 %293, i64 0
  %1399 = insertelement <2 x i16> undef, i16 %259, i64 0
  %1400 = insertelement <2 x i16> %1399, i16 %257, i64 1
  %1401 = sub <2 x i16> %1398, %1400
  %1402 = extractelement <2 x i16> %1401, i64 0
  %1403 = icmp slt i16 %1402, 1
  %1404 = extractelement <2 x i16> %1401, i64 1
  %1405 = icmp slt i16 %1404, 1
  %1406 = getelementptr inbounds [8 x i8], [8 x i8]* %17, i64 0, i64 0
  %1407 = bitcast [8 x float]* %18 to i8*
  %1408 = sext i32 %256 to i64
  %1409 = bitcast float addrspace(3)* %249 to i8 addrspace(3)*
  %1410 = select i1 %1403, i1 true, i1 %1405
  br label %1411

1411:                                             ; preds = %1570, %1397
  %1412 = phi i32 [ 0, %1397 ], [ %1573, %1570 ]
  %1413 = phi <64 x float> [ undef, %1397 ], [ %1552, %1570 ]
  %1414 = phi <64 x float> [ undef, %1397 ], [ %1555, %1570 ]
  %1415 = phi <64 x float> [ undef, %1397 ], [ %1558, %1570 ]
  %1416 = phi float addrspace(1)* [ %547, %1397 ], [ %1572, %1570 ]
  %1417 = phi float addrspace(1)* [ %546, %1397 ], [ %1571, %1570 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1418 = bitcast float addrspace(1)* %1417 to i8 addrspace(1)*
  call void @llvm.memcpy.p3i8.p1i8.i64(i8 addrspace(3)* noundef align 4 dereferenceable(32) %1409, i8 addrspace(1)* noundef align 4 dereferenceable(32) %1418, i64 32, i1 false) #9, !tbaa.struct !125
  br i1 %1410, label %1419, label %1425

1419:                                             ; preds = %1419, %1411
  %1420 = phi i32 [ %1423, %1419 ], [ 0, %1411 ]
  %1421 = zext i32 %1420 to i64
  %1422 = getelementptr inbounds float, float addrspace(3)* %265, i64 %1421
  store float 0.000000e+00, float addrspace(3)* %1422, align 4, !tbaa !100
  %1423 = add nuw nsw i32 %1420, 1
  %1424 = icmp eq i32 %1423, 8
  br i1 %1424, label %1470, label %1419, !llvm.loop !109

1425:                                             ; preds = %1411
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1406) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1407) #9
  br label %1426

1426:                                             ; preds = %1426, %1425
  %1427 = phi i16 [ 0, %1425 ], [ %1432, %1426 ]
  %1428 = icmp slt i16 %1427, %1402
  %1429 = zext i16 %1427 to i64
  %1430 = getelementptr inbounds [8 x i8], [8 x i8]* %17, i64 0, i64 %1429
  %1431 = zext i1 %1428 to i8
  store i8 %1431, i8* %1430, align 1, !tbaa !41
  %1432 = add nuw nsw i16 %1427, 1
  %1433 = icmp eq i16 %1432, 8
  br i1 %1433, label %1434, label %1426, !llvm.loop !110

1434:                                             ; preds = %1434, %1426
  %1435 = phi i32 [ %1445, %1434 ], [ 0, %1426 ]
  %1436 = zext i32 %1435 to i64
  %1437 = getelementptr inbounds [8 x i8], [8 x i8]* %17, i64 0, i64 %1436
  %1438 = load i8, i8* %1437, align 1, !tbaa !41, !range !45
  %1439 = icmp eq i8 %1438, 0
  %1440 = zext i32 %1435 to i64
  %1441 = select i1 %1439, i64 0, i64 %1440
  %1442 = getelementptr inbounds float, float addrspace(1)* %1416, i64 %1441
  %1443 = load float, float addrspace(1)* %1442, align 4, !tbaa !100, !alias.scope !111, !noalias !112
  %1444 = getelementptr inbounds [8 x float], [8 x float]* %18, i64 0, i64 %1436
  store float %1443, float* %1444, align 4, !tbaa !100
  %1445 = add nuw nsw i32 %1435, 1
  %1446 = icmp eq i32 %1445, 8
  br i1 %1446, label %1447, label %1434, !llvm.loop !113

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
  br i1 %1460, label %1462, label %1447, !llvm.loop !114

1461:                                             ; preds = %1462
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1407) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1406) #9
  br label %1470

1462:                                             ; preds = %1462, %1456
  %1463 = phi i32 [ %1468, %1462 ], [ 0, %1456 ]
  %1464 = zext i32 %1463 to i64
  %1465 = getelementptr inbounds [8 x float], [8 x float]* %18, i64 0, i64 %1464
  %1466 = load float, float* %1465, align 4, !tbaa !100
  %1467 = getelementptr inbounds float, float addrspace(3)* %265, i64 %1464
  store float %1466, float addrspace(3)* %1467, align 4, !tbaa !100
  %1468 = add nuw nsw i32 %1463, 1
  %1469 = icmp eq i32 %1468, 8
  br i1 %1469, label %1461, label %1462, !llvm.loop !115

1470:                                             ; preds = %1461, %1419
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1471 = load i16, i16* %229, align 4, !tbaa !86
  %1472 = sext i16 %1471 to i64
  %1473 = getelementptr inbounds [1280 x float], [1280 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %1472
  %1474 = load i16, i16* %234, align 2, !tbaa !92
  %1475 = sext i16 %1474 to i64
  %1476 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %1475
  br label %1477

1477:                                             ; preds = %1563, %1470
  %1478 = phi i32 [ 0, %1470 ], [ %1568, %1563 ]
  %1479 = phi float addrspace(3)* [ %1476, %1470 ], [ %1565, %1563 ]
  %1480 = phi float addrspace(3)* [ %1473, %1470 ], [ %1564, %1563 ]
  %1481 = phi <64 x float> [ %1413, %1470 ], [ %1552, %1563 ]
  %1482 = phi <64 x float> [ %1414, %1470 ], [ %1555, %1563 ]
  %1483 = phi <64 x float> [ %1415, %1470 ], [ %1558, %1563 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1484

1484:                                             ; preds = %1492, %1477
  %1485 = phi i32 [ 0, %1477 ], [ %1493, %1492 ]
  %1486 = mul nuw nsw i32 %1485, 320
  %1487 = zext i32 %1485 to i64
  %1488 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1487
  %1489 = zext i32 %1486 to i64
  %1490 = getelementptr inbounds float, float addrspace(3)* %1480, i64 %1489
  %1491 = load <2 x float>, <2 x float>* %1488, align 8
  br label %1495

1492:                                             ; preds = %1495
  store <2 x float> %1502, <2 x float>* %1488, align 8
  %1493 = add nuw nsw i32 %1485, 1
  %1494 = icmp eq i32 %1493, 4
  br i1 %1494, label %1503, label %1484, !llvm.loop !116

1495:                                             ; preds = %1495, %1484
  %1496 = phi i1 [ true, %1484 ], [ false, %1495 ]
  %1497 = phi i32 [ 0, %1484 ], [ 1, %1495 ]
  %1498 = phi <2 x float> [ %1491, %1484 ], [ %1502, %1495 ]
  %1499 = zext i32 %1497 to i64
  %1500 = getelementptr inbounds float, float addrspace(3)* %1490, i64 %1499
  %1501 = load float, float addrspace(3)* %1500, align 4, !tbaa !100
  %1502 = insertelement <2 x float> %1498, float %1501, i32 %1497
  br i1 %1496, label %1495, label %1492, !llvm.loop !117

1503:                                             ; preds = %1492
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1505

1504:                                             ; preds = %1513
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1524

1505:                                             ; preds = %1513, %1503
  %1506 = phi i32 [ 0, %1503 ], [ %1514, %1513 ]
  %1507 = zext i32 %1506 to i64
  %1508 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1507
  %1509 = shl nsw i32 %1506, 4
  %1510 = zext i32 %1509 to i64
  %1511 = getelementptr inbounds float, float addrspace(3)* %1479, i64 %1510
  %1512 = load <2 x float>, <2 x float>* %1508, align 8
  br label %1516

1513:                                             ; preds = %1516
  store <2 x float> %1523, <2 x float>* %1508, align 8
  %1514 = add nuw nsw i32 %1506, 1
  %1515 = icmp eq i32 %1514, 4
  br i1 %1515, label %1504, label %1505, !llvm.loop !118

1516:                                             ; preds = %1516, %1505
  %1517 = phi i1 [ true, %1505 ], [ false, %1516 ]
  %1518 = phi i32 [ 0, %1505 ], [ 1, %1516 ]
  %1519 = phi <2 x float> [ %1512, %1505 ], [ %1523, %1516 ]
  %1520 = zext i32 %1518 to i64
  %1521 = getelementptr inbounds float, float addrspace(3)* %1511, i64 %1520
  %1522 = load float, float addrspace(3)* %1521, align 4, !tbaa !100
  %1523 = insertelement <2 x float> %1519, float %1522, i32 %1518
  br i1 %1517, label %1516, label %1513, !llvm.loop !119

1524:                                             ; preds = %1534, %1504
  %1525 = phi i32 [ 0, %1504 ], [ %1535, %1534 ]
  %1526 = phi <64 x float> [ %1481, %1504 ], [ %1552, %1534 ]
  %1527 = phi <64 x float> [ %1482, %1504 ], [ %1555, %1534 ]
  %1528 = phi <64 x float> [ %1483, %1504 ], [ %1558, %1534 ]
  %1529 = and i32 %1525, 1
  %1530 = icmp eq i32 %1529, 0
  %1531 = shl nsw i32 %1525, 2
  %1532 = zext i32 %1525 to i64
  %1533 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1532
  br label %1537

1534:                                             ; preds = %1537
  %1535 = add nuw nsw i32 %1525, 1
  %1536 = icmp eq i32 %1535, 4
  br i1 %1536, label %1563, label %1524, !llvm.loop !120

1537:                                             ; preds = %1537, %1524
  %1538 = phi i16 [ 0, %1524 ], [ %1561, %1537 ]
  %1539 = phi <64 x float> [ %1526, %1524 ], [ %1552, %1537 ]
  %1540 = phi <64 x float> [ %1527, %1524 ], [ %1555, %1537 ]
  %1541 = phi <64 x float> [ %1528, %1524 ], [ %1558, %1537 ]
  %1542 = sub nuw nsw i16 3, %1538
  %1543 = select i1 %1530, i16 %1538, i16 %1542
  %1544 = sext i16 %1543 to i32
  %1545 = add nsw i32 %1531, %1544
  %1546 = sext i32 %1545 to i64
  %1547 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1546
  %1548 = sext i16 %1543 to i64
  %1549 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1548
  %1550 = load <2 x float>, <2 x float>* %1533, align 8, !tbaa !85
  %1551 = shufflevector <2 x float> %1550, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1552 = shufflevector <64 x float> %1551, <64 x float> %1539, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1553 = load <2 x float>, <2 x float>* %1549, align 8, !tbaa !85
  %1554 = shufflevector <2 x float> %1553, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1555 = shufflevector <64 x float> %1554, <64 x float> %1540, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1556 = load <2 x float>, <2 x float>* %1547, align 8, !tbaa !85
  %1557 = shufflevector <2 x float> %1556, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1558 = shufflevector <64 x float> %1557, <64 x float> %1541, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1559 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %1552, <64 x float> %1555, <64 x float> %1558) #8
  %1560 = shufflevector <64 x float> %1559, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %1560, <2 x float>* %1547, align 8, !tbaa !85
  %1561 = add nuw nsw i16 %1538, 1
  %1562 = icmp eq i16 %1561, 4
  br i1 %1562, label %1534, label %1537, !llvm.loop !121

1563:                                             ; preds = %1534
  %1564 = getelementptr inbounds float, float addrspace(3)* %1480, i64 8
  %1565 = getelementptr inbounds float, float addrspace(3)* %1479, i64 544
  %1566 = shl nsw i32 %1478, 16
  %1567 = add i32 %1566, 524288
  %1568 = ashr exact i32 %1567, 16
  %1569 = icmp slt i32 %1567, 1048576
  br i1 %1569, label %1477, label %1570, !llvm.loop !122

1570:                                             ; preds = %1563
  %1571 = getelementptr inbounds float, float addrspace(1)* %1417, i64 16
  %1572 = getelementptr inbounds float, float addrspace(1)* %1416, i64 %1408
  %1573 = add nuw nsw i32 %1412, 1
  %1574 = icmp eq i32 %1573, %295
  br i1 %1574, label %1575, label %1411, !llvm.loop !152

1575:                                             ; preds = %1570, %1396
  %1576 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %1577 = icmp eq i8 %1576, 0
  br i1 %1577, label %1578, label %1581

1578:                                             ; preds = %1575
  %1579 = insertelement <2 x i16> undef, i16 %293, i64 0
  %1580 = insertelement <2 x i16> %1579, i16 %281, i64 1
  br label %1701

1581:                                             ; preds = %1575
  %1582 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %1583 = icmp eq i8 %1582, 0
  %1584 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %1585 = load i32, i32 addrspace(2)* %1584, align 8, !tbaa !83
  %1586 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %1587 = load i32, i32 addrspace(2)* %1586, align 4, !tbaa !84
  %1588 = insertelement <2 x i16> undef, i16 %293, i64 0
  %1589 = insertelement <2 x i16> %1588, i16 %281, i64 1
  %1590 = load i16, i16* %222, align 8, !tbaa !93
  %1591 = sext i16 %1590 to i32
  %1592 = mul nsw i32 %1585, %1591
  %1593 = load i16, i16* %223, align 2, !tbaa !94
  %1594 = sext i16 %1593 to i32
  %1595 = mul nsw i32 %1587, %1594
  %1596 = add nsw i32 %1595, %1592
  %1597 = sext i32 %1596 to i64
  %1598 = getelementptr inbounds float, float addrspace(1)* %180, i64 %1597
  %1599 = insertelement <2 x i16> undef, i16 %1593, i64 0
  %1600 = insertelement <2 x i16> %1599, i16 %1590, i64 1
  %1601 = sub <2 x i16> %1589, %1600
  %1602 = extractelement <2 x i16> %1601, i64 0
  %1603 = sext i16 %1602 to i32
  %1604 = icmp slt i16 %1602, 1
  %1605 = extractelement <2 x i16> %1601, i64 1
  %1606 = icmp slt i16 %1605, 1
  %1607 = select i1 %1604, i1 true, i1 %1606
  br i1 %1583, label %1655, label %1608

1608:                                             ; preds = %1581
  br i1 %1607, label %1701, label %1609

1609:                                             ; preds = %1608
  %1610 = bitcast i64* %27 to i8*
  %1611 = shl i32 %1585, 4
  br label %1612

1612:                                             ; preds = %1616, %1609
  %1613 = phi i32 [ 0, %1609 ], [ %1617, %1616 ]
  %1614 = shl nsw i32 %1613, 2
  %1615 = mul i32 %1611, %1613
  br label %1619

1616:                                             ; preds = %1641
  %1617 = add nuw nsw i32 %1613, 1
  %1618 = icmp eq i32 %1617, 4
  br i1 %1618, label %1701, label %1612, !llvm.loop !141

1619:                                             ; preds = %1641, %1612
  %1620 = phi i32 [ 0, %1612 ], [ %1642, %1641 ]
  %1621 = add nuw nsw i32 %1620, %1614
  %1622 = zext i32 %1621 to i64
  %1623 = shl nsw i32 %1620, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1610) #9
  store i64 0, i64* %27, align 8
  br label %1627

1624:                                             ; preds = %1640
  %1625 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1622
  %1626 = load <2 x float>, <2 x float>* %1625, align 8
  br label %1644

1627:                                             ; preds = %1640, %1619
  %1628 = phi i1 [ true, %1619 ], [ false, %1640 ]
  %1629 = phi i32 [ 0, %1619 ], [ 1, %1640 ]
  %1630 = or i32 %1629, %1623
  %1631 = icmp slt i32 %1630, %1603
  br i1 %1631, label %1632, label %1640

1632:                                             ; preds = %1627
  %1633 = zext i32 %1629 to i64
  %1634 = getelementptr inbounds [2 x float], [2 x float]* %28, i64 0, i64 %1633
  %1635 = mul i32 %1630, %1587
  %1636 = add i32 %1635, %1615
  %1637 = sext i32 %1636 to i64
  %1638 = getelementptr inbounds float, float addrspace(1)* %1598, i64 %1637
  %1639 = load float, float addrspace(1)* %1638, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  store float %1639, float* %1634, align 4, !tbaa !100
  br label %1640

1640:                                             ; preds = %1632, %1627
  br i1 %1628, label %1627, label %1624, !llvm.loop !142

1641:                                             ; preds = %1644
  store <2 x float> %1654, <2 x float>* %1625, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1610) #9
  %1642 = add nuw nsw i32 %1620, 1
  %1643 = icmp eq i32 %1642, 4
  br i1 %1643, label %1616, label %1619, !llvm.loop !143

1644:                                             ; preds = %1644, %1624
  %1645 = phi i1 [ true, %1624 ], [ false, %1644 ]
  %1646 = phi i16 [ 0, %1624 ], [ 1, %1644 ]
  %1647 = phi <2 x float> [ %1626, %1624 ], [ %1654, %1644 ]
  %1648 = extractelement <2 x float> %1647, i16 %1646
  %1649 = zext i16 %1646 to i64
  %1650 = getelementptr inbounds [2 x float], [2 x float]* %28, i64 0, i64 %1649
  %1651 = load float, float* %1650, align 4, !tbaa !100
  %1652 = fmul float %551, %1651
  %1653 = call float @llvm.fmuladd.f32(float %1648, float %550, float %1652) #9
  %1654 = insertelement <2 x float> %1647, float %1653, i16 %1646
  br i1 %1645, label %1644, label %1641, !llvm.loop !144

1655:                                             ; preds = %1581
  br i1 %1607, label %1701, label %1656

1656:                                             ; preds = %1655
  %1657 = bitcast i64* %21 to i8*
  %1658 = shl i32 %1585, 4
  br label %1659

1659:                                             ; preds = %1663, %1656
  %1660 = phi i32 [ 0, %1656 ], [ %1664, %1663 ]
  %1661 = shl nsw i32 %1660, 2
  %1662 = mul i32 %1658, %1660
  br label %1666

1663:                                             ; preds = %1688
  %1664 = add nuw nsw i32 %1660, 1
  %1665 = icmp eq i32 %1664, 4
  br i1 %1665, label %1701, label %1659, !llvm.loop !145

1666:                                             ; preds = %1688, %1659
  %1667 = phi i32 [ 0, %1659 ], [ %1689, %1688 ]
  %1668 = add nuw nsw i32 %1667, %1661
  %1669 = zext i32 %1668 to i64
  %1670 = shl nsw i32 %1667, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1657) #9
  store i64 0, i64* %21, align 8
  br label %1674

1671:                                             ; preds = %1687
  %1672 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1669
  %1673 = load <2 x float>, <2 x float>* %1672, align 8
  br label %1691

1674:                                             ; preds = %1687, %1666
  %1675 = phi i1 [ true, %1666 ], [ false, %1687 ]
  %1676 = phi i32 [ 0, %1666 ], [ 1, %1687 ]
  %1677 = or i32 %1676, %1670
  %1678 = icmp slt i32 %1677, %1603
  br i1 %1678, label %1679, label %1687

1679:                                             ; preds = %1674
  %1680 = zext i32 %1676 to i64
  %1681 = getelementptr inbounds [2 x float], [2 x float]* %22, i64 0, i64 %1680
  %1682 = mul i32 %1677, %1587
  %1683 = add i32 %1682, %1662
  %1684 = sext i32 %1683 to i64
  %1685 = getelementptr inbounds float, float addrspace(1)* %1598, i64 %1684
  %1686 = load float, float addrspace(1)* %1685, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  store float %1686, float* %1681, align 4, !tbaa !100
  br label %1687

1687:                                             ; preds = %1679, %1674
  br i1 %1675, label %1674, label %1671, !llvm.loop !146

1688:                                             ; preds = %1691
  store <2 x float> %1700, <2 x float>* %1672, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1657) #9
  %1689 = add nuw nsw i32 %1667, 1
  %1690 = icmp eq i32 %1689, 4
  br i1 %1690, label %1663, label %1666, !llvm.loop !147

1691:                                             ; preds = %1691, %1671
  %1692 = phi i1 [ true, %1671 ], [ false, %1691 ]
  %1693 = phi i16 [ 0, %1671 ], [ 1, %1691 ]
  %1694 = phi <2 x float> [ %1673, %1671 ], [ %1700, %1691 ]
  %1695 = extractelement <2 x float> %1694, i16 %1693
  %1696 = zext i16 %1693 to i64
  %1697 = getelementptr inbounds [2 x float], [2 x float]* %22, i64 0, i64 %1696
  %1698 = load float, float* %1697, align 4, !tbaa !100
  %1699 = fadd float %1695, %1698
  %1700 = insertelement <2 x float> %1694, float %1699, i16 %1693
  br i1 %1692, label %1691, label %1688, !llvm.loop !148

1701:                                             ; preds = %1663, %1655, %1616, %1608, %1578
  %1702 = phi <2 x i16> [ %1580, %1578 ], [ %1589, %1655 ], [ %1589, %1608 ], [ %1589, %1663 ], [ %1589, %1616 ]
  %1703 = load i32, i32 addrspace(2)* %160, align 4, !tbaa !82, !alias.scope !50, !noalias !53
  %1704 = load i16, i16* %222, align 8, !tbaa !93
  %1705 = sext i16 %1704 to i32
  %1706 = mul nsw i32 %1703, %1705
  %1707 = load i16, i16* %223, align 2, !tbaa !94
  %1708 = sext i16 %1707 to i32
  %1709 = add nsw i32 %1706, %1708
  %1710 = sext i32 %1709 to i64
  %1711 = getelementptr inbounds float, float addrspace(1)* %165, i64 %1710
  %1712 = insertelement <2 x i16> undef, i16 %1707, i64 0
  %1713 = insertelement <2 x i16> %1712, i16 %1704, i64 1
  %1714 = sub <2 x i16> %1702, %1713
  %1715 = extractelement <2 x i16> %1714, i64 0
  %1716 = icmp slt i16 %1715, 1
  %1717 = extractelement <2 x i16> %1714, i64 1
  %1718 = icmp slt i16 %1717, 1
  %1719 = select i1 %1716, i1 true, i1 %1718
  br i1 %1719, label %2175, label %1720

1720:                                             ; preds = %1701
  %1721 = zext i16 %1717 to i32
  %1722 = zext i16 %1715 to i32
  br label %1723

1723:                                             ; preds = %1730, %1720
  %1724 = phi i32 [ 0, %1720 ], [ %1731, %1730 ]
  %1725 = shl i32 %1724, 16
  %1726 = ashr exact i32 %1725, 14
  %1727 = shl nsw i32 %1724, 4
  %1728 = icmp ult i32 %1727, %1721
  %1729 = mul nsw i32 %1727, %1703
  br label %1733

1730:                                             ; preds = %1739
  %1731 = add nuw nsw i32 %1724, 1
  %1732 = icmp eq i32 %1731, 4
  br i1 %1732, label %2175, label %1723, !llvm.loop !149

1733:                                             ; preds = %1739, %1723
  %1734 = phi i32 [ 0, %1723 ], [ %1740, %1739 ]
  %1735 = add nuw nsw i32 %1734, %1726
  %1736 = sext i32 %1735 to i64
  %1737 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1736
  %1738 = shl nuw nsw i32 %1734, 4
  br label %1742

1739:                                             ; preds = %1754
  %1740 = add nuw nsw i32 %1734, 1
  %1741 = icmp eq i32 %1740, 4
  br i1 %1741, label %1730, label %1733, !llvm.loop !150

1742:                                             ; preds = %1754, %1733
  %1743 = phi i1 [ true, %1733 ], [ false, %1754 ]
  %1744 = phi i32 [ 0, %1733 ], [ 1, %1754 ]
  br i1 %1728, label %1745, label %1754

1745:                                             ; preds = %1742
  %1746 = or i32 %1744, %1738
  %1747 = icmp ult i32 %1746, %1722
  br i1 %1747, label %1748, label %1754

1748:                                             ; preds = %1745
  %1749 = add nsw i32 %1746, %1729
  %1750 = sext i32 %1749 to i64
  %1751 = getelementptr inbounds float, float addrspace(1)* %1711, i64 %1750
  %1752 = load <2 x float>, <2 x float>* %1737, align 8, !tbaa !85
  %1753 = extractelement <2 x float> %1752, i32 %1744
  store float %1753, float addrspace(1)* %1751, align 4, !tbaa !100, !alias.scope !136, !noalias !137
  br label %1754

1754:                                             ; preds = %1748, %1745, %1742
  br i1 %1743, label %1742, label %1739, !llvm.loop !151

1755:                                             ; preds = %1395
  br i1 %1035, label %1756, label %1995

1756:                                             ; preds = %1755
  %1757 = insertelement <2 x i16> <i16 poison, i16 16>, i16 %293, i64 0
  %1758 = insertelement <2 x i16> <i16 16, i16 poison>, i16 %281, i64 1
  %1759 = insertelement <2 x i16> undef, i16 %243, i64 0
  %1760 = insertelement <2 x i16> %1759, i16 %241, i64 1
  %1761 = sub <2 x i16> %1758, %1760
  %1762 = extractelement <2 x i16> %1761, i64 0
  %1763 = icmp slt i16 %1762, 1
  %1764 = extractelement <2 x i16> %1761, i64 1
  %1765 = icmp slt i16 %1764, 1
  %1766 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 0
  %1767 = bitcast [8 x float]* %16 to i8*
  %1768 = insertelement <2 x i16> undef, i16 %259, i64 0
  %1769 = insertelement <2 x i16> %1768, i16 %257, i64 1
  %1770 = sub <2 x i16> %1757, %1769
  %1771 = extractelement <2 x i16> %1770, i64 0
  %1772 = icmp slt i16 %1771, 1
  %1773 = extractelement <2 x i16> %1770, i64 1
  %1774 = icmp slt i16 %1773, 1
  %1775 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 0
  %1776 = bitcast [8 x float]* %14 to i8*
  %1777 = sext i32 %256 to i64
  %1778 = select i1 %1763, i1 true, i1 %1765
  %1779 = select i1 %1772, i1 true, i1 %1774
  br label %1780

1780:                                             ; preds = %1990, %1756
  %1781 = phi i32 [ 0, %1756 ], [ %1993, %1990 ]
  %1782 = phi <64 x float> [ undef, %1756 ], [ %1972, %1990 ]
  %1783 = phi <64 x float> [ undef, %1756 ], [ %1975, %1990 ]
  %1784 = phi <64 x float> [ undef, %1756 ], [ %1978, %1990 ]
  %1785 = phi float addrspace(1)* [ %547, %1756 ], [ %1992, %1990 ]
  %1786 = phi float addrspace(1)* [ %546, %1756 ], [ %1991, %1990 ]
  call void @air.wg.barrier(i32 2, i32 1) #8
  br i1 %1778, label %1787, label %1793

1787:                                             ; preds = %1787, %1780
  %1788 = phi i32 [ %1791, %1787 ], [ 0, %1780 ]
  %1789 = zext i32 %1788 to i64
  %1790 = getelementptr inbounds float, float addrspace(3)* %249, i64 %1789
  store float 0.000000e+00, float addrspace(3)* %1790, align 4, !tbaa !100
  %1791 = add nuw nsw i32 %1788, 1
  %1792 = icmp eq i32 %1791, 8
  br i1 %1792, label %1838, label %1787, !llvm.loop !101

1793:                                             ; preds = %1780
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1766) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1767) #9
  br label %1794

1794:                                             ; preds = %1794, %1793
  %1795 = phi i16 [ 0, %1793 ], [ %1800, %1794 ]
  %1796 = icmp slt i16 %1795, %1762
  %1797 = zext i16 %1795 to i64
  %1798 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 %1797
  %1799 = zext i1 %1796 to i8
  store i8 %1799, i8* %1798, align 1, !tbaa !41
  %1800 = add nuw nsw i16 %1795, 1
  %1801 = icmp eq i16 %1800, 8
  br i1 %1801, label %1802, label %1794, !llvm.loop !103

1802:                                             ; preds = %1802, %1794
  %1803 = phi i32 [ %1813, %1802 ], [ 0, %1794 ]
  %1804 = zext i32 %1803 to i64
  %1805 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 %1804
  %1806 = load i8, i8* %1805, align 1, !tbaa !41, !range !45
  %1807 = icmp eq i8 %1806, 0
  %1808 = zext i32 %1803 to i64
  %1809 = select i1 %1807, i64 0, i64 %1808
  %1810 = getelementptr inbounds float, float addrspace(1)* %1786, i64 %1809
  %1811 = load float, float addrspace(1)* %1810, align 4, !tbaa !100, !alias.scope !104, !noalias !105
  %1812 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1804
  store float %1811, float* %1812, align 4, !tbaa !100
  %1813 = add nuw nsw i32 %1803, 1
  %1814 = icmp eq i32 %1813, 8
  br i1 %1814, label %1815, label %1802, !llvm.loop !106

1815:                                             ; preds = %1824, %1802
  %1816 = phi i16 [ %1827, %1824 ], [ 0, %1802 ]
  %1817 = zext i16 %1816 to i64
  %1818 = getelementptr inbounds [8 x i8], [8 x i8]* %15, i64 0, i64 %1817
  %1819 = load i8, i8* %1818, align 1, !tbaa !41, !range !45
  %1820 = icmp eq i8 %1819, 0
  br i1 %1820, label %1824, label %1821

1821:                                             ; preds = %1815
  %1822 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1817
  %1823 = load float, float* %1822, align 4, !tbaa !100
  br label %1824

1824:                                             ; preds = %1821, %1815
  %1825 = phi float [ %1823, %1821 ], [ 0.000000e+00, %1815 ]
  %1826 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1817
  store float %1825, float* %1826, align 4, !tbaa !100
  %1827 = add nuw nsw i16 %1816, 1
  %1828 = icmp eq i16 %1827, 8
  br i1 %1828, label %1830, label %1815, !llvm.loop !107

1829:                                             ; preds = %1830
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1767) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1766) #9
  br label %1838

1830:                                             ; preds = %1830, %1824
  %1831 = phi i32 [ %1836, %1830 ], [ 0, %1824 ]
  %1832 = zext i32 %1831 to i64
  %1833 = getelementptr inbounds [8 x float], [8 x float]* %16, i64 0, i64 %1832
  %1834 = load float, float* %1833, align 4, !tbaa !100
  %1835 = getelementptr inbounds float, float addrspace(3)* %249, i64 %1832
  store float %1834, float addrspace(3)* %1835, align 4, !tbaa !100
  %1836 = add nuw nsw i32 %1831, 1
  %1837 = icmp eq i32 %1836, 8
  br i1 %1837, label %1829, label %1830, !llvm.loop !108

1838:                                             ; preds = %1829, %1787
  br i1 %1779, label %1839, label %1845

1839:                                             ; preds = %1839, %1838
  %1840 = phi i32 [ %1843, %1839 ], [ 0, %1838 ]
  %1841 = zext i32 %1840 to i64
  %1842 = getelementptr inbounds float, float addrspace(3)* %265, i64 %1841
  store float 0.000000e+00, float addrspace(3)* %1842, align 4, !tbaa !100
  %1843 = add nuw nsw i32 %1840, 1
  %1844 = icmp eq i32 %1843, 8
  br i1 %1844, label %1890, label %1839, !llvm.loop !109

1845:                                             ; preds = %1838
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %1775) #9
  call void @llvm.lifetime.start.p0i8(i64 32, i8* nonnull %1776) #9
  br label %1846

1846:                                             ; preds = %1846, %1845
  %1847 = phi i16 [ 0, %1845 ], [ %1852, %1846 ]
  %1848 = icmp slt i16 %1847, %1771
  %1849 = zext i16 %1847 to i64
  %1850 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 %1849
  %1851 = zext i1 %1848 to i8
  store i8 %1851, i8* %1850, align 1, !tbaa !41
  %1852 = add nuw nsw i16 %1847, 1
  %1853 = icmp eq i16 %1852, 8
  br i1 %1853, label %1854, label %1846, !llvm.loop !110

1854:                                             ; preds = %1854, %1846
  %1855 = phi i32 [ %1865, %1854 ], [ 0, %1846 ]
  %1856 = zext i32 %1855 to i64
  %1857 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 %1856
  %1858 = load i8, i8* %1857, align 1, !tbaa !41, !range !45
  %1859 = icmp eq i8 %1858, 0
  %1860 = zext i32 %1855 to i64
  %1861 = select i1 %1859, i64 0, i64 %1860
  %1862 = getelementptr inbounds float, float addrspace(1)* %1785, i64 %1861
  %1863 = load float, float addrspace(1)* %1862, align 4, !tbaa !100, !alias.scope !111, !noalias !112
  %1864 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1856
  store float %1863, float* %1864, align 4, !tbaa !100
  %1865 = add nuw nsw i32 %1855, 1
  %1866 = icmp eq i32 %1865, 8
  br i1 %1866, label %1867, label %1854, !llvm.loop !113

1867:                                             ; preds = %1876, %1854
  %1868 = phi i16 [ %1879, %1876 ], [ 0, %1854 ]
  %1869 = zext i16 %1868 to i64
  %1870 = getelementptr inbounds [8 x i8], [8 x i8]* %13, i64 0, i64 %1869
  %1871 = load i8, i8* %1870, align 1, !tbaa !41, !range !45
  %1872 = icmp eq i8 %1871, 0
  br i1 %1872, label %1876, label %1873

1873:                                             ; preds = %1867
  %1874 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1869
  %1875 = load float, float* %1874, align 4, !tbaa !100
  br label %1876

1876:                                             ; preds = %1873, %1867
  %1877 = phi float [ %1875, %1873 ], [ 0.000000e+00, %1867 ]
  %1878 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1869
  store float %1877, float* %1878, align 4, !tbaa !100
  %1879 = add nuw nsw i16 %1868, 1
  %1880 = icmp eq i16 %1879, 8
  br i1 %1880, label %1882, label %1867, !llvm.loop !114

1881:                                             ; preds = %1882
  call void @llvm.lifetime.end.p0i8(i64 32, i8* nonnull %1776) #9
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %1775) #9
  br label %1890

1882:                                             ; preds = %1882, %1876
  %1883 = phi i32 [ %1888, %1882 ], [ 0, %1876 ]
  %1884 = zext i32 %1883 to i64
  %1885 = getelementptr inbounds [8 x float], [8 x float]* %14, i64 0, i64 %1884
  %1886 = load float, float* %1885, align 4, !tbaa !100
  %1887 = getelementptr inbounds float, float addrspace(3)* %265, i64 %1884
  store float %1886, float addrspace(3)* %1887, align 4, !tbaa !100
  %1888 = add nuw nsw i32 %1883, 1
  %1889 = icmp eq i32 %1888, 8
  br i1 %1889, label %1881, label %1882, !llvm.loop !115

1890:                                             ; preds = %1881, %1839
  call void @air.wg.barrier(i32 2, i32 1) #8
  %1891 = load i16, i16* %229, align 4, !tbaa !86
  %1892 = sext i16 %1891 to i64
  %1893 = getelementptr inbounds [1280 x float], [1280 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2As, i64 0, i64 %1892
  %1894 = load i16, i16* %234, align 2, !tbaa !92
  %1895 = sext i16 %1894 to i64
  %1896 = getelementptr inbounds [1088 x float], [1088 x float] addrspace(3)* @_ZZ4gemmIfLi64ELi64ELi16ELi2ELi2ELb0ELb0EfEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_PU11MTLconstantKN3mlx5steel10GEMMParamsEPU11MTLconstantKNS6_15GEMMAddMMParamsEPU11MTLconstantKiPU11MTLconstantKljjDv3_jSH_E2Bs, i64 0, i64 %1895
  br label %1897

1897:                                             ; preds = %1983, %1890
  %1898 = phi i32 [ 0, %1890 ], [ %1988, %1983 ]
  %1899 = phi float addrspace(3)* [ %1896, %1890 ], [ %1985, %1983 ]
  %1900 = phi float addrspace(3)* [ %1893, %1890 ], [ %1984, %1983 ]
  %1901 = phi <64 x float> [ %1782, %1890 ], [ %1972, %1983 ]
  %1902 = phi <64 x float> [ %1783, %1890 ], [ %1975, %1983 ]
  %1903 = phi <64 x float> [ %1784, %1890 ], [ %1978, %1983 ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1904

1904:                                             ; preds = %1912, %1897
  %1905 = phi i32 [ 0, %1897 ], [ %1913, %1912 ]
  %1906 = mul nuw nsw i32 %1905, 320
  %1907 = zext i32 %1905 to i64
  %1908 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1907
  %1909 = zext i32 %1906 to i64
  %1910 = getelementptr inbounds float, float addrspace(3)* %1900, i64 %1909
  %1911 = load <2 x float>, <2 x float>* %1908, align 8
  br label %1915

1912:                                             ; preds = %1915
  store <2 x float> %1922, <2 x float>* %1908, align 8
  %1913 = add nuw nsw i32 %1905, 1
  %1914 = icmp eq i32 %1913, 4
  br i1 %1914, label %1923, label %1904, !llvm.loop !116

1915:                                             ; preds = %1915, %1904
  %1916 = phi i1 [ true, %1904 ], [ false, %1915 ]
  %1917 = phi i32 [ 0, %1904 ], [ 1, %1915 ]
  %1918 = phi <2 x float> [ %1911, %1904 ], [ %1922, %1915 ]
  %1919 = zext i32 %1917 to i64
  %1920 = getelementptr inbounds float, float addrspace(3)* %1910, i64 %1919
  %1921 = load float, float addrspace(3)* %1920, align 4, !tbaa !100
  %1922 = insertelement <2 x float> %1918, float %1921, i32 %1917
  br i1 %1916, label %1915, label %1912, !llvm.loop !117

1923:                                             ; preds = %1912
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1925

1924:                                             ; preds = %1933
  call void @air.simdgroup.barrier(i32 0, i32 1) #8
  br label %1944

1925:                                             ; preds = %1933, %1923
  %1926 = phi i32 [ 0, %1923 ], [ %1934, %1933 ]
  %1927 = zext i32 %1926 to i64
  %1928 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1927
  %1929 = shl nsw i32 %1926, 4
  %1930 = zext i32 %1929 to i64
  %1931 = getelementptr inbounds float, float addrspace(3)* %1899, i64 %1930
  %1932 = load <2 x float>, <2 x float>* %1928, align 8
  br label %1936

1933:                                             ; preds = %1936
  store <2 x float> %1943, <2 x float>* %1928, align 8
  %1934 = add nuw nsw i32 %1926, 1
  %1935 = icmp eq i32 %1934, 4
  br i1 %1935, label %1924, label %1925, !llvm.loop !118

1936:                                             ; preds = %1936, %1925
  %1937 = phi i1 [ true, %1925 ], [ false, %1936 ]
  %1938 = phi i32 [ 0, %1925 ], [ 1, %1936 ]
  %1939 = phi <2 x float> [ %1932, %1925 ], [ %1943, %1936 ]
  %1940 = zext i32 %1938 to i64
  %1941 = getelementptr inbounds float, float addrspace(3)* %1931, i64 %1940
  %1942 = load float, float addrspace(3)* %1941, align 4, !tbaa !100
  %1943 = insertelement <2 x float> %1939, float %1942, i32 %1938
  br i1 %1937, label %1936, label %1933, !llvm.loop !119

1944:                                             ; preds = %1954, %1924
  %1945 = phi i32 [ 0, %1924 ], [ %1955, %1954 ]
  %1946 = phi <64 x float> [ %1901, %1924 ], [ %1972, %1954 ]
  %1947 = phi <64 x float> [ %1902, %1924 ], [ %1975, %1954 ]
  %1948 = phi <64 x float> [ %1903, %1924 ], [ %1978, %1954 ]
  %1949 = and i32 %1945, 1
  %1950 = icmp eq i32 %1949, 0
  %1951 = shl nsw i32 %1945, 2
  %1952 = zext i32 %1945 to i64
  %1953 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 0, i32 0, i64 %1952
  br label %1957

1954:                                             ; preds = %1957
  %1955 = add nuw nsw i32 %1945, 1
  %1956 = icmp eq i32 %1955, 4
  br i1 %1956, label %1983, label %1944, !llvm.loop !120

1957:                                             ; preds = %1957, %1944
  %1958 = phi i16 [ 0, %1944 ], [ %1981, %1957 ]
  %1959 = phi <64 x float> [ %1946, %1944 ], [ %1972, %1957 ]
  %1960 = phi <64 x float> [ %1947, %1944 ], [ %1975, %1957 ]
  %1961 = phi <64 x float> [ %1948, %1944 ], [ %1978, %1957 ]
  %1962 = sub nuw nsw i16 3, %1958
  %1963 = select i1 %1950, i16 %1958, i16 %1962
  %1964 = sext i16 %1963 to i32
  %1965 = add nsw i32 %1951, %1964
  %1966 = sext i32 %1965 to i64
  %1967 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %1966
  %1968 = sext i16 %1963 to i64
  %1969 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 1, i32 0, i64 %1968
  %1970 = load <2 x float>, <2 x float>* %1953, align 8, !tbaa !85
  %1971 = shufflevector <2 x float> %1970, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1972 = shufflevector <64 x float> %1971, <64 x float> %1959, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1973 = load <2 x float>, <2 x float>* %1969, align 8, !tbaa !85
  %1974 = shufflevector <2 x float> %1973, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1975 = shufflevector <64 x float> %1974, <64 x float> %1960, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1976 = load <2 x float>, <2 x float>* %1967, align 8, !tbaa !85
  %1977 = shufflevector <2 x float> %1976, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef, i32 undef>
  %1978 = shufflevector <64 x float> %1977, <64 x float> %1961, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %1979 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %1972, <64 x float> %1975, <64 x float> %1978) #8
  %1980 = shufflevector <64 x float> %1979, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %1980, <2 x float>* %1967, align 8, !tbaa !85
  %1981 = add nuw nsw i16 %1958, 1
  %1982 = icmp eq i16 %1981, 4
  br i1 %1982, label %1954, label %1957, !llvm.loop !121

1983:                                             ; preds = %1954
  %1984 = getelementptr inbounds float, float addrspace(3)* %1900, i64 8
  %1985 = getelementptr inbounds float, float addrspace(3)* %1899, i64 544
  %1986 = shl nsw i32 %1898, 16
  %1987 = add i32 %1986, 524288
  %1988 = ashr exact i32 %1987, 16
  %1989 = icmp slt i32 %1987, 1048576
  br i1 %1989, label %1897, label %1990, !llvm.loop !122

1990:                                             ; preds = %1983
  %1991 = getelementptr inbounds float, float addrspace(1)* %1786, i64 16
  %1992 = getelementptr inbounds float, float addrspace(1)* %1785, i64 %1777
  %1993 = add nuw nsw i32 %1781, 1
  %1994 = icmp eq i32 %1993, %295
  br i1 %1994, label %1995, label %1780, !llvm.loop !153

1995:                                             ; preds = %1990, %1755
  %1996 = load i8, i8 addrspace(2)* @_ZL14use_out_source, align 1, !tbaa !41, !range !45
  %1997 = icmp eq i8 %1996, 0
  br i1 %1997, label %1998, label %2001

1998:                                             ; preds = %1995
  %1999 = insertelement <2 x i16> undef, i16 %293, i64 0
  %2000 = insertelement <2 x i16> %1999, i16 %281, i64 1
  br label %2121

2001:                                             ; preds = %1995
  %2002 = load i8, i8 addrspace(2)* @_ZL8do_axpby, align 1, !tbaa !41, !range !45
  %2003 = icmp eq i8 %2002, 0
  %2004 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 0
  %2005 = load i32, i32 addrspace(2)* %2004, align 8, !tbaa !83
  %2006 = getelementptr inbounds %"struct.mlx::steel::GEMMAddMMParams", %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)* %5, i64 0, i32 1
  %2007 = load i32, i32 addrspace(2)* %2006, align 4, !tbaa !84
  %2008 = insertelement <2 x i16> undef, i16 %293, i64 0
  %2009 = insertelement <2 x i16> %2008, i16 %281, i64 1
  %2010 = load i16, i16* %222, align 8, !tbaa !93
  %2011 = sext i16 %2010 to i32
  %2012 = mul nsw i32 %2005, %2011
  %2013 = load i16, i16* %223, align 2, !tbaa !94
  %2014 = sext i16 %2013 to i32
  %2015 = mul nsw i32 %2007, %2014
  %2016 = add nsw i32 %2015, %2012
  %2017 = sext i32 %2016 to i64
  %2018 = getelementptr inbounds float, float addrspace(1)* %180, i64 %2017
  %2019 = insertelement <2 x i16> undef, i16 %2013, i64 0
  %2020 = insertelement <2 x i16> %2019, i16 %2010, i64 1
  %2021 = sub <2 x i16> %2009, %2020
  %2022 = extractelement <2 x i16> %2021, i64 0
  %2023 = sext i16 %2022 to i32
  %2024 = icmp slt i16 %2022, 1
  %2025 = extractelement <2 x i16> %2021, i64 1
  %2026 = icmp slt i16 %2025, 1
  %2027 = select i1 %2024, i1 true, i1 %2026
  br i1 %2003, label %2075, label %2028

2028:                                             ; preds = %2001
  br i1 %2027, label %2121, label %2029

2029:                                             ; preds = %2028
  %2030 = bitcast i64* %29 to i8*
  %2031 = shl i32 %2005, 4
  br label %2032

2032:                                             ; preds = %2036, %2029
  %2033 = phi i32 [ 0, %2029 ], [ %2037, %2036 ]
  %2034 = shl nsw i32 %2033, 2
  %2035 = mul i32 %2031, %2033
  br label %2039

2036:                                             ; preds = %2061
  %2037 = add nuw nsw i32 %2033, 1
  %2038 = icmp eq i32 %2037, 4
  br i1 %2038, label %2121, label %2032, !llvm.loop !141

2039:                                             ; preds = %2061, %2032
  %2040 = phi i32 [ 0, %2032 ], [ %2062, %2061 ]
  %2041 = add nuw nsw i32 %2040, %2034
  %2042 = zext i32 %2041 to i64
  %2043 = shl nsw i32 %2040, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %2030) #9
  store i64 0, i64* %29, align 8
  br label %2047

2044:                                             ; preds = %2060
  %2045 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %2042
  %2046 = load <2 x float>, <2 x float>* %2045, align 8
  br label %2064

2047:                                             ; preds = %2060, %2039
  %2048 = phi i1 [ true, %2039 ], [ false, %2060 ]
  %2049 = phi i32 [ 0, %2039 ], [ 1, %2060 ]
  %2050 = or i32 %2049, %2043
  %2051 = icmp slt i32 %2050, %2023
  br i1 %2051, label %2052, label %2060

2052:                                             ; preds = %2047
  %2053 = zext i32 %2049 to i64
  %2054 = getelementptr inbounds [2 x float], [2 x float]* %30, i64 0, i64 %2053
  %2055 = mul i32 %2050, %2007
  %2056 = add i32 %2055, %2035
  %2057 = sext i32 %2056 to i64
  %2058 = getelementptr inbounds float, float addrspace(1)* %2018, i64 %2057
  %2059 = load float, float addrspace(1)* %2058, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  store float %2059, float* %2054, align 4, !tbaa !100
  br label %2060

2060:                                             ; preds = %2052, %2047
  br i1 %2048, label %2047, label %2044, !llvm.loop !142

2061:                                             ; preds = %2064
  store <2 x float> %2074, <2 x float>* %2045, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %2030) #9
  %2062 = add nuw nsw i32 %2040, 1
  %2063 = icmp eq i32 %2062, 4
  br i1 %2063, label %2036, label %2039, !llvm.loop !143

2064:                                             ; preds = %2064, %2044
  %2065 = phi i1 [ true, %2044 ], [ false, %2064 ]
  %2066 = phi i16 [ 0, %2044 ], [ 1, %2064 ]
  %2067 = phi <2 x float> [ %2046, %2044 ], [ %2074, %2064 ]
  %2068 = extractelement <2 x float> %2067, i16 %2066
  %2069 = zext i16 %2066 to i64
  %2070 = getelementptr inbounds [2 x float], [2 x float]* %30, i64 0, i64 %2069
  %2071 = load float, float* %2070, align 4, !tbaa !100
  %2072 = fmul float %551, %2071
  %2073 = call float @llvm.fmuladd.f32(float %2068, float %550, float %2072) #9
  %2074 = insertelement <2 x float> %2067, float %2073, i16 %2066
  br i1 %2065, label %2064, label %2061, !llvm.loop !144

2075:                                             ; preds = %2001
  br i1 %2027, label %2121, label %2076

2076:                                             ; preds = %2075
  %2077 = bitcast i64* %23 to i8*
  %2078 = shl i32 %2005, 4
  br label %2079

2079:                                             ; preds = %2083, %2076
  %2080 = phi i32 [ 0, %2076 ], [ %2084, %2083 ]
  %2081 = shl nsw i32 %2080, 2
  %2082 = mul i32 %2078, %2080
  br label %2086

2083:                                             ; preds = %2108
  %2084 = add nuw nsw i32 %2080, 1
  %2085 = icmp eq i32 %2084, 4
  br i1 %2085, label %2121, label %2079, !llvm.loop !145

2086:                                             ; preds = %2108, %2079
  %2087 = phi i32 [ 0, %2079 ], [ %2109, %2108 ]
  %2088 = add nuw nsw i32 %2087, %2081
  %2089 = zext i32 %2088 to i64
  %2090 = shl nsw i32 %2087, 4
  call void @llvm.lifetime.start.p0i8(i64 8, i8* nonnull %2077) #9
  store i64 0, i64* %23, align 8
  br label %2094

2091:                                             ; preds = %2107
  %2092 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %2089
  %2093 = load <2 x float>, <2 x float>* %2092, align 8
  br label %2111

2094:                                             ; preds = %2107, %2086
  %2095 = phi i1 [ true, %2086 ], [ false, %2107 ]
  %2096 = phi i32 [ 0, %2086 ], [ 1, %2107 ]
  %2097 = or i32 %2096, %2090
  %2098 = icmp slt i32 %2097, %2023
  br i1 %2098, label %2099, label %2107

2099:                                             ; preds = %2094
  %2100 = zext i32 %2096 to i64
  %2101 = getelementptr inbounds [2 x float], [2 x float]* %24, i64 0, i64 %2100
  %2102 = mul i32 %2097, %2007
  %2103 = add i32 %2102, %2082
  %2104 = sext i32 %2103 to i64
  %2105 = getelementptr inbounds float, float addrspace(1)* %2018, i64 %2104
  %2106 = load float, float addrspace(1)* %2105, align 4, !tbaa !100, !alias.scope !129, !noalias !130
  store float %2106, float* %2101, align 4, !tbaa !100
  br label %2107

2107:                                             ; preds = %2099, %2094
  br i1 %2095, label %2094, label %2091, !llvm.loop !146

2108:                                             ; preds = %2111
  store <2 x float> %2120, <2 x float>* %2092, align 8
  call void @llvm.lifetime.end.p0i8(i64 8, i8* nonnull %2077) #9
  %2109 = add nuw nsw i32 %2087, 1
  %2110 = icmp eq i32 %2109, 4
  br i1 %2110, label %2083, label %2086, !llvm.loop !147

2111:                                             ; preds = %2111, %2091
  %2112 = phi i1 [ true, %2091 ], [ false, %2111 ]
  %2113 = phi i16 [ 0, %2091 ], [ 1, %2111 ]
  %2114 = phi <2 x float> [ %2093, %2091 ], [ %2120, %2111 ]
  %2115 = extractelement <2 x float> %2114, i16 %2113
  %2116 = zext i16 %2113 to i64
  %2117 = getelementptr inbounds [2 x float], [2 x float]* %24, i64 0, i64 %2116
  %2118 = load float, float* %2117, align 4, !tbaa !100
  %2119 = fadd float %2115, %2118
  %2120 = insertelement <2 x float> %2114, float %2119, i16 %2113
  br i1 %2112, label %2111, label %2108, !llvm.loop !148

2121:                                             ; preds = %2083, %2075, %2036, %2028, %1998
  %2122 = phi <2 x i16> [ %2000, %1998 ], [ %2009, %2075 ], [ %2009, %2028 ], [ %2009, %2083 ], [ %2009, %2036 ]
  %2123 = load i32, i32 addrspace(2)* %160, align 4, !tbaa !82, !alias.scope !50, !noalias !53
  %2124 = load i16, i16* %222, align 8, !tbaa !93
  %2125 = sext i16 %2124 to i32
  %2126 = mul nsw i32 %2123, %2125
  %2127 = load i16, i16* %223, align 2, !tbaa !94
  %2128 = sext i16 %2127 to i32
  %2129 = add nsw i32 %2126, %2128
  %2130 = sext i32 %2129 to i64
  %2131 = getelementptr inbounds float, float addrspace(1)* %165, i64 %2130
  %2132 = insertelement <2 x i16> undef, i16 %2127, i64 0
  %2133 = insertelement <2 x i16> %2132, i16 %2124, i64 1
  %2134 = sub <2 x i16> %2122, %2133
  %2135 = extractelement <2 x i16> %2134, i64 0
  %2136 = icmp slt i16 %2135, 1
  %2137 = extractelement <2 x i16> %2134, i64 1
  %2138 = icmp slt i16 %2137, 1
  %2139 = select i1 %2136, i1 true, i1 %2138
  br i1 %2139, label %2175, label %2140

2140:                                             ; preds = %2121
  %2141 = zext i16 %2137 to i32
  %2142 = zext i16 %2135 to i32
  br label %2143

2143:                                             ; preds = %2150, %2140
  %2144 = phi i32 [ 0, %2140 ], [ %2151, %2150 ]
  %2145 = shl i32 %2144, 16
  %2146 = ashr exact i32 %2145, 14
  %2147 = shl nsw i32 %2144, 4
  %2148 = icmp ult i32 %2147, %2141
  %2149 = mul nsw i32 %2147, %2123
  br label %2153

2150:                                             ; preds = %2159
  %2151 = add nuw nsw i32 %2144, 1
  %2152 = icmp eq i32 %2151, 4
  br i1 %2152, label %2175, label %2143, !llvm.loop !149

2153:                                             ; preds = %2159, %2143
  %2154 = phi i32 [ 0, %2143 ], [ %2160, %2159 ]
  %2155 = add nuw nsw i32 %2154, %2146
  %2156 = sext i32 %2155 to i64
  %2157 = getelementptr inbounds %"struct.mlx::steel::BlockMMA.7", %"struct.mlx::steel::BlockMMA.7"* %37, i64 0, i32 2, i32 0, i64 %2156
  %2158 = shl nuw nsw i32 %2154, 4
  br label %2162

2159:                                             ; preds = %2174
  %2160 = add nuw nsw i32 %2154, 1
  %2161 = icmp eq i32 %2160, 4
  br i1 %2161, label %2150, label %2153, !llvm.loop !150

2162:                                             ; preds = %2174, %2153
  %2163 = phi i1 [ true, %2153 ], [ false, %2174 ]
  %2164 = phi i32 [ 0, %2153 ], [ 1, %2174 ]
  br i1 %2148, label %2165, label %2174

2165:                                             ; preds = %2162
  %2166 = or i32 %2164, %2158
  %2167 = icmp ult i32 %2166, %2142
  br i1 %2167, label %2168, label %2174

2168:                                             ; preds = %2165
  %2169 = add nsw i32 %2166, %2149
  %2170 = sext i32 %2169 to i64
  %2171 = getelementptr inbounds float, float addrspace(1)* %2131, i64 %2170
  %2172 = load <2 x float>, <2 x float>* %2157, align 8, !tbaa !85
  %2173 = extractelement <2 x float> %2172, i32 %2164
  store float %2173, float addrspace(1)* %2171, align 4, !tbaa !100, !alias.scope !136, !noalias !137
  br label %2174

2174:                                             ; preds = %2168, %2165, %2162
  br i1 %2163, label %2162, label %2159, !llvm.loop !151

2175:                                             ; preds = %2150, %2121, %1730, %1701, %1370, %1341, %1013, %771
  call void @llvm.lifetime.end.p0i8(i64 200, i8* nonnull %181) #9
  br label %2176

2176:                                             ; preds = %2175, %52, %12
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
!15 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, %"struct.mlx::steel::GEMMParams.38" addrspace(2)*, %"struct.mlx::steel::GEMMAddMMParams" addrspace(2)*, i32 addrspace(2)*, i64 addrspace(2)*, i32, i32, <3 x i32>, <3 x i32>)* @steel_gemm_fused_nn_float32_float32_bm64_bn64_bk16_wm2_wn2, !16, !17, !34}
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
!52 = distinct !{!52, !"air-alias-scopes(steel_gemm_fused_nn_float32_float32_bm64_bn64_bk16_wm2_wn2)"}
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
!81 = !{!47, !48, i64 12}
!82 = !{!47, !48, i64 20}
!83 = !{!76, !48, i64 0}
!84 = !{!76, !48, i64 4}
!85 = !{!43, !43, i64 0}
!86 = !{!87, !91, i64 196}
!87 = !{!"_ZTSN3mlx5steel8BlockMMAIffLi64ELi64ELi16ELi2ELi2ELb0ELb0ELs20ELs68EfNS0_13TransformNoneIffEEEE", !88, i64 0, !89, i64 32, !90, i64 64, !91, i64 192, !91, i64 194, !91, i64 196, !91, i64 198}
!88 = !{!"_ZTSN3mlx5steel7MMATileIfLi4ELi1ENS0_11BaseMMAFragIfLi8ELi8EEEEE", !43, i64 0}
!89 = !{!"_ZTSN3mlx5steel7MMATileIfLi1ELi4ENS0_11BaseMMAFragIfLi8ELi8EEEEE", !43, i64 0}
!90 = !{!"_ZTSN3mlx5steel7MMATileIfLi4ELi4ENS0_11BaseMMAFragIfLi8ELi8EEEEE", !43, i64 0}
!91 = !{!"short", !43, i64 0}
!92 = !{!87, !91, i64 198}
!93 = !{!87, !91, i64 192}
!94 = !{!87, !91, i64 194}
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
!109 = distinct !{!109, !71, !102}
!110 = distinct !{!110, !71, !102}
!111 = !{!55}
!112 = !{!54, !56, !57, !51, !58, !59, !60}
!113 = distinct !{!113, !71, !102}
!114 = distinct !{!114, !71, !102}
!115 = distinct !{!115, !71, !102}
!116 = distinct !{!116, !71, !102}
!117 = distinct !{!117, !71, !102}
!118 = distinct !{!118, !71, !102}
!119 = distinct !{!119, !71, !102}
!120 = distinct !{!120, !71, !102}
!121 = distinct !{!121, !71, !102}
!122 = distinct !{!122, !71, !102}
!123 = !{!76, !77, i64 16}
!124 = !{!76, !77, i64 20}
!125 = !{i64 0, i64 32, !85}
!126 = distinct !{!126, !71}
!127 = distinct !{!127, !71, !102}
!128 = distinct !{!128, !71, !102}
!129 = !{!56}
!130 = !{!54, !55, !57, !51, !58, !59, !60}
!131 = distinct !{!131, !71, !102}
!132 = distinct !{!132, !71, !102}
!133 = distinct !{!133, !71, !102}
!134 = distinct !{!134, !71, !102}
!135 = distinct !{!135, !71, !102}
!136 = !{!57}
!137 = !{!54, !55, !56, !51, !58, !59, !60}
!138 = distinct !{!138, !71, !102}
!139 = distinct !{!139, !71}
!140 = distinct !{!140, !71}
!141 = distinct !{!141, !71, !102}
!142 = distinct !{!142, !71, !102}
!143 = distinct !{!143, !71, !102}
!144 = distinct !{!144, !71, !102}
!145 = distinct !{!145, !71, !102}
!146 = distinct !{!146, !71, !102}
!147 = distinct !{!147, !71, !102}
!148 = distinct !{!148, !71, !102}
!149 = distinct !{!149, !71, !102}
!150 = distinct !{!150, !71, !102}
!151 = distinct !{!151, !71, !102}
!152 = distinct !{!152, !71}
!153 = distinct !{!153, !71}

