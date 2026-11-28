; MLX 0.32.4.dist (MIT license), function layer_norm_loopedfloat32 of mlx.metallib, read with metal-objdump on 2026-11-15
source_filename = "layer_norm_loopedfloat32"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v26-apple-macosx14.0.0"

@_ZZ17layer_norm_loopedIfLi4EEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_RU11MTLconstantKfRU11MTLconstantKjS8_S8_jjjjjE12local_buffer = internal unnamed_addr addrspace(3) global [32 x float] undef, align 4
@llvm.global_ctors = appending global [0 x { i32, void ()*, i8* }] zeroinitializer

; Function Attrs: convergent mustprogress nounwind
define weak_odr void @layer_norm_loopedfloat32(float addrspace(1)* noundef "air-buffer-no-alias" %0, float addrspace(1)* noundef "air-buffer-no-alias" %1, float addrspace(1)* noundef "air-buffer-no-alias" %2, float addrspace(1)* noundef "air-buffer-no-alias" %3, float addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %4, i32 addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %5, i32 addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %6, i32 addrspace(2)* noundef align 4 dereferenceable(4) "air-buffer-no-alias" %7, i32 noundef %8, i32 noundef %9, i32 noundef %10, i32 noundef %11, i32 noundef %12) local_unnamed_addr #0 {
  %14 = icmp eq i32 %12, 0
  br i1 %14, label %15, label %18

15:                                               ; preds = %13
  %16 = zext i32 %11 to i64
  %17 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ17layer_norm_loopedIfLi4EEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_RU11MTLconstantKfRU11MTLconstantKjS8_S8_jjjjjE12local_buffer, i64 0, i64 %16
  store float 0.000000e+00, float addrspace(3)* %17, align 4, !tbaa !31
  br label %18

18:                                               ; preds = %15, %13
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %19 = zext i32 %8 to i64
  %20 = load i32, i32 addrspace(2)* %5, align 4, !tbaa !35, !alias.scope !37, !noalias !40
  %21 = zext i32 %20 to i64
  %22 = mul nuw i64 %21, %19
  %23 = shl i32 %9, 2
  %24 = zext i32 %23 to i64
  %25 = add nuw i64 %22, %24
  %26 = getelementptr inbounds float, float addrspace(1)* %0, i64 %25
  %27 = load i32, i32 addrspace(2)* %6, align 4, !tbaa !35, !alias.scope !48, !noalias !49
  %28 = shl i32 %9, 2
  %29 = mul i32 %28, %27
  %30 = zext i32 %29 to i64
  %31 = getelementptr inbounds float, float addrspace(1)* %1, i64 %30
  %32 = load i32, i32 addrspace(2)* %7, align 4, !tbaa !35, !alias.scope !50, !noalias !51
  %33 = mul i32 %28, %32
  %34 = zext i32 %33 to i64
  %35 = getelementptr inbounds float, float addrspace(1)* %2, i64 %34
  %36 = icmp eq i32 %20, 0
  br i1 %36, label %39, label %37

37:                                               ; preds = %18
  %38 = shl i32 %10, 2
  br label %57

39:                                               ; preds = %88, %18
  %40 = phi float [ 0.000000e+00, %18 ], [ %89, %88 ]
  %41 = tail call float @air.simd_sum.f32(float %40) #4
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %42 = icmp eq i32 %11, 0
  br i1 %42, label %43, label %46

43:                                               ; preds = %39
  %44 = zext i32 %12 to i64
  %45 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ17layer_norm_loopedIfLi4EEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_RU11MTLconstantKfRU11MTLconstantKjS8_S8_jjjjjE12local_buffer, i64 0, i64 %44
  store float %41, float addrspace(3)* %45, align 4, !tbaa !31
  br label %46

46:                                               ; preds = %43, %39
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %47 = zext i32 %11 to i64
  %48 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ17layer_norm_loopedIfLi4EEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_RU11MTLconstantKfRU11MTLconstantKjS8_S8_jjjjjE12local_buffer, i64 0, i64 %47
  %49 = load float, float addrspace(3)* %48, align 4, !tbaa !31
  %50 = tail call float @air.simd_sum.f32(float %49) #4
  %51 = load i32, i32 addrspace(2)* %5, align 4, !tbaa !35, !alias.scope !37, !noalias !40
  %52 = tail call float @air.convert.f.f32.u.i32(i32 %51) #5
  %53 = fdiv float %50, %52
  %54 = icmp eq i32 %51, 0
  br i1 %54, label %92, label %55

55:                                               ; preds = %46
  %56 = shl i32 %10, 2
  br label %116

57:                                               ; preds = %88, %37
  %58 = phi i32 [ 0, %37 ], [ %90, %88 ]
  %59 = phi float [ 0.000000e+00, %37 ], [ %89, %88 ]
  %60 = add i32 %58, %23
  %61 = add i32 %60, 4
  %62 = icmp ugt i32 %61, %20
  br i1 %62, label %73, label %63

63:                                               ; preds = %63, %57
  %64 = phi i32 [ %71, %63 ], [ 0, %57 ]
  %65 = phi float [ %70, %63 ], [ %59, %57 ]
  %66 = add nuw nsw i32 %64, %58
  %67 = zext i32 %66 to i64
  %68 = getelementptr inbounds float, float addrspace(1)* %26, i64 %67
  %69 = load float, float addrspace(1)* %68, align 4, !tbaa !31, !alias.scope !52, !noalias !53
  %70 = fadd float %65, %69
  %71 = add nuw nsw i32 %64, 1
  %72 = icmp eq i32 %71, 4
  br i1 %72, label %88, label %63, !llvm.loop !54

73:                                               ; preds = %84, %57
  %74 = phi i32 [ %86, %84 ], [ 0, %57 ]
  %75 = phi float [ %85, %84 ], [ %59, %57 ]
  %76 = add i32 %74, %60
  %77 = icmp ult i32 %76, %20
  br i1 %77, label %78, label %84

78:                                               ; preds = %73
  %79 = add nuw nsw i32 %74, %58
  %80 = zext i32 %79 to i64
  %81 = getelementptr inbounds float, float addrspace(1)* %26, i64 %80
  %82 = load float, float addrspace(1)* %81, align 4, !tbaa !31, !alias.scope !52, !noalias !53
  %83 = fadd float %75, %82
  br label %84

84:                                               ; preds = %78, %73
  %85 = phi float [ %83, %78 ], [ %75, %73 ]
  %86 = add nuw nsw i32 %74, 1
  %87 = icmp eq i32 %86, 4
  br i1 %87, label %88, label %73, !llvm.loop !56

88:                                               ; preds = %84, %63
  %89 = phi float [ %85, %84 ], [ %70, %63 ]
  %90 = add i32 %58, %38
  %91 = icmp ult i32 %90, %20
  br i1 %91, label %57, label %39, !llvm.loop !57

92:                                               ; preds = %149, %46
  %93 = phi float [ 0.000000e+00, %46 ], [ %150, %149 ]
  %94 = tail call float @air.simd_sum.f32(float %93) #4
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  br i1 %42, label %95, label %98

95:                                               ; preds = %92
  %96 = zext i32 %12 to i64
  %97 = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* @_ZZ17layer_norm_loopedIfLi4EEvPU9MTLdeviceKT_S2_S2_PU9MTLdeviceS0_RU11MTLconstantKfRU11MTLconstantKjS8_S8_jjjjjE12local_buffer, i64 0, i64 %96
  store float %94, float addrspace(3)* %97, align 4, !tbaa !31
  br label %98

98:                                               ; preds = %95, %92
  tail call void @air.wg.barrier(i32 2, i32 1) #4
  %99 = load float, float addrspace(3)* %48, align 4, !tbaa !31
  %100 = tail call float @air.simd_sum.f32(float %99) #4
  %101 = load i32, i32 addrspace(2)* %5, align 4, !tbaa !35, !alias.scope !37, !noalias !40
  %102 = tail call float @air.convert.f.f32.u.i32(i32 %101) #5
  %103 = fdiv float %100, %102
  %104 = load float, float addrspace(2)* %4, align 4, !tbaa !31, !alias.scope !58, !noalias !59
  %105 = fadd float %103, %104
  %106 = tail call float @air.rsqrt.f32(float %105) #5
  %107 = zext i32 %101 to i64
  %108 = mul nuw i64 %107, %19
  %109 = add i64 %108, %24
  %110 = getelementptr inbounds float, float addrspace(1)* %3, i64 %109
  %111 = icmp eq i32 %101, 0
  br i1 %111, label %153, label %112

112:                                              ; preds = %98
  %113 = load i32, i32 addrspace(2)* %6, align 4
  %114 = load i32, i32 addrspace(2)* %7, align 4
  %115 = shl i32 %10, 2
  br label %154

116:                                              ; preds = %149, %55
  %117 = phi i32 [ 0, %55 ], [ %151, %149 ]
  %118 = phi float [ 0.000000e+00, %55 ], [ %150, %149 ]
  %119 = add i32 %117, %23
  %120 = add i32 %119, 4
  %121 = icmp ugt i32 %120, %51
  br i1 %121, label %133, label %122

122:                                              ; preds = %122, %116
  %123 = phi i32 [ %131, %122 ], [ 0, %116 ]
  %124 = phi float [ %130, %122 ], [ %118, %116 ]
  %125 = add nuw nsw i32 %123, %117
  %126 = zext i32 %125 to i64
  %127 = getelementptr inbounds float, float addrspace(1)* %26, i64 %126
  %128 = load float, float addrspace(1)* %127, align 4, !tbaa !31, !alias.scope !52, !noalias !53
  %129 = fsub float %128, %53
  %130 = tail call float @llvm.fmuladd.f32(float %129, float %129, float %124)
  %131 = add nuw nsw i32 %123, 1
  %132 = icmp eq i32 %131, 4
  br i1 %132, label %149, label %122, !llvm.loop !60

133:                                              ; preds = %145, %116
  %134 = phi i32 [ %147, %145 ], [ 0, %116 ]
  %135 = phi float [ %146, %145 ], [ %118, %116 ]
  %136 = add i32 %134, %119
  %137 = icmp ult i32 %136, %51
  br i1 %137, label %138, label %145

138:                                              ; preds = %133
  %139 = add nuw nsw i32 %134, %117
  %140 = zext i32 %139 to i64
  %141 = getelementptr inbounds float, float addrspace(1)* %26, i64 %140
  %142 = load float, float addrspace(1)* %141, align 4, !tbaa !31, !alias.scope !52, !noalias !53
  %143 = fsub float %142, %53
  %144 = tail call float @llvm.fmuladd.f32(float %143, float %143, float %135)
  br label %145

145:                                              ; preds = %138, %133
  %146 = phi float [ %144, %138 ], [ %135, %133 ]
  %147 = add nuw nsw i32 %134, 1
  %148 = icmp eq i32 %147, 4
  br i1 %148, label %149, label %133, !llvm.loop !61

149:                                              ; preds = %145, %122
  %150 = phi float [ %146, %145 ], [ %130, %122 ]
  %151 = add i32 %117, %56
  %152 = icmp ult i32 %151, %51
  br i1 %152, label %116, label %92, !llvm.loop !62

153:                                              ; preds = %203, %98
  ret void

154:                                              ; preds = %203, %112
  %155 = phi i32 [ 0, %112 ], [ %204, %203 ]
  %156 = add i32 %155, %23
  %157 = add i32 %156, 4
  %158 = icmp ugt i32 %157, %101
  br i1 %158, label %179, label %159

159:                                              ; preds = %159, %154
  %160 = phi i32 [ %177, %159 ], [ 0, %154 ]
  %161 = add nuw nsw i32 %160, %155
  %162 = zext i32 %161 to i64
  %163 = getelementptr inbounds float, float addrspace(1)* %26, i64 %162
  %164 = load float, float addrspace(1)* %163, align 4, !tbaa !31, !alias.scope !52, !noalias !53
  %165 = fsub float %164, %53
  %166 = fmul float %106, %165
  %167 = mul i32 %161, %113
  %168 = zext i32 %167 to i64
  %169 = getelementptr inbounds float, float addrspace(1)* %31, i64 %168
  %170 = load float, float addrspace(1)* %169, align 4, !tbaa !31, !alias.scope !63, !noalias !64
  %171 = mul i32 %161, %114
  %172 = zext i32 %171 to i64
  %173 = getelementptr inbounds float, float addrspace(1)* %35, i64 %172
  %174 = load float, float addrspace(1)* %173, align 4, !tbaa !31, !alias.scope !65, !noalias !66
  %175 = tail call float @llvm.fmuladd.f32(float %170, float %166, float %174)
  %176 = getelementptr inbounds float, float addrspace(1)* %110, i64 %162
  store float %175, float addrspace(1)* %176, align 4, !tbaa !31, !alias.scope !67, !noalias !68
  %177 = add nuw nsw i32 %160, 1
  %178 = icmp eq i32 %177, 4
  br i1 %178, label %203, label %159, !llvm.loop !69

179:                                              ; preds = %200, %154
  %180 = phi i32 [ %201, %200 ], [ 0, %154 ]
  %181 = add i32 %180, %156
  %182 = icmp ult i32 %181, %101
  br i1 %182, label %183, label %200

183:                                              ; preds = %179
  %184 = add nuw nsw i32 %180, %155
  %185 = zext i32 %184 to i64
  %186 = getelementptr inbounds float, float addrspace(1)* %26, i64 %185
  %187 = load float, float addrspace(1)* %186, align 4, !tbaa !31, !alias.scope !52, !noalias !53
  %188 = fsub float %187, %53
  %189 = fmul float %106, %188
  %190 = mul i32 %184, %113
  %191 = zext i32 %190 to i64
  %192 = getelementptr inbounds float, float addrspace(1)* %31, i64 %191
  %193 = load float, float addrspace(1)* %192, align 4, !tbaa !31, !alias.scope !63, !noalias !64
  %194 = mul i32 %184, %114
  %195 = zext i32 %194 to i64
  %196 = getelementptr inbounds float, float addrspace(1)* %35, i64 %195
  %197 = load float, float addrspace(1)* %196, align 4, !tbaa !31, !alias.scope !65, !noalias !66
  %198 = tail call float @llvm.fmuladd.f32(float %193, float %189, float %197)
  %199 = getelementptr inbounds float, float addrspace(1)* %110, i64 %185
  store float %198, float addrspace(1)* %199, align 4, !tbaa !31, !alias.scope !67, !noalias !68
  br label %200

200:                                              ; preds = %183, %179
  %201 = add nuw nsw i32 %180, 1
  %202 = icmp eq i32 %201, 4
  br i1 %202, label %203, label %179, !llvm.loop !70

203:                                              ; preds = %200, %159
  %204 = add i32 %155, %115
  %205 = icmp ult i32 %204, %101
  br i1 %205, label %154, label %153, !llvm.loop !71
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare float @llvm.fmuladd.f32(float, float, float) #1

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
declare float @air.rsqrt.f32(float) local_unnamed_addr #2

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
declare float @air.simd_sum.f32(float) local_unnamed_addr #3

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #3

attributes #0 = { convergent mustprogress nounwind "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { nocallback nofree nosync nounwind readnone speculatable willreturn }
attributes #2 = { mustprogress nofree nosync nounwind readnone willreturn }
attributes #3 = { convergent mustprogress nounwind willreturn }
attributes #4 = { convergent nounwind willreturn }
attributes #5 = { nounwind readnone willreturn }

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
!15 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, float addrspace(2)*, i32 addrspace(2)*, i32 addrspace(2)*, i32 addrspace(2)*, i32, i32, i32, i32, i32)* @layer_norm_loopedfloat32, !16, !17}
!16 = !{}
!17 = !{!18, !19, !20, !21, !22, !23, !24, !25, !26, !27, !28, !29, !30}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!19 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"w"}
!20 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!21 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!22 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"eps"}
!23 = !{i32 5, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 5, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"axis_size"}
!24 = !{i32 6, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 6, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"w_stride"}
!25 = !{i32 7, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 7, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b_stride"}
!26 = !{i32 8, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!27 = !{i32 9, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lid"}
!28 = !{i32 10, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lsize"}
!29 = !{i32 11, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_lane_id"}
!30 = !{i32 12, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"simd_group_id"}
!31 = !{!32, !32, i64 0}
!32 = !{!"float", !33, i64 0}
!33 = !{!"omnipotent char", !34, i64 0}
!34 = !{!"Simple C++ TBAA"}
!35 = !{!36, !36, i64 0}
!36 = !{!"int", !33, i64 0}
!37 = !{!38}
!38 = distinct !{!38, !39, !"air-alias-scope-arg(5)"}
!39 = distinct !{!39, !"air-alias-scopes(layer_norm_loopedfloat32)"}
!40 = !{!41, !42, !43, !44, !45, !46, !47}
!41 = distinct !{!41, !39, !"air-alias-scope-arg(0)"}
!42 = distinct !{!42, !39, !"air-alias-scope-arg(1)"}
!43 = distinct !{!43, !39, !"air-alias-scope-arg(2)"}
!44 = distinct !{!44, !39, !"air-alias-scope-arg(3)"}
!45 = distinct !{!45, !39, !"air-alias-scope-arg(4)"}
!46 = distinct !{!46, !39, !"air-alias-scope-arg(6)"}
!47 = distinct !{!47, !39, !"air-alias-scope-arg(7)"}
!48 = !{!46}
!49 = !{!41, !42, !43, !44, !45, !38, !47}
!50 = !{!47}
!51 = !{!41, !42, !43, !44, !45, !38, !46}
!52 = !{!41}
!53 = !{!42, !43, !44, !45, !38, !46, !47}
!54 = distinct !{!54, !55}
!55 = !{!"llvm.loop.mustprogress"}
!56 = distinct !{!56, !55}
!57 = distinct !{!57, !55}
!58 = !{!45}
!59 = !{!41, !42, !43, !44, !38, !46, !47}
!60 = distinct !{!60, !55}
!61 = distinct !{!61, !55}
!62 = distinct !{!62, !55}
!63 = !{!42}
!64 = !{!41, !43, !44, !45, !38, !46, !47}
!65 = !{!43}
!66 = !{!41, !42, !44, !45, !38, !46, !47}
!67 = !{!44}
!68 = !{!41, !42, !43, !45, !38, !46, !47}
!69 = distinct !{!69, !55}
!70 = distinct !{!70, !55}
!71 = distinct !{!71, !55}

