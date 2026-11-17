; triton 3.9.0 on an RTX 4090: the LLVM IR of its cache and nvdisasm of its cubin, 2026-11-15
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"

@.str = private unnamed_addr constant [11 x i8] c"__CUDA_FTZ\00", align 1

; Function Attrs: nounwind
define ptx_kernel void @gelu_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, ptr addrspace(1) nofree readnone captures(none) %3, ptr addrspace(1) nofree readnone captures(none) %4) local_unnamed_addr #0 !dbg !6 {
  %6 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !14
  %7 = shl i32 %6, 10, !dbg !14
  %8 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !15
  %9 = shl nuw nsw i32 %8, 2, !dbg !15
  %10 = and i32 %9, 508, !dbg !15
  %11 = or disjoint i32 %10, %7, !dbg !14
  %12 = or disjoint i32 %11, 512, !dbg !14
  %13 = icmp slt i32 %11, %2, !dbg !16
  %14 = icmp slt i32 %12, %2, !dbg !16
  %15 = sext i32 %11 to i64, !dbg !17
  %16 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %15, !dbg !17
  %17 = sext i32 %12 to i64, !dbg !17
  %18 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %17, !dbg !17
  %19 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, 0x0;\0A\09mov.u32 $1, 0x0;\0A\09mov.u32 $2, 0x0;\0A\09mov.u32 $3, 0x0;\0A\09@$5 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $4 + 0 ];", "=r,=r,=r,=r,l,b"(ptr addrspace(1) %16, i1 %13) #5, !dbg !18
  %20 = extractvalue { i32, i32, i32, i32 } %19, 0, !dbg !18
  %21 = extractvalue { i32, i32, i32, i32 } %19, 1, !dbg !18
  %22 = extractvalue { i32, i32, i32, i32 } %19, 2, !dbg !18
  %23 = extractvalue { i32, i32, i32, i32 } %19, 3, !dbg !18
  %24 = bitcast i32 %20 to float, !dbg !18
  %25 = bitcast i32 %21 to float, !dbg !18
  %26 = bitcast i32 %22 to float, !dbg !18
  %27 = bitcast i32 %23 to float, !dbg !18
  %28 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, 0x0;\0A\09mov.u32 $1, 0x0;\0A\09mov.u32 $2, 0x0;\0A\09mov.u32 $3, 0x0;\0A\09@$5 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $4 + 0 ];", "=r,=r,=r,=r,l,b"(ptr addrspace(1) %18, i1 %14) #5, !dbg !18
  %29 = extractvalue { i32, i32, i32, i32 } %28, 0, !dbg !18
  %30 = extractvalue { i32, i32, i32, i32 } %28, 1, !dbg !18
  %31 = extractvalue { i32, i32, i32, i32 } %28, 2, !dbg !18
  %32 = extractvalue { i32, i32, i32, i32 } %28, 3, !dbg !18
  %33 = bitcast i32 %29 to float, !dbg !18
  %34 = bitcast i32 %30 to float, !dbg !18
  %35 = bitcast i32 %31 to float, !dbg !18
  %36 = bitcast i32 %32 to float, !dbg !18
  %37 = fmul float %24, f0x3F3504F3, !dbg !19
  %38 = fmul float %25, f0x3F3504F3, !dbg !19
  %39 = fmul float %26, f0x3F3504F3, !dbg !19
  %40 = fmul float %27, f0x3F3504F3, !dbg !19
  %41 = fmul float %33, f0x3F3504F3, !dbg !19
  %42 = fmul float %34, f0x3F3504F3, !dbg !19
  %43 = fmul float %35, f0x3F3504F3, !dbg !19
  %44 = fmul float %36, f0x3F3504F3, !dbg !19
  %45 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i = icmp eq i32 %45, 0, !dbg !20
  %46 = tail call float @llvm.nvvm.fabs.ftz.f32(float %37), !dbg !20
  %47 = tail call float @llvm.nvvm.fabs.f32(float %37), !dbg !20
  %.0.i = select i1 %.not.i, float %47, float %46, !dbg !20
  %48 = fcmp oge float %.0.i, 1.002960e+00, !dbg !20
  br i1 %48, label %__nv_fabsf.exit1.i, label %50, !dbg !20

__nv_fabsf.exit1.i:                               ; preds = %5
  %49 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i = icmp eq i32 %49, 0, !dbg !20
  %.01.i = select i1 %.not1.i, float %47, float %46, !dbg !20
  br label %__internal_fmad.exit.i, !dbg !20

50:                                               ; preds = %5
  %51 = fmul float %37, %37, !dbg !20
  br label %__internal_fmad.exit.i, !dbg !20

__internal_fmad.exit.i:                           ; preds = %50, %__nv_fabsf.exit1.i
  %52 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i ], [ f0x3E0375D3, %50 ], !dbg !20
  %53 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i ], [ f0xBEC093AC, %50 ], !dbg !20
  %54 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i ], [ f0x3DE718AF, %50 ], !dbg !20
  %55 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i ], [ f0xBCDC1BE7, %50 ], !dbg !20
  %56 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i ], [ f0x3BAAD5EA, %50 ], !dbg !20
  %57 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i ], [ f0xBA574D20, %50 ], !dbg !20
  %58 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i ], [ f0x38B1E96A, %50 ], !dbg !20
  %59 = phi float [ %.01.i, %__nv_fabsf.exit1.i ], [ %51, %50 ], !dbg !20
  %60 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i = icmp eq i32 %60, 0, !dbg !20
  %61 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %58, float %59, float %57) #5, !dbg !20
  %62 = tail call float @llvm.nvvm.fma.rn.f(float %58, float %59, float %57) #5, !dbg !20
  %.02.i = select i1 %.not2.i, float %62, float %61, !dbg !20
  %63 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i = icmp eq i32 %63, 0, !dbg !20
  %64 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i, float %59, float %56) #5, !dbg !20
  %65 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i, float %59, float %56) #5, !dbg !20
  %.03.i = select i1 %.not3.i, float %65, float %64, !dbg !20
  %66 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i = icmp eq i32 %66, 0, !dbg !20
  %67 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i, float %59, float %55) #5, !dbg !20
  %68 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i, float %59, float %55) #5, !dbg !20
  %.04.i = select i1 %.not4.i, float %68, float %67, !dbg !20
  %69 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i = icmp eq i32 %69, 0, !dbg !20
  %70 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i, float %59, float %54) #5, !dbg !20
  %71 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i, float %59, float %54) #5, !dbg !20
  %.05.i = select i1 %.not5.i, float %71, float %70, !dbg !20
  %72 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i = icmp eq i32 %72, 0, !dbg !20
  %73 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i, float %59, float %53) #5, !dbg !20
  %74 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i, float %59, float %53) #5, !dbg !20
  %.06.i = select i1 %.not6.i, float %74, float %73, !dbg !20
  %75 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i = icmp eq i32 %75, 0, !dbg !20
  %76 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i, float %59, float %52) #5, !dbg !20
  %77 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i, float %59, float %52) #5, !dbg !20
  %.07.i = select i1 %.not7.i, float %77, float %76, !dbg !20
  %78 = fneg float %59, !dbg !20
  %79 = select i1 %48, float %78, float %37, !dbg !20
  %80 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i = icmp eq i32 %80, 0, !dbg !20
  %81 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i, float %79, float %79) #5, !dbg !20
  %82 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i, float %79, float %79) #5, !dbg !20
  %.08.i = select i1 %.not8.i, float %82, float %81, !dbg !20
  br i1 %48, label %83, label %__nv_erff.exit, !dbg !20

83:                                               ; preds = %__internal_fmad.exit.i
  %84 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i), !dbg !20
  %85 = fsub float 1.000000e+00, %84, !dbg !20
  %86 = bitcast float %85 to i32, !dbg !20
  %87 = bitcast float %37 to i32, !dbg !20
  %88 = and i32 %87, -2147483648, !dbg !20
  %89 = or i32 %88, %86, !dbg !20
  %90 = bitcast i32 %89 to float, !dbg !20
  br label %__nv_erff.exit, !dbg !20

__nv_erff.exit:                                   ; preds = %__internal_fmad.exit.i, %83
  %r.0.i = phi float [ %90, %83 ], [ %.08.i, %__internal_fmad.exit.i ], !dbg !20
  %91 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i1 = icmp eq i32 %91, 0, !dbg !20
  %92 = tail call float @llvm.nvvm.fabs.ftz.f32(float %38), !dbg !20
  %93 = tail call float @llvm.nvvm.fabs.f32(float %38), !dbg !20
  %.0.i2 = select i1 %.not.i1, float %93, float %92, !dbg !20
  %94 = fcmp oge float %.0.i2, 1.002960e+00, !dbg !20
  br i1 %94, label %__nv_fabsf.exit1.i19, label %96, !dbg !20

__nv_fabsf.exit1.i19:                             ; preds = %__nv_erff.exit
  %95 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i20 = icmp eq i32 %95, 0, !dbg !20
  %.01.i21 = select i1 %.not1.i20, float %93, float %92, !dbg !20
  br label %__internal_fmad.exit.i3, !dbg !20

96:                                               ; preds = %__nv_erff.exit
  %97 = fmul float %38, %38, !dbg !20
  br label %__internal_fmad.exit.i3, !dbg !20

__internal_fmad.exit.i3:                          ; preds = %96, %__nv_fabsf.exit1.i19
  %98 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i19 ], [ f0x3E0375D3, %96 ], !dbg !20
  %99 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i19 ], [ f0xBEC093AC, %96 ], !dbg !20
  %100 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i19 ], [ f0x3DE718AF, %96 ], !dbg !20
  %101 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i19 ], [ f0xBCDC1BE7, %96 ], !dbg !20
  %102 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i19 ], [ f0x3BAAD5EA, %96 ], !dbg !20
  %103 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i19 ], [ f0xBA574D20, %96 ], !dbg !20
  %104 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i19 ], [ f0x38B1E96A, %96 ], !dbg !20
  %105 = phi float [ %.01.i21, %__nv_fabsf.exit1.i19 ], [ %97, %96 ], !dbg !20
  %106 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i4 = icmp eq i32 %106, 0, !dbg !20
  %107 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %104, float %105, float %103) #5, !dbg !20
  %108 = tail call float @llvm.nvvm.fma.rn.f(float %104, float %105, float %103) #5, !dbg !20
  %.02.i5 = select i1 %.not2.i4, float %108, float %107, !dbg !20
  %109 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i6 = icmp eq i32 %109, 0, !dbg !20
  %110 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i5, float %105, float %102) #5, !dbg !20
  %111 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i5, float %105, float %102) #5, !dbg !20
  %.03.i7 = select i1 %.not3.i6, float %111, float %110, !dbg !20
  %112 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i8 = icmp eq i32 %112, 0, !dbg !20
  %113 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i7, float %105, float %101) #5, !dbg !20
  %114 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i7, float %105, float %101) #5, !dbg !20
  %.04.i9 = select i1 %.not4.i8, float %114, float %113, !dbg !20
  %115 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i10 = icmp eq i32 %115, 0, !dbg !20
  %116 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i9, float %105, float %100) #5, !dbg !20
  %117 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i9, float %105, float %100) #5, !dbg !20
  %.05.i11 = select i1 %.not5.i10, float %117, float %116, !dbg !20
  %118 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i12 = icmp eq i32 %118, 0, !dbg !20
  %119 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i11, float %105, float %99) #5, !dbg !20
  %120 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i11, float %105, float %99) #5, !dbg !20
  %.06.i13 = select i1 %.not6.i12, float %120, float %119, !dbg !20
  %121 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i14 = icmp eq i32 %121, 0, !dbg !20
  %122 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i13, float %105, float %98) #5, !dbg !20
  %123 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i13, float %105, float %98) #5, !dbg !20
  %.07.i15 = select i1 %.not7.i14, float %123, float %122, !dbg !20
  %124 = fneg float %105, !dbg !20
  %125 = select i1 %94, float %124, float %38, !dbg !20
  %126 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i16 = icmp eq i32 %126, 0, !dbg !20
  %127 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i15, float %125, float %125) #5, !dbg !20
  %128 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i15, float %125, float %125) #5, !dbg !20
  %.08.i17 = select i1 %.not8.i16, float %128, float %127, !dbg !20
  br i1 %94, label %129, label %__nv_erff.exit22, !dbg !20

129:                                              ; preds = %__internal_fmad.exit.i3
  %130 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i17), !dbg !20
  %131 = fsub float 1.000000e+00, %130, !dbg !20
  %132 = bitcast float %131 to i32, !dbg !20
  %133 = bitcast float %38 to i32, !dbg !20
  %134 = and i32 %133, -2147483648, !dbg !20
  %135 = or i32 %134, %132, !dbg !20
  %136 = bitcast i32 %135 to float, !dbg !20
  br label %__nv_erff.exit22, !dbg !20

__nv_erff.exit22:                                 ; preds = %__internal_fmad.exit.i3, %129
  %r.0.i18 = phi float [ %136, %129 ], [ %.08.i17, %__internal_fmad.exit.i3 ], !dbg !20
  %137 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i23 = icmp eq i32 %137, 0, !dbg !20
  %138 = tail call float @llvm.nvvm.fabs.ftz.f32(float %39), !dbg !20
  %139 = tail call float @llvm.nvvm.fabs.f32(float %39), !dbg !20
  %.0.i24 = select i1 %.not.i23, float %139, float %138, !dbg !20
  %140 = fcmp oge float %.0.i24, 1.002960e+00, !dbg !20
  br i1 %140, label %__nv_fabsf.exit1.i41, label %142, !dbg !20

__nv_fabsf.exit1.i41:                             ; preds = %__nv_erff.exit22
  %141 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i42 = icmp eq i32 %141, 0, !dbg !20
  %.01.i43 = select i1 %.not1.i42, float %139, float %138, !dbg !20
  br label %__internal_fmad.exit.i25, !dbg !20

142:                                              ; preds = %__nv_erff.exit22
  %143 = fmul float %39, %39, !dbg !20
  br label %__internal_fmad.exit.i25, !dbg !20

__internal_fmad.exit.i25:                         ; preds = %142, %__nv_fabsf.exit1.i41
  %144 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i41 ], [ f0x3E0375D3, %142 ], !dbg !20
  %145 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i41 ], [ f0xBEC093AC, %142 ], !dbg !20
  %146 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i41 ], [ f0x3DE718AF, %142 ], !dbg !20
  %147 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i41 ], [ f0xBCDC1BE7, %142 ], !dbg !20
  %148 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i41 ], [ f0x3BAAD5EA, %142 ], !dbg !20
  %149 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i41 ], [ f0xBA574D20, %142 ], !dbg !20
  %150 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i41 ], [ f0x38B1E96A, %142 ], !dbg !20
  %151 = phi float [ %.01.i43, %__nv_fabsf.exit1.i41 ], [ %143, %142 ], !dbg !20
  %152 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i26 = icmp eq i32 %152, 0, !dbg !20
  %153 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %150, float %151, float %149) #5, !dbg !20
  %154 = tail call float @llvm.nvvm.fma.rn.f(float %150, float %151, float %149) #5, !dbg !20
  %.02.i27 = select i1 %.not2.i26, float %154, float %153, !dbg !20
  %155 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i28 = icmp eq i32 %155, 0, !dbg !20
  %156 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i27, float %151, float %148) #5, !dbg !20
  %157 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i27, float %151, float %148) #5, !dbg !20
  %.03.i29 = select i1 %.not3.i28, float %157, float %156, !dbg !20
  %158 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i30 = icmp eq i32 %158, 0, !dbg !20
  %159 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i29, float %151, float %147) #5, !dbg !20
  %160 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i29, float %151, float %147) #5, !dbg !20
  %.04.i31 = select i1 %.not4.i30, float %160, float %159, !dbg !20
  %161 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i32 = icmp eq i32 %161, 0, !dbg !20
  %162 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i31, float %151, float %146) #5, !dbg !20
  %163 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i31, float %151, float %146) #5, !dbg !20
  %.05.i33 = select i1 %.not5.i32, float %163, float %162, !dbg !20
  %164 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i34 = icmp eq i32 %164, 0, !dbg !20
  %165 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i33, float %151, float %145) #5, !dbg !20
  %166 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i33, float %151, float %145) #5, !dbg !20
  %.06.i35 = select i1 %.not6.i34, float %166, float %165, !dbg !20
  %167 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i36 = icmp eq i32 %167, 0, !dbg !20
  %168 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i35, float %151, float %144) #5, !dbg !20
  %169 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i35, float %151, float %144) #5, !dbg !20
  %.07.i37 = select i1 %.not7.i36, float %169, float %168, !dbg !20
  %170 = fneg float %151, !dbg !20
  %171 = select i1 %140, float %170, float %39, !dbg !20
  %172 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i38 = icmp eq i32 %172, 0, !dbg !20
  %173 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i37, float %171, float %171) #5, !dbg !20
  %174 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i37, float %171, float %171) #5, !dbg !20
  %.08.i39 = select i1 %.not8.i38, float %174, float %173, !dbg !20
  br i1 %140, label %175, label %__nv_erff.exit44, !dbg !20

175:                                              ; preds = %__internal_fmad.exit.i25
  %176 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i39), !dbg !20
  %177 = fsub float 1.000000e+00, %176, !dbg !20
  %178 = bitcast float %177 to i32, !dbg !20
  %179 = bitcast float %39 to i32, !dbg !20
  %180 = and i32 %179, -2147483648, !dbg !20
  %181 = or i32 %180, %178, !dbg !20
  %182 = bitcast i32 %181 to float, !dbg !20
  br label %__nv_erff.exit44, !dbg !20

__nv_erff.exit44:                                 ; preds = %__internal_fmad.exit.i25, %175
  %r.0.i40 = phi float [ %182, %175 ], [ %.08.i39, %__internal_fmad.exit.i25 ], !dbg !20
  %183 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i45 = icmp eq i32 %183, 0, !dbg !20
  %184 = tail call float @llvm.nvvm.fabs.ftz.f32(float %40), !dbg !20
  %185 = tail call float @llvm.nvvm.fabs.f32(float %40), !dbg !20
  %.0.i46 = select i1 %.not.i45, float %185, float %184, !dbg !20
  %186 = fcmp oge float %.0.i46, 1.002960e+00, !dbg !20
  br i1 %186, label %__nv_fabsf.exit1.i63, label %188, !dbg !20

__nv_fabsf.exit1.i63:                             ; preds = %__nv_erff.exit44
  %187 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i64 = icmp eq i32 %187, 0, !dbg !20
  %.01.i65 = select i1 %.not1.i64, float %185, float %184, !dbg !20
  br label %__internal_fmad.exit.i47, !dbg !20

188:                                              ; preds = %__nv_erff.exit44
  %189 = fmul float %40, %40, !dbg !20
  br label %__internal_fmad.exit.i47, !dbg !20

__internal_fmad.exit.i47:                         ; preds = %188, %__nv_fabsf.exit1.i63
  %190 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i63 ], [ f0x3E0375D3, %188 ], !dbg !20
  %191 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i63 ], [ f0xBEC093AC, %188 ], !dbg !20
  %192 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i63 ], [ f0x3DE718AF, %188 ], !dbg !20
  %193 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i63 ], [ f0xBCDC1BE7, %188 ], !dbg !20
  %194 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i63 ], [ f0x3BAAD5EA, %188 ], !dbg !20
  %195 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i63 ], [ f0xBA574D20, %188 ], !dbg !20
  %196 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i63 ], [ f0x38B1E96A, %188 ], !dbg !20
  %197 = phi float [ %.01.i65, %__nv_fabsf.exit1.i63 ], [ %189, %188 ], !dbg !20
  %198 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i48 = icmp eq i32 %198, 0, !dbg !20
  %199 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %196, float %197, float %195) #5, !dbg !20
  %200 = tail call float @llvm.nvvm.fma.rn.f(float %196, float %197, float %195) #5, !dbg !20
  %.02.i49 = select i1 %.not2.i48, float %200, float %199, !dbg !20
  %201 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i50 = icmp eq i32 %201, 0, !dbg !20
  %202 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i49, float %197, float %194) #5, !dbg !20
  %203 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i49, float %197, float %194) #5, !dbg !20
  %.03.i51 = select i1 %.not3.i50, float %203, float %202, !dbg !20
  %204 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i52 = icmp eq i32 %204, 0, !dbg !20
  %205 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i51, float %197, float %193) #5, !dbg !20
  %206 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i51, float %197, float %193) #5, !dbg !20
  %.04.i53 = select i1 %.not4.i52, float %206, float %205, !dbg !20
  %207 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i54 = icmp eq i32 %207, 0, !dbg !20
  %208 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i53, float %197, float %192) #5, !dbg !20
  %209 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i53, float %197, float %192) #5, !dbg !20
  %.05.i55 = select i1 %.not5.i54, float %209, float %208, !dbg !20
  %210 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i56 = icmp eq i32 %210, 0, !dbg !20
  %211 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i55, float %197, float %191) #5, !dbg !20
  %212 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i55, float %197, float %191) #5, !dbg !20
  %.06.i57 = select i1 %.not6.i56, float %212, float %211, !dbg !20
  %213 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i58 = icmp eq i32 %213, 0, !dbg !20
  %214 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i57, float %197, float %190) #5, !dbg !20
  %215 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i57, float %197, float %190) #5, !dbg !20
  %.07.i59 = select i1 %.not7.i58, float %215, float %214, !dbg !20
  %216 = fneg float %197, !dbg !20
  %217 = select i1 %186, float %216, float %40, !dbg !20
  %218 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i60 = icmp eq i32 %218, 0, !dbg !20
  %219 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i59, float %217, float %217) #5, !dbg !20
  %220 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i59, float %217, float %217) #5, !dbg !20
  %.08.i61 = select i1 %.not8.i60, float %220, float %219, !dbg !20
  br i1 %186, label %221, label %__nv_erff.exit66, !dbg !20

221:                                              ; preds = %__internal_fmad.exit.i47
  %222 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i61), !dbg !20
  %223 = fsub float 1.000000e+00, %222, !dbg !20
  %224 = bitcast float %223 to i32, !dbg !20
  %225 = bitcast float %40 to i32, !dbg !20
  %226 = and i32 %225, -2147483648, !dbg !20
  %227 = or i32 %226, %224, !dbg !20
  %228 = bitcast i32 %227 to float, !dbg !20
  br label %__nv_erff.exit66, !dbg !20

__nv_erff.exit66:                                 ; preds = %__internal_fmad.exit.i47, %221
  %r.0.i62 = phi float [ %228, %221 ], [ %.08.i61, %__internal_fmad.exit.i47 ], !dbg !20
  %229 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i67 = icmp eq i32 %229, 0, !dbg !20
  %230 = tail call float @llvm.nvvm.fabs.ftz.f32(float %41), !dbg !20
  %231 = tail call float @llvm.nvvm.fabs.f32(float %41), !dbg !20
  %.0.i68 = select i1 %.not.i67, float %231, float %230, !dbg !20
  %232 = fcmp oge float %.0.i68, 1.002960e+00, !dbg !20
  br i1 %232, label %__nv_fabsf.exit1.i85, label %234, !dbg !20

__nv_fabsf.exit1.i85:                             ; preds = %__nv_erff.exit66
  %233 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i86 = icmp eq i32 %233, 0, !dbg !20
  %.01.i87 = select i1 %.not1.i86, float %231, float %230, !dbg !20
  br label %__internal_fmad.exit.i69, !dbg !20

234:                                              ; preds = %__nv_erff.exit66
  %235 = fmul float %41, %41, !dbg !20
  br label %__internal_fmad.exit.i69, !dbg !20

__internal_fmad.exit.i69:                         ; preds = %234, %__nv_fabsf.exit1.i85
  %236 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i85 ], [ f0x3E0375D3, %234 ], !dbg !20
  %237 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i85 ], [ f0xBEC093AC, %234 ], !dbg !20
  %238 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i85 ], [ f0x3DE718AF, %234 ], !dbg !20
  %239 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i85 ], [ f0xBCDC1BE7, %234 ], !dbg !20
  %240 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i85 ], [ f0x3BAAD5EA, %234 ], !dbg !20
  %241 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i85 ], [ f0xBA574D20, %234 ], !dbg !20
  %242 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i85 ], [ f0x38B1E96A, %234 ], !dbg !20
  %243 = phi float [ %.01.i87, %__nv_fabsf.exit1.i85 ], [ %235, %234 ], !dbg !20
  %244 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i70 = icmp eq i32 %244, 0, !dbg !20
  %245 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %242, float %243, float %241) #5, !dbg !20
  %246 = tail call float @llvm.nvvm.fma.rn.f(float %242, float %243, float %241) #5, !dbg !20
  %.02.i71 = select i1 %.not2.i70, float %246, float %245, !dbg !20
  %247 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i72 = icmp eq i32 %247, 0, !dbg !20
  %248 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i71, float %243, float %240) #5, !dbg !20
  %249 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i71, float %243, float %240) #5, !dbg !20
  %.03.i73 = select i1 %.not3.i72, float %249, float %248, !dbg !20
  %250 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i74 = icmp eq i32 %250, 0, !dbg !20
  %251 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i73, float %243, float %239) #5, !dbg !20
  %252 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i73, float %243, float %239) #5, !dbg !20
  %.04.i75 = select i1 %.not4.i74, float %252, float %251, !dbg !20
  %253 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i76 = icmp eq i32 %253, 0, !dbg !20
  %254 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i75, float %243, float %238) #5, !dbg !20
  %255 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i75, float %243, float %238) #5, !dbg !20
  %.05.i77 = select i1 %.not5.i76, float %255, float %254, !dbg !20
  %256 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i78 = icmp eq i32 %256, 0, !dbg !20
  %257 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i77, float %243, float %237) #5, !dbg !20
  %258 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i77, float %243, float %237) #5, !dbg !20
  %.06.i79 = select i1 %.not6.i78, float %258, float %257, !dbg !20
  %259 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i80 = icmp eq i32 %259, 0, !dbg !20
  %260 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i79, float %243, float %236) #5, !dbg !20
  %261 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i79, float %243, float %236) #5, !dbg !20
  %.07.i81 = select i1 %.not7.i80, float %261, float %260, !dbg !20
  %262 = fneg float %243, !dbg !20
  %263 = select i1 %232, float %262, float %41, !dbg !20
  %264 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i82 = icmp eq i32 %264, 0, !dbg !20
  %265 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i81, float %263, float %263) #5, !dbg !20
  %266 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i81, float %263, float %263) #5, !dbg !20
  %.08.i83 = select i1 %.not8.i82, float %266, float %265, !dbg !20
  br i1 %232, label %267, label %__nv_erff.exit88, !dbg !20

267:                                              ; preds = %__internal_fmad.exit.i69
  %268 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i83), !dbg !20
  %269 = fsub float 1.000000e+00, %268, !dbg !20
  %270 = bitcast float %269 to i32, !dbg !20
  %271 = bitcast float %41 to i32, !dbg !20
  %272 = and i32 %271, -2147483648, !dbg !20
  %273 = or i32 %272, %270, !dbg !20
  %274 = bitcast i32 %273 to float, !dbg !20
  br label %__nv_erff.exit88, !dbg !20

__nv_erff.exit88:                                 ; preds = %__internal_fmad.exit.i69, %267
  %r.0.i84 = phi float [ %274, %267 ], [ %.08.i83, %__internal_fmad.exit.i69 ], !dbg !20
  %275 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i89 = icmp eq i32 %275, 0, !dbg !20
  %276 = tail call float @llvm.nvvm.fabs.ftz.f32(float %42), !dbg !20
  %277 = tail call float @llvm.nvvm.fabs.f32(float %42), !dbg !20
  %.0.i90 = select i1 %.not.i89, float %277, float %276, !dbg !20
  %278 = fcmp oge float %.0.i90, 1.002960e+00, !dbg !20
  br i1 %278, label %__nv_fabsf.exit1.i107, label %280, !dbg !20

__nv_fabsf.exit1.i107:                            ; preds = %__nv_erff.exit88
  %279 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i108 = icmp eq i32 %279, 0, !dbg !20
  %.01.i109 = select i1 %.not1.i108, float %277, float %276, !dbg !20
  br label %__internal_fmad.exit.i91, !dbg !20

280:                                              ; preds = %__nv_erff.exit88
  %281 = fmul float %42, %42, !dbg !20
  br label %__internal_fmad.exit.i91, !dbg !20

__internal_fmad.exit.i91:                         ; preds = %280, %__nv_fabsf.exit1.i107
  %282 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i107 ], [ f0x3E0375D3, %280 ], !dbg !20
  %283 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i107 ], [ f0xBEC093AC, %280 ], !dbg !20
  %284 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i107 ], [ f0x3DE718AF, %280 ], !dbg !20
  %285 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i107 ], [ f0xBCDC1BE7, %280 ], !dbg !20
  %286 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i107 ], [ f0x3BAAD5EA, %280 ], !dbg !20
  %287 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i107 ], [ f0xBA574D20, %280 ], !dbg !20
  %288 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i107 ], [ f0x38B1E96A, %280 ], !dbg !20
  %289 = phi float [ %.01.i109, %__nv_fabsf.exit1.i107 ], [ %281, %280 ], !dbg !20
  %290 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i92 = icmp eq i32 %290, 0, !dbg !20
  %291 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %288, float %289, float %287) #5, !dbg !20
  %292 = tail call float @llvm.nvvm.fma.rn.f(float %288, float %289, float %287) #5, !dbg !20
  %.02.i93 = select i1 %.not2.i92, float %292, float %291, !dbg !20
  %293 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i94 = icmp eq i32 %293, 0, !dbg !20
  %294 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i93, float %289, float %286) #5, !dbg !20
  %295 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i93, float %289, float %286) #5, !dbg !20
  %.03.i95 = select i1 %.not3.i94, float %295, float %294, !dbg !20
  %296 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i96 = icmp eq i32 %296, 0, !dbg !20
  %297 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i95, float %289, float %285) #5, !dbg !20
  %298 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i95, float %289, float %285) #5, !dbg !20
  %.04.i97 = select i1 %.not4.i96, float %298, float %297, !dbg !20
  %299 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i98 = icmp eq i32 %299, 0, !dbg !20
  %300 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i97, float %289, float %284) #5, !dbg !20
  %301 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i97, float %289, float %284) #5, !dbg !20
  %.05.i99 = select i1 %.not5.i98, float %301, float %300, !dbg !20
  %302 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i100 = icmp eq i32 %302, 0, !dbg !20
  %303 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i99, float %289, float %283) #5, !dbg !20
  %304 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i99, float %289, float %283) #5, !dbg !20
  %.06.i101 = select i1 %.not6.i100, float %304, float %303, !dbg !20
  %305 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i102 = icmp eq i32 %305, 0, !dbg !20
  %306 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i101, float %289, float %282) #5, !dbg !20
  %307 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i101, float %289, float %282) #5, !dbg !20
  %.07.i103 = select i1 %.not7.i102, float %307, float %306, !dbg !20
  %308 = fneg float %289, !dbg !20
  %309 = select i1 %278, float %308, float %42, !dbg !20
  %310 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i104 = icmp eq i32 %310, 0, !dbg !20
  %311 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i103, float %309, float %309) #5, !dbg !20
  %312 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i103, float %309, float %309) #5, !dbg !20
  %.08.i105 = select i1 %.not8.i104, float %312, float %311, !dbg !20
  br i1 %278, label %313, label %__nv_erff.exit110, !dbg !20

313:                                              ; preds = %__internal_fmad.exit.i91
  %314 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i105), !dbg !20
  %315 = fsub float 1.000000e+00, %314, !dbg !20
  %316 = bitcast float %315 to i32, !dbg !20
  %317 = bitcast float %42 to i32, !dbg !20
  %318 = and i32 %317, -2147483648, !dbg !20
  %319 = or i32 %318, %316, !dbg !20
  %320 = bitcast i32 %319 to float, !dbg !20
  br label %__nv_erff.exit110, !dbg !20

__nv_erff.exit110:                                ; preds = %__internal_fmad.exit.i91, %313
  %r.0.i106 = phi float [ %320, %313 ], [ %.08.i105, %__internal_fmad.exit.i91 ], !dbg !20
  %321 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i111 = icmp eq i32 %321, 0, !dbg !20
  %322 = tail call float @llvm.nvvm.fabs.ftz.f32(float %43), !dbg !20
  %323 = tail call float @llvm.nvvm.fabs.f32(float %43), !dbg !20
  %.0.i112 = select i1 %.not.i111, float %323, float %322, !dbg !20
  %324 = fcmp oge float %.0.i112, 1.002960e+00, !dbg !20
  br i1 %324, label %__nv_fabsf.exit1.i129, label %326, !dbg !20

__nv_fabsf.exit1.i129:                            ; preds = %__nv_erff.exit110
  %325 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i130 = icmp eq i32 %325, 0, !dbg !20
  %.01.i131 = select i1 %.not1.i130, float %323, float %322, !dbg !20
  br label %__internal_fmad.exit.i113, !dbg !20

326:                                              ; preds = %__nv_erff.exit110
  %327 = fmul float %43, %43, !dbg !20
  br label %__internal_fmad.exit.i113, !dbg !20

__internal_fmad.exit.i113:                        ; preds = %326, %__nv_fabsf.exit1.i129
  %328 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i129 ], [ f0x3E0375D3, %326 ], !dbg !20
  %329 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i129 ], [ f0xBEC093AC, %326 ], !dbg !20
  %330 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i129 ], [ f0x3DE718AF, %326 ], !dbg !20
  %331 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i129 ], [ f0xBCDC1BE7, %326 ], !dbg !20
  %332 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i129 ], [ f0x3BAAD5EA, %326 ], !dbg !20
  %333 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i129 ], [ f0xBA574D20, %326 ], !dbg !20
  %334 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i129 ], [ f0x38B1E96A, %326 ], !dbg !20
  %335 = phi float [ %.01.i131, %__nv_fabsf.exit1.i129 ], [ %327, %326 ], !dbg !20
  %336 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i114 = icmp eq i32 %336, 0, !dbg !20
  %337 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %334, float %335, float %333) #5, !dbg !20
  %338 = tail call float @llvm.nvvm.fma.rn.f(float %334, float %335, float %333) #5, !dbg !20
  %.02.i115 = select i1 %.not2.i114, float %338, float %337, !dbg !20
  %339 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i116 = icmp eq i32 %339, 0, !dbg !20
  %340 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i115, float %335, float %332) #5, !dbg !20
  %341 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i115, float %335, float %332) #5, !dbg !20
  %.03.i117 = select i1 %.not3.i116, float %341, float %340, !dbg !20
  %342 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i118 = icmp eq i32 %342, 0, !dbg !20
  %343 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i117, float %335, float %331) #5, !dbg !20
  %344 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i117, float %335, float %331) #5, !dbg !20
  %.04.i119 = select i1 %.not4.i118, float %344, float %343, !dbg !20
  %345 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i120 = icmp eq i32 %345, 0, !dbg !20
  %346 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i119, float %335, float %330) #5, !dbg !20
  %347 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i119, float %335, float %330) #5, !dbg !20
  %.05.i121 = select i1 %.not5.i120, float %347, float %346, !dbg !20
  %348 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i122 = icmp eq i32 %348, 0, !dbg !20
  %349 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i121, float %335, float %329) #5, !dbg !20
  %350 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i121, float %335, float %329) #5, !dbg !20
  %.06.i123 = select i1 %.not6.i122, float %350, float %349, !dbg !20
  %351 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i124 = icmp eq i32 %351, 0, !dbg !20
  %352 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i123, float %335, float %328) #5, !dbg !20
  %353 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i123, float %335, float %328) #5, !dbg !20
  %.07.i125 = select i1 %.not7.i124, float %353, float %352, !dbg !20
  %354 = fneg float %335, !dbg !20
  %355 = select i1 %324, float %354, float %43, !dbg !20
  %356 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i126 = icmp eq i32 %356, 0, !dbg !20
  %357 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i125, float %355, float %355) #5, !dbg !20
  %358 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i125, float %355, float %355) #5, !dbg !20
  %.08.i127 = select i1 %.not8.i126, float %358, float %357, !dbg !20
  br i1 %324, label %359, label %__nv_erff.exit132, !dbg !20

359:                                              ; preds = %__internal_fmad.exit.i113
  %360 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i127), !dbg !20
  %361 = fsub float 1.000000e+00, %360, !dbg !20
  %362 = bitcast float %361 to i32, !dbg !20
  %363 = bitcast float %43 to i32, !dbg !20
  %364 = and i32 %363, -2147483648, !dbg !20
  %365 = or i32 %364, %362, !dbg !20
  %366 = bitcast i32 %365 to float, !dbg !20
  br label %__nv_erff.exit132, !dbg !20

__nv_erff.exit132:                                ; preds = %__internal_fmad.exit.i113, %359
  %r.0.i128 = phi float [ %366, %359 ], [ %.08.i127, %__internal_fmad.exit.i113 ], !dbg !20
  %367 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not.i133 = icmp eq i32 %367, 0, !dbg !20
  %368 = tail call float @llvm.nvvm.fabs.ftz.f32(float %44), !dbg !20
  %369 = tail call float @llvm.nvvm.fabs.f32(float %44), !dbg !20
  %.0.i134 = select i1 %.not.i133, float %369, float %368, !dbg !20
  %370 = fcmp oge float %.0.i134, 1.002960e+00, !dbg !20
  br i1 %370, label %__nv_fabsf.exit1.i151, label %372, !dbg !20

__nv_fabsf.exit1.i151:                            ; preds = %__nv_erff.exit132
  %371 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not1.i152 = icmp eq i32 %371, 0, !dbg !20
  %.01.i153 = select i1 %.not1.i152, float %369, float %368, !dbg !20
  br label %__internal_fmad.exit.i135, !dbg !20

372:                                              ; preds = %__nv_erff.exit132
  %373 = fmul float %44, %44, !dbg !20
  br label %__internal_fmad.exit.i135, !dbg !20

__internal_fmad.exit.i135:                        ; preds = %372, %__nv_fabsf.exit1.i151
  %374 = phi float [ f0x3F210A14, %__nv_fabsf.exit1.i151 ], [ f0x3E0375D3, %372 ], !dbg !20
  %375 = phi float [ f0x3F69B4F9, %__nv_fabsf.exit1.i151 ], [ f0xBEC093AC, %372 ], !dbg !20
  %376 = phi float [ f0x3E235519, %__nv_fabsf.exit1.i151 ], [ f0x3DE718AF, %372 ], !dbg !20
  %377 = phi float [ f0xBD24D99A, %__nv_fabsf.exit1.i151 ], [ f0xBCDC1BE7, %372 ], !dbg !20
  %378 = phi float [ f0x3C09919F, %__nv_fabsf.exit1.i151 ], [ f0x3BAAD5EA, %372 ], !dbg !20
  %379 = phi float [ f0xBAAE005B, %__nv_fabsf.exit1.i151 ], [ f0xBA574D20, %372 ], !dbg !20
  %380 = phi float [ f0x38EB4C3A, %__nv_fabsf.exit1.i151 ], [ f0x38B1E96A, %372 ], !dbg !20
  %381 = phi float [ %.01.i153, %__nv_fabsf.exit1.i151 ], [ %373, %372 ], !dbg !20
  %382 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not2.i136 = icmp eq i32 %382, 0, !dbg !20
  %383 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %380, float %381, float %379) #5, !dbg !20
  %384 = tail call float @llvm.nvvm.fma.rn.f(float %380, float %381, float %379) #5, !dbg !20
  %.02.i137 = select i1 %.not2.i136, float %384, float %383, !dbg !20
  %385 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not3.i138 = icmp eq i32 %385, 0, !dbg !20
  %386 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.02.i137, float %381, float %378) #5, !dbg !20
  %387 = tail call float @llvm.nvvm.fma.rn.f(float %.02.i137, float %381, float %378) #5, !dbg !20
  %.03.i139 = select i1 %.not3.i138, float %387, float %386, !dbg !20
  %388 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not4.i140 = icmp eq i32 %388, 0, !dbg !20
  %389 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.03.i139, float %381, float %377) #5, !dbg !20
  %390 = tail call float @llvm.nvvm.fma.rn.f(float %.03.i139, float %381, float %377) #5, !dbg !20
  %.04.i141 = select i1 %.not4.i140, float %390, float %389, !dbg !20
  %391 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not5.i142 = icmp eq i32 %391, 0, !dbg !20
  %392 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.04.i141, float %381, float %376) #5, !dbg !20
  %393 = tail call float @llvm.nvvm.fma.rn.f(float %.04.i141, float %381, float %376) #5, !dbg !20
  %.05.i143 = select i1 %.not5.i142, float %393, float %392, !dbg !20
  %394 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not6.i144 = icmp eq i32 %394, 0, !dbg !20
  %395 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.05.i143, float %381, float %375) #5, !dbg !20
  %396 = tail call float @llvm.nvvm.fma.rn.f(float %.05.i143, float %381, float %375) #5, !dbg !20
  %.06.i145 = select i1 %.not6.i144, float %396, float %395, !dbg !20
  %397 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not7.i146 = icmp eq i32 %397, 0, !dbg !20
  %398 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.06.i145, float %381, float %374) #5, !dbg !20
  %399 = tail call float @llvm.nvvm.fma.rn.f(float %.06.i145, float %381, float %374) #5, !dbg !20
  %.07.i147 = select i1 %.not7.i146, float %399, float %398, !dbg !20
  %400 = fneg float %381, !dbg !20
  %401 = select i1 %370, float %400, float %44, !dbg !20
  %402 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #5, !dbg !20
  %.not8.i148 = icmp eq i32 %402, 0, !dbg !20
  %403 = tail call float @llvm.nvvm.fma.rn.ftz.f(float %.07.i147, float %401, float %401) #5, !dbg !20
  %404 = tail call float @llvm.nvvm.fma.rn.f(float %.07.i147, float %401, float %401) #5, !dbg !20
  %.08.i149 = select i1 %.not8.i148, float %404, float %403, !dbg !20
  br i1 %370, label %405, label %__nv_erff.exit154, !dbg !20

405:                                              ; preds = %__internal_fmad.exit.i135
  %406 = tail call float @llvm.nvvm.ex2.approx.ftz.f32(float %.08.i149), !dbg !20
  %407 = fsub float 1.000000e+00, %406, !dbg !20
  %408 = bitcast float %407 to i32, !dbg !20
  %409 = bitcast float %44 to i32, !dbg !20
  %410 = and i32 %409, -2147483648, !dbg !20
  %411 = or i32 %410, %408, !dbg !20
  %412 = bitcast i32 %411 to float, !dbg !20
  br label %__nv_erff.exit154, !dbg !20

__nv_erff.exit154:                                ; preds = %__internal_fmad.exit.i135, %405
  %r.0.i150 = phi float [ %412, %405 ], [ %.08.i149, %__internal_fmad.exit.i135 ], !dbg !20
  %413 = fmul float %36, 5.000000e-01, !dbg !21
  %414 = fmul float %35, 5.000000e-01, !dbg !21
  %415 = fmul float %34, 5.000000e-01, !dbg !21
  %416 = fmul float %33, 5.000000e-01, !dbg !21
  %417 = fmul float %27, 5.000000e-01, !dbg !21
  %418 = fmul float %26, 5.000000e-01, !dbg !21
  %419 = fmul float %25, 5.000000e-01, !dbg !21
  %420 = fmul float %24, 5.000000e-01, !dbg !21
  %421 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %17, !dbg !22
  %422 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %15, !dbg !22
  %423 = fadd float %r.0.i, 1.000000e+00, !dbg !23
  %424 = fadd float %r.0.i18, 1.000000e+00, !dbg !23
  %425 = fadd float %r.0.i40, 1.000000e+00, !dbg !23
  %426 = fadd float %r.0.i62, 1.000000e+00, !dbg !23
  %427 = fadd float %r.0.i84, 1.000000e+00, !dbg !23
  %428 = fadd float %r.0.i106, 1.000000e+00, !dbg !23
  %429 = fadd float %r.0.i128, 1.000000e+00, !dbg !23
  %430 = fadd float %r.0.i150, 1.000000e+00, !dbg !23
  %431 = fmul float %420, %423, !dbg !21
  %432 = fmul float %419, %424, !dbg !21
  %433 = fmul float %418, %425, !dbg !21
  %434 = fmul float %417, %426, !dbg !21
  %435 = fmul float %416, %427, !dbg !21
  %436 = fmul float %415, %428, !dbg !21
  %437 = fmul float %414, %429, !dbg !21
  %438 = fmul float %413, %430, !dbg !21
  %439 = bitcast float %431 to i32, !dbg !24
  %440 = bitcast float %432 to i32, !dbg !24
  %441 = bitcast float %433 to i32, !dbg !24
  %442 = bitcast float %434 to i32, !dbg !24
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %439, i32 %440, i32 %441, i32 %442, ptr addrspace(1) %422, i1 %13) #5, !dbg !24
  %443 = bitcast float %435 to i32, !dbg !24
  %444 = bitcast float %436 to i32, !dbg !24
  %445 = bitcast float %437 to i32, !dbg !24
  %446 = bitcast float %438 to i32, !dbg !24
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %443, i32 %444, i32 %445, i32 %446, ptr addrspace(1) %421, i1 %14) #5, !dbg !24
  ret void, !dbg !25
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

declare i32 @__nvvm_reflect(ptr) local_unnamed_addr #2

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.nvvm.fabs.ftz.f32(float) #3

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.nvvm.fabs.f32(float) #3

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.nvvm.fma.rn.ftz.f(float, float, float) #3

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.nvvm.fma.rn.f(float, float, float) #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.ex2.approx.ftz.f32(float) #4

attributes #0 = { nounwind "nvvm.reqntid"="128" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "no-infs-fp-math"="false" "no-nans-fp-math"="false" "stack-protector-buffer-size"="8" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #3 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { mustprogress nocallback nofree nosync nounwind willreturn memory(none) }
attributes #5 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}
!llvm.ident = !{!4}
!nvvmir.version = !{!5}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "_triton.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_026_gelu")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 1}
!4 = !{!"clang version 3.8.0 (tags/RELEASE_380/final)"}
!5 = !{i32 2, i32 0}
!6 = distinct !DISubprogram(name: "gelu_kernel", linkageName: "gelu_kernel", scope: !1, file: !1, line: 15, type: !7, scopeLine: 15, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!7 = !DISubroutineType(cc: DW_CC_normal, types: !8)
!8 = !{null, !9, !9, !11, !12, !12}
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !10, size: 64, dwarfAddressSpace: 1)
!10 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!11 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!12 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !13, size: 64, dwarfAddressSpace: 1)
!13 = !DIBasicType(name: "unknown_type", encoding: DW_ATE_signed)
!14 = !DILocation(line: 16, column: 15, scope: !6)
!15 = !DILocation(line: 16, column: 42, scope: !6)
!16 = !DILocation(line: 17, column: 12, scope: !6)
!17 = !DILocation(line: 18, column: 17, scope: !6)
!18 = !DILocation(line: 18, column: 9, scope: !6)
!19 = !DILocation(line: 19, column: 55, scope: !6)
!20 = !DILocation(line: 19, column: 48, scope: !6)
!21 = !DILocation(line: 19, column: 31, scope: !6)
!22 = !DILocation(line: 19, column: 14, scope: !6)
!23 = !DILocation(line: 19, column: 42, scope: !6)
!24 = !DILocation(line: 19, column: 5, scope: !6)
!25 = !DILocation(line: 15, column: 1, scope: !6)
