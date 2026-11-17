; triton 3.9.0 on an RTX 4090: the LLVM IR of its cache and nvdisasm of its cubin, 2026-11-15
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"

@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 16
@.str = private unnamed_addr constant [11 x i8] c"__CUDA_FTZ\00", align 1
@.str.2 = private unnamed_addr constant [17 x i8] c"__CUDA_PREC_SQRT\00", align 1

; Function Attrs: nounwind
define ptx_kernel void @layer_norm_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, ptr addrspace(1) nofree readnone captures(none) %3, ptr addrspace(1) nofree readnone captures(none) %4) local_unnamed_addr #0 !dbg !6 {
  %6 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !14
  %7 = mul i32 %2, %6, !dbg !14
  %8 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !15
  %9 = shl nuw nsw i32 %8, 2, !dbg !15
  %10 = and i32 %9, 1020, !dbg !15
  %11 = or disjoint i32 %10, 1024, !dbg !15
  %12 = or disjoint i32 %10, 2048, !dbg !15
  %13 = or i32 %9, 3072, !dbg !15
  %14 = insertelement <4 x i32> poison, i32 %9, i64 0, !dbg !15
  %15 = insertelement <4 x i32> %14, i32 %10, i64 1, !dbg !15
  %16 = shufflevector <4 x i32> %15, <4 x i32> poison, <4 x i32> <i32 0, i32 1, i32 1, i32 1>, !dbg !15
  %17 = or <4 x i32> %16, <i32 7168, i32 6144, i32 5120, i32 4096>, !dbg !15
  %18 = shufflevector <4 x i32> %15, <4 x i32> poison, <8 x i32> <i32 0, i32 1, i32 1, i32 1, i32 0, i32 1, i32 1, i32 1>, !dbg !15
  %19 = or <8 x i32> %18, <i32 15360, i32 14336, i32 13312, i32 12288, i32 11264, i32 10240, i32 9216, i32 8192>, !dbg !15
  %20 = sext i32 %7 to i64, !dbg !16
  %21 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %20, !dbg !16
  %22 = icmp sgt i32 %2, 0, !dbg !17
  br i1 %22, label %.lr.ph, label %._crit_edge, !dbg !17

.lr.ph:                                           ; preds = %5
  %23 = zext nneg i32 %10 to i64
  %24 = zext nneg i32 %11 to i64
  %25 = zext nneg i32 %12 to i64
  %26 = zext nneg i32 %13 to i64
  %27 = extractelement <4 x i32> %17, i64 3
  %28 = zext nneg i32 %27 to i64
  %29 = extractelement <4 x i32> %17, i64 2
  %30 = zext nneg i32 %29 to i64
  %31 = extractelement <4 x i32> %17, i64 1
  %32 = zext nneg i32 %31 to i64
  %33 = extractelement <4 x i32> %17, i64 0
  %34 = zext nneg i32 %33 to i64
  %35 = extractelement <8 x i32> %19, i64 7
  %36 = zext nneg i32 %35 to i64
  %37 = extractelement <8 x i32> %19, i64 6
  %38 = zext nneg i32 %37 to i64
  %39 = extractelement <8 x i32> %19, i64 5
  %40 = zext nneg i32 %39 to i64
  %41 = extractelement <8 x i32> %19, i64 4
  %42 = zext nneg i32 %41 to i64
  %43 = extractelement <8 x i32> %19, i64 3
  %44 = zext nneg i32 %43 to i64
  %45 = extractelement <8 x i32> %19, i64 2
  %46 = zext nneg i32 %45 to i64
  %47 = extractelement <8 x i32> %19, i64 1
  %48 = zext nneg i32 %47 to i64
  %49 = extractelement <8 x i32> %19, i64 0
  %50 = zext nneg i32 %49 to i64
  %51 = insertelement <16 x i32> poison, i32 %13, i64 12, !dbg !18
  %52 = insertelement <16 x i32> %51, i32 %12, i64 13, !dbg !18
  %53 = insertelement <16 x i32> %52, i32 %11, i64 14, !dbg !18
  %54 = insertelement <16 x i32> %53, i32 %10, i64 15, !dbg !18
  %55 = shufflevector <8 x i32> %19, <8 x i32> poison, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !18
  %56 = shufflevector <16 x i32> %55, <16 x i32> %54, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 poison, i32 poison, i32 poison, i32 poison, i32 28, i32 29, i32 30, i32 31>, !dbg !18
  %57 = shufflevector <4 x i32> %17, <4 x i32> poison, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !18
  %58 = shufflevector <16 x i32> %56, <16 x i32> %57, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 16, i32 17, i32 18, i32 19, i32 12, i32 13, i32 14, i32 15>, !dbg !18
  %59 = insertelement <16 x i32> poison, i32 %2, i64 0, !dbg !18
  %60 = shufflevector <16 x i32> %59, <16 x i32> poison, <16 x i32> zeroinitializer, !dbg !18
  br label %61, !dbg !17

61:                                               ; preds = %.lr.ph, %61
  %62 = phi i32 [ 0, %.lr.ph ], [ %248, %61 ]
  %63 = phi <64 x float> [ zeroinitializer, %.lr.ph ], [ %247, %61 ]
  %64 = insertelement <16 x i32> poison, i32 %62, i64 0, !dbg !18
  %65 = shufflevector <16 x i32> %64, <16 x i32> poison, <16 x i32> zeroinitializer, !dbg !18
  %66 = or disjoint <16 x i32> %65, %58, !dbg !18
  %67 = icmp slt <16 x i32> %66, %60, !dbg !18
  %68 = sext i32 %62 to i64, !dbg !16
  %69 = getelementptr [4 x i8], ptr addrspace(1) %21, i64 %68, !dbg !16
  %70 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %23, !dbg !16
  %71 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %24, !dbg !16
  %72 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %25, !dbg !16
  %73 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %26, !dbg !16
  %74 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %28, !dbg !16
  %75 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %30, !dbg !16
  %76 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %32, !dbg !16
  %77 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %34, !dbg !16
  %78 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %36, !dbg !16
  %79 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %38, !dbg !16
  %80 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %40, !dbg !16
  %81 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %42, !dbg !16
  %82 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %44, !dbg !16
  %83 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %46, !dbg !16
  %84 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %48, !dbg !16
  %85 = getelementptr [4 x i8], ptr addrspace(1) %69, i64 %50, !dbg !16
  %86 = extractelement <16 x i1> %67, i64 15, !dbg !19
  %87 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %70, i1 %86) #7, !dbg !19
  %88 = extractvalue { i32, i32, i32, i32 } %87, 0, !dbg !19
  %89 = extractvalue { i32, i32, i32, i32 } %87, 1, !dbg !19
  %90 = extractvalue { i32, i32, i32, i32 } %87, 2, !dbg !19
  %91 = extractvalue { i32, i32, i32, i32 } %87, 3, !dbg !19
  %92 = extractelement <16 x i1> %67, i64 14, !dbg !19
  %93 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %71, i1 %92) #7, !dbg !19
  %94 = extractvalue { i32, i32, i32, i32 } %93, 0, !dbg !19
  %95 = extractvalue { i32, i32, i32, i32 } %93, 1, !dbg !19
  %96 = extractvalue { i32, i32, i32, i32 } %93, 2, !dbg !19
  %97 = extractvalue { i32, i32, i32, i32 } %93, 3, !dbg !19
  %98 = extractelement <16 x i1> %67, i64 13, !dbg !19
  %99 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %72, i1 %98) #7, !dbg !19
  %100 = extractvalue { i32, i32, i32, i32 } %99, 0, !dbg !19
  %101 = extractvalue { i32, i32, i32, i32 } %99, 1, !dbg !19
  %102 = extractvalue { i32, i32, i32, i32 } %99, 2, !dbg !19
  %103 = extractvalue { i32, i32, i32, i32 } %99, 3, !dbg !19
  %104 = extractelement <16 x i1> %67, i64 12, !dbg !19
  %105 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %73, i1 %104) #7, !dbg !19
  %106 = extractvalue { i32, i32, i32, i32 } %105, 0, !dbg !19
  %107 = extractvalue { i32, i32, i32, i32 } %105, 1, !dbg !19
  %108 = extractvalue { i32, i32, i32, i32 } %105, 2, !dbg !19
  %109 = extractvalue { i32, i32, i32, i32 } %105, 3, !dbg !19
  %110 = extractelement <16 x i1> %67, i64 11, !dbg !19
  %111 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %74, i1 %110) #7, !dbg !19
  %112 = extractvalue { i32, i32, i32, i32 } %111, 0, !dbg !19
  %113 = extractvalue { i32, i32, i32, i32 } %111, 1, !dbg !19
  %114 = extractvalue { i32, i32, i32, i32 } %111, 2, !dbg !19
  %115 = extractvalue { i32, i32, i32, i32 } %111, 3, !dbg !19
  %116 = extractelement <16 x i1> %67, i64 10, !dbg !19
  %117 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %75, i1 %116) #7, !dbg !19
  %118 = extractvalue { i32, i32, i32, i32 } %117, 0, !dbg !19
  %119 = extractvalue { i32, i32, i32, i32 } %117, 1, !dbg !19
  %120 = extractvalue { i32, i32, i32, i32 } %117, 2, !dbg !19
  %121 = extractvalue { i32, i32, i32, i32 } %117, 3, !dbg !19
  %122 = extractelement <16 x i1> %67, i64 9, !dbg !19
  %123 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %76, i1 %122) #7, !dbg !19
  %124 = extractvalue { i32, i32, i32, i32 } %123, 0, !dbg !19
  %125 = extractvalue { i32, i32, i32, i32 } %123, 1, !dbg !19
  %126 = extractvalue { i32, i32, i32, i32 } %123, 2, !dbg !19
  %127 = extractvalue { i32, i32, i32, i32 } %123, 3, !dbg !19
  %128 = extractelement <16 x i1> %67, i64 8, !dbg !19
  %129 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %77, i1 %128) #7, !dbg !19
  %130 = extractvalue { i32, i32, i32, i32 } %129, 0, !dbg !19
  %131 = extractvalue { i32, i32, i32, i32 } %129, 1, !dbg !19
  %132 = extractvalue { i32, i32, i32, i32 } %129, 2, !dbg !19
  %133 = extractvalue { i32, i32, i32, i32 } %129, 3, !dbg !19
  %134 = extractelement <16 x i1> %67, i64 7, !dbg !19
  %135 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %78, i1 %134) #7, !dbg !19
  %136 = extractvalue { i32, i32, i32, i32 } %135, 0, !dbg !19
  %137 = extractvalue { i32, i32, i32, i32 } %135, 1, !dbg !19
  %138 = extractvalue { i32, i32, i32, i32 } %135, 2, !dbg !19
  %139 = extractvalue { i32, i32, i32, i32 } %135, 3, !dbg !19
  %140 = extractelement <16 x i1> %67, i64 6, !dbg !19
  %141 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %79, i1 %140) #7, !dbg !19
  %142 = extractvalue { i32, i32, i32, i32 } %141, 0, !dbg !19
  %143 = extractvalue { i32, i32, i32, i32 } %141, 1, !dbg !19
  %144 = extractvalue { i32, i32, i32, i32 } %141, 2, !dbg !19
  %145 = extractvalue { i32, i32, i32, i32 } %141, 3, !dbg !19
  %146 = extractelement <16 x i1> %67, i64 5, !dbg !19
  %147 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %80, i1 %146) #7, !dbg !19
  %148 = extractvalue { i32, i32, i32, i32 } %147, 0, !dbg !19
  %149 = extractvalue { i32, i32, i32, i32 } %147, 1, !dbg !19
  %150 = extractvalue { i32, i32, i32, i32 } %147, 2, !dbg !19
  %151 = extractvalue { i32, i32, i32, i32 } %147, 3, !dbg !19
  %152 = extractelement <16 x i1> %67, i64 4, !dbg !19
  %153 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %81, i1 %152) #7, !dbg !19
  %154 = extractvalue { i32, i32, i32, i32 } %153, 0, !dbg !19
  %155 = extractvalue { i32, i32, i32, i32 } %153, 1, !dbg !19
  %156 = extractvalue { i32, i32, i32, i32 } %153, 2, !dbg !19
  %157 = extractvalue { i32, i32, i32, i32 } %153, 3, !dbg !19
  %158 = extractelement <16 x i1> %67, i64 3, !dbg !19
  %159 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %82, i1 %158) #7, !dbg !19
  %160 = extractvalue { i32, i32, i32, i32 } %159, 0, !dbg !19
  %161 = extractvalue { i32, i32, i32, i32 } %159, 1, !dbg !19
  %162 = extractvalue { i32, i32, i32, i32 } %159, 2, !dbg !19
  %163 = extractvalue { i32, i32, i32, i32 } %159, 3, !dbg !19
  %164 = extractelement <16 x i1> %67, i64 2, !dbg !19
  %165 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %83, i1 %164) #7, !dbg !19
  %166 = extractvalue { i32, i32, i32, i32 } %165, 0, !dbg !19
  %167 = extractvalue { i32, i32, i32, i32 } %165, 1, !dbg !19
  %168 = extractvalue { i32, i32, i32, i32 } %165, 2, !dbg !19
  %169 = extractvalue { i32, i32, i32, i32 } %165, 3, !dbg !19
  %170 = extractelement <16 x i1> %67, i64 1, !dbg !19
  %171 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %84, i1 %170) #7, !dbg !19
  %172 = extractvalue { i32, i32, i32, i32 } %171, 0, !dbg !19
  %173 = extractvalue { i32, i32, i32, i32 } %171, 1, !dbg !19
  %174 = extractvalue { i32, i32, i32, i32 } %171, 2, !dbg !19
  %175 = extractvalue { i32, i32, i32, i32 } %171, 3, !dbg !19
  %176 = extractelement <16 x i1> %67, i64 0, !dbg !19
  %177 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %85, i1 %176) #7, !dbg !19
  %178 = extractvalue { i32, i32, i32, i32 } %177, 0, !dbg !19
  %179 = extractvalue { i32, i32, i32, i32 } %177, 1, !dbg !19
  %180 = extractvalue { i32, i32, i32, i32 } %177, 2, !dbg !19
  %181 = extractvalue { i32, i32, i32, i32 } %177, 3, !dbg !19
  %182 = insertelement <64 x i32> poison, i32 %88, i64 0, !dbg !19
  %183 = insertelement <64 x i32> %182, i32 %89, i64 1, !dbg !19
  %184 = insertelement <64 x i32> %183, i32 %90, i64 2, !dbg !19
  %185 = insertelement <64 x i32> %184, i32 %91, i64 3, !dbg !19
  %186 = insertelement <64 x i32> %185, i32 %94, i64 4, !dbg !19
  %187 = insertelement <64 x i32> %186, i32 %95, i64 5, !dbg !19
  %188 = insertelement <64 x i32> %187, i32 %96, i64 6, !dbg !19
  %189 = insertelement <64 x i32> %188, i32 %97, i64 7, !dbg !19
  %190 = insertelement <64 x i32> %189, i32 %100, i64 8, !dbg !19
  %191 = insertelement <64 x i32> %190, i32 %101, i64 9, !dbg !19
  %192 = insertelement <64 x i32> %191, i32 %102, i64 10, !dbg !19
  %193 = insertelement <64 x i32> %192, i32 %103, i64 11, !dbg !19
  %194 = insertelement <64 x i32> %193, i32 %106, i64 12, !dbg !19
  %195 = insertelement <64 x i32> %194, i32 %107, i64 13, !dbg !19
  %196 = insertelement <64 x i32> %195, i32 %108, i64 14, !dbg !19
  %197 = insertelement <64 x i32> %196, i32 %109, i64 15, !dbg !19
  %198 = insertelement <64 x i32> %197, i32 %112, i64 16, !dbg !19
  %199 = insertelement <64 x i32> %198, i32 %113, i64 17, !dbg !19
  %200 = insertelement <64 x i32> %199, i32 %114, i64 18, !dbg !19
  %201 = insertelement <64 x i32> %200, i32 %115, i64 19, !dbg !19
  %202 = insertelement <64 x i32> %201, i32 %118, i64 20, !dbg !19
  %203 = insertelement <64 x i32> %202, i32 %119, i64 21, !dbg !19
  %204 = insertelement <64 x i32> %203, i32 %120, i64 22, !dbg !19
  %205 = insertelement <64 x i32> %204, i32 %121, i64 23, !dbg !19
  %206 = insertelement <64 x i32> %205, i32 %124, i64 24, !dbg !19
  %207 = insertelement <64 x i32> %206, i32 %125, i64 25, !dbg !19
  %208 = insertelement <64 x i32> %207, i32 %126, i64 26, !dbg !19
  %209 = insertelement <64 x i32> %208, i32 %127, i64 27, !dbg !19
  %210 = insertelement <64 x i32> %209, i32 %130, i64 28, !dbg !19
  %211 = insertelement <64 x i32> %210, i32 %131, i64 29, !dbg !19
  %212 = insertelement <64 x i32> %211, i32 %132, i64 30, !dbg !19
  %213 = insertelement <64 x i32> %212, i32 %133, i64 31, !dbg !19
  %214 = insertelement <64 x i32> %213, i32 %136, i64 32, !dbg !19
  %215 = insertelement <64 x i32> %214, i32 %137, i64 33, !dbg !19
  %216 = insertelement <64 x i32> %215, i32 %138, i64 34, !dbg !19
  %217 = insertelement <64 x i32> %216, i32 %139, i64 35, !dbg !19
  %218 = insertelement <64 x i32> %217, i32 %142, i64 36, !dbg !19
  %219 = insertelement <64 x i32> %218, i32 %143, i64 37, !dbg !19
  %220 = insertelement <64 x i32> %219, i32 %144, i64 38, !dbg !19
  %221 = insertelement <64 x i32> %220, i32 %145, i64 39, !dbg !19
  %222 = insertelement <64 x i32> %221, i32 %148, i64 40, !dbg !19
  %223 = insertelement <64 x i32> %222, i32 %149, i64 41, !dbg !19
  %224 = insertelement <64 x i32> %223, i32 %150, i64 42, !dbg !19
  %225 = insertelement <64 x i32> %224, i32 %151, i64 43, !dbg !19
  %226 = insertelement <64 x i32> %225, i32 %154, i64 44, !dbg !19
  %227 = insertelement <64 x i32> %226, i32 %155, i64 45, !dbg !19
  %228 = insertelement <64 x i32> %227, i32 %156, i64 46, !dbg !19
  %229 = insertelement <64 x i32> %228, i32 %157, i64 47, !dbg !19
  %230 = insertelement <64 x i32> %229, i32 %160, i64 48, !dbg !19
  %231 = insertelement <64 x i32> %230, i32 %161, i64 49, !dbg !19
  %232 = insertelement <64 x i32> %231, i32 %162, i64 50, !dbg !19
  %233 = insertelement <64 x i32> %232, i32 %163, i64 51, !dbg !19
  %234 = insertelement <64 x i32> %233, i32 %166, i64 52, !dbg !19
  %235 = insertelement <64 x i32> %234, i32 %167, i64 53, !dbg !19
  %236 = insertelement <64 x i32> %235, i32 %168, i64 54, !dbg !19
  %237 = insertelement <64 x i32> %236, i32 %169, i64 55, !dbg !19
  %238 = insertelement <64 x i32> %237, i32 %172, i64 56, !dbg !19
  %239 = insertelement <64 x i32> %238, i32 %173, i64 57, !dbg !19
  %240 = insertelement <64 x i32> %239, i32 %174, i64 58, !dbg !19
  %241 = insertelement <64 x i32> %240, i32 %175, i64 59, !dbg !19
  %242 = insertelement <64 x i32> %241, i32 %178, i64 60, !dbg !19
  %243 = insertelement <64 x i32> %242, i32 %179, i64 61, !dbg !19
  %244 = insertelement <64 x i32> %243, i32 %180, i64 62, !dbg !19
  %245 = insertelement <64 x i32> %244, i32 %181, i64 63, !dbg !19
  %246 = bitcast <64 x i32> %245 to <64 x float>, !dbg !19
  %247 = fadd <64 x float> %63, %246, !dbg !20
  %248 = add i32 %62, 16384, !dbg !17
  %249 = icmp slt i32 %248, %2, !dbg !17
  br i1 %249, label %61, label %._crit_edge.loopexit, !dbg !17

._crit_edge.loopexit:                             ; preds = %61
  %shift = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 3, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop = fadd <64 x float> %247, %shift, !dbg !21
  %shift149 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 19, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop150 = fadd <64 x float> %247, %shift149, !dbg !21
  %shift155 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 23, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop156 = fadd <64 x float> %247, %shift155, !dbg !21
  %shift161 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 27, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop162 = fadd <64 x float> %247, %shift161, !dbg !21
  %shift167 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 31, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop168 = fadd <64 x float> %247, %shift167, !dbg !21
  %shift170 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 33, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop171 = fadd <64 x float> %247, %shift170, !dbg !21
  %shift173 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 35, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop174 = fadd <64 x float> %247, %shift173, !dbg !21
  %shift176 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 37, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop177 = fadd <64 x float> %247, %shift176, !dbg !21
  %shift179 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 39, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop180 = fadd <64 x float> %247, %shift179, !dbg !21
  %shift182 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 41, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop183 = fadd <64 x float> %247, %shift182, !dbg !21
  %shift185 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 43, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop186 = fadd <64 x float> %247, %shift185, !dbg !21
  %shift188 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 45, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop189 = fadd <64 x float> %247, %shift188, !dbg !21
  %shift191 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 47, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop192 = fadd <64 x float> %247, %shift191, !dbg !21
  %shift194 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 49, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop195 = fadd <64 x float> %247, %shift194, !dbg !21
  %shift197 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 51, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop198 = fadd <64 x float> %247, %shift197, !dbg !21
  %shift200 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 53, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop201 = fadd <64 x float> %247, %shift200, !dbg !21
  %shift203 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 55, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop204 = fadd <64 x float> %247, %shift203, !dbg !21
  %shift206 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 57, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop207 = fadd <64 x float> %247, %shift206, !dbg !21
  %shift209 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 59, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop210 = fadd <64 x float> %247, %shift209, !dbg !21
  %shift212 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 61, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop213 = fadd <64 x float> %247, %shift212, !dbg !21
  %shift215 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 63, i32 poison>, !dbg !21
  %foldExtExtBinop216 = fadd <64 x float> %247, %shift215, !dbg !21
  %shift218 = shufflevector <64 x float> %foldExtExtBinop174, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 34, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop219 = fadd <64 x float> %foldExtExtBinop171, %shift218, !dbg !21
  %shift221 = shufflevector <64 x float> %foldExtExtBinop180, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 38, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop222 = fadd <64 x float> %foldExtExtBinop177, %shift221, !dbg !21
  %shift224 = shufflevector <64 x float> %foldExtExtBinop186, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 42, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop225 = fadd <64 x float> %foldExtExtBinop183, %shift224, !dbg !21
  %shift227 = shufflevector <64 x float> %foldExtExtBinop192, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 46, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop228 = fadd <64 x float> %foldExtExtBinop189, %shift227, !dbg !21
  %shift230 = shufflevector <64 x float> %foldExtExtBinop198, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 50, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop231 = fadd <64 x float> %foldExtExtBinop195, %shift230, !dbg !21
  %shift233 = shufflevector <64 x float> %foldExtExtBinop204, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 54, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop234 = fadd <64 x float> %foldExtExtBinop201, %shift233, !dbg !21
  %shift236 = shufflevector <64 x float> %foldExtExtBinop210, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 58, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop237 = fadd <64 x float> %foldExtExtBinop207, %shift236, !dbg !21
  %shift239 = shufflevector <64 x float> %foldExtExtBinop216, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 62, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop240 = fadd <64 x float> %foldExtExtBinop213, %shift239, !dbg !21
  %250 = shufflevector <64 x float> %63, <64 x float> %247, <4 x i32> <i32 4, i32 8, i32 80, i32 poison>, !dbg !21
  %251 = shufflevector <64 x float> %246, <64 x float> %247, <4 x i32> <i32 4, i32 8, i32 81, i32 poison>, !dbg !21
  %252 = fadd <4 x float> %250, %251, !dbg !21
  %253 = shufflevector <64 x float> %foldExtExtBinop219, <64 x float> poison, <4 x i32> <i32 32, i32 poison, i32 poison, i32 poison>, !dbg !21
  %254 = shufflevector <4 x float> %252, <4 x float> %253, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %255 = shufflevector <64 x float> %247, <64 x float> poison, <4 x i32> <i32 poison, i32 9, i32 poison, i32 poison>, !dbg !21
  %256 = insertelement <4 x float> %255, float -0.000000e+00, i64 0, !dbg !21
  %257 = shufflevector <64 x float> %foldExtExtBinop150, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 18, i32 poison>, !dbg !21
  %258 = shufflevector <4 x float> %256, <4 x float> %257, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !21
  %259 = shufflevector <64 x float> %foldExtExtBinop222, <64 x float> poison, <4 x i32> <i32 36, i32 poison, i32 poison, i32 poison>, !dbg !21
  %260 = shufflevector <4 x float> %258, <4 x float> %259, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %261 = fadd <4 x float> %254, %260, !dbg !21
  %262 = shufflevector <64 x float> %63, <64 x float> %247, <4 x i32> <i32 5, i32 10, i32 84, i32 poison>, !dbg !21
  %263 = shufflevector <64 x float> %246, <64 x float> %247, <4 x i32> <i32 5, i32 10, i32 85, i32 poison>, !dbg !21
  %264 = fadd <4 x float> %262, %263, !dbg !21
  %265 = shufflevector <64 x float> %foldExtExtBinop225, <64 x float> poison, <4 x i32> <i32 40, i32 poison, i32 poison, i32 poison>, !dbg !21
  %266 = shufflevector <4 x float> %264, <4 x float> %265, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %267 = shufflevector <64 x float> %247, <64 x float> poison, <4 x i32> <i32 poison, i32 11, i32 poison, i32 poison>, !dbg !21
  %268 = insertelement <4 x float> %267, float -0.000000e+00, i64 0, !dbg !21
  %269 = shufflevector <64 x float> %foldExtExtBinop156, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 22, i32 poison>, !dbg !21
  %270 = shufflevector <4 x float> %268, <4 x float> %269, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !21
  %271 = shufflevector <64 x float> %foldExtExtBinop228, <64 x float> poison, <4 x i32> <i32 44, i32 poison, i32 poison, i32 poison>, !dbg !21
  %272 = shufflevector <4 x float> %270, <4 x float> %271, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %273 = fadd <4 x float> %266, %272, !dbg !21
  %274 = shufflevector <64 x float> %63, <64 x float> %247, <4 x i32> <i32 6, i32 12, i32 88, i32 poison>, !dbg !21
  %275 = shufflevector <64 x float> %246, <64 x float> %247, <4 x i32> <i32 6, i32 12, i32 89, i32 poison>, !dbg !21
  %276 = fadd <4 x float> %274, %275, !dbg !21
  %277 = shufflevector <64 x float> %foldExtExtBinop231, <64 x float> poison, <4 x i32> <i32 48, i32 poison, i32 poison, i32 poison>, !dbg !21
  %278 = shufflevector <4 x float> %276, <4 x float> %277, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %279 = shufflevector <64 x float> %247, <64 x float> poison, <4 x i32> <i32 poison, i32 13, i32 poison, i32 poison>, !dbg !21
  %280 = insertelement <4 x float> %279, float -0.000000e+00, i64 0, !dbg !21
  %281 = shufflevector <64 x float> %foldExtExtBinop162, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 26, i32 poison>, !dbg !21
  %282 = shufflevector <4 x float> %280, <4 x float> %281, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !21
  %283 = shufflevector <64 x float> %foldExtExtBinop234, <64 x float> poison, <4 x i32> <i32 52, i32 poison, i32 poison, i32 poison>, !dbg !21
  %284 = shufflevector <4 x float> %282, <4 x float> %283, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %285 = fadd <4 x float> %278, %284, !dbg !21
  %286 = shufflevector <64 x float> %63, <64 x float> %247, <4 x i32> <i32 7, i32 14, i32 92, i32 poison>, !dbg !21
  %287 = shufflevector <64 x float> %246, <64 x float> %247, <4 x i32> <i32 7, i32 14, i32 93, i32 poison>, !dbg !21
  %288 = fadd <4 x float> %286, %287, !dbg !21
  %289 = shufflevector <64 x float> %foldExtExtBinop237, <64 x float> poison, <4 x i32> <i32 56, i32 poison, i32 poison, i32 poison>, !dbg !21
  %290 = shufflevector <4 x float> %288, <4 x float> %289, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %291 = shufflevector <64 x float> %247, <64 x float> poison, <4 x i32> <i32 poison, i32 15, i32 poison, i32 poison>, !dbg !21
  %292 = insertelement <4 x float> %291, float -0.000000e+00, i64 0, !dbg !21
  %293 = shufflevector <64 x float> %foldExtExtBinop168, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 30, i32 poison>, !dbg !21
  %294 = shufflevector <4 x float> %292, <4 x float> %293, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !21
  %295 = shufflevector <64 x float> %foldExtExtBinop240, <64 x float> poison, <4 x i32> <i32 60, i32 poison, i32 poison, i32 poison>, !dbg !21
  %296 = shufflevector <4 x float> %294, <4 x float> %295, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !21
  %297 = fadd <4 x float> %290, %296, !dbg !21
  %298 = fadd <4 x float> %261, %273, !dbg !21
  %299 = fadd <4 x float> %285, %297, !dbg !21
  %300 = fadd <4 x float> %298, %299, !dbg !21
  %shift242 = shufflevector <64 x float> %247, <64 x float> poison, <64 x i32> <i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop243 = fadd <64 x float> %247, %shift242, !dbg !21
  %shift245 = shufflevector <64 x float> %foldExtExtBinop, <64 x float> poison, <64 x i32> <i32 2, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !21
  %foldExtExtBinop246 = fadd <64 x float> %foldExtExtBinop243, %shift245, !dbg !21
  %op.rdx144 = extractelement <64 x float> %foldExtExtBinop246, i64 0, !dbg !21
  %301 = tail call float @llvm.vector.reduce.fadd.v4f32(float %op.rdx144, <4 x float> %300), !dbg !21
  br label %._crit_edge, !dbg !21

._crit_edge:                                      ; preds = %._crit_edge.loopexit, %5
  %302 = phi float [ 0.000000e+00, %5 ], [ %301, %._crit_edge.loopexit ], !dbg !21
  %303 = bitcast float %302 to i32, !dbg !24
  %304 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %303, i32 16, i32 31), !dbg !24
  %305 = bitcast i32 %304 to float, !dbg !24
  %306 = fadd float %302, %305, !dbg !21
  %307 = bitcast float %306 to i32, !dbg !24
  %308 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %307, i32 8, i32 31), !dbg !24
  %309 = bitcast i32 %308 to float, !dbg !24
  %310 = fadd float %306, %309, !dbg !21
  %311 = bitcast float %310 to i32, !dbg !24
  %312 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %311, i32 4, i32 31), !dbg !24
  %313 = bitcast i32 %312 to float, !dbg !24
  %314 = fadd float %310, %313, !dbg !21
  %315 = bitcast float %314 to i32, !dbg !24
  %316 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %315, i32 2, i32 31), !dbg !24
  %317 = bitcast i32 %316 to float, !dbg !24
  %318 = fadd float %314, %317, !dbg !21
  %319 = bitcast float %318 to i32, !dbg !24
  %320 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %319, i32 1, i32 31), !dbg !24
  %321 = bitcast i32 %320 to float, !dbg !24
  %322 = fadd float %318, %321, !dbg !21
  %323 = lshr i32 %8, 3, !dbg !24
  %324 = and i32 %323, 28, !dbg !24
  %325 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %324, !dbg !24
  store float %322, ptr addrspace(3) %325, align 4, !dbg !24
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !24
  %326 = and i32 %9, 28, !dbg !24
  %327 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %326, !dbg !24
  %328 = load i32, ptr addrspace(3) %327, align 4, !dbg !24
  %329 = bitcast i32 %328 to float, !dbg !24
  %330 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %328, i32 4, i32 31), !dbg !24
  %331 = bitcast i32 %330 to float, !dbg !24
  %332 = fadd float %329, %331, !dbg !21
  %333 = bitcast float %332 to i32, !dbg !24
  %334 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %333, i32 2, i32 31), !dbg !24
  %335 = bitcast i32 %334 to float, !dbg !24
  %336 = fadd float %332, %335, !dbg !21
  %337 = bitcast float %336 to i32, !dbg !24
  %338 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %337, i32 1, i32 31), !dbg !24
  %339 = bitcast i32 %338 to float, !dbg !24
  %340 = fadd float %336, %339, !dbg !21
  %341 = sitofp i32 %2 to float, !dbg !27
  %342 = tail call float @llvm.nvvm.div.full(float %340, float %341), !dbg !27
  br i1 %22, label %.lr.ph6, label %._crit_edge7, !dbg !28

.lr.ph6:                                          ; preds = %._crit_edge
  %343 = zext nneg i32 %10 to i64
  %344 = zext nneg i32 %11 to i64
  %345 = zext nneg i32 %12 to i64
  %346 = zext nneg i32 %13 to i64
  %347 = extractelement <4 x i32> %17, i64 3
  %348 = zext nneg i32 %347 to i64
  %349 = extractelement <4 x i32> %17, i64 2
  %350 = zext nneg i32 %349 to i64
  %351 = extractelement <4 x i32> %17, i64 1
  %352 = zext nneg i32 %351 to i64
  %353 = extractelement <4 x i32> %17, i64 0
  %354 = zext nneg i32 %353 to i64
  %355 = extractelement <8 x i32> %19, i64 7
  %356 = zext nneg i32 %355 to i64
  %357 = extractelement <8 x i32> %19, i64 6
  %358 = zext nneg i32 %357 to i64
  %359 = extractelement <8 x i32> %19, i64 5
  %360 = zext nneg i32 %359 to i64
  %361 = extractelement <8 x i32> %19, i64 4
  %362 = zext nneg i32 %361 to i64
  %363 = extractelement <8 x i32> %19, i64 3
  %364 = zext nneg i32 %363 to i64
  %365 = extractelement <8 x i32> %19, i64 2
  %366 = zext nneg i32 %365 to i64
  %367 = extractelement <8 x i32> %19, i64 1
  %368 = zext nneg i32 %367 to i64
  %369 = extractelement <8 x i32> %19, i64 0
  %370 = zext nneg i32 %369 to i64
  %371 = insertelement <16 x i32> poison, i32 %10, i64 0, !dbg !29
  %372 = insertelement <16 x i32> %371, i32 %11, i64 1, !dbg !29
  %373 = insertelement <16 x i32> %372, i32 %12, i64 2, !dbg !29
  %374 = insertelement <16 x i32> %373, i32 %13, i64 3, !dbg !29
  %375 = shufflevector <8 x i32> %19, <8 x i32> poison, <16 x i32> <i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !29
  %376 = shufflevector <16 x i32> %374, <16 x i32> %375, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison, i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22, i32 23>, !dbg !29
  %377 = shufflevector <4 x i32> %17, <4 x i32> poison, <16 x i32> <i32 3, i32 2, i32 1, i32 0, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !29
  %378 = shufflevector <16 x i32> %376, <16 x i32> %377, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 16, i32 17, i32 18, i32 19, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>, !dbg !29
  %379 = insertelement <16 x i32> poison, i32 %2, i64 0, !dbg !29
  %380 = shufflevector <16 x i32> %379, <16 x i32> poison, <16 x i32> zeroinitializer, !dbg !29
  %381 = insertelement <64 x float> poison, float %342, i64 0, !dbg !30
  %382 = shufflevector <64 x float> %381, <64 x float> poison, <64 x i32> zeroinitializer, !dbg !30
  br label %383, !dbg !28

383:                                              ; preds = %.lr.ph6, %383
  %384 = phi i32 [ 0, %.lr.ph6 ], [ %574, %383 ]
  %385 = phi <64 x float> [ zeroinitializer, %.lr.ph6 ], [ %573, %383 ]
  %386 = sext i32 %384 to i64, !dbg !31
  %387 = getelementptr [4 x i8], ptr addrspace(1) %21, i64 %386, !dbg !31
  %388 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %343, !dbg !31
  %389 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %344, !dbg !31
  %390 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %345, !dbg !31
  %391 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %346, !dbg !31
  %392 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %348, !dbg !31
  %393 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %350, !dbg !31
  %394 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %352, !dbg !31
  %395 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %354, !dbg !31
  %396 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %356, !dbg !31
  %397 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %358, !dbg !31
  %398 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %360, !dbg !31
  %399 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %362, !dbg !31
  %400 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %364, !dbg !31
  %401 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %366, !dbg !31
  %402 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %368, !dbg !31
  %403 = getelementptr [4 x i8], ptr addrspace(1) %387, i64 %370, !dbg !31
  %404 = insertelement <16 x i32> poison, i32 %384, i64 0, !dbg !29
  %405 = shufflevector <16 x i32> %404, <16 x i32> poison, <16 x i32> zeroinitializer, !dbg !29
  %406 = or disjoint <16 x i32> %405, %378, !dbg !29
  %407 = icmp slt <16 x i32> %406, %380, !dbg !29
  %408 = shufflevector <16 x i1> %407, <16 x i1> poison, <64 x i32> <i32 0, i32 0, i32 0, i32 0, i32 1, i32 1, i32 1, i32 1, i32 2, i32 2, i32 2, i32 2, i32 3, i32 3, i32 3, i32 3, i32 4, i32 4, i32 4, i32 4, i32 5, i32 5, i32 5, i32 5, i32 6, i32 6, i32 6, i32 6, i32 7, i32 7, i32 7, i32 7, i32 8, i32 8, i32 8, i32 8, i32 9, i32 9, i32 9, i32 9, i32 10, i32 10, i32 10, i32 10, i32 11, i32 11, i32 11, i32 11, i32 12, i32 12, i32 12, i32 12, i32 13, i32 13, i32 13, i32 13, i32 14, i32 14, i32 14, i32 14, i32 15, i32 15, i32 15, i32 15>, !dbg !29
  %409 = extractelement <16 x i1> %407, i64 0, !dbg !30
  %410 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %388, i1 %409) #7, !dbg !30
  %411 = extractvalue { i32, i32, i32, i32 } %410, 0, !dbg !30
  %412 = extractvalue { i32, i32, i32, i32 } %410, 1, !dbg !30
  %413 = extractvalue { i32, i32, i32, i32 } %410, 2, !dbg !30
  %414 = extractvalue { i32, i32, i32, i32 } %410, 3, !dbg !30
  %415 = extractelement <16 x i1> %407, i64 1, !dbg !30
  %416 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %389, i1 %415) #7, !dbg !30
  %417 = extractvalue { i32, i32, i32, i32 } %416, 0, !dbg !30
  %418 = extractvalue { i32, i32, i32, i32 } %416, 1, !dbg !30
  %419 = extractvalue { i32, i32, i32, i32 } %416, 2, !dbg !30
  %420 = extractvalue { i32, i32, i32, i32 } %416, 3, !dbg !30
  %421 = extractelement <16 x i1> %407, i64 2, !dbg !30
  %422 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %390, i1 %421) #7, !dbg !30
  %423 = extractvalue { i32, i32, i32, i32 } %422, 0, !dbg !30
  %424 = extractvalue { i32, i32, i32, i32 } %422, 1, !dbg !30
  %425 = extractvalue { i32, i32, i32, i32 } %422, 2, !dbg !30
  %426 = extractvalue { i32, i32, i32, i32 } %422, 3, !dbg !30
  %427 = extractelement <16 x i1> %407, i64 3, !dbg !30
  %428 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %391, i1 %427) #7, !dbg !30
  %429 = extractvalue { i32, i32, i32, i32 } %428, 0, !dbg !30
  %430 = extractvalue { i32, i32, i32, i32 } %428, 1, !dbg !30
  %431 = extractvalue { i32, i32, i32, i32 } %428, 2, !dbg !30
  %432 = extractvalue { i32, i32, i32, i32 } %428, 3, !dbg !30
  %433 = extractelement <16 x i1> %407, i64 4, !dbg !30
  %434 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %392, i1 %433) #7, !dbg !30
  %435 = extractvalue { i32, i32, i32, i32 } %434, 0, !dbg !30
  %436 = extractvalue { i32, i32, i32, i32 } %434, 1, !dbg !30
  %437 = extractvalue { i32, i32, i32, i32 } %434, 2, !dbg !30
  %438 = extractvalue { i32, i32, i32, i32 } %434, 3, !dbg !30
  %439 = extractelement <16 x i1> %407, i64 5, !dbg !30
  %440 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %393, i1 %439) #7, !dbg !30
  %441 = extractvalue { i32, i32, i32, i32 } %440, 0, !dbg !30
  %442 = extractvalue { i32, i32, i32, i32 } %440, 1, !dbg !30
  %443 = extractvalue { i32, i32, i32, i32 } %440, 2, !dbg !30
  %444 = extractvalue { i32, i32, i32, i32 } %440, 3, !dbg !30
  %445 = extractelement <16 x i1> %407, i64 6, !dbg !30
  %446 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %394, i1 %445) #7, !dbg !30
  %447 = extractvalue { i32, i32, i32, i32 } %446, 0, !dbg !30
  %448 = extractvalue { i32, i32, i32, i32 } %446, 1, !dbg !30
  %449 = extractvalue { i32, i32, i32, i32 } %446, 2, !dbg !30
  %450 = extractvalue { i32, i32, i32, i32 } %446, 3, !dbg !30
  %451 = extractelement <16 x i1> %407, i64 7, !dbg !30
  %452 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %395, i1 %451) #7, !dbg !30
  %453 = extractvalue { i32, i32, i32, i32 } %452, 0, !dbg !30
  %454 = extractvalue { i32, i32, i32, i32 } %452, 1, !dbg !30
  %455 = extractvalue { i32, i32, i32, i32 } %452, 2, !dbg !30
  %456 = extractvalue { i32, i32, i32, i32 } %452, 3, !dbg !30
  %457 = extractelement <16 x i1> %407, i64 8, !dbg !30
  %458 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %396, i1 %457) #7, !dbg !30
  %459 = extractvalue { i32, i32, i32, i32 } %458, 0, !dbg !30
  %460 = extractvalue { i32, i32, i32, i32 } %458, 1, !dbg !30
  %461 = extractvalue { i32, i32, i32, i32 } %458, 2, !dbg !30
  %462 = extractvalue { i32, i32, i32, i32 } %458, 3, !dbg !30
  %463 = extractelement <16 x i1> %407, i64 9, !dbg !30
  %464 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %397, i1 %463) #7, !dbg !30
  %465 = extractvalue { i32, i32, i32, i32 } %464, 0, !dbg !30
  %466 = extractvalue { i32, i32, i32, i32 } %464, 1, !dbg !30
  %467 = extractvalue { i32, i32, i32, i32 } %464, 2, !dbg !30
  %468 = extractvalue { i32, i32, i32, i32 } %464, 3, !dbg !30
  %469 = extractelement <16 x i1> %407, i64 10, !dbg !30
  %470 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %398, i1 %469) #7, !dbg !30
  %471 = extractvalue { i32, i32, i32, i32 } %470, 0, !dbg !30
  %472 = extractvalue { i32, i32, i32, i32 } %470, 1, !dbg !30
  %473 = extractvalue { i32, i32, i32, i32 } %470, 2, !dbg !30
  %474 = extractvalue { i32, i32, i32, i32 } %470, 3, !dbg !30
  %475 = extractelement <16 x i1> %407, i64 11, !dbg !30
  %476 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %399, i1 %475) #7, !dbg !30
  %477 = extractvalue { i32, i32, i32, i32 } %476, 0, !dbg !30
  %478 = extractvalue { i32, i32, i32, i32 } %476, 1, !dbg !30
  %479 = extractvalue { i32, i32, i32, i32 } %476, 2, !dbg !30
  %480 = extractvalue { i32, i32, i32, i32 } %476, 3, !dbg !30
  %481 = extractelement <16 x i1> %407, i64 12, !dbg !30
  %482 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %400, i1 %481) #7, !dbg !30
  %483 = extractvalue { i32, i32, i32, i32 } %482, 0, !dbg !30
  %484 = extractvalue { i32, i32, i32, i32 } %482, 1, !dbg !30
  %485 = extractvalue { i32, i32, i32, i32 } %482, 2, !dbg !30
  %486 = extractvalue { i32, i32, i32, i32 } %482, 3, !dbg !30
  %487 = extractelement <16 x i1> %407, i64 13, !dbg !30
  %488 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %401, i1 %487) #7, !dbg !30
  %489 = extractvalue { i32, i32, i32, i32 } %488, 0, !dbg !30
  %490 = extractvalue { i32, i32, i32, i32 } %488, 1, !dbg !30
  %491 = extractvalue { i32, i32, i32, i32 } %488, 2, !dbg !30
  %492 = extractvalue { i32, i32, i32, i32 } %488, 3, !dbg !30
  %493 = extractelement <16 x i1> %407, i64 14, !dbg !30
  %494 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %402, i1 %493) #7, !dbg !30
  %495 = extractvalue { i32, i32, i32, i32 } %494, 0, !dbg !30
  %496 = extractvalue { i32, i32, i32, i32 } %494, 1, !dbg !30
  %497 = extractvalue { i32, i32, i32, i32 } %494, 2, !dbg !30
  %498 = extractvalue { i32, i32, i32, i32 } %494, 3, !dbg !30
  %499 = extractelement <16 x i1> %407, i64 15, !dbg !30
  %500 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %403, i1 %499) #7, !dbg !30
  %501 = extractvalue { i32, i32, i32, i32 } %500, 0, !dbg !30
  %502 = extractvalue { i32, i32, i32, i32 } %500, 1, !dbg !30
  %503 = extractvalue { i32, i32, i32, i32 } %500, 2, !dbg !30
  %504 = extractvalue { i32, i32, i32, i32 } %500, 3, !dbg !30
  %505 = insertelement <64 x i32> poison, i32 %411, i64 0, !dbg !30
  %506 = insertelement <64 x i32> %505, i32 %412, i64 1, !dbg !30
  %507 = insertelement <64 x i32> %506, i32 %413, i64 2, !dbg !30
  %508 = insertelement <64 x i32> %507, i32 %414, i64 3, !dbg !30
  %509 = insertelement <64 x i32> %508, i32 %417, i64 4, !dbg !30
  %510 = insertelement <64 x i32> %509, i32 %418, i64 5, !dbg !30
  %511 = insertelement <64 x i32> %510, i32 %419, i64 6, !dbg !30
  %512 = insertelement <64 x i32> %511, i32 %420, i64 7, !dbg !30
  %513 = insertelement <64 x i32> %512, i32 %423, i64 8, !dbg !30
  %514 = insertelement <64 x i32> %513, i32 %424, i64 9, !dbg !30
  %515 = insertelement <64 x i32> %514, i32 %425, i64 10, !dbg !30
  %516 = insertelement <64 x i32> %515, i32 %426, i64 11, !dbg !30
  %517 = insertelement <64 x i32> %516, i32 %429, i64 12, !dbg !30
  %518 = insertelement <64 x i32> %517, i32 %430, i64 13, !dbg !30
  %519 = insertelement <64 x i32> %518, i32 %431, i64 14, !dbg !30
  %520 = insertelement <64 x i32> %519, i32 %432, i64 15, !dbg !30
  %521 = insertelement <64 x i32> %520, i32 %435, i64 16, !dbg !30
  %522 = insertelement <64 x i32> %521, i32 %436, i64 17, !dbg !30
  %523 = insertelement <64 x i32> %522, i32 %437, i64 18, !dbg !30
  %524 = insertelement <64 x i32> %523, i32 %438, i64 19, !dbg !30
  %525 = insertelement <64 x i32> %524, i32 %441, i64 20, !dbg !30
  %526 = insertelement <64 x i32> %525, i32 %442, i64 21, !dbg !30
  %527 = insertelement <64 x i32> %526, i32 %443, i64 22, !dbg !30
  %528 = insertelement <64 x i32> %527, i32 %444, i64 23, !dbg !30
  %529 = insertelement <64 x i32> %528, i32 %447, i64 24, !dbg !30
  %530 = insertelement <64 x i32> %529, i32 %448, i64 25, !dbg !30
  %531 = insertelement <64 x i32> %530, i32 %449, i64 26, !dbg !30
  %532 = insertelement <64 x i32> %531, i32 %450, i64 27, !dbg !30
  %533 = insertelement <64 x i32> %532, i32 %453, i64 28, !dbg !30
  %534 = insertelement <64 x i32> %533, i32 %454, i64 29, !dbg !30
  %535 = insertelement <64 x i32> %534, i32 %455, i64 30, !dbg !30
  %536 = insertelement <64 x i32> %535, i32 %456, i64 31, !dbg !30
  %537 = insertelement <64 x i32> %536, i32 %459, i64 32, !dbg !30
  %538 = insertelement <64 x i32> %537, i32 %460, i64 33, !dbg !30
  %539 = insertelement <64 x i32> %538, i32 %461, i64 34, !dbg !30
  %540 = insertelement <64 x i32> %539, i32 %462, i64 35, !dbg !30
  %541 = insertelement <64 x i32> %540, i32 %465, i64 36, !dbg !30
  %542 = insertelement <64 x i32> %541, i32 %466, i64 37, !dbg !30
  %543 = insertelement <64 x i32> %542, i32 %467, i64 38, !dbg !30
  %544 = insertelement <64 x i32> %543, i32 %468, i64 39, !dbg !30
  %545 = insertelement <64 x i32> %544, i32 %471, i64 40, !dbg !30
  %546 = insertelement <64 x i32> %545, i32 %472, i64 41, !dbg !30
  %547 = insertelement <64 x i32> %546, i32 %473, i64 42, !dbg !30
  %548 = insertelement <64 x i32> %547, i32 %474, i64 43, !dbg !30
  %549 = insertelement <64 x i32> %548, i32 %477, i64 44, !dbg !30
  %550 = insertelement <64 x i32> %549, i32 %478, i64 45, !dbg !30
  %551 = insertelement <64 x i32> %550, i32 %479, i64 46, !dbg !30
  %552 = insertelement <64 x i32> %551, i32 %480, i64 47, !dbg !30
  %553 = insertelement <64 x i32> %552, i32 %483, i64 48, !dbg !30
  %554 = insertelement <64 x i32> %553, i32 %484, i64 49, !dbg !30
  %555 = insertelement <64 x i32> %554, i32 %485, i64 50, !dbg !30
  %556 = insertelement <64 x i32> %555, i32 %486, i64 51, !dbg !30
  %557 = insertelement <64 x i32> %556, i32 %489, i64 52, !dbg !30
  %558 = insertelement <64 x i32> %557, i32 %490, i64 53, !dbg !30
  %559 = insertelement <64 x i32> %558, i32 %491, i64 54, !dbg !30
  %560 = insertelement <64 x i32> %559, i32 %492, i64 55, !dbg !30
  %561 = insertelement <64 x i32> %560, i32 %495, i64 56, !dbg !30
  %562 = insertelement <64 x i32> %561, i32 %496, i64 57, !dbg !30
  %563 = insertelement <64 x i32> %562, i32 %497, i64 58, !dbg !30
  %564 = insertelement <64 x i32> %563, i32 %498, i64 59, !dbg !30
  %565 = insertelement <64 x i32> %564, i32 %501, i64 60, !dbg !30
  %566 = insertelement <64 x i32> %565, i32 %502, i64 61, !dbg !30
  %567 = insertelement <64 x i32> %566, i32 %503, i64 62, !dbg !30
  %568 = insertelement <64 x i32> %567, i32 %504, i64 63, !dbg !30
  %569 = bitcast <64 x i32> %568 to <64 x float>, !dbg !30
  %570 = fsub <64 x float> %569, %382, !dbg !30
  %571 = fmul <64 x float> %570, %570, !dbg !32
  %572 = select <64 x i1> %408, <64 x float> %571, <64 x float> zeroinitializer, !dbg !33
  %573 = fadd <64 x float> %385, %572, !dbg !34
  %574 = add i32 %384, 16384, !dbg !28
  %575 = icmp slt i32 %574, %2, !dbg !28
  br i1 %575, label %383, label %._crit_edge7.loopexit, !dbg !28

._crit_edge7.loopexit:                            ; preds = %383
  %shift248 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 3, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop249 = fadd <64 x float> %573, %shift248, !dbg !35
  %shift254 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 19, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop255 = fadd <64 x float> %573, %shift254, !dbg !35
  %shift260 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 23, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop261 = fadd <64 x float> %573, %shift260, !dbg !35
  %shift266 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 27, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop267 = fadd <64 x float> %573, %shift266, !dbg !35
  %shift272 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 31, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop273 = fadd <64 x float> %573, %shift272, !dbg !35
  %shift275 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 33, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop276 = fadd <64 x float> %573, %shift275, !dbg !35
  %shift278 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 35, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop279 = fadd <64 x float> %573, %shift278, !dbg !35
  %shift281 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 37, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop282 = fadd <64 x float> %573, %shift281, !dbg !35
  %shift284 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 39, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop285 = fadd <64 x float> %573, %shift284, !dbg !35
  %shift287 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 41, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop288 = fadd <64 x float> %573, %shift287, !dbg !35
  %shift290 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 43, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop291 = fadd <64 x float> %573, %shift290, !dbg !35
  %shift293 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 45, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop294 = fadd <64 x float> %573, %shift293, !dbg !35
  %shift296 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 47, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop297 = fadd <64 x float> %573, %shift296, !dbg !35
  %shift299 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 49, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop300 = fadd <64 x float> %573, %shift299, !dbg !35
  %shift302 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 51, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop303 = fadd <64 x float> %573, %shift302, !dbg !35
  %shift305 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 53, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop306 = fadd <64 x float> %573, %shift305, !dbg !35
  %shift308 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 55, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop309 = fadd <64 x float> %573, %shift308, !dbg !35
  %shift311 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 57, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop312 = fadd <64 x float> %573, %shift311, !dbg !35
  %shift314 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 59, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop315 = fadd <64 x float> %573, %shift314, !dbg !35
  %shift317 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 61, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop318 = fadd <64 x float> %573, %shift317, !dbg !35
  %shift320 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 63, i32 poison>, !dbg !35
  %foldExtExtBinop321 = fadd <64 x float> %573, %shift320, !dbg !35
  %shift323 = shufflevector <64 x float> %foldExtExtBinop279, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 34, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop324 = fadd <64 x float> %foldExtExtBinop276, %shift323, !dbg !35
  %shift326 = shufflevector <64 x float> %foldExtExtBinop285, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 38, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop327 = fadd <64 x float> %foldExtExtBinop282, %shift326, !dbg !35
  %shift329 = shufflevector <64 x float> %foldExtExtBinop291, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 42, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop330 = fadd <64 x float> %foldExtExtBinop288, %shift329, !dbg !35
  %shift332 = shufflevector <64 x float> %foldExtExtBinop297, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 46, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop333 = fadd <64 x float> %foldExtExtBinop294, %shift332, !dbg !35
  %shift335 = shufflevector <64 x float> %foldExtExtBinop303, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 50, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop336 = fadd <64 x float> %foldExtExtBinop300, %shift335, !dbg !35
  %shift338 = shufflevector <64 x float> %foldExtExtBinop309, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 54, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop339 = fadd <64 x float> %foldExtExtBinop306, %shift338, !dbg !35
  %shift341 = shufflevector <64 x float> %foldExtExtBinop315, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 58, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop342 = fadd <64 x float> %foldExtExtBinop312, %shift341, !dbg !35
  %shift344 = shufflevector <64 x float> %foldExtExtBinop321, <64 x float> poison, <64 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 62, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop345 = fadd <64 x float> %foldExtExtBinop318, %shift344, !dbg !35
  %576 = shufflevector <64 x float> %385, <64 x float> %573, <4 x i32> <i32 4, i32 8, i32 80, i32 poison>, !dbg !35
  %577 = shufflevector <64 x float> %572, <64 x float> %573, <4 x i32> <i32 4, i32 8, i32 81, i32 poison>, !dbg !35
  %578 = fadd <4 x float> %576, %577, !dbg !35
  %579 = shufflevector <64 x float> %foldExtExtBinop324, <64 x float> poison, <4 x i32> <i32 32, i32 poison, i32 poison, i32 poison>, !dbg !35
  %580 = shufflevector <4 x float> %578, <4 x float> %579, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %581 = shufflevector <64 x float> %573, <64 x float> poison, <4 x i32> <i32 poison, i32 9, i32 poison, i32 poison>, !dbg !35
  %582 = insertelement <4 x float> %581, float -0.000000e+00, i64 0, !dbg !35
  %583 = shufflevector <64 x float> %foldExtExtBinop255, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 18, i32 poison>, !dbg !35
  %584 = shufflevector <4 x float> %582, <4 x float> %583, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !35
  %585 = shufflevector <64 x float> %foldExtExtBinop327, <64 x float> poison, <4 x i32> <i32 36, i32 poison, i32 poison, i32 poison>, !dbg !35
  %586 = shufflevector <4 x float> %584, <4 x float> %585, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %587 = fadd <4 x float> %580, %586, !dbg !35
  %588 = shufflevector <64 x float> %385, <64 x float> %573, <4 x i32> <i32 5, i32 10, i32 84, i32 poison>, !dbg !35
  %589 = shufflevector <64 x float> %572, <64 x float> %573, <4 x i32> <i32 5, i32 10, i32 85, i32 poison>, !dbg !35
  %590 = fadd <4 x float> %588, %589, !dbg !35
  %591 = shufflevector <64 x float> %foldExtExtBinop330, <64 x float> poison, <4 x i32> <i32 40, i32 poison, i32 poison, i32 poison>, !dbg !35
  %592 = shufflevector <4 x float> %590, <4 x float> %591, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %593 = shufflevector <64 x float> %573, <64 x float> poison, <4 x i32> <i32 poison, i32 11, i32 poison, i32 poison>, !dbg !35
  %594 = insertelement <4 x float> %593, float -0.000000e+00, i64 0, !dbg !35
  %595 = shufflevector <64 x float> %foldExtExtBinop261, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 22, i32 poison>, !dbg !35
  %596 = shufflevector <4 x float> %594, <4 x float> %595, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !35
  %597 = shufflevector <64 x float> %foldExtExtBinop333, <64 x float> poison, <4 x i32> <i32 44, i32 poison, i32 poison, i32 poison>, !dbg !35
  %598 = shufflevector <4 x float> %596, <4 x float> %597, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %599 = fadd <4 x float> %592, %598, !dbg !35
  %600 = shufflevector <64 x float> %385, <64 x float> %573, <4 x i32> <i32 6, i32 12, i32 88, i32 poison>, !dbg !35
  %601 = shufflevector <64 x float> %572, <64 x float> %573, <4 x i32> <i32 6, i32 12, i32 89, i32 poison>, !dbg !35
  %602 = fadd <4 x float> %600, %601, !dbg !35
  %603 = shufflevector <64 x float> %foldExtExtBinop336, <64 x float> poison, <4 x i32> <i32 48, i32 poison, i32 poison, i32 poison>, !dbg !35
  %604 = shufflevector <4 x float> %602, <4 x float> %603, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %605 = shufflevector <64 x float> %573, <64 x float> poison, <4 x i32> <i32 poison, i32 13, i32 poison, i32 poison>, !dbg !35
  %606 = insertelement <4 x float> %605, float -0.000000e+00, i64 0, !dbg !35
  %607 = shufflevector <64 x float> %foldExtExtBinop267, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 26, i32 poison>, !dbg !35
  %608 = shufflevector <4 x float> %606, <4 x float> %607, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !35
  %609 = shufflevector <64 x float> %foldExtExtBinop339, <64 x float> poison, <4 x i32> <i32 52, i32 poison, i32 poison, i32 poison>, !dbg !35
  %610 = shufflevector <4 x float> %608, <4 x float> %609, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %611 = fadd <4 x float> %604, %610, !dbg !35
  %612 = shufflevector <64 x float> %385, <64 x float> %573, <4 x i32> <i32 7, i32 14, i32 92, i32 poison>, !dbg !35
  %613 = shufflevector <64 x float> %572, <64 x float> %573, <4 x i32> <i32 7, i32 14, i32 93, i32 poison>, !dbg !35
  %614 = fadd <4 x float> %612, %613, !dbg !35
  %615 = shufflevector <64 x float> %foldExtExtBinop342, <64 x float> poison, <4 x i32> <i32 56, i32 poison, i32 poison, i32 poison>, !dbg !35
  %616 = shufflevector <4 x float> %614, <4 x float> %615, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %617 = shufflevector <64 x float> %573, <64 x float> poison, <4 x i32> <i32 poison, i32 15, i32 poison, i32 poison>, !dbg !35
  %618 = insertelement <4 x float> %617, float -0.000000e+00, i64 0, !dbg !35
  %619 = shufflevector <64 x float> %foldExtExtBinop273, <64 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 30, i32 poison>, !dbg !35
  %620 = shufflevector <4 x float> %618, <4 x float> %619, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !35
  %621 = shufflevector <64 x float> %foldExtExtBinop345, <64 x float> poison, <4 x i32> <i32 60, i32 poison, i32 poison, i32 poison>, !dbg !35
  %622 = shufflevector <4 x float> %620, <4 x float> %621, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !35
  %623 = fadd <4 x float> %616, %622, !dbg !35
  %624 = fadd <4 x float> %587, %599, !dbg !35
  %625 = fadd <4 x float> %611, %623, !dbg !35
  %626 = fadd <4 x float> %624, %625, !dbg !35
  %shift347 = shufflevector <64 x float> %573, <64 x float> poison, <64 x i32> <i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop348 = fadd <64 x float> %573, %shift347, !dbg !35
  %shift350 = shufflevector <64 x float> %foldExtExtBinop249, <64 x float> poison, <64 x i32> <i32 2, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !35
  %foldExtExtBinop351 = fadd <64 x float> %foldExtExtBinop348, %shift350, !dbg !35
  %op.rdx142 = extractelement <64 x float> %foldExtExtBinop351, i64 0, !dbg !35
  %627 = tail call float @llvm.vector.reduce.fadd.v4f32(float %op.rdx142, <4 x float> %626), !dbg !35
  br label %._crit_edge7, !dbg !36

._crit_edge7:                                     ; preds = %._crit_edge7.loopexit, %._crit_edge
  %628 = phi float [ 0.000000e+00, %._crit_edge ], [ %627, %._crit_edge7.loopexit ], !dbg !38
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !36
  %629 = bitcast float %628 to i32, !dbg !36
  %630 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %629, i32 16, i32 31), !dbg !36
  %631 = bitcast i32 %630 to float, !dbg !36
  %632 = fadd float %628, %631, !dbg !35
  %633 = bitcast float %632 to i32, !dbg !36
  %634 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %633, i32 8, i32 31), !dbg !36
  %635 = bitcast i32 %634 to float, !dbg !36
  %636 = fadd float %632, %635, !dbg !35
  %637 = bitcast float %636 to i32, !dbg !36
  %638 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %637, i32 4, i32 31), !dbg !36
  %639 = bitcast i32 %638 to float, !dbg !36
  %640 = fadd float %636, %639, !dbg !35
  %641 = bitcast float %640 to i32, !dbg !36
  %642 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %641, i32 2, i32 31), !dbg !36
  %643 = bitcast i32 %642 to float, !dbg !36
  %644 = fadd float %640, %643, !dbg !35
  %645 = bitcast float %644 to i32, !dbg !36
  %646 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %645, i32 1, i32 31), !dbg !36
  %647 = bitcast i32 %646 to float, !dbg !36
  %648 = fadd float %644, %647, !dbg !35
  store float %648, ptr addrspace(3) %325, align 4, !dbg !36
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !36
  %649 = load i32, ptr addrspace(3) %327, align 4, !dbg !36
  %650 = bitcast i32 %649 to float, !dbg !36
  %651 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %649, i32 4, i32 31), !dbg !36
  %652 = bitcast i32 %651 to float, !dbg !36
  %653 = fadd float %650, %652, !dbg !35
  %654 = bitcast float %653 to i32, !dbg !36
  %655 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %654, i32 2, i32 31), !dbg !36
  %656 = bitcast i32 %655 to float, !dbg !36
  %657 = fadd float %653, %656, !dbg !35
  %658 = bitcast float %657 to i32, !dbg !36
  %659 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %658, i32 1, i32 31), !dbg !36
  %660 = bitcast i32 %659 to float, !dbg !36
  %661 = fadd float %657, %660, !dbg !35
  %662 = tail call float @llvm.nvvm.div.full(float %661, float %341), !dbg !39
  %663 = fadd float %662, f0x3727C5AC, !dbg !39
  %664 = tail call i32 @__nvvm_reflect(ptr nonnull @.str) #7, !dbg !40
  %.not.i = icmp eq i32 %664, 0, !dbg !40
  %665 = tail call i32 @__nvvm_reflect(ptr nonnull @.str.2) #7, !dbg !40
  %.not1.i = icmp eq i32 %665, 0, !dbg !40
  br i1 %.not.i, label %671, label %666, !dbg !40

666:                                              ; preds = %._crit_edge7
  br i1 %.not1.i, label %669, label %667, !dbg !40

667:                                              ; preds = %666
  %668 = tail call float @llvm.nvvm.sqrt.rn.ftz.f(float %663) #7, !dbg !40
  br label %__nv_sqrtf.exit, !dbg !40

669:                                              ; preds = %666
  %670 = tail call float @llvm.nvvm.sqrt.approx.ftz.f(float %663) #7, !dbg !40
  br label %__nv_sqrtf.exit, !dbg !40

671:                                              ; preds = %._crit_edge7
  br i1 %.not1.i, label %674, label %672, !dbg !40

672:                                              ; preds = %671
  %673 = tail call float @llvm.nvvm.sqrt.rn.f(float %663) #7, !dbg !40
  br label %__nv_sqrtf.exit, !dbg !40

674:                                              ; preds = %671
  %675 = tail call float @llvm.nvvm.sqrt.approx.f(float %663) #7, !dbg !40
  br label %__nv_sqrtf.exit, !dbg !40

__nv_sqrtf.exit:                                  ; preds = %667, %669, %672, %674
  %.0.i = phi float [ %668, %667 ], [ %670, %669 ], [ %673, %672 ], [ %675, %674 ], !dbg !40
  %676 = tail call float @llvm.nvvm.div.full(float 1.000000e+00, float %.0.i), !dbg !41
  %677 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %20, !dbg !42
  br i1 %22, label %.lr.ph9, label %._crit_edge10, !dbg !43

.lr.ph9:                                          ; preds = %__nv_sqrtf.exit
  %678 = zext nneg i32 %10 to i64
  %679 = zext nneg i32 %11 to i64
  %680 = zext nneg i32 %12 to i64
  %681 = zext nneg i32 %13 to i64
  %682 = extractelement <4 x i32> %17, i64 3
  %683 = zext nneg i32 %682 to i64
  %684 = extractelement <4 x i32> %17, i64 2
  %685 = zext nneg i32 %684 to i64
  %686 = extractelement <4 x i32> %17, i64 1
  %687 = zext nneg i32 %686 to i64
  %688 = extractelement <4 x i32> %17, i64 0
  %689 = zext nneg i32 %688 to i64
  %690 = extractelement <8 x i32> %19, i64 7
  %691 = zext nneg i32 %690 to i64
  %692 = extractelement <8 x i32> %19, i64 6
  %693 = zext nneg i32 %692 to i64
  %694 = extractelement <8 x i32> %19, i64 5
  %695 = zext nneg i32 %694 to i64
  %696 = extractelement <8 x i32> %19, i64 4
  %697 = zext nneg i32 %696 to i64
  %698 = extractelement <8 x i32> %19, i64 3
  %699 = zext nneg i32 %698 to i64
  %700 = extractelement <8 x i32> %19, i64 2
  %701 = zext nneg i32 %700 to i64
  %702 = extractelement <8 x i32> %19, i64 1
  %703 = zext nneg i32 %702 to i64
  %704 = extractelement <8 x i32> %19, i64 0
  %705 = zext nneg i32 %704 to i64
  %706 = insertelement <16 x i32> poison, i32 %13, i64 12, !dbg !44
  %707 = insertelement <16 x i32> %706, i32 %12, i64 13, !dbg !44
  %708 = insertelement <16 x i32> %707, i32 %11, i64 14, !dbg !44
  %709 = insertelement <16 x i32> %708, i32 %10, i64 15, !dbg !44
  %710 = shufflevector <8 x i32> %19, <8 x i32> poison, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !44
  %711 = shufflevector <16 x i32> %710, <16 x i32> %709, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 poison, i32 poison, i32 poison, i32 poison, i32 28, i32 29, i32 30, i32 31>, !dbg !44
  %712 = shufflevector <4 x i32> %17, <4 x i32> poison, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !44
  %713 = shufflevector <16 x i32> %711, <16 x i32> %712, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 16, i32 17, i32 18, i32 19, i32 12, i32 13, i32 14, i32 15>, !dbg !44
  %714 = insertelement <16 x i32> poison, i32 %2, i64 0, !dbg !44
  %715 = shufflevector <16 x i32> %714, <16 x i32> poison, <16 x i32> zeroinitializer, !dbg !44
  br label %716, !dbg !43

716:                                              ; preds = %.lr.ph9, %716
  %717 = phi i32 [ 0, %.lr.ph9 ], [ %1109, %716 ]
  %718 = insertelement <16 x i32> poison, i32 %717, i64 0, !dbg !44
  %719 = shufflevector <16 x i32> %718, <16 x i32> poison, <16 x i32> zeroinitializer, !dbg !44
  %720 = or disjoint <16 x i32> %719, %713, !dbg !44
  %721 = icmp slt <16 x i32> %720, %715, !dbg !44
  %722 = sext i32 %717 to i64, !dbg !45
  %723 = getelementptr [4 x i8], ptr addrspace(1) %21, i64 %722, !dbg !45
  %724 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %678, !dbg !45
  %725 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %679, !dbg !45
  %726 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %680, !dbg !45
  %727 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %681, !dbg !45
  %728 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %683, !dbg !45
  %729 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %685, !dbg !45
  %730 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %687, !dbg !45
  %731 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %689, !dbg !45
  %732 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %691, !dbg !45
  %733 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %693, !dbg !45
  %734 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %695, !dbg !45
  %735 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %697, !dbg !45
  %736 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %699, !dbg !45
  %737 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %701, !dbg !45
  %738 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %703, !dbg !45
  %739 = getelementptr [4 x i8], ptr addrspace(1) %723, i64 %705, !dbg !45
  %740 = extractelement <16 x i1> %721, i64 15, !dbg !46
  %741 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %724, i1 %740) #7, !dbg !47
  %742 = extractvalue { i32, i32, i32, i32 } %741, 0, !dbg !47
  %743 = extractvalue { i32, i32, i32, i32 } %741, 1, !dbg !47
  %744 = extractvalue { i32, i32, i32, i32 } %741, 2, !dbg !47
  %745 = extractvalue { i32, i32, i32, i32 } %741, 3, !dbg !47
  %746 = bitcast i32 %742 to float, !dbg !47
  %747 = bitcast i32 %743 to float, !dbg !47
  %748 = bitcast i32 %744 to float, !dbg !47
  %749 = bitcast i32 %745 to float, !dbg !47
  %750 = extractelement <16 x i1> %721, i64 14, !dbg !46
  %751 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %725, i1 %750) #7, !dbg !47
  %752 = extractvalue { i32, i32, i32, i32 } %751, 0, !dbg !47
  %753 = extractvalue { i32, i32, i32, i32 } %751, 1, !dbg !47
  %754 = extractvalue { i32, i32, i32, i32 } %751, 2, !dbg !47
  %755 = extractvalue { i32, i32, i32, i32 } %751, 3, !dbg !47
  %756 = bitcast i32 %752 to float, !dbg !47
  %757 = bitcast i32 %753 to float, !dbg !47
  %758 = bitcast i32 %754 to float, !dbg !47
  %759 = bitcast i32 %755 to float, !dbg !47
  %760 = extractelement <16 x i1> %721, i64 13, !dbg !46
  %761 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %726, i1 %760) #7, !dbg !47
  %762 = extractvalue { i32, i32, i32, i32 } %761, 0, !dbg !47
  %763 = extractvalue { i32, i32, i32, i32 } %761, 1, !dbg !47
  %764 = extractvalue { i32, i32, i32, i32 } %761, 2, !dbg !47
  %765 = extractvalue { i32, i32, i32, i32 } %761, 3, !dbg !47
  %766 = bitcast i32 %762 to float, !dbg !47
  %767 = bitcast i32 %763 to float, !dbg !47
  %768 = bitcast i32 %764 to float, !dbg !47
  %769 = bitcast i32 %765 to float, !dbg !47
  %770 = extractelement <16 x i1> %721, i64 12, !dbg !46
  %771 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %727, i1 %770) #7, !dbg !47
  %772 = extractvalue { i32, i32, i32, i32 } %771, 0, !dbg !47
  %773 = extractvalue { i32, i32, i32, i32 } %771, 1, !dbg !47
  %774 = extractvalue { i32, i32, i32, i32 } %771, 2, !dbg !47
  %775 = extractvalue { i32, i32, i32, i32 } %771, 3, !dbg !47
  %776 = bitcast i32 %772 to float, !dbg !47
  %777 = bitcast i32 %773 to float, !dbg !47
  %778 = bitcast i32 %774 to float, !dbg !47
  %779 = bitcast i32 %775 to float, !dbg !47
  %780 = extractelement <16 x i1> %721, i64 11, !dbg !46
  %781 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %728, i1 %780) #7, !dbg !47
  %782 = extractvalue { i32, i32, i32, i32 } %781, 0, !dbg !47
  %783 = extractvalue { i32, i32, i32, i32 } %781, 1, !dbg !47
  %784 = extractvalue { i32, i32, i32, i32 } %781, 2, !dbg !47
  %785 = extractvalue { i32, i32, i32, i32 } %781, 3, !dbg !47
  %786 = bitcast i32 %782 to float, !dbg !47
  %787 = bitcast i32 %783 to float, !dbg !47
  %788 = bitcast i32 %784 to float, !dbg !47
  %789 = bitcast i32 %785 to float, !dbg !47
  %790 = extractelement <16 x i1> %721, i64 10, !dbg !46
  %791 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %729, i1 %790) #7, !dbg !47
  %792 = extractvalue { i32, i32, i32, i32 } %791, 0, !dbg !47
  %793 = extractvalue { i32, i32, i32, i32 } %791, 1, !dbg !47
  %794 = extractvalue { i32, i32, i32, i32 } %791, 2, !dbg !47
  %795 = extractvalue { i32, i32, i32, i32 } %791, 3, !dbg !47
  %796 = bitcast i32 %792 to float, !dbg !47
  %797 = bitcast i32 %793 to float, !dbg !47
  %798 = bitcast i32 %794 to float, !dbg !47
  %799 = bitcast i32 %795 to float, !dbg !47
  %800 = extractelement <16 x i1> %721, i64 9, !dbg !46
  %801 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %730, i1 %800) #7, !dbg !47
  %802 = extractvalue { i32, i32, i32, i32 } %801, 0, !dbg !47
  %803 = extractvalue { i32, i32, i32, i32 } %801, 1, !dbg !47
  %804 = extractvalue { i32, i32, i32, i32 } %801, 2, !dbg !47
  %805 = extractvalue { i32, i32, i32, i32 } %801, 3, !dbg !47
  %806 = bitcast i32 %802 to float, !dbg !47
  %807 = bitcast i32 %803 to float, !dbg !47
  %808 = bitcast i32 %804 to float, !dbg !47
  %809 = bitcast i32 %805 to float, !dbg !47
  %810 = extractelement <16 x i1> %721, i64 8, !dbg !46
  %811 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %731, i1 %810) #7, !dbg !47
  %812 = extractvalue { i32, i32, i32, i32 } %811, 0, !dbg !47
  %813 = extractvalue { i32, i32, i32, i32 } %811, 1, !dbg !47
  %814 = extractvalue { i32, i32, i32, i32 } %811, 2, !dbg !47
  %815 = extractvalue { i32, i32, i32, i32 } %811, 3, !dbg !47
  %816 = bitcast i32 %812 to float, !dbg !47
  %817 = bitcast i32 %813 to float, !dbg !47
  %818 = bitcast i32 %814 to float, !dbg !47
  %819 = bitcast i32 %815 to float, !dbg !47
  %820 = extractelement <16 x i1> %721, i64 7, !dbg !46
  %821 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %732, i1 %820) #7, !dbg !47
  %822 = extractvalue { i32, i32, i32, i32 } %821, 0, !dbg !47
  %823 = extractvalue { i32, i32, i32, i32 } %821, 1, !dbg !47
  %824 = extractvalue { i32, i32, i32, i32 } %821, 2, !dbg !47
  %825 = extractvalue { i32, i32, i32, i32 } %821, 3, !dbg !47
  %826 = bitcast i32 %822 to float, !dbg !47
  %827 = bitcast i32 %823 to float, !dbg !47
  %828 = bitcast i32 %824 to float, !dbg !47
  %829 = bitcast i32 %825 to float, !dbg !47
  %830 = extractelement <16 x i1> %721, i64 6, !dbg !46
  %831 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %733, i1 %830) #7, !dbg !47
  %832 = extractvalue { i32, i32, i32, i32 } %831, 0, !dbg !47
  %833 = extractvalue { i32, i32, i32, i32 } %831, 1, !dbg !47
  %834 = extractvalue { i32, i32, i32, i32 } %831, 2, !dbg !47
  %835 = extractvalue { i32, i32, i32, i32 } %831, 3, !dbg !47
  %836 = bitcast i32 %832 to float, !dbg !47
  %837 = bitcast i32 %833 to float, !dbg !47
  %838 = bitcast i32 %834 to float, !dbg !47
  %839 = bitcast i32 %835 to float, !dbg !47
  %840 = extractelement <16 x i1> %721, i64 5, !dbg !46
  %841 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %734, i1 %840) #7, !dbg !47
  %842 = extractvalue { i32, i32, i32, i32 } %841, 0, !dbg !47
  %843 = extractvalue { i32, i32, i32, i32 } %841, 1, !dbg !47
  %844 = extractvalue { i32, i32, i32, i32 } %841, 2, !dbg !47
  %845 = extractvalue { i32, i32, i32, i32 } %841, 3, !dbg !47
  %846 = bitcast i32 %842 to float, !dbg !47
  %847 = bitcast i32 %843 to float, !dbg !47
  %848 = bitcast i32 %844 to float, !dbg !47
  %849 = bitcast i32 %845 to float, !dbg !47
  %850 = extractelement <16 x i1> %721, i64 4, !dbg !46
  %851 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %735, i1 %850) #7, !dbg !47
  %852 = extractvalue { i32, i32, i32, i32 } %851, 0, !dbg !47
  %853 = extractvalue { i32, i32, i32, i32 } %851, 1, !dbg !47
  %854 = extractvalue { i32, i32, i32, i32 } %851, 2, !dbg !47
  %855 = extractvalue { i32, i32, i32, i32 } %851, 3, !dbg !47
  %856 = bitcast i32 %852 to float, !dbg !47
  %857 = bitcast i32 %853 to float, !dbg !47
  %858 = bitcast i32 %854 to float, !dbg !47
  %859 = bitcast i32 %855 to float, !dbg !47
  %860 = extractelement <16 x i1> %721, i64 3, !dbg !46
  %861 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %736, i1 %860) #7, !dbg !47
  %862 = extractvalue { i32, i32, i32, i32 } %861, 0, !dbg !47
  %863 = extractvalue { i32, i32, i32, i32 } %861, 1, !dbg !47
  %864 = extractvalue { i32, i32, i32, i32 } %861, 2, !dbg !47
  %865 = extractvalue { i32, i32, i32, i32 } %861, 3, !dbg !47
  %866 = bitcast i32 %862 to float, !dbg !47
  %867 = bitcast i32 %863 to float, !dbg !47
  %868 = bitcast i32 %864 to float, !dbg !47
  %869 = bitcast i32 %865 to float, !dbg !47
  %870 = extractelement <16 x i1> %721, i64 2, !dbg !46
  %871 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %737, i1 %870) #7, !dbg !47
  %872 = extractvalue { i32, i32, i32, i32 } %871, 0, !dbg !47
  %873 = extractvalue { i32, i32, i32, i32 } %871, 1, !dbg !47
  %874 = extractvalue { i32, i32, i32, i32 } %871, 2, !dbg !47
  %875 = extractvalue { i32, i32, i32, i32 } %871, 3, !dbg !47
  %876 = bitcast i32 %872 to float, !dbg !47
  %877 = bitcast i32 %873 to float, !dbg !47
  %878 = bitcast i32 %874 to float, !dbg !47
  %879 = bitcast i32 %875 to float, !dbg !47
  %880 = extractelement <16 x i1> %721, i64 1, !dbg !46
  %881 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %738, i1 %880) #7, !dbg !47
  %882 = extractvalue { i32, i32, i32, i32 } %881, 0, !dbg !47
  %883 = extractvalue { i32, i32, i32, i32 } %881, 1, !dbg !47
  %884 = extractvalue { i32, i32, i32, i32 } %881, 2, !dbg !47
  %885 = extractvalue { i32, i32, i32, i32 } %881, 3, !dbg !47
  %886 = bitcast i32 %882 to float, !dbg !47
  %887 = bitcast i32 %883 to float, !dbg !47
  %888 = bitcast i32 %884 to float, !dbg !47
  %889 = bitcast i32 %885 to float, !dbg !47
  %890 = extractelement <16 x i1> %721, i64 0, !dbg !46
  %891 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %739, i1 %890) #7, !dbg !47
  %892 = extractvalue { i32, i32, i32, i32 } %891, 0, !dbg !47
  %893 = extractvalue { i32, i32, i32, i32 } %891, 1, !dbg !47
  %894 = extractvalue { i32, i32, i32, i32 } %891, 2, !dbg !47
  %895 = extractvalue { i32, i32, i32, i32 } %891, 3, !dbg !47
  %896 = bitcast i32 %892 to float, !dbg !47
  %897 = bitcast i32 %893 to float, !dbg !47
  %898 = bitcast i32 %894 to float, !dbg !47
  %899 = bitcast i32 %895 to float, !dbg !47
  %900 = getelementptr [4 x i8], ptr addrspace(1) %677, i64 %722, !dbg !42
  %901 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %678, !dbg !42
  %902 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %679, !dbg !42
  %903 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %680, !dbg !42
  %904 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %681, !dbg !42
  %905 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %683, !dbg !42
  %906 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %685, !dbg !42
  %907 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %687, !dbg !42
  %908 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %689, !dbg !42
  %909 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %691, !dbg !42
  %910 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %693, !dbg !42
  %911 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %695, !dbg !42
  %912 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %697, !dbg !42
  %913 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %699, !dbg !42
  %914 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %701, !dbg !42
  %915 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %703, !dbg !42
  %916 = getelementptr [4 x i8], ptr addrspace(1) %900, i64 %705, !dbg !42
  %917 = fsub float %746, %342, !dbg !48
  %918 = fsub float %747, %342, !dbg !48
  %919 = fsub float %748, %342, !dbg !48
  %920 = fsub float %749, %342, !dbg !48
  %921 = fsub float %756, %342, !dbg !48
  %922 = fsub float %757, %342, !dbg !48
  %923 = fsub float %758, %342, !dbg !48
  %924 = fsub float %759, %342, !dbg !48
  %925 = fsub float %766, %342, !dbg !48
  %926 = fsub float %767, %342, !dbg !48
  %927 = fsub float %768, %342, !dbg !48
  %928 = fsub float %769, %342, !dbg !48
  %929 = fsub float %776, %342, !dbg !48
  %930 = fsub float %777, %342, !dbg !48
  %931 = fsub float %778, %342, !dbg !48
  %932 = fsub float %779, %342, !dbg !48
  %933 = fsub float %786, %342, !dbg !48
  %934 = fsub float %787, %342, !dbg !48
  %935 = fsub float %788, %342, !dbg !48
  %936 = fsub float %789, %342, !dbg !48
  %937 = fsub float %796, %342, !dbg !48
  %938 = fsub float %797, %342, !dbg !48
  %939 = fsub float %798, %342, !dbg !48
  %940 = fsub float %799, %342, !dbg !48
  %941 = fsub float %806, %342, !dbg !48
  %942 = fsub float %807, %342, !dbg !48
  %943 = fsub float %808, %342, !dbg !48
  %944 = fsub float %809, %342, !dbg !48
  %945 = fsub float %816, %342, !dbg !48
  %946 = fsub float %817, %342, !dbg !48
  %947 = fsub float %818, %342, !dbg !48
  %948 = fsub float %819, %342, !dbg !48
  %949 = fsub float %826, %342, !dbg !48
  %950 = fsub float %827, %342, !dbg !48
  %951 = fsub float %828, %342, !dbg !48
  %952 = fsub float %829, %342, !dbg !48
  %953 = fsub float %836, %342, !dbg !48
  %954 = fsub float %837, %342, !dbg !48
  %955 = fsub float %838, %342, !dbg !48
  %956 = fsub float %839, %342, !dbg !48
  %957 = fsub float %846, %342, !dbg !48
  %958 = fsub float %847, %342, !dbg !48
  %959 = fsub float %848, %342, !dbg !48
  %960 = fsub float %849, %342, !dbg !48
  %961 = fsub float %856, %342, !dbg !48
  %962 = fsub float %857, %342, !dbg !48
  %963 = fsub float %858, %342, !dbg !48
  %964 = fsub float %859, %342, !dbg !48
  %965 = fsub float %866, %342, !dbg !48
  %966 = fsub float %867, %342, !dbg !48
  %967 = fsub float %868, %342, !dbg !48
  %968 = fsub float %869, %342, !dbg !48
  %969 = fsub float %876, %342, !dbg !48
  %970 = fsub float %877, %342, !dbg !48
  %971 = fsub float %878, %342, !dbg !48
  %972 = fsub float %879, %342, !dbg !48
  %973 = fsub float %886, %342, !dbg !48
  %974 = fsub float %887, %342, !dbg !48
  %975 = fsub float %888, %342, !dbg !48
  %976 = fsub float %889, %342, !dbg !48
  %977 = fsub float %896, %342, !dbg !48
  %978 = fsub float %897, %342, !dbg !48
  %979 = fsub float %898, %342, !dbg !48
  %980 = fsub float %899, %342, !dbg !48
  %981 = fmul float %676, %917, !dbg !49
  %982 = fmul float %676, %918, !dbg !49
  %983 = fmul float %676, %919, !dbg !49
  %984 = fmul float %676, %920, !dbg !49
  %985 = fmul float %676, %921, !dbg !49
  %986 = fmul float %676, %922, !dbg !49
  %987 = fmul float %676, %923, !dbg !49
  %988 = fmul float %676, %924, !dbg !49
  %989 = fmul float %676, %925, !dbg !49
  %990 = fmul float %676, %926, !dbg !49
  %991 = fmul float %676, %927, !dbg !49
  %992 = fmul float %676, %928, !dbg !49
  %993 = fmul float %676, %929, !dbg !49
  %994 = fmul float %676, %930, !dbg !49
  %995 = fmul float %676, %931, !dbg !49
  %996 = fmul float %676, %932, !dbg !49
  %997 = fmul float %676, %933, !dbg !49
  %998 = fmul float %676, %934, !dbg !49
  %999 = fmul float %676, %935, !dbg !49
  %1000 = fmul float %676, %936, !dbg !49
  %1001 = fmul float %676, %937, !dbg !49
  %1002 = fmul float %676, %938, !dbg !49
  %1003 = fmul float %676, %939, !dbg !49
  %1004 = fmul float %676, %940, !dbg !49
  %1005 = fmul float %676, %941, !dbg !49
  %1006 = fmul float %676, %942, !dbg !49
  %1007 = fmul float %676, %943, !dbg !49
  %1008 = fmul float %676, %944, !dbg !49
  %1009 = fmul float %676, %945, !dbg !49
  %1010 = fmul float %676, %946, !dbg !49
  %1011 = fmul float %676, %947, !dbg !49
  %1012 = fmul float %676, %948, !dbg !49
  %1013 = fmul float %676, %949, !dbg !49
  %1014 = fmul float %676, %950, !dbg !49
  %1015 = fmul float %676, %951, !dbg !49
  %1016 = fmul float %676, %952, !dbg !49
  %1017 = fmul float %676, %953, !dbg !49
  %1018 = fmul float %676, %954, !dbg !49
  %1019 = fmul float %676, %955, !dbg !49
  %1020 = fmul float %676, %956, !dbg !49
  %1021 = fmul float %676, %957, !dbg !49
  %1022 = fmul float %676, %958, !dbg !49
  %1023 = fmul float %676, %959, !dbg !49
  %1024 = fmul float %676, %960, !dbg !49
  %1025 = fmul float %676, %961, !dbg !49
  %1026 = fmul float %676, %962, !dbg !49
  %1027 = fmul float %676, %963, !dbg !49
  %1028 = fmul float %676, %964, !dbg !49
  %1029 = fmul float %676, %965, !dbg !49
  %1030 = fmul float %676, %966, !dbg !49
  %1031 = fmul float %676, %967, !dbg !49
  %1032 = fmul float %676, %968, !dbg !49
  %1033 = fmul float %676, %969, !dbg !49
  %1034 = fmul float %676, %970, !dbg !49
  %1035 = fmul float %676, %971, !dbg !49
  %1036 = fmul float %676, %972, !dbg !49
  %1037 = fmul float %676, %973, !dbg !49
  %1038 = fmul float %676, %974, !dbg !49
  %1039 = fmul float %676, %975, !dbg !49
  %1040 = fmul float %676, %976, !dbg !49
  %1041 = fmul float %676, %977, !dbg !49
  %1042 = fmul float %676, %978, !dbg !49
  %1043 = fmul float %676, %979, !dbg !49
  %1044 = fmul float %676, %980, !dbg !49
  %1045 = bitcast float %981 to i32, !dbg !46
  %1046 = bitcast float %982 to i32, !dbg !46
  %1047 = bitcast float %983 to i32, !dbg !46
  %1048 = bitcast float %984 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1045, i32 %1046, i32 %1047, i32 %1048, ptr addrspace(1) %901, i1 %740) #7, !dbg !46
  %1049 = bitcast float %985 to i32, !dbg !46
  %1050 = bitcast float %986 to i32, !dbg !46
  %1051 = bitcast float %987 to i32, !dbg !46
  %1052 = bitcast float %988 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1049, i32 %1050, i32 %1051, i32 %1052, ptr addrspace(1) %902, i1 %750) #7, !dbg !46
  %1053 = bitcast float %989 to i32, !dbg !46
  %1054 = bitcast float %990 to i32, !dbg !46
  %1055 = bitcast float %991 to i32, !dbg !46
  %1056 = bitcast float %992 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1053, i32 %1054, i32 %1055, i32 %1056, ptr addrspace(1) %903, i1 %760) #7, !dbg !46
  %1057 = bitcast float %993 to i32, !dbg !46
  %1058 = bitcast float %994 to i32, !dbg !46
  %1059 = bitcast float %995 to i32, !dbg !46
  %1060 = bitcast float %996 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1057, i32 %1058, i32 %1059, i32 %1060, ptr addrspace(1) %904, i1 %770) #7, !dbg !46
  %1061 = bitcast float %997 to i32, !dbg !46
  %1062 = bitcast float %998 to i32, !dbg !46
  %1063 = bitcast float %999 to i32, !dbg !46
  %1064 = bitcast float %1000 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1061, i32 %1062, i32 %1063, i32 %1064, ptr addrspace(1) %905, i1 %780) #7, !dbg !46
  %1065 = bitcast float %1001 to i32, !dbg !46
  %1066 = bitcast float %1002 to i32, !dbg !46
  %1067 = bitcast float %1003 to i32, !dbg !46
  %1068 = bitcast float %1004 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1065, i32 %1066, i32 %1067, i32 %1068, ptr addrspace(1) %906, i1 %790) #7, !dbg !46
  %1069 = bitcast float %1005 to i32, !dbg !46
  %1070 = bitcast float %1006 to i32, !dbg !46
  %1071 = bitcast float %1007 to i32, !dbg !46
  %1072 = bitcast float %1008 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1069, i32 %1070, i32 %1071, i32 %1072, ptr addrspace(1) %907, i1 %800) #7, !dbg !46
  %1073 = bitcast float %1009 to i32, !dbg !46
  %1074 = bitcast float %1010 to i32, !dbg !46
  %1075 = bitcast float %1011 to i32, !dbg !46
  %1076 = bitcast float %1012 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1073, i32 %1074, i32 %1075, i32 %1076, ptr addrspace(1) %908, i1 %810) #7, !dbg !46
  %1077 = bitcast float %1013 to i32, !dbg !46
  %1078 = bitcast float %1014 to i32, !dbg !46
  %1079 = bitcast float %1015 to i32, !dbg !46
  %1080 = bitcast float %1016 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1077, i32 %1078, i32 %1079, i32 %1080, ptr addrspace(1) %909, i1 %820) #7, !dbg !46
  %1081 = bitcast float %1017 to i32, !dbg !46
  %1082 = bitcast float %1018 to i32, !dbg !46
  %1083 = bitcast float %1019 to i32, !dbg !46
  %1084 = bitcast float %1020 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1081, i32 %1082, i32 %1083, i32 %1084, ptr addrspace(1) %910, i1 %830) #7, !dbg !46
  %1085 = bitcast float %1021 to i32, !dbg !46
  %1086 = bitcast float %1022 to i32, !dbg !46
  %1087 = bitcast float %1023 to i32, !dbg !46
  %1088 = bitcast float %1024 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1085, i32 %1086, i32 %1087, i32 %1088, ptr addrspace(1) %911, i1 %840) #7, !dbg !46
  %1089 = bitcast float %1025 to i32, !dbg !46
  %1090 = bitcast float %1026 to i32, !dbg !46
  %1091 = bitcast float %1027 to i32, !dbg !46
  %1092 = bitcast float %1028 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1089, i32 %1090, i32 %1091, i32 %1092, ptr addrspace(1) %912, i1 %850) #7, !dbg !46
  %1093 = bitcast float %1029 to i32, !dbg !46
  %1094 = bitcast float %1030 to i32, !dbg !46
  %1095 = bitcast float %1031 to i32, !dbg !46
  %1096 = bitcast float %1032 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1093, i32 %1094, i32 %1095, i32 %1096, ptr addrspace(1) %913, i1 %860) #7, !dbg !46
  %1097 = bitcast float %1033 to i32, !dbg !46
  %1098 = bitcast float %1034 to i32, !dbg !46
  %1099 = bitcast float %1035 to i32, !dbg !46
  %1100 = bitcast float %1036 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1097, i32 %1098, i32 %1099, i32 %1100, ptr addrspace(1) %914, i1 %870) #7, !dbg !46
  %1101 = bitcast float %1037 to i32, !dbg !46
  %1102 = bitcast float %1038 to i32, !dbg !46
  %1103 = bitcast float %1039 to i32, !dbg !46
  %1104 = bitcast float %1040 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1101, i32 %1102, i32 %1103, i32 %1104, ptr addrspace(1) %915, i1 %880) #7, !dbg !46
  %1105 = bitcast float %1041 to i32, !dbg !46
  %1106 = bitcast float %1042 to i32, !dbg !46
  %1107 = bitcast float %1043 to i32, !dbg !46
  %1108 = bitcast float %1044 to i32, !dbg !46
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %1105, i32 %1106, i32 %1107, i32 %1108, ptr addrspace(1) %916, i1 %890) #7, !dbg !46
  %1109 = add i32 %717, 16384, !dbg !43
  %1110 = icmp slt i32 %1109, %2, !dbg !43
  br i1 %1110, label %716, label %._crit_edge10, !dbg !43

._crit_edge10:                                    ; preds = %716, %__nv_sqrtf.exit
  ret void, !dbg !50
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: convergent nocallback nounwind memory(inaccessiblemem: readwrite)
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32) #2

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #3

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.div.full(float, float) #4

declare i32 @__nvvm_reflect(ptr) local_unnamed_addr #5

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.sqrt.rn.ftz.f(float) #4

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.sqrt.approx.ftz.f(float) #4

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.sqrt.rn.f(float) #4

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.sqrt.approx.f(float) #4

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>) #6

attributes #0 = { nounwind "nvvm.reqntid"="256" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nounwind memory(inaccessiblemem: readwrite) }
attributes #3 = { convergent nocallback nounwind }
attributes #4 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none) }
attributes #5 = { "disable-tail-calls"="false" "frame-pointer"="all" "less-precise-fpmad"="false" "no-infs-fp-math"="false" "no-nans-fp-math"="false" "stack-protector-buffer-size"="8" "unsafe-fp-math"="false" "use-soft-float"="false" }
attributes #6 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}
!llvm.ident = !{!4}
!nvvmir.version = !{!5}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "_triton.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_040_layernorm")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 1}
!4 = !{!"clang version 3.8.0 (tags/RELEASE_380/final)"}
!5 = !{i32 2, i32 0}
!6 = distinct !DISubprogram(name: "layer_norm_kernel", linkageName: "layer_norm_kernel", scope: !1, file: !1, line: 13, type: !7, scopeLine: 13, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!7 = !DISubroutineType(cc: DW_CC_normal, types: !8)
!8 = !{null, !9, !9, !11, !12, !12}
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !10, size: 64, dwarfAddressSpace: 1)
!10 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!11 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!12 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !13, size: 64, dwarfAddressSpace: 1)
!13 = !DIBasicType(name: "unknown_type", encoding: DW_ATE_signed)
!14 = !DILocation(line: 14, column: 11, scope: !6)
!15 = !DILocation(line: 15, column: 12, scope: !6)
!16 = !DILocation(line: 19, column: 26, scope: !6)
!17 = !DILocation(line: 17, column: 5, scope: !6)
!18 = !DILocation(line: 18, column: 16, scope: !6)
!19 = !DILocation(line: 19, column: 18, scope: !6)
!20 = !DILocation(line: 19, column: 9, scope: !6)
!21 = !DILocation(line: 287, column: 12, scope: !22, inlinedAt: !24)
!22 = distinct !DILexicalBlockFile(scope: !6, file: !23, discriminator: 0)
!23 = !DIFile(filename: "standard.py", directory: "/home/pedro/.mb-jobs/.mb/envs/bench/.pixi/envs/bench/lib/python3.14/site-packages/triton/language")
!24 = !DILocation(line: 314, column: 12, scope: !22, inlinedAt: !25)
!25 = !DILocation(line: 20, column: 12, scope: !26)
!26 = distinct !DILexicalBlockFile(scope: !6, file: !1, discriminator: 0)
!27 = !DILocation(line: 20, column: 12, scope: !6)
!28 = !DILocation(line: 22, column: 5, scope: !6)
!29 = !DILocation(line: 23, column: 16, scope: !6)
!30 = !DILocation(line: 24, column: 13, scope: !6)
!31 = !DILocation(line: 24, column: 21, scope: !6)
!32 = !DILocation(line: 25, column: 35, scope: !6)
!33 = !DILocation(line: 25, column: 20, scope: !6)
!34 = !DILocation(line: 25, column: 9, scope: !6)
!35 = !DILocation(line: 287, column: 12, scope: !22, inlinedAt: !36)
!36 = !DILocation(line: 314, column: 12, scope: !22, inlinedAt: !37)
!37 = !DILocation(line: 26, column: 24, scope: !26)
!38 = !DILocation(line: 21, column: 15, scope: !6)
!39 = !DILocation(line: 26, column: 24, scope: !6)
!40 = !DILocation(line: 26, column: 16, scope: !6)
!41 = !DILocation(line: 26, column: 12, scope: !6)
!42 = !DILocation(line: 30, column: 18, scope: !6)
!43 = !DILocation(line: 27, column: 5, scope: !6)
!44 = !DILocation(line: 28, column: 16, scope: !6)
!45 = !DILocation(line: 29, column: 21, scope: !6)
!46 = !DILocation(line: 30, column: 9, scope: !6)
!47 = !DILocation(line: 29, column: 13, scope: !6)
!48 = !DILocation(line: 30, column: 47, scope: !6)
!49 = !DILocation(line: 30, column: 46, scope: !6)
!50 = !DILocation(line: 13, column: 1, scope: !6)
