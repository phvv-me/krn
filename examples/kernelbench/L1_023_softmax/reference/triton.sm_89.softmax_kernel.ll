; triton 3.9.0 on an RTX 4090: the LLVM IR of its cache and nvdisasm of its cubin, 2026-11-15
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"

@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 16

; Function Attrs: nounwind
define ptx_kernel void @softmax_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, ptr addrspace(1) nofree readnone captures(none) %3, ptr addrspace(1) nofree readnone captures(none) %4) local_unnamed_addr #0 !dbg !4 {
  %6 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %7 = mul i32 %2, %6, !dbg !12
  %8 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %9 = shl nuw nsw i32 %8, 2, !dbg !13
  %10 = and i32 %9, 1020, !dbg !13
  %11 = or disjoint i32 %10, 1024, !dbg !13
  %12 = or disjoint i32 %10, 2048, !dbg !13
  %13 = or i32 %9, 3072, !dbg !13
  %14 = sext i32 %7 to i64, !dbg !14
  %15 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %14, !dbg !14
  %16 = icmp sgt i32 %2, 0, !dbg !15
  br i1 %16, label %.lr.ph, label %._crit_edge7, !dbg !15

.lr.ph:                                           ; preds = %5
  %17 = zext nneg i32 %10 to i64
  %18 = zext nneg i32 %11 to i64
  %19 = zext nneg i32 %12 to i64
  %20 = zext nneg i32 %13 to i64
  %21 = lshr i32 %8, 3
  %22 = and i32 %21, 28
  %23 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %22
  %24 = and i32 %9, 28
  %25 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %24
  br label %26, !dbg !15

26:                                               ; preds = %.lr.ph, %26
  %27 = phi float [ 0.000000e+00, %.lr.ph ], [ %239, %26 ]
  %28 = phi float [ -inf, %.lr.ph ], [ %142, %26 ]
  %29 = phi i32 [ 0, %.lr.ph ], [ %240, %26 ]
  %30 = or disjoint i32 %29, %10, !dbg !16
  %31 = or disjoint i32 %29, %11, !dbg !16
  %32 = or disjoint i32 %29, %12, !dbg !16
  %33 = or disjoint i32 %29, %13, !dbg !16
  %34 = icmp slt i32 %30, %2, !dbg !16
  %35 = icmp slt i32 %31, %2, !dbg !16
  %36 = icmp slt i32 %32, %2, !dbg !16
  %37 = icmp slt i32 %33, %2, !dbg !16
  %38 = sext i32 %29 to i64, !dbg !14
  %39 = getelementptr [4 x i8], ptr addrspace(1) %15, i64 %38, !dbg !14
  %40 = getelementptr [4 x i8], ptr addrspace(1) %39, i64 %17, !dbg !14
  %41 = getelementptr [4 x i8], ptr addrspace(1) %39, i64 %18, !dbg !14
  %42 = getelementptr [4 x i8], ptr addrspace(1) %39, i64 %19, !dbg !14
  %43 = getelementptr [4 x i8], ptr addrspace(1) %39, i64 %20, !dbg !14
  %44 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %40, i1 %34) #7, !dbg !17
  %45 = extractvalue { i32, i32, i32, i32 } %44, 0, !dbg !17
  %46 = extractvalue { i32, i32, i32, i32 } %44, 1, !dbg !17
  %47 = extractvalue { i32, i32, i32, i32 } %44, 2, !dbg !17
  %48 = extractvalue { i32, i32, i32, i32 } %44, 3, !dbg !17
  %49 = bitcast i32 %45 to float, !dbg !17
  %50 = bitcast i32 %46 to float, !dbg !17
  %51 = bitcast i32 %47 to float, !dbg !17
  %52 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %41, i1 %35) #7, !dbg !17
  %53 = extractvalue { i32, i32, i32, i32 } %52, 0, !dbg !17
  %54 = extractvalue { i32, i32, i32, i32 } %52, 1, !dbg !17
  %55 = extractvalue { i32, i32, i32, i32 } %52, 2, !dbg !17
  %56 = extractvalue { i32, i32, i32, i32 } %52, 3, !dbg !17
  %57 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %42, i1 %36) #7, !dbg !17
  %58 = extractvalue { i32, i32, i32, i32 } %57, 0, !dbg !17
  %59 = extractvalue { i32, i32, i32, i32 } %57, 1, !dbg !17
  %60 = extractvalue { i32, i32, i32, i32 } %57, 2, !dbg !17
  %61 = extractvalue { i32, i32, i32, i32 } %57, 3, !dbg !17
  %62 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %43, i1 %37) #7, !dbg !17
  %63 = extractvalue { i32, i32, i32, i32 } %62, 0, !dbg !17
  %64 = extractvalue { i32, i32, i32, i32 } %62, 1, !dbg !17
  %65 = extractvalue { i32, i32, i32, i32 } %62, 2, !dbg !17
  %66 = extractvalue { i32, i32, i32, i32 } %62, 3, !dbg !17
  %67 = bitcast i32 %66 to float, !dbg !17
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !18
  %68 = tail call float @llvm.maxnum.f32(float %49, float %50), !dbg !23
  %69 = insertelement <4 x i32> poison, i32 %48, i64 0, !dbg !17
  %70 = insertelement <4 x i32> %69, i32 %53, i64 1, !dbg !17
  %71 = insertelement <4 x i32> %70, i32 %54, i64 2, !dbg !17
  %72 = insertelement <4 x i32> %71, i32 %55, i64 3, !dbg !17
  %73 = bitcast <4 x i32> %72 to <4 x float>, !dbg !17
  %74 = insertelement <8 x i32> poison, i32 %56, i64 0, !dbg !17
  %75 = insertelement <8 x i32> %74, i32 %58, i64 1, !dbg !17
  %76 = insertelement <8 x i32> %75, i32 %59, i64 2, !dbg !17
  %77 = insertelement <8 x i32> %76, i32 %60, i64 3, !dbg !17
  %78 = insertelement <8 x i32> %77, i32 %61, i64 4, !dbg !17
  %79 = insertelement <8 x i32> %78, i32 %63, i64 5, !dbg !17
  %80 = insertelement <8 x i32> %79, i32 %64, i64 6, !dbg !17
  %81 = insertelement <8 x i32> %80, i32 %65, i64 7, !dbg !17
  %82 = bitcast <8 x i32> %81 to <8 x float>, !dbg !17
  %83 = bitcast i32 %48 to float, !dbg !23
  %84 = tail call float @llvm.maxnum.f32(float %51, float %83), !dbg !23
  %85 = bitcast i32 %53 to float, !dbg !23
  %86 = bitcast i32 %54 to float, !dbg !23
  %87 = tail call float @llvm.maxnum.f32(float %85, float %86), !dbg !23
  %88 = bitcast i32 %56 to float, !dbg !23
  %89 = bitcast i32 %55 to float, !dbg !23
  %90 = tail call float @llvm.maxnum.f32(float %89, float %88), !dbg !23
  %91 = bitcast i32 %58 to float, !dbg !23
  %92 = bitcast i32 %59 to float, !dbg !23
  %93 = tail call float @llvm.maxnum.f32(float %91, float %92), !dbg !23
  %94 = bitcast i32 %60 to float, !dbg !23
  %95 = bitcast i32 %61 to float, !dbg !23
  %96 = tail call float @llvm.maxnum.f32(float %94, float %95), !dbg !23
  %97 = bitcast i32 %63 to float, !dbg !23
  %98 = bitcast i32 %64 to float, !dbg !23
  %99 = tail call float @llvm.maxnum.f32(float %97, float %98), !dbg !23
  %100 = bitcast i32 %65 to float, !dbg !23
  %101 = tail call float @llvm.maxnum.f32(float %100, float %67), !dbg !23
  %102 = tail call float @llvm.maxnum.f32(float %68, float %84), !dbg !23
  %103 = tail call float @llvm.maxnum.f32(float %87, float %90), !dbg !23
  %104 = tail call float @llvm.maxnum.f32(float %93, float %96), !dbg !23
  %105 = tail call float @llvm.maxnum.f32(float %99, float %101), !dbg !23
  %106 = tail call float @llvm.maxnum.f32(float %102, float %103), !dbg !23
  %107 = tail call float @llvm.maxnum.f32(float %104, float %105), !dbg !23
  %108 = tail call float @llvm.maxnum.f32(float %106, float %107), !dbg !23
  %109 = bitcast float %108 to i32, !dbg !18
  %110 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %109, i32 16, i32 31), !dbg !18
  %111 = bitcast i32 %110 to float, !dbg !18
  %112 = tail call float @llvm.maxnum.f32(float %108, float %111), !dbg !23
  %113 = bitcast float %112 to i32, !dbg !18
  %114 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %113, i32 8, i32 31), !dbg !18
  %115 = bitcast i32 %114 to float, !dbg !18
  %116 = tail call float @llvm.maxnum.f32(float %112, float %115), !dbg !23
  %117 = bitcast float %116 to i32, !dbg !18
  %118 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %117, i32 4, i32 31), !dbg !18
  %119 = bitcast i32 %118 to float, !dbg !18
  %120 = tail call float @llvm.maxnum.f32(float %116, float %119), !dbg !23
  %121 = bitcast float %120 to i32, !dbg !18
  %122 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %121, i32 2, i32 31), !dbg !18
  %123 = bitcast i32 %122 to float, !dbg !18
  %124 = tail call float @llvm.maxnum.f32(float %120, float %123), !dbg !23
  %125 = bitcast float %124 to i32, !dbg !18
  %126 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %125, i32 1, i32 31), !dbg !18
  %127 = bitcast i32 %126 to float, !dbg !18
  %128 = tail call float @llvm.maxnum.f32(float %124, float %127), !dbg !23
  store float %128, ptr addrspace(3) %23, align 4, !dbg !18
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !18
  %129 = load i32, ptr addrspace(3) %25, align 4, !dbg !18
  %130 = bitcast i32 %129 to float, !dbg !18
  %131 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %129, i32 4, i32 31), !dbg !18
  %132 = bitcast i32 %131 to float, !dbg !18
  %133 = tail call float @llvm.maxnum.f32(float %130, float %132), !dbg !23
  %134 = bitcast float %133 to i32, !dbg !18
  %135 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %134, i32 2, i32 31), !dbg !18
  %136 = bitcast i32 %135 to float, !dbg !18
  %137 = tail call float @llvm.maxnum.f32(float %133, float %136), !dbg !23
  %138 = bitcast float %137 to i32, !dbg !18
  %139 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %138, i32 1, i32 31), !dbg !18
  %140 = bitcast i32 %139 to float, !dbg !18
  %141 = tail call float @llvm.maxnum.f32(float %137, float %140), !dbg !23
  %142 = tail call float @llvm.maxnum.f32(float %28, float %141), !dbg !24
  %143 = insertelement <16 x float> poison, float %28, i64 0, !dbg !25
  %144 = insertelement <16 x float> %143, float %49, i64 1, !dbg !25
  %145 = insertelement <16 x float> %144, float %50, i64 2, !dbg !25
  %146 = insertelement <16 x float> %145, float %51, i64 3, !dbg !25
  %147 = shufflevector <8 x float> %82, <8 x float> poison, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !25
  %148 = shufflevector <16 x float> %146, <16 x float> %147, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison, i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22, i32 23>, !dbg !25
  %149 = shufflevector <4 x float> %73, <4 x float> poison, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !25
  %150 = shufflevector <16 x float> %148, <16 x float> %149, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 16, i32 17, i32 18, i32 19, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>, !dbg !25
  %151 = insertelement <16 x float> poison, float %142, i64 0, !dbg !25
  %152 = shufflevector <16 x float> %151, <16 x float> poison, <16 x i32> zeroinitializer, !dbg !25
  %153 = fsub <16 x float> %150, %152, !dbg !25
  %154 = fmul <16 x float> %153, splat (float f0x3FB8AA3B), !dbg !26
  %155 = extractelement <16 x float> %154, i64 0, !dbg !26
  %156 = tail call float @llvm.nvvm.ex2.approx.f32(float %155), !dbg !26
  %157 = fmul float %27, %156, !dbg !27
  %158 = fsub float %67, %142, !dbg !28
  %159 = extractelement <16 x float> %154, i64 1, !dbg !29
  %160 = tail call float @llvm.nvvm.ex2.approx.f32(float %159), !dbg !29
  %161 = extractelement <16 x float> %154, i64 2, !dbg !29
  %162 = tail call float @llvm.nvvm.ex2.approx.f32(float %161), !dbg !29
  %163 = extractelement <16 x float> %154, i64 3, !dbg !29
  %164 = tail call float @llvm.nvvm.ex2.approx.f32(float %163), !dbg !29
  %165 = extractelement <16 x float> %154, i64 4, !dbg !29
  %166 = tail call float @llvm.nvvm.ex2.approx.f32(float %165), !dbg !29
  %167 = extractelement <16 x float> %154, i64 5, !dbg !29
  %168 = tail call float @llvm.nvvm.ex2.approx.f32(float %167), !dbg !29
  %169 = extractelement <16 x float> %154, i64 6, !dbg !29
  %170 = tail call float @llvm.nvvm.ex2.approx.f32(float %169), !dbg !29
  %171 = extractelement <16 x float> %154, i64 7, !dbg !29
  %172 = tail call float @llvm.nvvm.ex2.approx.f32(float %171), !dbg !29
  %173 = extractelement <16 x float> %154, i64 8, !dbg !29
  %174 = tail call float @llvm.nvvm.ex2.approx.f32(float %173), !dbg !29
  %175 = extractelement <16 x float> %154, i64 9, !dbg !29
  %176 = tail call float @llvm.nvvm.ex2.approx.f32(float %175), !dbg !29
  %177 = extractelement <16 x float> %154, i64 10, !dbg !29
  %178 = tail call float @llvm.nvvm.ex2.approx.f32(float %177), !dbg !29
  %179 = extractelement <16 x float> %154, i64 11, !dbg !29
  %180 = tail call float @llvm.nvvm.ex2.approx.f32(float %179), !dbg !29
  %181 = extractelement <16 x float> %154, i64 12, !dbg !29
  %182 = tail call float @llvm.nvvm.ex2.approx.f32(float %181), !dbg !29
  %183 = extractelement <16 x float> %154, i64 13, !dbg !29
  %184 = tail call float @llvm.nvvm.ex2.approx.f32(float %183), !dbg !29
  %185 = extractelement <16 x float> %154, i64 14, !dbg !29
  %186 = tail call float @llvm.nvvm.ex2.approx.f32(float %185), !dbg !29
  %187 = extractelement <16 x float> %154, i64 15, !dbg !29
  %188 = tail call float @llvm.nvvm.ex2.approx.f32(float %187), !dbg !29
  %189 = fmul float %158, f0x3FB8AA3B, !dbg !29
  %190 = tail call float @llvm.nvvm.ex2.approx.f32(float %189), !dbg !29
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !30
  %191 = fadd float %160, %162, !dbg !32
  %192 = fadd float %164, %166, !dbg !32
  %193 = fadd float %168, %170, !dbg !32
  %194 = fadd float %172, %174, !dbg !32
  %195 = fadd float %176, %178, !dbg !32
  %196 = fadd float %180, %182, !dbg !32
  %197 = fadd float %184, %186, !dbg !32
  %198 = fadd float %188, %190, !dbg !32
  %199 = fadd float %191, %192, !dbg !32
  %200 = fadd float %193, %194, !dbg !32
  %201 = fadd float %195, %196, !dbg !32
  %202 = fadd float %197, %198, !dbg !32
  %203 = fadd float %199, %200, !dbg !32
  %204 = fadd float %201, %202, !dbg !32
  %205 = fadd float %203, %204, !dbg !32
  %206 = bitcast float %205 to i32, !dbg !30
  %207 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %206, i32 16, i32 31), !dbg !30
  %208 = bitcast i32 %207 to float, !dbg !30
  %209 = fadd float %205, %208, !dbg !32
  %210 = bitcast float %209 to i32, !dbg !30
  %211 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %210, i32 8, i32 31), !dbg !30
  %212 = bitcast i32 %211 to float, !dbg !30
  %213 = fadd float %209, %212, !dbg !32
  %214 = bitcast float %213 to i32, !dbg !30
  %215 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %214, i32 4, i32 31), !dbg !30
  %216 = bitcast i32 %215 to float, !dbg !30
  %217 = fadd float %213, %216, !dbg !32
  %218 = bitcast float %217 to i32, !dbg !30
  %219 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %218, i32 2, i32 31), !dbg !30
  %220 = bitcast i32 %219 to float, !dbg !30
  %221 = fadd float %217, %220, !dbg !32
  %222 = bitcast float %221 to i32, !dbg !30
  %223 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %222, i32 1, i32 31), !dbg !30
  %224 = bitcast i32 %223 to float, !dbg !30
  %225 = fadd float %221, %224, !dbg !32
  store float %225, ptr addrspace(3) %23, align 4, !dbg !30
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !30
  %226 = load i32, ptr addrspace(3) %25, align 4, !dbg !30
  %227 = bitcast i32 %226 to float, !dbg !30
  %228 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %226, i32 4, i32 31), !dbg !30
  %229 = bitcast i32 %228 to float, !dbg !30
  %230 = fadd float %227, %229, !dbg !32
  %231 = bitcast float %230 to i32, !dbg !30
  %232 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %231, i32 2, i32 31), !dbg !30
  %233 = bitcast i32 %232 to float, !dbg !30
  %234 = fadd float %230, %233, !dbg !32
  %235 = bitcast float %234 to i32, !dbg !30
  %236 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %235, i32 1, i32 31), !dbg !30
  %237 = bitcast i32 %236 to float, !dbg !30
  %238 = fadd float %234, %237, !dbg !32
  %239 = fadd float %157, %238, !dbg !27
  %240 = add i32 %29, 4096, !dbg !15
  %241 = icmp slt i32 %240, %2, !dbg !15
  br i1 %241, label %26, label %.lr.ph6, !dbg !15

.lr.ph6:                                          ; preds = %26
  %242 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %14, !dbg !33
  %243 = zext nneg i32 %10 to i64
  %244 = zext nneg i32 %11 to i64
  %245 = zext nneg i32 %12 to i64
  %246 = zext nneg i32 %13 to i64
  br label %247, !dbg !34

247:                                              ; preds = %.lr.ph6, %247
  %248 = phi i32 [ 0, %.lr.ph6 ], [ %371, %247 ]
  %249 = or disjoint i32 %248, %10, !dbg !35
  %250 = or disjoint i32 %248, %11, !dbg !35
  %251 = or disjoint i32 %248, %12, !dbg !35
  %252 = or disjoint i32 %248, %13, !dbg !35
  %253 = icmp slt i32 %249, %2, !dbg !35
  %254 = icmp slt i32 %250, %2, !dbg !35
  %255 = icmp slt i32 %251, %2, !dbg !35
  %256 = icmp slt i32 %252, %2, !dbg !35
  %257 = sext i32 %248 to i64, !dbg !36
  %258 = getelementptr [4 x i8], ptr addrspace(1) %15, i64 %257, !dbg !36
  %259 = getelementptr [4 x i8], ptr addrspace(1) %258, i64 %243, !dbg !36
  %260 = getelementptr [4 x i8], ptr addrspace(1) %258, i64 %244, !dbg !36
  %261 = getelementptr [4 x i8], ptr addrspace(1) %258, i64 %245, !dbg !36
  %262 = getelementptr [4 x i8], ptr addrspace(1) %258, i64 %246, !dbg !36
  %263 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %259, i1 %253) #7, !dbg !37
  %264 = extractvalue { i32, i32, i32, i32 } %263, 0, !dbg !37
  %265 = extractvalue { i32, i32, i32, i32 } %263, 1, !dbg !37
  %266 = extractvalue { i32, i32, i32, i32 } %263, 2, !dbg !37
  %267 = extractvalue { i32, i32, i32, i32 } %263, 3, !dbg !37
  %268 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %260, i1 %254) #7, !dbg !37
  %269 = extractvalue { i32, i32, i32, i32 } %268, 0, !dbg !37
  %270 = extractvalue { i32, i32, i32, i32 } %268, 1, !dbg !37
  %271 = extractvalue { i32, i32, i32, i32 } %268, 2, !dbg !37
  %272 = extractvalue { i32, i32, i32, i32 } %268, 3, !dbg !37
  %273 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %261, i1 %255) #7, !dbg !37
  %274 = extractvalue { i32, i32, i32, i32 } %273, 0, !dbg !37
  %275 = extractvalue { i32, i32, i32, i32 } %273, 1, !dbg !37
  %276 = extractvalue { i32, i32, i32, i32 } %273, 2, !dbg !37
  %277 = extractvalue { i32, i32, i32, i32 } %273, 3, !dbg !37
  %278 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 -8388608, i32 -8388608, i32 -8388608, i32 -8388608, ptr addrspace(1) %262, i1 %256) #7, !dbg !37
  %279 = extractvalue { i32, i32, i32, i32 } %278, 0, !dbg !37
  %280 = extractvalue { i32, i32, i32, i32 } %278, 1, !dbg !37
  %281 = extractvalue { i32, i32, i32, i32 } %278, 2, !dbg !37
  %282 = extractvalue { i32, i32, i32, i32 } %278, 3, !dbg !37
  %283 = getelementptr [4 x i8], ptr addrspace(1) %242, i64 %257, !dbg !33
  %284 = getelementptr [4 x i8], ptr addrspace(1) %283, i64 %243, !dbg !33
  %285 = getelementptr [4 x i8], ptr addrspace(1) %283, i64 %244, !dbg !33
  %286 = getelementptr [4 x i8], ptr addrspace(1) %283, i64 %245, !dbg !33
  %287 = getelementptr [4 x i8], ptr addrspace(1) %283, i64 %246, !dbg !33
  %288 = insertelement <16 x i32> poison, i32 %264, i64 0, !dbg !37
  %289 = insertelement <16 x i32> %288, i32 %265, i64 1, !dbg !37
  %290 = insertelement <16 x i32> %289, i32 %266, i64 2, !dbg !37
  %291 = insertelement <16 x i32> %290, i32 %267, i64 3, !dbg !37
  %292 = insertelement <16 x i32> %291, i32 %269, i64 4, !dbg !37
  %293 = insertelement <16 x i32> %292, i32 %270, i64 5, !dbg !37
  %294 = insertelement <16 x i32> %293, i32 %271, i64 6, !dbg !37
  %295 = insertelement <16 x i32> %294, i32 %272, i64 7, !dbg !37
  %296 = insertelement <16 x i32> %295, i32 %274, i64 8, !dbg !37
  %297 = insertelement <16 x i32> %296, i32 %275, i64 9, !dbg !37
  %298 = insertelement <16 x i32> %297, i32 %276, i64 10, !dbg !37
  %299 = insertelement <16 x i32> %298, i32 %277, i64 11, !dbg !37
  %300 = insertelement <16 x i32> %299, i32 %279, i64 12, !dbg !37
  %301 = insertelement <16 x i32> %300, i32 %280, i64 13, !dbg !37
  %302 = insertelement <16 x i32> %301, i32 %281, i64 14, !dbg !37
  %303 = insertelement <16 x i32> %302, i32 %282, i64 15, !dbg !37
  %304 = bitcast <16 x i32> %303 to <16 x float>, !dbg !37
  %305 = fsub <16 x float> %304, %152, !dbg !38
  %306 = fmul <16 x float> %305, splat (float f0x3FB8AA3B), !dbg !39
  %307 = extractelement <16 x float> %306, i64 0, !dbg !39
  %308 = tail call float @llvm.nvvm.ex2.approx.f32(float %307), !dbg !39
  %309 = extractelement <16 x float> %306, i64 1, !dbg !39
  %310 = tail call float @llvm.nvvm.ex2.approx.f32(float %309), !dbg !39
  %311 = extractelement <16 x float> %306, i64 2, !dbg !39
  %312 = tail call float @llvm.nvvm.ex2.approx.f32(float %311), !dbg !39
  %313 = extractelement <16 x float> %306, i64 3, !dbg !39
  %314 = tail call float @llvm.nvvm.ex2.approx.f32(float %313), !dbg !39
  %315 = extractelement <16 x float> %306, i64 4, !dbg !39
  %316 = tail call float @llvm.nvvm.ex2.approx.f32(float %315), !dbg !39
  %317 = extractelement <16 x float> %306, i64 5, !dbg !39
  %318 = tail call float @llvm.nvvm.ex2.approx.f32(float %317), !dbg !39
  %319 = extractelement <16 x float> %306, i64 6, !dbg !39
  %320 = tail call float @llvm.nvvm.ex2.approx.f32(float %319), !dbg !39
  %321 = extractelement <16 x float> %306, i64 7, !dbg !39
  %322 = tail call float @llvm.nvvm.ex2.approx.f32(float %321), !dbg !39
  %323 = extractelement <16 x float> %306, i64 8, !dbg !39
  %324 = tail call float @llvm.nvvm.ex2.approx.f32(float %323), !dbg !39
  %325 = extractelement <16 x float> %306, i64 9, !dbg !39
  %326 = tail call float @llvm.nvvm.ex2.approx.f32(float %325), !dbg !39
  %327 = extractelement <16 x float> %306, i64 10, !dbg !39
  %328 = tail call float @llvm.nvvm.ex2.approx.f32(float %327), !dbg !39
  %329 = extractelement <16 x float> %306, i64 11, !dbg !39
  %330 = tail call float @llvm.nvvm.ex2.approx.f32(float %329), !dbg !39
  %331 = extractelement <16 x float> %306, i64 12, !dbg !39
  %332 = tail call float @llvm.nvvm.ex2.approx.f32(float %331), !dbg !39
  %333 = extractelement <16 x float> %306, i64 13, !dbg !39
  %334 = tail call float @llvm.nvvm.ex2.approx.f32(float %333), !dbg !39
  %335 = extractelement <16 x float> %306, i64 14, !dbg !39
  %336 = tail call float @llvm.nvvm.ex2.approx.f32(float %335), !dbg !39
  %337 = extractelement <16 x float> %306, i64 15, !dbg !39
  %338 = tail call float @llvm.nvvm.ex2.approx.f32(float %337), !dbg !39
  %339 = tail call float @llvm.nvvm.div.full(float %308, float %239), !dbg !39
  %340 = tail call float @llvm.nvvm.div.full(float %310, float %239), !dbg !39
  %341 = tail call float @llvm.nvvm.div.full(float %312, float %239), !dbg !39
  %342 = tail call float @llvm.nvvm.div.full(float %314, float %239), !dbg !39
  %343 = tail call float @llvm.nvvm.div.full(float %316, float %239), !dbg !39
  %344 = tail call float @llvm.nvvm.div.full(float %318, float %239), !dbg !39
  %345 = tail call float @llvm.nvvm.div.full(float %320, float %239), !dbg !39
  %346 = tail call float @llvm.nvvm.div.full(float %322, float %239), !dbg !39
  %347 = tail call float @llvm.nvvm.div.full(float %324, float %239), !dbg !39
  %348 = tail call float @llvm.nvvm.div.full(float %326, float %239), !dbg !39
  %349 = tail call float @llvm.nvvm.div.full(float %328, float %239), !dbg !39
  %350 = tail call float @llvm.nvvm.div.full(float %330, float %239), !dbg !39
  %351 = tail call float @llvm.nvvm.div.full(float %332, float %239), !dbg !39
  %352 = tail call float @llvm.nvvm.div.full(float %334, float %239), !dbg !39
  %353 = tail call float @llvm.nvvm.div.full(float %336, float %239), !dbg !39
  %354 = tail call float @llvm.nvvm.div.full(float %338, float %239), !dbg !39
  %355 = bitcast float %339 to i32, !dbg !40
  %356 = bitcast float %340 to i32, !dbg !40
  %357 = bitcast float %341 to i32, !dbg !40
  %358 = bitcast float %342 to i32, !dbg !40
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %355, i32 %356, i32 %357, i32 %358, ptr addrspace(1) %284, i1 %253) #7, !dbg !40
  %359 = bitcast float %343 to i32, !dbg !40
  %360 = bitcast float %344 to i32, !dbg !40
  %361 = bitcast float %345 to i32, !dbg !40
  %362 = bitcast float %346 to i32, !dbg !40
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %359, i32 %360, i32 %361, i32 %362, ptr addrspace(1) %285, i1 %254) #7, !dbg !40
  %363 = bitcast float %347 to i32, !dbg !40
  %364 = bitcast float %348 to i32, !dbg !40
  %365 = bitcast float %349 to i32, !dbg !40
  %366 = bitcast float %350 to i32, !dbg !40
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %363, i32 %364, i32 %365, i32 %366, ptr addrspace(1) %286, i1 %255) #7, !dbg !40
  %367 = bitcast float %351 to i32, !dbg !40
  %368 = bitcast float %352 to i32, !dbg !40
  %369 = bitcast float %353 to i32, !dbg !40
  %370 = bitcast float %354 to i32, !dbg !40
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %367, i32 %368, i32 %369, i32 %370, ptr addrspace(1) %287, i1 %256) #7, !dbg !40
  %371 = add i32 %248, 4096, !dbg !34
  %372 = icmp slt i32 %371, %2, !dbg !34
  br i1 %372, label %247, label %._crit_edge7, !dbg !34

._crit_edge7:                                     ; preds = %247, %5
  ret void, !dbg !41
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.ex2.approx.f32(float) #2

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.div.full(float, float) #3

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #4

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.maxnum.f32(float, float) #5

; Function Attrs: convergent nocallback nounwind memory(inaccessiblemem: readwrite)
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32) #6

attributes #0 = { nounwind "nvvm.reqntid"="256" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { mustprogress nocallback nofree nosync nounwind willreturn memory(none) }
attributes #3 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none) }
attributes #4 = { convergent nocallback nounwind }
attributes #5 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #6 = { convergent nocallback nounwind memory(inaccessiblemem: readwrite) }
attributes #7 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "_triton.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_023_softmax")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 1}
!4 = distinct !DISubprogram(name: "softmax_kernel", linkageName: "softmax_kernel", scope: !1, file: !1, line: 13, type: !5, scopeLine: 13, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{null, !7, !7, !9, !10, !10}
!7 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !8, size: 64, dwarfAddressSpace: 1)
!8 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !11, size: 64, dwarfAddressSpace: 1)
!11 = !DIBasicType(name: "unknown_type", encoding: DW_ATE_signed)
!12 = !DILocation(line: 14, column: 11, scope: !4)
!13 = !DILocation(line: 15, column: 12, scope: !4)
!14 = !DILocation(line: 19, column: 21, scope: !4)
!15 = !DILocation(line: 18, column: 5, scope: !4)
!16 = !DILocation(line: 19, column: 54, scope: !4)
!17 = !DILocation(line: 19, column: 13, scope: !4)
!18 = !DILocation(line: 216, column: 16, scope: !19, inlinedAt: !21)
!19 = distinct !DILexicalBlockFile(scope: !4, file: !20, discriminator: 0)
!20 = !DIFile(filename: "standard.py", directory: "/home/pedro/.mb-jobs/.mb/envs/bench/.pixi/envs/bench/lib/python3.14/site-packages/triton/language")
!21 = !DILocation(line: 20, column: 31, scope: !22)
!22 = distinct !DILexicalBlockFile(scope: !4, file: !1, discriminator: 0)
!23 = !DILocation(line: 196, column: 12, scope: !19, inlinedAt: !18)
!24 = !DILocation(line: 20, column: 17, scope: !4)
!25 = !DILocation(line: 21, column: 24, scope: !4)
!26 = !DILocation(line: 21, column: 17, scope: !4)
!27 = !DILocation(line: 21, column: 13, scope: !4)
!28 = !DILocation(line: 21, column: 51, scope: !4)
!29 = !DILocation(line: 21, column: 44, scope: !4)
!30 = !DILocation(line: 314, column: 12, scope: !19, inlinedAt: !31)
!31 = !DILocation(line: 21, column: 37, scope: !22)
!32 = !DILocation(line: 287, column: 12, scope: !19, inlinedAt: !30)
!33 = !DILocation(line: 25, column: 18, scope: !4)
!34 = !DILocation(line: 23, column: 5, scope: !4)
!35 = !DILocation(line: 24, column: 54, scope: !4)
!36 = !DILocation(line: 24, column: 21, scope: !4)
!37 = !DILocation(line: 24, column: 13, scope: !4)
!38 = !DILocation(line: 25, column: 53, scope: !4)
!39 = !DILocation(line: 25, column: 46, scope: !4)
!40 = !DILocation(line: 25, column: 9, scope: !4)
!41 = !DILocation(line: 13, column: 1, scope: !4)
