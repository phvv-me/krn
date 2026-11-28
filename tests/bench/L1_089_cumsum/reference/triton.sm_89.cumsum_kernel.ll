; triton 3.9.0 on an RTX 4090: the LLVM IR of its cache and nvdisasm of its cubin, 2026-11-15
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"

@global_smem = external addrspace(3) global [0 x i8], align 16

; Function Attrs: nounwind
define ptx_kernel void @cumsum_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, ptr addrspace(1) nofree readnone captures(none) %3, ptr addrspace(1) nofree readnone captures(none) %4) local_unnamed_addr #0 !dbg !4 {
  %6 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %7 = mul i32 %2, %6, !dbg !12
  %8 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %9 = shl nuw nsw i32 %8, 2, !dbg !13
  %10 = and i32 %9, 508, !dbg !13
  %11 = sext i32 %7 to i64, !dbg !14
  %12 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %11, !dbg !14
  %13 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %11, !dbg !15
  %14 = icmp sgt i32 %2, 0, !dbg !16
  br i1 %14, label %.lr.ph, label %._crit_edge, !dbg !16

.lr.ph:                                           ; preds = %5
  %15 = and i32 %8, 31, !dbg !13
  %16 = lshr i32 %8, 5
  %17 = and i32 %16, 3
  %.not = icmp eq i32 %15, 0
  %18 = icmp samesign ugt i32 %15, 1
  %19 = icmp samesign ugt i32 %15, 3
  %20 = icmp samesign ugt i32 %15, 7
  %21 = icmp samesign ugt i32 %15, 15
  %22 = icmp eq i32 %15, 31
  %23 = getelementptr [4 x i8], ptr addrspace(3) @global_smem, i32 %17
  %24 = getelementptr i8, ptr addrspace(3) %23, i32 16
  %.not3 = icmp eq i32 %17, 0
  %25 = or i32 %17, %15
  %.not2 = icmp eq i32 %25, 0
  %26 = icmp samesign ugt i32 %17, 1
  %27 = icmp eq i32 %17, 3
  %28 = lshr i32 %8, 3
  %29 = and i32 %28, 12
  %30 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %29
  %31 = and i32 %9, 12
  %32 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %31
  br label %33, !dbg !16

33:                                               ; preds = %.lr.ph, %33
  %34 = phi float [ 0.000000e+00, %.lr.ph ], [ %210, %33 ]
  %35 = phi i32 [ 0, %.lr.ph ], [ %211, %33 ]
  %36 = or disjoint i32 %35, %10, !dbg !17
  %37 = or disjoint i32 %36, 512, !dbg !17
  %38 = icmp slt i32 %36, %2, !dbg !18
  %39 = icmp slt i32 %37, %2, !dbg !18
  %40 = sext i32 %36 to i64, !dbg !14
  %41 = getelementptr [4 x i8], ptr addrspace(1) %12, i64 %40, !dbg !14
  %42 = sext i32 %37 to i64, !dbg !14
  %43 = getelementptr [4 x i8], ptr addrspace(1) %12, i64 %42, !dbg !14
  %44 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %41, i1 %38) #4, !dbg !19
  %45 = extractvalue { i32, i32, i32, i32 } %44, 0, !dbg !19
  %46 = extractvalue { i32, i32, i32, i32 } %44, 1, !dbg !19
  %47 = extractvalue { i32, i32, i32, i32 } %44, 2, !dbg !19
  %48 = extractvalue { i32, i32, i32, i32 } %44, 3, !dbg !19
  %49 = bitcast i32 %45 to float, !dbg !19
  %50 = bitcast i32 %46 to float, !dbg !19
  %51 = bitcast i32 %47 to float, !dbg !19
  %52 = bitcast i32 %48 to float, !dbg !19
  %53 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, $4;\0A\09mov.u32 $1, $5;\0A\09mov.u32 $2, $6;\0A\09mov.u32 $3, $7;\0A\09@$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,r,r,r,r,l,b"(i32 0, i32 0, i32 0, i32 0, ptr addrspace(1) %43, i1 %39) #4, !dbg !19
  %54 = extractvalue { i32, i32, i32, i32 } %53, 0, !dbg !19
  %55 = extractvalue { i32, i32, i32, i32 } %53, 1, !dbg !19
  %56 = extractvalue { i32, i32, i32, i32 } %53, 2, !dbg !19
  %57 = extractvalue { i32, i32, i32, i32 } %53, 3, !dbg !19
  %58 = bitcast i32 %54 to float, !dbg !19
  %59 = bitcast i32 %55 to float, !dbg !19
  %60 = bitcast i32 %56 to float, !dbg !19
  %61 = bitcast i32 %57 to float, !dbg !19
  %62 = getelementptr [4 x i8], ptr addrspace(1) %13, i64 %40, !dbg !15
  %63 = getelementptr [4 x i8], ptr addrspace(1) %13, i64 %42, !dbg !15
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !20
  %64 = fadd float %49, %50, !dbg !25
  %65 = fadd float %64, %51, !dbg !25
  %66 = fadd float %65, %52, !dbg !25
  %67 = fadd float %58, %59, !dbg !25
  %68 = fadd float %67, %60, !dbg !25
  %69 = fadd float %68, %61, !dbg !25
  %70 = bitcast float %66 to i32, !dbg !20
  %71 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %70, i32 1, i32 0), !dbg !20
  %72 = bitcast i32 %71 to float, !dbg !20
  %73 = fadd float %66, %72, !dbg !25
  %74 = select i1 %.not, float %66, float %73, !dbg !20
  %75 = bitcast float %74 to i32, !dbg !20
  %76 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %75, i32 2, i32 0), !dbg !20
  %77 = bitcast i32 %76 to float, !dbg !20
  %78 = fadd float %74, %77, !dbg !25
  %79 = select i1 %18, float %78, float %74, !dbg !20
  %80 = bitcast float %79 to i32, !dbg !20
  %81 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %80, i32 4, i32 0), !dbg !20
  %82 = bitcast i32 %81 to float, !dbg !20
  %83 = fadd float %79, %82, !dbg !25
  %84 = select i1 %19, float %83, float %79, !dbg !20
  %85 = bitcast float %84 to i32, !dbg !20
  %86 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %85, i32 8, i32 0), !dbg !20
  %87 = bitcast i32 %86 to float, !dbg !20
  %88 = fadd float %84, %87, !dbg !25
  %89 = select i1 %20, float %88, float %84, !dbg !20
  %90 = bitcast float %89 to i32, !dbg !20
  %91 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %90, i32 16, i32 0), !dbg !20
  %92 = bitcast i32 %91 to float, !dbg !20
  %93 = fadd float %89, %92, !dbg !25
  %94 = select i1 %21, float %93, float %89, !dbg !20
  %95 = bitcast float %69 to i32, !dbg !20
  %96 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %95, i32 1, i32 0), !dbg !20
  %97 = bitcast i32 %96 to float, !dbg !20
  %98 = fadd float %69, %97, !dbg !25
  %99 = select i1 %.not, float %69, float %98, !dbg !20
  %100 = bitcast float %99 to i32, !dbg !20
  %101 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %100, i32 2, i32 0), !dbg !20
  %102 = bitcast i32 %101 to float, !dbg !20
  %103 = fadd float %99, %102, !dbg !25
  %104 = select i1 %18, float %103, float %99, !dbg !20
  %105 = bitcast float %104 to i32, !dbg !20
  %106 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %105, i32 4, i32 0), !dbg !20
  %107 = bitcast i32 %106 to float, !dbg !20
  %108 = fadd float %104, %107, !dbg !25
  %109 = select i1 %19, float %108, float %104, !dbg !20
  %110 = bitcast float %109 to i32, !dbg !20
  %111 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %110, i32 8, i32 0), !dbg !20
  %112 = bitcast i32 %111 to float, !dbg !20
  %113 = fadd float %109, %112, !dbg !25
  %114 = select i1 %20, float %113, float %109, !dbg !20
  %115 = bitcast float %114 to i32, !dbg !20
  %116 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %115, i32 16, i32 0), !dbg !20
  %117 = bitcast i32 %116 to float, !dbg !20
  %118 = fadd float %114, %117, !dbg !25
  %119 = select i1 %21, float %118, float %114, !dbg !20
  %120 = bitcast float %94 to <1 x i32>, !dbg !20
  tail call void asm sideeffect "@$2 st.shared::cta.b32 [ $0 + 0 ], $1;", "r,r,b"(ptr addrspace(3) %23, <1 x i32> %120, i1 %22) #4, !dbg !20
  %121 = bitcast float %119 to <1 x i32>, !dbg !20
  tail call void asm sideeffect "@$2 st.shared::cta.b32 [ $0 + 0 ], $1;", "r,r,b"(ptr addrspace(3) %24, <1 x i32> %121, i1 %22) #4, !dbg !20
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !20
  %122 = load float, ptr addrspace(3) @global_smem, align 16, !dbg !20
  %123 = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 4), align 4, !dbg !20
  %124 = fadd float %122, %123, !dbg !25
  %125 = select i1 %26, float %124, float %122, !dbg !20
  %126 = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 8), align 8, !dbg !20
  %127 = fadd float %124, %126, !dbg !25
  %128 = select i1 %27, float %127, float %125, !dbg !20
  %129 = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 12), align 4, !dbg !20
  %130 = fadd float %127, %129, !dbg !25
  %131 = fadd float %94, %128, !dbg !25
  %132 = select i1 %.not3, float %94, float %131, !dbg !20
  %133 = bitcast float %132 to i32, !dbg !20
  %134 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %133, i32 1, i32 0), !dbg !20
  %135 = bitcast i32 %134 to float, !dbg !20
  %136 = select i1 %.not, float %128, float %135, !dbg !20
  %137 = fadd float %65, %136, !dbg !25
  %138 = select i1 %.not2, float %65, float %137, !dbg !20
  %139 = fadd float %64, %136, !dbg !25
  %140 = select i1 %.not2, float %64, float %139, !dbg !20
  %141 = fadd float %136, %49, !dbg !25
  %142 = select i1 %.not2, float %49, float %141, !dbg !20
  %143 = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 16), align 16, !dbg !20
  %144 = fadd float %130, %143, !dbg !25
  %145 = select i1 %.not3, float %130, float %144, !dbg !20
  %146 = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 20), align 4, !dbg !20
  %147 = fadd float %144, %146, !dbg !25
  %148 = select i1 %26, float %147, float %145, !dbg !20
  %149 = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 24), align 8, !dbg !20
  %150 = fadd float %147, %149, !dbg !25
  %151 = select i1 %27, float %150, float %148, !dbg !20
  %152 = fadd float %119, %151, !dbg !25
  %153 = bitcast float %152 to i32, !dbg !20
  %154 = tail call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %153, i32 1, i32 0), !dbg !20
  %155 = bitcast i32 %154 to float, !dbg !20
  %156 = select i1 %.not, float %151, float %155, !dbg !20
  %157 = fadd float %68, %156, !dbg !25
  %158 = fadd float %67, %156, !dbg !25
  %159 = fadd float %156, %58, !dbg !25
  %160 = fadd float %34, %142, !dbg !26
  %161 = fadd float %34, %140, !dbg !26
  %162 = fadd float %34, %138, !dbg !26
  %163 = fadd float %34, %132, !dbg !26
  %164 = fadd float %34, %159, !dbg !26
  %165 = fadd float %34, %158, !dbg !26
  %166 = fadd float %34, %157, !dbg !26
  %167 = fadd float %34, %152, !dbg !26
  %168 = bitcast float %160 to i32, !dbg !27
  %169 = bitcast float %161 to i32, !dbg !27
  %170 = bitcast float %162 to i32, !dbg !27
  %171 = bitcast float %163 to i32, !dbg !27
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %168, i32 %169, i32 %170, i32 %171, ptr addrspace(1) %62, i1 %38) #4, !dbg !27
  %172 = bitcast float %164 to i32, !dbg !27
  %173 = bitcast float %165 to i32, !dbg !27
  %174 = bitcast float %166 to i32, !dbg !27
  %175 = bitcast float %167 to i32, !dbg !27
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %172, i32 %173, i32 %174, i32 %175, ptr addrspace(1) %63, i1 %39) #4, !dbg !27
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !28
  %176 = fadd float %51, %52, !dbg !30
  %177 = fadd float %60, %61, !dbg !30
  %178 = fadd float %64, %176, !dbg !30
  %179 = fadd float %67, %177, !dbg !30
  %180 = fadd float %178, %179, !dbg !30
  %181 = bitcast float %180 to i32, !dbg !28
  %182 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %181, i32 16, i32 31), !dbg !28
  %183 = bitcast i32 %182 to float, !dbg !28
  %184 = fadd float %180, %183, !dbg !30
  %185 = bitcast float %184 to i32, !dbg !28
  %186 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %185, i32 8, i32 31), !dbg !28
  %187 = bitcast i32 %186 to float, !dbg !28
  %188 = fadd float %184, %187, !dbg !30
  %189 = bitcast float %188 to i32, !dbg !28
  %190 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %189, i32 4, i32 31), !dbg !28
  %191 = bitcast i32 %190 to float, !dbg !28
  %192 = fadd float %188, %191, !dbg !30
  %193 = bitcast float %192 to i32, !dbg !28
  %194 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %193, i32 2, i32 31), !dbg !28
  %195 = bitcast i32 %194 to float, !dbg !28
  %196 = fadd float %192, %195, !dbg !30
  %197 = bitcast float %196 to i32, !dbg !28
  %198 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %197, i32 1, i32 31), !dbg !28
  %199 = bitcast i32 %198 to float, !dbg !28
  %200 = fadd float %196, %199, !dbg !30
  store float %200, ptr addrspace(3) %30, align 4, !dbg !28
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !28
  %201 = load i32, ptr addrspace(3) %32, align 4, !dbg !28
  %202 = bitcast i32 %201 to float, !dbg !28
  %203 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %201, i32 2, i32 31), !dbg !28
  %204 = bitcast i32 %203 to float, !dbg !28
  %205 = fadd float %202, %204, !dbg !30
  %206 = bitcast float %205 to i32, !dbg !28
  %207 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %206, i32 1, i32 31), !dbg !28
  %208 = bitcast i32 %207 to float, !dbg !28
  %209 = fadd float %205, %208, !dbg !30
  %210 = fadd float %34, %209, !dbg !31
  %211 = add i32 %35, 1024, !dbg !16
  %212 = icmp slt i32 %211, %2, !dbg !16
  br i1 %212, label %33, label %._crit_edge, !dbg !16

._crit_edge:                                      ; preds = %33, %5
  ret void, !dbg !32
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #2

; Function Attrs: convergent nocallback nounwind memory(inaccessiblemem: readwrite)
declare i32 @llvm.nvvm.shfl.sync.up.i32(i32, i32, i32, i32) #3

; Function Attrs: convergent nocallback nounwind memory(inaccessiblemem: readwrite)
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32) #3

attributes #0 = { nounwind "nvvm.reqntid"="128" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nounwind }
attributes #3 = { convergent nocallback nounwind memory(inaccessiblemem: readwrite) }
attributes #4 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "_triton.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_089_cumsum")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 1}
!4 = distinct !DISubprogram(name: "cumsum_kernel", linkageName: "cumsum_kernel", scope: !1, file: !1, line: 16, type: !5, scopeLine: 16, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{null, !7, !7, !9, !10, !10}
!7 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !8, size: 64, dwarfAddressSpace: 1)
!8 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !11, size: 64, dwarfAddressSpace: 1)
!11 = !DIBasicType(name: "unknown_type", encoding: DW_ATE_signed)
!12 = !DILocation(line: 17, column: 11, scope: !4)
!13 = !DILocation(line: 18, column: 12, scope: !4)
!14 = !DILocation(line: 22, column: 21, scope: !4)
!15 = !DILocation(line: 23, column: 18, scope: !4)
!16 = !DILocation(line: 20, column: 5, scope: !4)
!17 = !DILocation(line: 21, column: 15, scope: !4)
!18 = !DILocation(line: 22, column: 45, scope: !4)
!19 = !DILocation(line: 22, column: 13, scope: !4)
!20 = !DILocation(line: 358, column: 12, scope: !21, inlinedAt: !23)
!21 = distinct !DILexicalBlockFile(scope: !4, file: !22, discriminator: 0)
!22 = !DIFile(filename: "standard.py", directory: "/home/pedro/.mb-jobs/.mb/envs/bench/.pixi/envs/bench/lib/python3.14/site-packages/triton/language")
!23 = !DILocation(line: 23, column: 37, scope: !24)
!24 = distinct !DILexicalBlockFile(scope: !4, file: !1, discriminator: 0)
!25 = !DILocation(line: 287, column: 12, scope: !21, inlinedAt: !20)
!26 = !DILocation(line: 23, column: 37, scope: !4)
!27 = !DILocation(line: 23, column: 9, scope: !4)
!28 = !DILocation(line: 314, column: 12, scope: !21, inlinedAt: !29)
!29 = !DILocation(line: 24, column: 18, scope: !24)
!30 = !DILocation(line: 287, column: 12, scope: !21, inlinedAt: !28)
!31 = !DILocation(line: 24, column: 9, scope: !4)
!32 = !DILocation(line: 16, column: 1, scope: !4)
