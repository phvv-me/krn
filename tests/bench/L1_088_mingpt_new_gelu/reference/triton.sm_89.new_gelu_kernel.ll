; triton 3.9.0 on an RTX 4090: the LLVM IR of its cache and nvdisasm of its cubin, 2026-11-15
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"

; Function Attrs: nounwind
define ptx_kernel void @new_gelu_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, ptr addrspace(1) nofree readnone captures(none) %3, ptr addrspace(1) nofree readnone captures(none) %4) local_unnamed_addr #0 !dbg !4 {
  %6 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %7 = shl i32 %6, 10, !dbg !12
  %8 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %9 = shl nuw nsw i32 %8, 2, !dbg !13
  %10 = and i32 %9, 508, !dbg !13
  %11 = or disjoint i32 %10, %7, !dbg !12
  %12 = or disjoint i32 %11, 512, !dbg !12
  %13 = icmp slt i32 %11, %2, !dbg !14
  %14 = icmp slt i32 %12, %2, !dbg !14
  %15 = sext i32 %11 to i64, !dbg !15
  %16 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %15, !dbg !15
  %17 = sext i32 %12 to i64, !dbg !15
  %18 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %17, !dbg !15
  %19 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, 0x0;\0A\09mov.u32 $1, 0x0;\0A\09mov.u32 $2, 0x0;\0A\09mov.u32 $3, 0x0;\0A\09@$5 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $4 + 0 ];", "=r,=r,=r,=r,l,b"(ptr addrspace(1) %16, i1 %13) #4, !dbg !16
  %20 = extractvalue { i32, i32, i32, i32 } %19, 0, !dbg !16
  %21 = extractvalue { i32, i32, i32, i32 } %19, 1, !dbg !16
  %22 = extractvalue { i32, i32, i32, i32 } %19, 2, !dbg !16
  %23 = extractvalue { i32, i32, i32, i32 } %19, 3, !dbg !16
  %24 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, 0x0;\0A\09mov.u32 $1, 0x0;\0A\09mov.u32 $2, 0x0;\0A\09mov.u32 $3, 0x0;\0A\09@$5 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $4 + 0 ];", "=r,=r,=r,=r,l,b"(ptr addrspace(1) %18, i1 %14) #4, !dbg !16
  %25 = extractvalue { i32, i32, i32, i32 } %24, 0, !dbg !16
  %26 = extractvalue { i32, i32, i32, i32 } %24, 1, !dbg !16
  %27 = extractvalue { i32, i32, i32, i32 } %24, 2, !dbg !16
  %28 = extractvalue { i32, i32, i32, i32 } %24, 3, !dbg !16
  %29 = insertelement <8 x i32> poison, i32 %20, i64 0, !dbg !16
  %30 = insertelement <8 x i32> %29, i32 %21, i64 1, !dbg !16
  %31 = insertelement <8 x i32> %30, i32 %22, i64 2, !dbg !16
  %32 = insertelement <8 x i32> %31, i32 %23, i64 3, !dbg !16
  %33 = insertelement <8 x i32> %32, i32 %25, i64 4, !dbg !16
  %34 = insertelement <8 x i32> %33, i32 %26, i64 5, !dbg !16
  %35 = insertelement <8 x i32> %34, i32 %27, i64 6, !dbg !16
  %36 = insertelement <8 x i32> %35, i32 %28, i64 7, !dbg !16
  %37 = bitcast <8 x i32> %36 to <8 x float>, !dbg !16
  %38 = fmul <8 x float> %37, splat (float 4.471500e-02), !dbg !17
  %39 = fmul <8 x float> %38, %37, !dbg !17
  %40 = fmul <8 x float> %39, %37, !dbg !17
  %41 = fadd <8 x float> %40, %37, !dbg !18
  %42 = fmul <8 x float> %41, splat (float f0x3F4C422A), !dbg !19
  %43 = fmul <8 x float> %42, splat (float 2.000000e+00), !dbg !20
  %44 = fmul <8 x float> %43, splat (float f0x3FB8AA3B), !dbg !21
  %45 = extractelement <8 x float> %44, i64 0, !dbg !21
  %46 = tail call float @llvm.nvvm.ex2.approx.f32(float %45), !dbg !21
  %47 = extractelement <8 x float> %44, i64 1, !dbg !21
  %48 = tail call float @llvm.nvvm.ex2.approx.f32(float %47), !dbg !21
  %49 = extractelement <8 x float> %44, i64 2, !dbg !21
  %50 = tail call float @llvm.nvvm.ex2.approx.f32(float %49), !dbg !21
  %51 = extractelement <8 x float> %44, i64 3, !dbg !21
  %52 = tail call float @llvm.nvvm.ex2.approx.f32(float %51), !dbg !21
  %53 = extractelement <8 x float> %44, i64 4, !dbg !21
  %54 = tail call float @llvm.nvvm.ex2.approx.f32(float %53), !dbg !21
  %55 = extractelement <8 x float> %44, i64 5, !dbg !21
  %56 = tail call float @llvm.nvvm.ex2.approx.f32(float %55), !dbg !21
  %57 = extractelement <8 x float> %44, i64 6, !dbg !21
  %58 = tail call float @llvm.nvvm.ex2.approx.f32(float %57), !dbg !21
  %59 = extractelement <8 x float> %44, i64 7, !dbg !21
  %60 = tail call float @llvm.nvvm.ex2.approx.f32(float %59), !dbg !21
  %61 = fadd float %46, 1.000000e+00, !dbg !21
  %62 = fadd float %48, 1.000000e+00, !dbg !21
  %63 = fadd float %50, 1.000000e+00, !dbg !21
  %64 = fadd float %52, 1.000000e+00, !dbg !21
  %65 = fadd float %54, 1.000000e+00, !dbg !21
  %66 = fadd float %56, 1.000000e+00, !dbg !21
  %67 = fadd float %58, 1.000000e+00, !dbg !21
  %68 = fadd float %60, 1.000000e+00, !dbg !21
  %69 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %61), !dbg !22
  %70 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %62), !dbg !22
  %71 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %63), !dbg !22
  %72 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %64), !dbg !22
  %73 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %65), !dbg !22
  %74 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %66), !dbg !22
  %75 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %67), !dbg !22
  %76 = tail call float @llvm.nvvm.div.full(float 2.000000e+00, float %68), !dbg !22
  %77 = fsub float 1.000000e+00, %69, !dbg !23
  %78 = fsub float 1.000000e+00, %70, !dbg !23
  %79 = fsub float 1.000000e+00, %71, !dbg !23
  %80 = fsub float 1.000000e+00, %72, !dbg !23
  %81 = fsub float 1.000000e+00, %73, !dbg !23
  %82 = fsub float 1.000000e+00, %74, !dbg !23
  %83 = fsub float 1.000000e+00, %75, !dbg !23
  %84 = fsub float 1.000000e+00, %76, !dbg !23
  %85 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %15, !dbg !24
  %86 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %17, !dbg !24
  %87 = bitcast i32 %20 to float, !dbg !25
  %88 = fmul float %87, 5.000000e-01, !dbg !25
  %89 = bitcast i32 %21 to float, !dbg !25
  %90 = fmul float %89, 5.000000e-01, !dbg !25
  %91 = bitcast i32 %22 to float, !dbg !25
  %92 = fmul float %91, 5.000000e-01, !dbg !25
  %93 = bitcast i32 %23 to float, !dbg !25
  %94 = fmul float %93, 5.000000e-01, !dbg !25
  %95 = bitcast i32 %25 to float, !dbg !25
  %96 = fmul float %95, 5.000000e-01, !dbg !25
  %97 = bitcast i32 %26 to float, !dbg !25
  %98 = fmul float %97, 5.000000e-01, !dbg !25
  %99 = bitcast i32 %27 to float, !dbg !25
  %100 = fmul float %99, 5.000000e-01, !dbg !25
  %101 = bitcast i32 %28 to float, !dbg !25
  %102 = fmul float %101, 5.000000e-01, !dbg !25
  %103 = fadd float %77, 1.000000e+00, !dbg !26
  %104 = fadd float %78, 1.000000e+00, !dbg !26
  %105 = fadd float %79, 1.000000e+00, !dbg !26
  %106 = fadd float %80, 1.000000e+00, !dbg !26
  %107 = fadd float %81, 1.000000e+00, !dbg !26
  %108 = fadd float %82, 1.000000e+00, !dbg !26
  %109 = fadd float %83, 1.000000e+00, !dbg !26
  %110 = fadd float %84, 1.000000e+00, !dbg !26
  %111 = fmul float %88, %103, !dbg !25
  %112 = fmul float %90, %104, !dbg !25
  %113 = fmul float %92, %105, !dbg !25
  %114 = fmul float %94, %106, !dbg !25
  %115 = fmul float %96, %107, !dbg !25
  %116 = fmul float %98, %108, !dbg !25
  %117 = fmul float %100, %109, !dbg !25
  %118 = fmul float %102, %110, !dbg !25
  %119 = bitcast float %111 to i32, !dbg !27
  %120 = bitcast float %112 to i32, !dbg !27
  %121 = bitcast float %113 to i32, !dbg !27
  %122 = bitcast float %114 to i32, !dbg !27
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %119, i32 %120, i32 %121, i32 %122, ptr addrspace(1) %85, i1 %13) #4, !dbg !27
  %123 = bitcast float %115 to i32, !dbg !27
  %124 = bitcast float %116 to i32, !dbg !27
  %125 = bitcast float %117 to i32, !dbg !27
  %126 = bitcast float %118 to i32, !dbg !27
  tail call void asm sideeffect "@$5 st.global.v4.b32 [ $4 + 0 ], { $0, $1, $2, $3 };", "r,r,r,r,l,b"(i32 %123, i32 %124, i32 %125, i32 %126, ptr addrspace(1) %86, i1 %14) #4, !dbg !27
  ret void, !dbg !28
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.ex2.approx.f32(float) #2

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare float @llvm.nvvm.div.full(float, float) #3

attributes #0 = { nounwind "nvvm.reqntid"="128" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { mustprogress nocallback nofree nosync nounwind willreturn memory(none) }
attributes #3 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none) }
attributes #4 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "_triton.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_088_mingpt_new_gelu")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 1}
!4 = distinct !DISubprogram(name: "new_gelu_kernel", linkageName: "new_gelu_kernel", scope: !1, file: !1, line: 15, type: !5, scopeLine: 15, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{null, !7, !7, !9, !10, !10}
!7 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !8, size: 64, dwarfAddressSpace: 1)
!8 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !11, size: 64, dwarfAddressSpace: 1)
!11 = !DIBasicType(name: "unknown_type", encoding: DW_ATE_signed)
!12 = !DILocation(line: 16, column: 15, scope: !4)
!13 = !DILocation(line: 16, column: 42, scope: !4)
!14 = !DILocation(line: 17, column: 12, scope: !4)
!15 = !DILocation(line: 18, column: 17, scope: !4)
!16 = !DILocation(line: 18, column: 9, scope: !4)
!17 = !DILocation(line: 19, column: 35, scope: !4)
!18 = !DILocation(line: 19, column: 31, scope: !4)
!19 = !DILocation(line: 19, column: 9, scope: !4)
!20 = !DILocation(line: 20, column: 29, scope: !4)
!21 = !DILocation(line: 20, column: 22, scope: !4)
!22 = !DILocation(line: 20, column: 15, scope: !4)
!23 = !DILocation(line: 20, column: 9, scope: !4)
!24 = !DILocation(line: 21, column: 14, scope: !4)
!25 = !DILocation(line: 21, column: 31, scope: !4)
!26 = !DILocation(line: 21, column: 42, scope: !4)
!27 = !DILocation(line: 21, column: 5, scope: !4)
!28 = !DILocation(line: 15, column: 1, scope: !4)
