; triton 3.9.0 on an RTX 4090: the LLVM IR of its cache and nvdisasm of its cubin, 2026-11-15
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-p101:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"

@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 16

; Function Attrs: nounwind
define ptx_kernel void @sum_dim1_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, ptr addrspace(1) nofree readnone captures(none) %4, ptr addrspace(1) nofree readnone captures(none) %5) local_unnamed_addr #0 !dbg !4 {
  %7 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %8 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !13
  %9 = shl nuw nsw i32 %8, 7, !dbg !13
  %10 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %11 = and i32 %10, 127, !dbg !14
  %12 = or disjoint i32 %9, %11, !dbg !13
  %13 = and i32 %10, 128, !dbg !15
  %14 = lshr exact i32 %13, 7, !dbg !15
  %15 = or disjoint i32 %14, 2, !dbg !15
  %16 = or disjoint i32 %14, 4, !dbg !15
  %17 = or disjoint i32 %14, 6, !dbg !15
  %18 = or disjoint i32 %14, 8, !dbg !15
  %19 = or disjoint i32 %14, 10, !dbg !15
  %20 = or disjoint i32 %14, 12, !dbg !15
  %21 = or disjoint i32 %14, 14, !dbg !15
  %22 = or disjoint i32 %14, 18, !dbg !15
  %23 = or disjoint i32 %14, 20, !dbg !15
  %24 = or disjoint i32 %14, 22, !dbg !15
  %25 = or disjoint i32 %14, 24, !dbg !15
  %26 = or disjoint i32 %14, 26, !dbg !15
  %27 = or disjoint i32 %14, 28, !dbg !15
  %28 = or disjoint i32 %14, 30, !dbg !15
  %29 = or disjoint i32 %14, 34, !dbg !15
  %30 = or disjoint i32 %14, 36, !dbg !15
  %31 = or disjoint i32 %14, 38, !dbg !15
  %32 = or disjoint i32 %14, 40, !dbg !15
  %33 = or disjoint i32 %14, 42, !dbg !15
  %34 = or disjoint i32 %14, 44, !dbg !15
  %35 = or disjoint i32 %14, 46, !dbg !15
  %36 = or disjoint i32 %14, 50, !dbg !15
  %37 = or disjoint i32 %14, 52, !dbg !15
  %38 = or disjoint i32 %14, 54, !dbg !15
  %39 = or disjoint i32 %14, 56, !dbg !15
  %40 = or disjoint i32 %14, 58, !dbg !15
  %41 = or disjoint i32 %14, 60, !dbg !15
  %42 = or disjoint i32 %14, 62, !dbg !15
  %43 = icmp slt i32 %12, %3, !dbg !16
  %44 = icmp sgt i32 %2, 0, !dbg !17
  %45 = mul i32 %3, %7, !dbg !18
  br i1 %44, label %.lr.ph, label %.._crit_edge_crit_edge, !dbg !17

.._crit_edge_crit_edge:                           ; preds = %6
  %.pre65 = zext nneg i32 %12 to i64, !dbg !19
  br label %._crit_edge, !dbg !17

.lr.ph:                                           ; preds = %6
  %46 = mul i32 %45, %2, !dbg !20
  %47 = sext i32 %46 to i64, !dbg !21
  %48 = getelementptr [4 x i8], ptr addrspace(1) %1, i64 %47, !dbg !21
  %49 = zext nneg i32 %12 to i64
  %invariant.gep = getelementptr [4 x i8], ptr addrspace(1) %48, i64 %49, !dbg !17
  br label %50, !dbg !17

50:                                               ; preds = %.lr.ph, %50
  %51 = phi i32 [ 0, %.lr.ph ], [ %223, %50 ]
  %52 = phi <32 x float> [ zeroinitializer, %.lr.ph ], [ %222, %50 ]
  %53 = or disjoint i32 %51, %14, !dbg !22
  %54 = or disjoint i32 %51, %15, !dbg !22
  %55 = or disjoint i32 %51, %16, !dbg !22
  %56 = or disjoint i32 %51, %17, !dbg !22
  %57 = or disjoint i32 %51, %18, !dbg !22
  %58 = or disjoint i32 %51, %19, !dbg !22
  %59 = or disjoint i32 %51, %20, !dbg !22
  %60 = or disjoint i32 %51, %21, !dbg !22
  %61 = or disjoint i32 %53, 16, !dbg !22
  %62 = or disjoint i32 %51, %22, !dbg !22
  %63 = or disjoint i32 %51, %23, !dbg !22
  %64 = or disjoint i32 %51, %24, !dbg !22
  %65 = or disjoint i32 %51, %25, !dbg !22
  %66 = or disjoint i32 %51, %26, !dbg !22
  %67 = or disjoint i32 %51, %27, !dbg !22
  %68 = or disjoint i32 %51, %28, !dbg !22
  %69 = or disjoint i32 %53, 32, !dbg !22
  %70 = or disjoint i32 %51, %29, !dbg !22
  %71 = or disjoint i32 %51, %30, !dbg !22
  %72 = or disjoint i32 %51, %31, !dbg !22
  %73 = or disjoint i32 %51, %32, !dbg !22
  %74 = or disjoint i32 %51, %33, !dbg !22
  %75 = or disjoint i32 %51, %34, !dbg !22
  %76 = or disjoint i32 %51, %35, !dbg !22
  %77 = or disjoint i32 %53, 48, !dbg !22
  %78 = or disjoint i32 %51, %36, !dbg !22
  %79 = or disjoint i32 %51, %37, !dbg !22
  %80 = or disjoint i32 %51, %38, !dbg !22
  %81 = or disjoint i32 %51, %39, !dbg !22
  %82 = or disjoint i32 %51, %40, !dbg !22
  %83 = or disjoint i32 %51, %41, !dbg !22
  %84 = or disjoint i32 %51, %42, !dbg !22
  %85 = mul i32 %53, %3, !dbg !23
  %86 = mul i32 %54, %3, !dbg !23
  %87 = mul i32 %55, %3, !dbg !23
  %88 = mul i32 %56, %3, !dbg !23
  %89 = mul i32 %57, %3, !dbg !23
  %90 = mul i32 %58, %3, !dbg !23
  %91 = mul i32 %59, %3, !dbg !23
  %92 = mul i32 %60, %3, !dbg !23
  %93 = mul i32 %61, %3, !dbg !23
  %94 = mul i32 %62, %3, !dbg !23
  %95 = mul i32 %63, %3, !dbg !23
  %96 = mul i32 %64, %3, !dbg !23
  %97 = mul i32 %65, %3, !dbg !23
  %98 = mul i32 %66, %3, !dbg !23
  %99 = mul i32 %67, %3, !dbg !23
  %100 = mul i32 %68, %3, !dbg !23
  %101 = mul i32 %69, %3, !dbg !23
  %102 = mul i32 %70, %3, !dbg !23
  %103 = mul i32 %71, %3, !dbg !23
  %104 = mul i32 %72, %3, !dbg !23
  %105 = mul i32 %73, %3, !dbg !23
  %106 = mul i32 %74, %3, !dbg !23
  %107 = mul i32 %75, %3, !dbg !23
  %108 = mul i32 %76, %3, !dbg !23
  %109 = mul i32 %77, %3, !dbg !23
  %110 = mul i32 %78, %3, !dbg !23
  %111 = mul i32 %79, %3, !dbg !23
  %112 = mul i32 %80, %3, !dbg !23
  %113 = mul i32 %81, %3, !dbg !23
  %114 = mul i32 %82, %3, !dbg !23
  %115 = mul i32 %83, %3, !dbg !23
  %116 = mul i32 %84, %3, !dbg !23
  %117 = sext i32 %85 to i64, !dbg !21
  %118 = sext i32 %86 to i64, !dbg !21
  %119 = sext i32 %87 to i64, !dbg !21
  %120 = sext i32 %88 to i64, !dbg !21
  %121 = sext i32 %89 to i64, !dbg !21
  %122 = sext i32 %90 to i64, !dbg !21
  %123 = sext i32 %91 to i64, !dbg !21
  %124 = sext i32 %92 to i64, !dbg !21
  %125 = sext i32 %93 to i64, !dbg !21
  %126 = sext i32 %94 to i64, !dbg !21
  %127 = sext i32 %95 to i64, !dbg !21
  %128 = sext i32 %96 to i64, !dbg !21
  %129 = sext i32 %97 to i64, !dbg !21
  %130 = sext i32 %98 to i64, !dbg !21
  %131 = sext i32 %99 to i64, !dbg !21
  %132 = sext i32 %100 to i64, !dbg !21
  %133 = sext i32 %101 to i64, !dbg !21
  %134 = sext i32 %102 to i64, !dbg !21
  %135 = sext i32 %103 to i64, !dbg !21
  %136 = sext i32 %104 to i64, !dbg !21
  %137 = sext i32 %105 to i64, !dbg !21
  %138 = sext i32 %106 to i64, !dbg !21
  %139 = sext i32 %107 to i64, !dbg !21
  %140 = sext i32 %108 to i64, !dbg !21
  %141 = sext i32 %109 to i64, !dbg !21
  %142 = sext i32 %110 to i64, !dbg !21
  %143 = sext i32 %111 to i64, !dbg !21
  %144 = sext i32 %112 to i64, !dbg !21
  %145 = sext i32 %113 to i64, !dbg !21
  %146 = sext i32 %114 to i64, !dbg !21
  %147 = sext i32 %115 to i64, !dbg !21
  %148 = sext i32 %116 to i64, !dbg !21
  %gep = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %117, !dbg !21
  %gep3 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %118, !dbg !21
  %gep5 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %119, !dbg !21
  %gep7 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %120, !dbg !21
  %gep9 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %121, !dbg !21
  %gep11 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %122, !dbg !21
  %gep13 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %123, !dbg !21
  %gep15 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %124, !dbg !21
  %gep17 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %125, !dbg !21
  %gep19 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %126, !dbg !21
  %gep21 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %127, !dbg !21
  %gep23 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %128, !dbg !21
  %gep25 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %129, !dbg !21
  %gep27 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %130, !dbg !21
  %gep29 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %131, !dbg !21
  %gep31 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %132, !dbg !21
  %gep33 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %133, !dbg !21
  %gep35 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %134, !dbg !21
  %gep37 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %135, !dbg !21
  %gep39 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %136, !dbg !21
  %gep41 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %137, !dbg !21
  %gep43 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %138, !dbg !21
  %gep45 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %139, !dbg !21
  %gep47 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %140, !dbg !21
  %gep49 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %141, !dbg !21
  %gep51 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %142, !dbg !21
  %gep53 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %143, !dbg !21
  %gep55 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %144, !dbg !21
  %gep57 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %145, !dbg !21
  %gep59 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %146, !dbg !21
  %gep61 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %147, !dbg !21
  %gep63 = getelementptr [4 x i8], ptr addrspace(1) %invariant.gep, i64 %148, !dbg !21
  %149 = icmp slt i32 %53, %2, !dbg !24
  %150 = icmp slt i32 %61, %2, !dbg !24
  %151 = icmp slt i32 %69, %2, !dbg !24
  %152 = icmp slt i32 %77, %2, !dbg !24
  %153 = and i1 %43, %149, !dbg !25
  %154 = and i1 %43, %150, !dbg !25
  %155 = and i1 %43, %151, !dbg !25
  %156 = and i1 %43, %152, !dbg !25
  %157 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep, i1 %153) #5, !dbg !26
  %158 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep3, i1 %153) #5, !dbg !26
  %159 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep5, i1 %153) #5, !dbg !26
  %160 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep7, i1 %153) #5, !dbg !26
  %161 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep9, i1 %153) #5, !dbg !26
  %162 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep11, i1 %153) #5, !dbg !26
  %163 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep13, i1 %153) #5, !dbg !26
  %164 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep15, i1 %153) #5, !dbg !26
  %165 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep17, i1 %154) #5, !dbg !26
  %166 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep19, i1 %154) #5, !dbg !26
  %167 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep21, i1 %154) #5, !dbg !26
  %168 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep23, i1 %154) #5, !dbg !26
  %169 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep25, i1 %154) #5, !dbg !26
  %170 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep27, i1 %154) #5, !dbg !26
  %171 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep29, i1 %154) #5, !dbg !26
  %172 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep31, i1 %154) #5, !dbg !26
  %173 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep33, i1 %155) #5, !dbg !26
  %174 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep35, i1 %155) #5, !dbg !26
  %175 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep37, i1 %155) #5, !dbg !26
  %176 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep39, i1 %155) #5, !dbg !26
  %177 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep41, i1 %155) #5, !dbg !26
  %178 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep43, i1 %155) #5, !dbg !26
  %179 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep45, i1 %155) #5, !dbg !26
  %180 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep47, i1 %155) #5, !dbg !26
  %181 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep49, i1 %156) #5, !dbg !26
  %182 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep51, i1 %156) #5, !dbg !26
  %183 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep53, i1 %156) #5, !dbg !26
  %184 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep55, i1 %156) #5, !dbg !26
  %185 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep57, i1 %156) #5, !dbg !26
  %186 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep59, i1 %156) #5, !dbg !26
  %187 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep61, i1 %156) #5, !dbg !26
  %188 = tail call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %gep63, i1 %156) #5, !dbg !26
  %189 = insertelement <32 x i32> poison, i32 %157, i64 0, !dbg !26
  %190 = insertelement <32 x i32> %189, i32 %158, i64 1, !dbg !26
  %191 = insertelement <32 x i32> %190, i32 %159, i64 2, !dbg !26
  %192 = insertelement <32 x i32> %191, i32 %160, i64 3, !dbg !26
  %193 = insertelement <32 x i32> %192, i32 %161, i64 4, !dbg !26
  %194 = insertelement <32 x i32> %193, i32 %162, i64 5, !dbg !26
  %195 = insertelement <32 x i32> %194, i32 %163, i64 6, !dbg !26
  %196 = insertelement <32 x i32> %195, i32 %164, i64 7, !dbg !26
  %197 = insertelement <32 x i32> %196, i32 %165, i64 8, !dbg !26
  %198 = insertelement <32 x i32> %197, i32 %166, i64 9, !dbg !26
  %199 = insertelement <32 x i32> %198, i32 %167, i64 10, !dbg !26
  %200 = insertelement <32 x i32> %199, i32 %168, i64 11, !dbg !26
  %201 = insertelement <32 x i32> %200, i32 %169, i64 12, !dbg !26
  %202 = insertelement <32 x i32> %201, i32 %170, i64 13, !dbg !26
  %203 = insertelement <32 x i32> %202, i32 %171, i64 14, !dbg !26
  %204 = insertelement <32 x i32> %203, i32 %172, i64 15, !dbg !26
  %205 = insertelement <32 x i32> %204, i32 %173, i64 16, !dbg !26
  %206 = insertelement <32 x i32> %205, i32 %174, i64 17, !dbg !26
  %207 = insertelement <32 x i32> %206, i32 %175, i64 18, !dbg !26
  %208 = insertelement <32 x i32> %207, i32 %176, i64 19, !dbg !26
  %209 = insertelement <32 x i32> %208, i32 %177, i64 20, !dbg !26
  %210 = insertelement <32 x i32> %209, i32 %178, i64 21, !dbg !26
  %211 = insertelement <32 x i32> %210, i32 %179, i64 22, !dbg !26
  %212 = insertelement <32 x i32> %211, i32 %180, i64 23, !dbg !26
  %213 = insertelement <32 x i32> %212, i32 %181, i64 24, !dbg !26
  %214 = insertelement <32 x i32> %213, i32 %182, i64 25, !dbg !26
  %215 = insertelement <32 x i32> %214, i32 %183, i64 26, !dbg !26
  %216 = insertelement <32 x i32> %215, i32 %184, i64 27, !dbg !26
  %217 = insertelement <32 x i32> %216, i32 %185, i64 28, !dbg !26
  %218 = insertelement <32 x i32> %217, i32 %186, i64 29, !dbg !26
  %219 = insertelement <32 x i32> %218, i32 %187, i64 30, !dbg !26
  %220 = insertelement <32 x i32> %219, i32 %188, i64 31, !dbg !26
  %221 = bitcast <32 x i32> %220 to <32 x float>, !dbg !26
  %222 = fadd <32 x float> %52, %221, !dbg !27
  %223 = add i32 %51, 64, !dbg !17
  %224 = icmp slt i32 %223, %2, !dbg !17
  br i1 %224, label %50, label %._crit_edge.loopexit, !dbg !17

._crit_edge.loopexit:                             ; preds = %50
  %shift100 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 11, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop101 = fadd <32 x float> %222, %shift100, !dbg !19
  %shift106 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 15, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop107 = fadd <32 x float> %222, %shift106, !dbg !19
  %shift109 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 17, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop110 = fadd <32 x float> %222, %shift109, !dbg !19
  %shift112 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 19, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop113 = fadd <32 x float> %222, %shift112, !dbg !19
  %shift115 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 21, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop116 = fadd <32 x float> %222, %shift115, !dbg !19
  %shift118 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 23, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop119 = fadd <32 x float> %222, %shift118, !dbg !19
  %shift121 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 25, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop122 = fadd <32 x float> %222, %shift121, !dbg !19
  %shift124 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 27, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop125 = fadd <32 x float> %222, %shift124, !dbg !19
  %shift127 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 29, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop128 = fadd <32 x float> %222, %shift127, !dbg !19
  %shift130 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 31, i32 poison>, !dbg !19
  %foldExtExtBinop131 = fadd <32 x float> %222, %shift130, !dbg !19
  %shift133 = shufflevector <32 x float> %foldExtExtBinop113, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 18, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop134 = fadd <32 x float> %foldExtExtBinop110, %shift133, !dbg !19
  %shift136 = shufflevector <32 x float> %foldExtExtBinop119, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 22, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop137 = fadd <32 x float> %foldExtExtBinop116, %shift136, !dbg !19
  %shift139 = shufflevector <32 x float> %foldExtExtBinop125, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 26, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop140 = fadd <32 x float> %foldExtExtBinop122, %shift139, !dbg !19
  %shift142 = shufflevector <32 x float> %foldExtExtBinop131, <32 x float> poison, <32 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 30, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop143 = fadd <32 x float> %foldExtExtBinop128, %shift142, !dbg !19
  %225 = shufflevector <32 x float> %52, <32 x float> %222, <4 x i32> <i32 2, i32 4, i32 40, i32 poison>, !dbg !19
  %226 = shufflevector <32 x float> %221, <32 x float> %222, <4 x i32> <i32 2, i32 4, i32 41, i32 poison>, !dbg !19
  %227 = fadd <4 x float> %225, %226, !dbg !19
  %228 = shufflevector <32 x float> %foldExtExtBinop134, <32 x float> poison, <4 x i32> <i32 16, i32 poison, i32 poison, i32 poison>, !dbg !19
  %229 = shufflevector <4 x float> %227, <4 x float> %228, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !19
  %230 = shufflevector <32 x float> %222, <32 x float> poison, <4 x i32> <i32 poison, i32 5, i32 poison, i32 poison>, !dbg !19
  %231 = insertelement <4 x float> %230, float -0.000000e+00, i64 0, !dbg !19
  %232 = shufflevector <32 x float> %foldExtExtBinop101, <32 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 10, i32 poison>, !dbg !19
  %233 = shufflevector <4 x float> %231, <4 x float> %232, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !19
  %234 = shufflevector <32 x float> %foldExtExtBinop137, <32 x float> poison, <4 x i32> <i32 20, i32 poison, i32 poison, i32 poison>, !dbg !19
  %235 = shufflevector <4 x float> %233, <4 x float> %234, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !19
  %236 = fadd <4 x float> %229, %235, !dbg !19
  %237 = shufflevector <32 x float> %52, <32 x float> %222, <4 x i32> <i32 3, i32 6, i32 44, i32 poison>, !dbg !19
  %238 = shufflevector <32 x float> %221, <32 x float> %222, <4 x i32> <i32 3, i32 6, i32 45, i32 poison>, !dbg !19
  %239 = fadd <4 x float> %237, %238, !dbg !19
  %240 = shufflevector <32 x float> %foldExtExtBinop140, <32 x float> poison, <4 x i32> <i32 24, i32 poison, i32 poison, i32 poison>, !dbg !19
  %241 = shufflevector <4 x float> %239, <4 x float> %240, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !19
  %242 = shufflevector <32 x float> %222, <32 x float> poison, <4 x i32> <i32 poison, i32 7, i32 poison, i32 poison>, !dbg !19
  %243 = insertelement <4 x float> %242, float -0.000000e+00, i64 0, !dbg !19
  %244 = shufflevector <32 x float> %foldExtExtBinop107, <32 x float> poison, <4 x i32> <i32 poison, i32 poison, i32 14, i32 poison>, !dbg !19
  %245 = shufflevector <4 x float> %243, <4 x float> %244, <4 x i32> <i32 0, i32 1, i32 6, i32 poison>, !dbg !19
  %246 = shufflevector <32 x float> %foldExtExtBinop143, <32 x float> poison, <4 x i32> <i32 28, i32 poison, i32 poison, i32 poison>, !dbg !19
  %247 = shufflevector <4 x float> %245, <4 x float> %246, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !19
  %248 = fadd <4 x float> %241, %247, !dbg !19
  %249 = fadd <4 x float> %236, %248, !dbg !19
  %shift145 = shufflevector <32 x float> %222, <32 x float> poison, <32 x i32> <i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>, !dbg !19
  %foldExtExtBinop146 = fadd <32 x float> %222, %shift145, !dbg !19
  %op.rdx = extractelement <32 x float> %foldExtExtBinop146, i64 0, !dbg !19
  %250 = tail call float @llvm.vector.reduce.fadd.v4f32(float %op.rdx, <4 x float> %249), !dbg !19
  br label %._crit_edge, !dbg !19

._crit_edge:                                      ; preds = %._crit_edge.loopexit, %.._crit_edge_crit_edge
  %.pre-phi66 = phi i64 [ %.pre65, %.._crit_edge_crit_edge ], [ %49, %._crit_edge.loopexit ], !dbg !19
  %251 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %250, %._crit_edge.loopexit ], !dbg !28
  %252 = sext i32 %45 to i64, !dbg !19
  %253 = getelementptr [4 x i8], ptr addrspace(1) %0, i64 %252, !dbg !19
  %254 = getelementptr [4 x i8], ptr addrspace(1) %253, i64 %.pre-phi66, !dbg !19
  %255 = shl nuw nsw i32 %11, 2, !dbg !31
  %256 = icmp eq i32 %13, 0, !dbg !31
  %257 = select i1 %256, i32 0, i32 516, !dbg !31
  %258 = xor i32 %257, %255, !dbg !31
  %259 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %258, !dbg !31
  store float %251, ptr addrspace(3) %259, align 4, !dbg !31
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !31
  %260 = shl nuw nsw i32 %10, 2, !dbg !31
  %261 = and i32 %260, 504, !dbg !31
  %262 = and i32 %10, 1, !dbg !31
  %263 = icmp eq i32 %262, 0, !dbg !31
  %264 = select i1 %263, i32 0, i32 516, !dbg !31
  %265 = lshr exact i32 %13, 5, !dbg !31
  %266 = or disjoint i32 %264, %261, !dbg !31
  %267 = xor i32 %266, %265, !dbg !31
  %268 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %267, !dbg !31
  %269 = load i32, ptr addrspace(3) %268, align 4, !dbg !31
  %270 = bitcast i32 %269 to float, !dbg !31
  %271 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %269, i32 1, i32 31), !dbg !31
  %272 = bitcast i32 %271 to float, !dbg !31
  %273 = fadd float %270, %272, !dbg !28
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !31
  %274 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %261, !dbg !31
  %275 = getelementptr inbounds nuw i8, ptr addrspace(3) %274, i32 %265, !dbg !31
  store float %273, ptr addrspace(3) %275, align 4, !dbg !31
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0), !dbg !31
  %276 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %255, !dbg !31
  %277 = load i32, ptr addrspace(3) %276, align 4, !dbg !31
  %278 = and i1 %256, %43, !dbg !34
  tail call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %277, ptr addrspace(1) %254, i1 %278) #5, !dbg !34
  ret void, !dbg !35
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #2

; Function Attrs: convergent nocallback nounwind memory(inaccessiblemem: readwrite)
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32) #3

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>) #4

attributes #0 = { nounwind "nvvm.reqntid"="256" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nounwind }
attributes #3 = { convergent nocallback nounwind memory(inaccessiblemem: readwrite) }
attributes #4 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #5 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "_triton.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_047_sum_over_a_dimension")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 4, !"nvvm-reflect-ftz", i32 1}
!4 = distinct !DISubprogram(name: "sum_dim1_kernel", linkageName: "sum_dim1_kernel", scope: !1, file: !1, line: 17, type: !5, scopeLine: 17, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{null, !7, !7, !9, !9, !10, !10}
!7 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !8, size: 64, dwarfAddressSpace: 1)
!8 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !DIDerivedType(tag: DW_TAG_pointer_type, name: "pointer", baseType: !11, size: 64, dwarfAddressSpace: 1)
!11 = !DIBasicType(name: "unknown_type", encoding: DW_ATE_signed)
!12 = !DILocation(line: 18, column: 13, scope: !4)
!13 = !DILocation(line: 19, column: 12, scope: !4)
!14 = !DILocation(line: 19, column: 41, scope: !4)
!15 = !DILocation(line: 20, column: 12, scope: !4)
!16 = !DILocation(line: 25, column: 60, scope: !4)
!17 = !DILocation(line: 22, column: 5, scope: !4)
!18 = !DILocation(line: 0, scope: !4)
!19 = !DILocation(line: 26, column: 14, scope: !4)
!20 = !DILocation(line: 24, column: 24, scope: !4)
!21 = !DILocation(line: 24, column: 16, scope: !4)
!22 = !DILocation(line: 23, column: 15, scope: !4)
!23 = !DILocation(line: 24, column: 46, scope: !4)
!24 = !DILocation(line: 25, column: 36, scope: !4)
!25 = !DILocation(line: 25, column: 35, scope: !4)
!26 = !DILocation(line: 25, column: 16, scope: !4)
!27 = !DILocation(line: 25, column: 9, scope: !4)
!28 = !DILocation(line: 287, column: 12, scope: !29, inlinedAt: !31)
!29 = distinct !DILexicalBlockFile(scope: !4, file: !30, discriminator: 0)
!30 = !DIFile(filename: "standard.py", directory: "/home/pedro/.mb-jobs/.mb/envs/bench/.pixi/envs/bench/lib/python3.14/site-packages/triton/language")
!31 = !DILocation(line: 314, column: 12, scope: !29, inlinedAt: !32)
!32 = !DILocation(line: 26, column: 43, scope: !33)
!33 = distinct !DILexicalBlockFile(scope: !4, file: !1, discriminator: 0)
!34 = !DILocation(line: 26, column: 5, scope: !4)
!35 = !DILocation(line: 17, column: 1, scope: !4)
