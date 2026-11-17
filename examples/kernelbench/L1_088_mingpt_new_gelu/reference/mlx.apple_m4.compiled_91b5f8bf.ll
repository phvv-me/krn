; MLX 0.32.4.dist (MIT license), a kernel it generated at run time, compiled with metal -O2 on 2026-11-15
; Gf4IBroadcastABHf4IBroadcastBAIf4IMultiplyGHJf4IBroadcastCDKf4IBroadcastDCLf4IMultiplyJKMf4IBroadcastALNf4IBroadcastLAOf4IAddMNPf4IBroadcastOEQf4IBroadcastEORf4IMultiplyPQSf4ITanhRTf4IBroadcastSFUf4IBroadcastFSVf4IAddTUWf4IBroadcastIVXf4IBroadcastVIYf4OMultiplyWX_VCVCCC_f4f4_376020389945445511_contiguous
define void @Gf4IBroadcastABHf4IBroadcastBAIf4IMultiplyGHJf4IBroadcastCDKf4IBroadcastDCLf4IMultiplyJKMf4IBroadcastALNf4IBroadcastLAOf4IAddMNPf4IBroadcastOEQf4IBroadcastEORf4IMultiplyPQSf4ITanhRTf4IBroadcastSFUf4IBroadcastFSVf4IAddTUWf4IBroadcastIVXf4IBroadcastVIYf4OMultiplyWX_VCVCCC_f4f4_376020389945445511_contiguous(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %1, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %2, i32 addrspace(2)* nocapture noundef readnone align 4 dereferenceable(4) "air-buffer-no-alias" %3, <3 x i32> noundef %4, <3 x i32> noundef %5) local_unnamed_addr #5 {
  %7 = extractelement <3 x i32> %4, i64 0
  %8 = zext i32 %7 to i64
  %9 = getelementptr inbounds float, float addrspace(1)* %0, i64 %8
  %10 = load float, float addrspace(1)* %9, align 4, !tbaa !60, !alias.scope !64, !noalias !67
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 %8
  %12 = load float, float addrspace(1)* %11, align 4, !tbaa !60, !alias.scope !70, !noalias !71
  %13 = fmul fast float %10, 5.000000e-01
  %14 = fmul fast float %12, 0x3FA6E4E260000000
  %15 = fadd fast float %14, %10
  %16 = fmul fast float %15, 0x3FE9884540000000
  %17 = tail call fast float @air.tanh.f32(float %16) #8
  %18 = fadd fast float %17, 1.000000e+00
  %19 = fmul fast float %13, %18
  %20 = getelementptr inbounds float, float addrspace(1)* %2, i64 %8
  store float %19, float addrspace(1)* %20, align 4, !tbaa !60, !alias.scope !72, !noalias !73
  ret void
}
