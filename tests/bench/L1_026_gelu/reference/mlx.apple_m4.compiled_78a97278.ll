; MLX 0.32.4.dist (MIT license), a kernel it generated at run time, compiled with metal -O2 on 2026-11-15
; Ef4IBroadcastABFf4IBroadcastBAGf4IDivideEFHf4IErfGIf4IBroadcastHCJf4IBroadcastCHKf4IAddIJLf4IBroadcastAKMf4IBroadcastKANf4IMultiplyLMOf4IBroadcastNDPf4IBroadcastDNQf4ODivideOP_VCCC_f4_9980304959113967881_contiguous
define void @Ef4IBroadcastABFf4IBroadcastBAGf4IDivideEFHf4IErfGIf4IBroadcastHCJf4IBroadcastCHKf4IAddIJLf4IBroadcastAKMf4IBroadcastKANf4IMultiplyLMOf4IBroadcastNDPf4IBroadcastDNQf4ODivideOP_VCCC_f4_9980304959113967881_contiguous(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %1, i32 addrspace(2)* nocapture noundef readnone align 4 dereferenceable(4) "air-buffer-no-alias" %2, <3 x i32> noundef %3, <3 x i32> noundef %4) local_unnamed_addr #5 {
  %6 = extractelement <3 x i32> %3, i64 0
  %7 = zext i32 %6 to i64
  %8 = getelementptr inbounds float, float addrspace(1)* %0, i64 %7
  %9 = load float, float addrspace(1)* %8, align 4, !tbaa !59, !alias.scope !63, !noalias !66
  %10 = fmul fast float %9, 0x3FE6A09E60000000
  %11 = tail call fast float @_Z3erff(float noundef %10) #10
  %12 = fadd fast float %11, 1.000000e+00
  %13 = fmul fast float %9, 5.000000e-01
  %14 = fmul fast float %13, %12
  %15 = getelementptr inbounds float, float addrspace(1)* %1, i64 %7
  store float %14, float addrspace(1)* %15, align 4, !tbaa !59, !alias.scope !66, !noalias !63
  ret void
}
