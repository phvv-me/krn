; MLX 0.32.4.dist (MIT license), a kernel it generated at run time, compiled with metal -O2 on 2026-11-15
; Cf4IBroadcastABDf4IBroadcastBAEf4OPowerCD_VC_f4_11275350073939794026_contiguous
define void @Cf4IBroadcastABDf4IBroadcastBAEf4OPowerCD_VC_f4_11275350073939794026_contiguous(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %1, i32 addrspace(2)* nocapture noundef readnone align 4 dereferenceable(4) "air-buffer-no-alias" %2, <3 x i32> noundef %3, <3 x i32> noundef %4) local_unnamed_addr #5 {
  %6 = extractelement <3 x i32> %3, i64 0
  %7 = zext i32 %6 to i64
  %8 = getelementptr inbounds float, float addrspace(1)* %0, i64 %7
  %9 = load float, float addrspace(1)* %8, align 4, !tbaa !59, !alias.scope !63, !noalias !66
  %10 = tail call fast float @air.fast_pow.f32(float %9, float 3.000000e+00) #8
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 %7
  store float %10, float addrspace(1)* %11, align 4, !tbaa !59, !alias.scope !66, !noalias !63
  ret void
}
