declare float @llvm.fma.f32(float, float, float)

define float @negated(float %a, float %b, float %c) {
  %sum = call float @llvm.fma.f32(float %a, float %b, float %c)
  %negative = fneg float %sum
  ret float %negative
}
