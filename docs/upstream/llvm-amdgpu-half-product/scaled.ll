target triple = "amdgcn-amd-amdhsa"

define half @scaled(half %x) {
  %wide = fpext half %x to float
  %product = fmul float %wide, 0x3F91DF46A0000000
  %narrow = fptrunc float %product to half
  ret half %narrow
}
