target triple = "x86_64-unknown-linux-gnu"

define void @sign_of(ptr %source, ptr %target) {
  %value = load bfloat, ptr %source
  %bits = bitcast bfloat %value to i16
  %sign = and i16 %bits, -32768
  store i16 %sign, ptr %target
  ret void
}
