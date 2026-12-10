## [ ] krn.quantization — Encoders and decoders {#quantization}
Gate: Packed storage and accumulation contracts.

### [ ] Format contract {#quant-format}

### [ ] Encode and decode {#quant-codec}

Cover integer and narrow/block-scaled formats; capture `Matrix[NVFP4]` (the format as the element type, rule 46; `QTile` and `QMatrix` were deleted 2026-12-01) before advertising block-scaled products.

#### [ ] Integer codecs {#quant-integer-work}

##### [ ] Scalar i8 codec {#quant-integer-i8}
Depends: #quant-format

##### [ ] Per-axis scales {#quant-integer-axis}
Depends: #quant-integer-i8

##### [ ] Packed integers {#quant-integer-packed}
Depends: #layout-packed-writes #quant-integer-i8

##### [ ] Integer codecs {#quant-integer .verify}
Depends: #quant-integer-i8 #quant-integer-axis #quant-integer-packed

#### [ ] FP8 codecs {#quant-fp8}
Depends: #quant-format

#### [ ] Block codecs {#quant-block}
Depends: #quant-format

### [ ] Use the codec {#quant-products}
Depends: #quant-format #quant-integer-i8

### [ ] Codec cases {#quant-cases}
Depends: #quant-format #quant-integer-i8

### [ ] FP8 products {#quant-fp8-products .contract}
Depends: #la-basic-gemm #quant-format #quant-fp8

### [ ] Groupwise W4A16 linear baseline {#quant-w4-linear}
Depends: #quant-format #quant-integer-packed #la-basic-gemm

### [ ] Calibrate the same linear projection with AWQ and AutoRound {#quant-calibration-recipes}
Depends: #quant-w4-linear

### [ ] Eight-dimensional lattice codebook experiment {#quant-lattice-e8}
Depends: #quant-w4-linear #block-map-lowering
