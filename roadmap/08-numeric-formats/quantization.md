## [ ] krn.quantization — Encoders and decoders {#quantization}
Gate: Packed storage and accumulation contracts.

### [ ] Format contract {#quant-format}
Refs: 209

### [ ] Encode and decode {#quant-codec}

Cover integer and narrow/block-scaled formats; capture QMatrix before advertising block-scaled products.

#### [ ] Integer codecs {#quant-integer-work}
Refs: 209

##### [ ] Scalar i8 codec {#quant-integer-i8}
Depends: #quant-format
Refs: 209

##### [ ] Per-axis scales {#quant-integer-axis}
Depends: #quant-integer-i8
Refs: 209

##### [ ] Packed integers {#quant-integer-packed}
Depends: #layout-packed-writes #quant-integer-i8
Refs: 209

##### [ ] Integer codecs {#quant-integer .verify}
Depends: #quant-integer-i8 #quant-integer-axis #quant-integer-packed
Refs: 209

#### [ ] FP8 codecs {#quant-fp8}
Depends: #quant-format
Refs: 124, 125, 114

#### [ ] Block codecs {#quant-block}
Depends: #quant-format
Refs: 124, 125, 114

### [ ] Use the codec {#quant-products}
Depends: #quant-format #quant-integer-i8
Refs: 124, 125, 114

### [ ] Codec cases {#quant-cases}
Depends: #quant-format #quant-integer-i8
Refs: 124, 125, 114, 9

### [ ] FP8 products {#quant-fp8-products .contract}
Depends: #la-basic-gemm #quant-format #quant-fp8
Refs: 124, 125, 114

### [ ] Groupwise W4A16 linear baseline {#quant-w4-linear}
Depends: #quant-format #quant-integer-packed #la-basic-gemm
Refs: 534, 535

### [ ] Calibrate the same linear projection with AWQ and AutoRound {#quant-calibration-recipes}
Depends: #quant-w4-linear
Refs: 534, 535

### [ ] Eight-dimensional lattice codebook experiment {#quant-lattice-e8}
Depends: #quant-w4-linear #block-map-lowering
Refs: 536
