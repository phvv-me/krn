## [ ] krn.quantization — Encoders and decoders {#quantization}
Gate: Packed storage and accumulation contracts.

### [ ] Format contract {#quant-format}
Refs: 209

Specify scales, zero points, rounding, saturation, block layout, serialization and malformed-input handling. Specify format bits independently from quantization recipes and declare positive finite scales, zero-point dtype, rounding, clipping and scale shapes.

- zero/negative/nonfinite scale
- per-tensor/per-axis/block scale shape
- odd packed tail
- zero-sized tensor

ONNX is a compatibility reference, not an obligation to copy every format or default.

### [ ] Encode and decode {#quant-codec}

Cover integer and narrow/block-scaled formats; capture QMatrix before advertising block-scaled products.

#### [ ] Integer codecs {#quant-integer-work}
Refs: 209

Implement these bounded slices independently; the final integration gate preserves the existing stable task ID.

##### [ ] Scalar i8 codec {#quant-integer-i8}
Depends: #quant-format
Refs: 209

Implement per-tensor signed i8 encoding and reconstruction with explicit rounding, clipping, scale and zero-point cases.

##### [ ] Per-axis scales {#quant-integer-axis}
Depends: #quant-integer-i8
Refs: 209

Add declared scale and zero-point broadcasting by axis with shape mismatch and zero-range cases.

##### [ ] Packed integers {#quant-integer-packed}
Depends: #layout-packed-writes #quant-integer-i8
Refs: 209

Pack and reconstruct one admitted signed sub-byte format with explicit bit order, odd tails and physical-store ownership.

Built in part, 2026-11-13 (lane lang; the item stays open): sub-byte integer loads (i2, u2, i4, u4). The host copy packs the low lane first and pads the last byte, so any element count is accepted; a load widens one element to the byte type in the shared printer on apple_m4 and neon (AIR and llvmlite), and packed device tensors are read-only views. Stores, tile loads and stores, atomics, whole-tensor reductions, block-shared arrays, readback, allocation, import and CUDA export are refused by name until a packed store has an atomic byte update (a packed store is a read-modify-write of a byte another thread may write). Evidence: `tests/integration/test_sub_byte.py` (7 cases) and `examples/working/197_language_read_packed_int4.py`; instruction-level IR gate identical on 532 example texts. Next proof: the NVVM load on silo and pedro-cvlab; the store path and the odd-tail round trip through a packed store.

##### [ ] Integer codecs {#quant-integer .verify}
Depends: #quant-integer-i8 #quant-integer-axis #quant-integer-packed
Refs: 209

Accept integer quantization only after separate i8, per-axis and admitted packed-format receipts agree with independent encoders and reconstruction oracles.

#### [ ] FP8 codecs {#quant-fp8}
Depends: #quant-format
Refs: 124, 125, 114

Implement admitted FP8 encodings and reconstruction with explicit rounding, saturation and special-value behavior.

#### [ ] Block codecs {#quant-block}
Depends: #quant-format
Refs: 124, 125, 114

Implement admitted packed FP4 and block-scaled formats with scale metadata, edge-block and alignment checks.

### [ ] Use the codec {#quant-products}
Depends: #quant-format #quant-integer-i8
Refs: 124, 125, 114

Implement products for the admitted i8 recipe with explicit reconstruction/product/accumulator/output semantics and include conversion costs; record the exact format and target instead of claiming every packed or FP8 path.

Removed from `src/krn/frontend` on 2026-11-12, as placeholders that could not lower: `Tile.quantize`, `QTile.dequantize`, `QTile.mma`, `QTile.__matmul__` and `QMatrix.__getitem__` (the codes and scales of a tile, #quant-block). The codec bodies exist at tensor level in `src/krn/frontend/block_scaling.py` (`quantize`, `dequantize`, `quantize_nvfp4`, `dequantize_nvfp4`), so the tile form reuses them. What is missing: a block-scaled value in capture (no tile of codes exists, and CONTRIBUTING rule 46 makes the format an element type of `Tile` rather than a `QTile`, which is #type-system step 2). Acceptance: on the Mac, `x[rows, cols].quantize(MXFP4)` and the tile `dequantize` agree bit for bit with `block_scaling.quantize` and `dequantize` over the same 32-element blocks, the NVFP4 pair likewise over 16-element blocks, and a tile whose extent is not a whole number of blocks is refused by name.

### [ ] Codec cases {#quant-cases}
Depends: #quant-format #quant-integer-i8
Refs: 124, 125, 114, 9

Round trips, boundary ties, saturation, sub-byte tails, corrupt metadata and downstream error/quality at matched memory cost. Start with the admitted i8 recipe and add formats only with their own codec receipts; a passed selected-format case does not certify the whole format family.

### [ ] FP8 products {#quant-fp8-products .contract}
Depends: #la-basic-gemm #quant-format #quant-fp8
Refs: 124, 125, 114

Qualify native or composed FP8 products only after the selected codec and backend product/scaling contracts pass, comparing reconstruction error and conversion cost; an Apple composed path is a separate measured capability.

### [ ] Groupwise W4A16 linear baseline {#quant-w4-linear}
Depends: #quant-format #quant-integer-packed #la-basic-gemm
Refs: 534, 535

First experiment: one linear projection with FP16 activations and groupwise 4-bit weights. Specify grouping along input channels, nibble order, signed range, scale precision, optional zero point, accumulator and output type. Export an independently readable fixture including dimensions and padding. For unsigned codes [1, 15], low nibble first gives 0xf1; test odd tails, a zero group, a clipped outlier and a partial final group. Compare unpacked bytes exactly, then compare device output to dense multiplication of independently reconstructed weights. Measure decode (one token) and prefill separately, including scale traffic. Preserve the straightforward unpack-then-multiply route as a baseline for fused tile decoding.

### [ ] Calibrate the same linear projection with AWQ and AutoRound {#quant-calibration-recipes}
Depends: #quant-w4-linear
Refs: 534, 535

Freeze one licensed checkpoint revision, layer, tokenizer, calibration/held-out sample IDs and token budget. Start with groupwise round-to-nearest. For AWQ, collect input-channel activation magnitudes and select channel scales on calibration inputs; check the compensating activation and weight transforms preserve the dense product before packing. For AutoRound, tune rounding and clipping to minimize block-output error; record seed, step count, learning rate, time and peak calibration memory. Calibration may run offline in optional Torch. Export both to the same logical groupwise format where compatible, and reject unknown upstream layout versions when importing. Run inference without the calibrator. Report held-out normalized output error and downstream quality at matched effective bits/weight, including scales and padding, before picking a recipe.

### [ ] Eight-dimensional lattice codebook experiment {#quant-lattice-e8}
Depends: #quant-w4-linear #block-map-lowering
Refs: 536

Start with the finite E8P codebook and ordering in the pinned QuIP# implementation. A 16-bit index represents eight weights at two index bits per weight before side information. Specify signs, scale, coordinate permutation, transform seed, padding and inverse transform in the artifact. For a small matrix, compare a butterfly Hadamard implementation with an explicitly formed normalized matrix; verify norm preservation and inverse on a basis vector. Check every index against the reference table, deterministic ties and reconstruction error against brute-force nearest-codeword search on tiny inputs. Then compare dense decode plus GEMV to tile-local decode plus GEMV. Compare against a scalar two-bit baseline with equivalent metadata accounting. Report transform and table costs, especially for batch one, before proposing an API or another lattice.
