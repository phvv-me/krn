## [ ] KV cache {#serving-kv}
Gate: Arithmetic, page ownership and prefix lookup are separate contracts.

### [ ] KV append {#serve-kv-append}
Depends: #async-callbacks #async-cancel #async-threads #serve-version-seal #serve-kv-descriptors
Refs: 281, 290

Implement bounded KV append and layout-aware gather/scatter with completion-dependent lifetime and ownership.

- Appending across a page boundary never corrupts neighbors; overflow, overlapping writes and cancellation before completion cannot release live storage.

### [ ] Shared page ownership {#serve-shared-page-ownership}
Depends: #serve-kv-append
Refs: 291, 290, 292

Specify reusable buffer reference and copy-on-write semantics so two users of a shared read-only prefix can diverge without corrupting each other or recycling a page before its last device use completes.

### [ ] Quantized KV {#serve-quantized-kv}
Depends: #quant-integer-i8 #serve-numerical-receipts #serve-paged-attention #serve-kv-append
Refs: 285, 281

Add one admitted KV quantization scheme with explicit scale granularity, packing, saturation and dequantization semantics before extending formats.

- Measure storage bytes and output error separately; report whether queries or attention products also use low precision rather than inferring arithmetic from the cache dtype.

Test scales per tensor, head, page or block only when admitted; changing scales must not reinterpret previously written cache pages, and saturation plus calibration identity belongs in the format descriptor.

The first portable fixture uses the admitted signed-integer codec with explicit scales; FP8 and block-scaled FP4 are separately qualified extensions, not prerequisites for this path.
