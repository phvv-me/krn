## [ ] KV cache {#serving-kv}
Gate: Arithmetic, page ownership and prefix lookup are separate contracts.

### [ ] KV append {#serve-kv-append}
Depends: #async-callbacks #async-cancel #async-threads #serve-version-seal #serve-kv-descriptors
Refs: 281, 290

### [ ] Shared page ownership {#serve-shared-page-ownership}
Depends: #serve-kv-append
Refs: 291, 290, 292

### [ ] Quantized KV {#serve-quantized-kv}
Depends: #quant-integer-i8 #serve-numerical-receipts #serve-paged-attention #serve-kv-append
Refs: 285, 281
