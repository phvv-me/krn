## [~] krn.unicode and krn.data — Text and collections {#text}
Gate: Memory/atomic primitives; device exceptions for requested errors.

### [x] Initial text {#done-text}
Refs: 165, 166, 167

Initial strings, columns, hashes and collections exist with per-target limits; the new Unicode contract remains unverified.

### [x] Code unit contract {#text-units .decision}
Refs: 165

Use a Python-like text facade whose len and indexing count Unicode code points over explicit UTF-8/16/32 code-unit views; grapheme indexing is explicit and str is not a literal Vector\[utf8] alias.

### [ ] UTF-8/16/32 {#text-utf}

Implement validation and transcoding with explicit code-unit/scalar/grapheme distinctions, endianness, surrogates and invalid-input rules.

#### [ ] UTF-8 validation {#text-utf8-validate .contract}
Refs: 167

Reject overlong sequences, isolated continuations, surrogate encodings and values beyond U+10FFFF with exact source byte positions. Cutoken Text.decode assumes complete sequences, so validation must precede reuse of its unchecked accessor.

#### [ ] UTF-16 validation {#text-utf16-validate .contract}
Refs: 167

Decode paired surrogates and reject incomplete or isolated pairs under strict policy while keeping byte order explicit.

#### [ ] UTF-32 validation {#text-utf32-validate .contract}
Refs: 167

Validate scalar bounds and reject surrogate values under strict policy with explicit byte order and BOM handling.

#### [ ] Transcoding {#text-transcode .contract}
Depends: #text-utf8-validate #text-utf16-validate #text-utf32-validate
Refs: 167

Convert admitted encodings with explicit strict, replace and ignore consumption rules and source positions in every decoding error. Specify malformed-sequence consumption and source offset units for strict, replace and ignore independently for each encoding pair.

### [ ] Streaming cases {#text-stream}
Refs: 47

Split sequences across buffers, incomplete tails, empty input, malformed code units and output-capacity limits.

#### [ ] Incremental decoding {#text-stream-codec .contract}
Depends: #text-utf8-validate #text-utf16-validate #text-utf32-validate #text-transcode
Refs: 47, 167

Carry incomplete sequences across chunks and distinguish an incomplete prefix from a final-flush decoding error.

### [ ] Column operations {#text-columns}
Refs: 165, 166, 167

Specify offsets, null masks, null versus NaN, output capacity and string/column ownership; make public launch examples run. Imported mutable aliases require the text-index-cache ownership rule before cached validation or code-point boundaries are reused.

### [ ] Sets and maps {#text-maps}
Refs: 165, 166, 167

Finish portable insert/find/erase and load-factor/capacity semantics; validate publication under contention.

### [ ] Multisets and sketches {#text-sketches}
Refs: 48

Add counters, Bloom filters and distinct-count estimates with explicit error contracts. Compare with cuCollections.

### [ ] Offset invariants {#text-offsets}
Depends: #text-units
Refs: 165, 167

Validate N+1 u32/u64 document offsets in encoding code units with owner-relative bounds, empty documents and independent null masks, rejecting overflow or boundaries that split an encoded character. Specify owner-relative encoding-unit offsets, slice base, independent null validity and checked u32/u64 conversion before migrating current i32 storage.

- empty versus null
- N+1 offsets
- nonzero owner base
- overflow
- split multibyte sequence

Cutoken uses u64 addresses but i32 stored counts; check every narrowing boundary during the port.

```python
# Same three documents in different storage encodings.
documents = ["", "é", "𝄞"]
utf8_offsets = [0, 0, 2, 6]
utf16_offsets = [0, 0, 1, 3]
utf32_offsets = [0, 0, 1, 2]
# Splitting the UTF-8 bytes of é into [0, 1, 2] is invalid text.
```

### [ ] Normalization {#text-normalization}

Version Unicode normalization, segmentation and case-folding data and distinguish normalization from byte-preserving transcoding.

#### [ ] Unicode data {#text-ucd-store .contract}
Refs: 166, 170

Reuse Cutoken Unicode tables and source digests with independently pinned property and normalization releases, making acquisition explicit instead of copying load-triggered network downloads.

#### [ ] Case and properties {#text-python-properties .contract}
Depends: #text-utf8-validate #text-ucd-store
Refs: 165

Implement locale-independent lower, upper, casefold and character properties against a declared Python-compatible Unicode version.

#### [ ] Decomposition {#text-normalize-decompose .contract}
Depends: #text-utf8-validate #text-ucd-store
Refs: 169

Port existing decomposition, canonical ordering and bounded scratch stages against the selected Unicode conformance fixtures before adding general text helpers.

#### [ ] Composition {#text-normalize-compose .contract}
Depends: #text-normalize-decompose
Refs: 169

Port existing composition and quick-check paths with blocking rules first, treating unresolved streaming combining sequences as a separate extension.

#### [ ] Grapheme boundaries {#text-graphemes .contract}
Depends: #text-utf8-validate #text-ucd-store
Refs: 168

Implement a named UAX29 extended-grapheme profile with official boundary fixtures while keeping word tokenization a separate operation.

#### [ ] Custom profiles {#text-tailoring .contract}
Depends: #text-ucd-store
Refs: 165, 166, 167

Represent cutok-style Unicode versions, normalization and boundary tailoring in typed immutable profiles included in cache identity.

### [ ] Python text {#text-python-facade .contract}
Refs: 165, 167

Match Python indexing, slicing and text helpers on valid decoded text while keeping storage views and optional tailoring explicit.

```python
s = "Aé𝄞e\u0301"
assert len(s) == 5             # Python code points
assert len(s.encode("utf-8")) == 10
# UTF-16 has 6 units; UTF-32 has 5; graphemes have 4.
```

#### [ ] Text indexing {#text-indexing .contract}
Depends: #text-units #text-utf8-validate
Refs: 165, 167

Implement code-point len, negative indexes and slices with the same results as Python str and no implicit normalization. Implement Python-like codepoint len, negative indexing and slicing over validated UTF8 before adding other encoded storage views.

#### [ ] Encoded views {#text-unit-view .contract}
Depends: #text-units
Refs: 165, 167

Expose UTF-8, UTF-16 and UTF-32 views with code-unit indexing and distinguish invalid raw storage from validated text. Imported mutable aliases require the text-index-cache ownership rule before cached validation or code-point boundaries are reused.

#### [ ] Index acceleration {#text-index-cache .contract}
Depends: #text-indexing
Refs: 165, 167

Build optional code-point checkpoints only for immutable or copy-owned validated storage, or under an enforceable generation and write-lease contract; disable cached validation and indexing for untracked mutable foreign aliases and test mutation into malformed UTF8 after a cached lookup.

#### [ ] Helper inventory {#text-helper-scope .contract}
Refs: 165, 167

Inventory Python string signatures and implement each admitted helper independently, preserving code-point positions, empty-substring behavior and explicit encoded views rather than adding tokenizer-specific policies.

#### [ ] Surrogate policy {#text-surrogate-policy .contract}
Refs: 165, 167

Preserve the distinction between Python strings containing isolated surrogates and strict Unicode scalar text, with explicit surrogatepass or surrogateescape profiles.

### [ ] One text four lengths {#lesson-6-4}
Depends: #text-graphemes #text-indexing #text-unit-view
Refs: 168

Publish a focused planned lesson after its APIs are admitted.

- Input: Python text `"Aé𝄞e\u0301"`; UTF8 bytes `41 C3 A9 F0 9D 84 9E 65 CC 81`.
- Expected: 5 code points; 10 UTF8 code units; 6 UTF16 code units; 5 UTF32 code units; 4 default extended grapheme clusters. UTF8 code-point boundaries=\[0,1,3,7,8,10], grapheme boundaries=\[0,1,3,7,10]. Last code point is combining acute; last grapheme is e+acute.
- Failure: Offset 2 lies inside é and must be rejected as a validated text boundary; raw byte views may still expose it.
- Resolve before implementation: Pin the segmentation profile independently from Python/UCD version; byte views and text indexes must remain different.

### [ ] Empty strings and null documents {#lesson-6-5}
Depends: #text-columns #text-offsets
Refs: 167

Publish a focused planned lesson after its APIs are admitted.

- Input: Documents `['a', '', 'é', None]`, UTF8 payload `61 C3 A9`, offsets `[0,1,1,3,3]`, validity `[True,True,True,False]`.
- Expected: Round trip preserves empty string versus null; slicing documents 1:3 preserves owner-relative base and reconstructs \['', 'é']; u32 and u64 representations agree.
- Failure: Offsets \[0,1,2,3,3] split é; decreasing offsets and beyond-payload terminal offsets are refused before unsafe reads.
- Resolve before implementation: N+1 offsets, owner-relative slice base, null validity and bounds policy. Codec reference supports byte-boundary validity; null-column layout is krn's own proposed contract.

### [ ] Chunked decoding {#lesson-6-6}
Depends: #text-stream-codec #text-normalize-compose
Refs: 169

Decode split UTF8 code units and normalize the assembled text only at final flush, checking incomplete input and a declared assembly-capacity limit without claiming incremental normalization.

### [ ] Unicode cache footprint {#unicode-table-footprint}
Depends: #text-ucd-store
Refs: 403, 404, 166, 170

Measure compressed Unicode table size, decode instructions and actual cache behavior against the uncompressed baseline instead of assuming the representation remains resident in every target cache.
