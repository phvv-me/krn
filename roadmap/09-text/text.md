## [~] krn.unicode and krn.data — Text and collections {#text}
Gate: Memory/atomic primitives; device exceptions for requested errors.

### [x] Initial text {#done-text}
Refs: 165, 166, 167

### [x] Code unit contract {#text-units .decision}
Refs: 165

### [ ] UTF-8/16/32 {#text-utf}

Implement validation and transcoding with explicit code-unit/scalar/grapheme distinctions, endianness, surrogates and invalid-input rules.

#### [ ] UTF-8 validation {#text-utf8-validate .contract}
Refs: 167

#### [ ] UTF-16 validation {#text-utf16-validate .contract}
Refs: 167

#### [ ] UTF-32 validation {#text-utf32-validate .contract}
Refs: 167

#### [ ] Transcoding {#text-transcode .contract}
Depends: #text-utf8-validate #text-utf16-validate #text-utf32-validate
Refs: 167

### [ ] Streaming cases {#text-stream}
Refs: 47

#### [ ] Incremental decoding {#text-stream-codec .contract}
Depends: #text-utf8-validate #text-utf16-validate #text-utf32-validate #text-transcode
Refs: 47, 167

### [ ] Column operations {#text-columns}
Refs: 165, 166, 167

### [ ] Sets and maps {#text-maps}
Refs: 165, 166, 167

### [ ] Multisets and sketches {#text-sketches}
Refs: 48

### [ ] Offset invariants {#text-offsets}
Depends: #text-units
Refs: 165, 167

### [ ] Normalization {#text-normalization}

Version Unicode normalization, segmentation and case-folding data and distinguish normalization from byte-preserving transcoding.

#### [ ] Unicode data {#text-ucd-store .contract}
Refs: 166, 170

#### [ ] Case and properties {#text-python-properties .contract}
Depends: #text-utf8-validate #text-ucd-store
Refs: 165

#### [ ] Decomposition {#text-normalize-decompose .contract}
Depends: #text-utf8-validate #text-ucd-store
Refs: 169

#### [ ] Composition {#text-normalize-compose .contract}
Depends: #text-normalize-decompose
Refs: 169

#### [ ] Grapheme boundaries {#text-graphemes .contract}
Depends: #text-utf8-validate #text-ucd-store
Refs: 168

#### [ ] Custom profiles {#text-tailoring .contract}
Depends: #text-ucd-store
Refs: 165, 166, 167

### [ ] Python text {#text-python-facade .contract}
Refs: 165, 167

#### [ ] Text indexing {#text-indexing .contract}
Depends: #text-units #text-utf8-validate
Refs: 165, 167

#### [ ] Encoded views {#text-unit-view .contract}
Depends: #text-units
Refs: 165, 167

#### [ ] Index acceleration {#text-index-cache .contract}
Depends: #text-indexing
Refs: 165, 167

#### [ ] Helper inventory {#text-helper-scope .contract}
Refs: 165, 167

#### [ ] Surrogate policy {#text-surrogate-policy .contract}
Refs: 165, 167

### [ ] One text four lengths {#lesson-6-4}
Depends: #text-graphemes #text-indexing #text-unit-view
Refs: 168

### [ ] Empty strings and null documents {#lesson-6-5}
Depends: #text-columns #text-offsets
Refs: 167

### [ ] Chunked decoding {#lesson-6-6}
Depends: #text-stream-codec #text-normalize-compose
Refs: 169

### [ ] Unicode cache footprint {#unicode-table-footprint}
Depends: #text-ucd-store
Refs: 403, 404, 166, 170
