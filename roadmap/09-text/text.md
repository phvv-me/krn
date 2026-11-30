## [~] krn.unicode and krn.data — Text and collections {#text}
Gate: Memory/atomic primitives; device exceptions for requested errors.

### [x] Initial text {#done-text}

### [x] Code unit contract {#text-units .decision}

### [ ] UTF-8/16/32 {#text-utf}

Implement validation and transcoding with explicit code-unit/scalar/grapheme distinctions, endianness, surrogates and invalid-input rules.

#### [ ] UTF-8 validation {#text-utf8-validate .contract}

#### [ ] UTF-16 validation {#text-utf16-validate .contract}

#### [ ] UTF-32 validation {#text-utf32-validate .contract}

#### [ ] Transcoding {#text-transcode .contract}
Depends: #text-utf8-validate #text-utf16-validate #text-utf32-validate

### [ ] Streaming cases {#text-stream}

#### [ ] Incremental decoding {#text-stream-codec .contract}
Depends: #text-utf8-validate #text-utf16-validate #text-utf32-validate #text-transcode

### [ ] Column operations {#text-columns}

### [ ] Sets and maps {#text-maps}

### [ ] Multisets and sketches {#text-sketches}

### [ ] Offset invariants {#text-offsets}
Depends: #text-units

### [ ] Normalization {#text-normalization}

Version Unicode normalization, segmentation and case-folding data and distinguish normalization from byte-preserving transcoding.

#### [ ] Unicode data {#text-ucd-store .contract}

#### [ ] Case and properties {#text-python-properties .contract}
Depends: #text-utf8-validate #text-ucd-store

#### [ ] Decomposition {#text-normalize-decompose .contract}
Depends: #text-utf8-validate #text-ucd-store

#### [ ] Composition {#text-normalize-compose .contract}
Depends: #text-normalize-decompose

#### [ ] Grapheme boundaries {#text-graphemes .contract}
Depends: #text-utf8-validate #text-ucd-store

#### [ ] Custom profiles {#text-tailoring .contract}
Depends: #text-ucd-store

### [ ] Python text {#text-python-facade .contract}

#### [ ] Text indexing {#text-indexing .contract}
Depends: #text-units #text-utf8-validate

#### [ ] Encoded views {#text-unit-view .contract}
Depends: #text-units

#### [ ] Index acceleration {#text-index-cache .contract}
Depends: #text-indexing

#### [ ] Helper inventory {#text-helper-scope .contract}

#### [ ] Surrogate policy {#text-surrogate-policy .contract}

### [ ] One text four lengths {#lesson-6-4}
Depends: #text-graphemes #text-indexing #text-unit-view

### [ ] Empty strings and null documents {#lesson-6-5}
Depends: #text-columns #text-offsets

### [ ] Chunked decoding {#lesson-6-6}
Depends: #text-stream-codec #text-normalize-compose

### [ ] Unicode cache footprint {#unicode-table-footprint}
Depends: #text-ucd-store
