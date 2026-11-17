## [ ] Pattern primitives {#text-patterns}
Gate: Optional general matching beyond the first string helpers; Cutoken is a source reference and downstream consumer.

### [ ] Pattern tables {#text-regex-compiler}
Depends: #text-ucd-store
Refs: 312, 170, 47

Compile an explicitly admitted pattern grammar into versioned scalar classes and UTF-8 automata with ordered matching, independent of tokenizer models, vocabularies or merge rules.

### [ ] Pattern scanning {#text-regex-walker}
Depends: #text-utf8-validate #text-regex-compiler
Refs: 312, 170, 47

Scan validated UTF-8 with table-driven walkers and verified boundary repair, returning ordered match spans without implying Python re feature parity or token IDs.
