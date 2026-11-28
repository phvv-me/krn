## [~] Translated references {#translations-2}
Gate: Code is a proposed contract; independent fixture checks do not establish compilation or hardware execution.

### [x] Row softmax {#translation-softmax}
Depends: #num-config-portable #return-allocation #reduce-native
Refs: 369

### [~] Layer normalization {#translation-normalization}
Depends: #num-zero #return-allocation #error-handlers #reduce-native
Refs: 263

### [~] Transpose and layout {#translation-transpose}
Depends: #return-allocation #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150, 64

### [~] Named specialization {#translation-named-specialization .contract}
Depends: #return-allocation #callable-cases #specialization-scenarios
Refs: 387, 386
