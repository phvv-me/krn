## [~] Translated references {#translations-2}
Gate: Code is a proposed contract; independent fixture checks do not establish compilation or hardware execution.

### [x] Row softmax {#translation-softmax}
Depends: #num-config-portable #return-allocation #reduce-native

### [~] Layer normalization {#translation-normalization}
Depends: #num-zero #return-allocation #error-handlers #reduce-native

### [~] Transpose and layout {#translation-transpose}
Depends: #return-allocation #layout-ir-abi #layout-cpu #layout-cuda #layout-metal

### [~] Named specialization {#translation-named-specialization .contract}
Depends: #return-allocation #callable-cases #specialization-scenarios
