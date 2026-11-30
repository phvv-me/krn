## [ ] Examples {#examples-quantization}

### [ ] Quantization round trip {#example-4-1}
Depends: #quant-integer-i8 #quant-integer-axis #quant-integer-packed #quant-integer #quant-fp8 #quant-block #example-case-contract #bench-qualified-envelope

### [ ] Axis scales {#example-quant-axis}
Depends: #quant-integer-axis #example-case-contract #profile-provider-admission

### [ ] Packed tail {#example-quant-pack}
Depends: #quant-integer-packed #example-case-contract #profile-provider-admission

### [ ] FP8 boundary {#example-quant-fp8}
Depends: #quant-fp8 #example-case-contract #profile-provider-admission

### [ ] Packed product {#example-quant-product}
Depends: #quant-products #example-case-contract #profile-provider-admission

### [ ] Function domains {#example-science-domains}
Depends: #special-function-domains #example-case-contract #profile-provider-admission

### [ ] Scaled functions {#example-science-scaled}
Depends: #special-i0 #special-i0e #example-case-contract #profile-provider-admission

### [ ] Sampled integral {#example-science-samples}
Depends: #integrate-trapezoid #example-case-contract #profile-provider-admission

### [ ] Callable integral {#example-science-callable}
Depends: #integrate-callback #example-case-contract #profile-provider-admission

### [ ] Bounded refinement {#example-science-convergence}
Depends: #integrate-adaptive-study #example-case-contract #profile-provider-admission
