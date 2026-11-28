## [~] Host launch API {#launch-1}

### [~] Public launch surface {#launch-public-surface}
Depends: #api-launchers #device-aliases
Refs: 482, 175

### [x] Placement precedence {#launch-placement}
Depends: #device-selection #device-argument-access #launch-owned-arrays #launch-placement-decision
Refs: 485, 152, 478

### [x] Device scopes {#launch-device-context}
Depends: #device-cache
Refs: 419, 482

### [!] Native context binding {#launch-driver-rebind}
Depends: #device-cache #launch-device-context
Refs: 482, 481

### [x] Typed launch selectors {#launch-selectors}
Depends: #api-launchers #launch-placement #launch-shorthand-contract
Refs: 480, 483, 488

### [x] Input ownership {#launch-owned-arrays}
Depends: #return-structure #device-cache
Refs: 175, 487, 482

### [x] Stream validation {#launch-stream-owner}
Depends: #device-stream-validation #launch-placement
Refs: 484, 152, 482

### [~] Result completion {#launch-result-readiness}
Depends: #return-structure #launch-owned-arrays
Refs: 152, 487, 483

### [x] Code and context caches {#launch-binding-cache}
Depends: #device-cache #device-session-cases
Refs: 477, 482, 488
