## [~] Host launch API {#launch-1}

### [~] Public launch surface {#launch-public-surface}
Depends: #api-launchers #device-aliases

### [x] Placement precedence {#launch-placement}
Depends: #device-selection #device-argument-access #launch-owned-arrays #launch-placement-decision

### [x] Device scopes {#launch-device-context}
Depends: #device-cache

### [!] Native context binding {#launch-driver-rebind}
Depends: #device-cache #launch-device-context

### [x] Typed launch selectors {#launch-selectors}
Depends: #api-launchers #launch-placement #launch-shorthand-contract

### [x] Input ownership {#launch-owned-arrays}
Depends: #return-structure #device-cache

### [x] Stream validation {#launch-stream-owner}
Depends: #device-stream-validation #launch-placement

### [~] Result completion {#launch-result-readiness}
Depends: #return-structure #launch-owned-arrays

### [x] Code and context caches {#launch-binding-cache}
Depends: #device-cache #device-session-cases
