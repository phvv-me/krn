## [x] Launch contracts {#launch-decisions}

### [x] Input placement {#launch-placement-decision .decision}
Refs: 175, 485

Accepted: bare calls follow their unique resident input device; explicit launch selection or device context overrides it and mismatches raise without hidden migration.

### [x] Short calls {#launch-shorthand-contract .contract}
Depends: #device-aliases #launch-placement-decision
Refs: 175, 482, 480

Define krn.device() as a current-device query and krn.device(id) as a side-effect-free handle lookup, with typed Device and Launch selectors distinct from one-record Config specialization.

```python
# Proposed API; not current runtime support.
from krn import types as T, host as H
import krn

d = krn.device(1)
y = add_two(x)       # follows x without an explicit scope
y = add_two[d](x)    # explicit placement; no implicit copy
with d:
    y = add_two(x)
# Device lookup alone never changes the active scope.
```
