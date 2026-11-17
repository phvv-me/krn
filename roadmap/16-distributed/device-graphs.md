## [ ] krn.distributed {#device-graphs}

### [ ] Device communication IR {#device-communication-ir .contract}

Represent remote windows, put, get, signal, wait and collective effects without conflating local completion, buffer reuse, remote visibility or group synchronization.

#### [ ] JIT linkage {#comm-linking .contract}
Depends: #collective-adapters
Refs: 79, 103, 121

Pin device-library and compiler ABIs in cache keys and validate required symbols and relocation before launch.
