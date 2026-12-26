"""Identify each device by its alias and its token: the host CPU is alias 0, the GPU alias 1, a token names one device

`krn.devices()` lists every device krn can launch on here, each with an alias, a token and a target. The host CPU is
alias 0 and the GPU alias 1, so the default device is the GPU and an alias never implies CPU-first selection. A token
is the identity a device is saved under: the host CPU token is its kind, the word host and the short hostname, and the
Apple GPU token is its Metal registry id. Looking a device up by its token returns the same Device object every time.
Each listed device runs the same kernel, checked against NumPy.

Milestone: 0
Topics: devices, aliases, tokens, device identity, device cache
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging
import socket

import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.runtime.settings import current_settings

log = logging.getLogger("003_baseline_identify_devices_by_alias_and_token")


@kernel
def add_two(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + 2


def main() -> None:
    devices = tuple(krn.devices())
    assert [device.token for device in devices] == [device.token for device in tuple(krn.devices())], "order changed"
    tokens = [device.token for device in devices]
    assert len(set(tokens)) == len(tokens), tokens
    by_alias = {device.alias: device for device in devices}
    cpu, gpu = by_alias[0], krn.device()
    assert cpu.kind == "cpu" and cpu.alias == 0, cpu
    if current_settings().run.device is None and current_settings().run.target is None:
        assert gpu is by_alias.get(1, cpu), (cpu, gpu)
    log.info("[inspect] aliases %s; default %s", sorted(by_alias), gpu.token)

    host_name = socket.gethostname().split(".")[0]
    assert cpu.token.split("/")[1:3] == ["cpu", "host"] and cpu.token.endswith("/" + host_name), cpu.token
    if gpu.token.startswith("apple/gpu/"):
        assert gpu.token == f"apple/gpu/registry/{gpu.adapter.registry_id}", gpu.token

    for device in devices:
        assert krn.device(device.token) is device, device.token
    assert krn.device() is krn.device() and krn.device(gpu.token) is krn.device(gpu.token)
    log.info("[inspect] each token looks up its own device, and two lookups return one Device object")

    for device in devices:
        with device:
            level = f"[device {device.target.arch}]"
            source = np.arange(300, dtype=np.float32)
            out = krn.empty((300,), dtype=T.f32)
            add_two(krn.tensor(source), out)
            np.testing.assert_array_equal(out.numpy(), source + 2)
            log.info("%s alias %d, token %s: add_two agrees with numpy", level, device.alias, device.token)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
