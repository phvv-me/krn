"""Choose the executing device by the resident inputs, then the scope, then the startup default

A launch runs on the device its arguments live on when one device holds them, and krn never copies an array to another
device. A call names no device. Two residents on two devices are refused as an inference the program must settle. A
scope names the device for a block: host arrays run on it, and a resident of the other device is refused by name with
both refs and the fix. With no resident and no scope the launch takes the startup default, which `run.target` picks: a
CPU target is the host CPU, a GPU target its GPU, and a target that no visible device has is refused with the visible
architectures.

Milestone: 0
Topics: device selection, placement, scopes, residents, startup default
Needs: 015_baseline_read_and_change_settings
"""

import logging

import numpy as np

import krn
from krn import Run, configure, items, kernel
from krn import types as T
from krn._devices import DeviceLookupError, PlacementError

log = logging.getLogger("013_baseline_choose_the_device_a_launch_runs_on")


@kernel
def add_two(x, out) -> None:
    for i in items(x):
        out[i] = x[i] + 2


def main() -> None:
    gpu = krn.device()
    cpu = next(device for device in krn.devices() if device.kind == "cpu")
    source = np.arange(8, dtype=np.float32)
    on_gpu, on_cpu, out = (
        krn.tensor(source),
        krn.tensor(source, device=cpu),
        krn.empty((8,), dtype=T.f32),
    )

    add_two(on_gpu, out)
    np.testing.assert_array_equal(out.numpy(), source + 2)
    log.info("[inspect] one resident on %s: the launch runs there", gpu.token)

    if gpu.token == cpu.token:  # a CPU target pin makes the CPU the default, so both residents sit on one device
        log.info(
            "[inspect] the default is the CPU %s: both residents are on it, the cross-device refusals do not apply",
            gpu.token,
        )
    else:
        try:
            add_two(on_cpu, out)
        except PlacementError as error:
            assert "cannot infer the device" in str(error) and gpu.token in str(error) and cpu.token in str(error), str(
                error
            )
            log.info("[inspect] residents on two devices and no choice: refused, both refs named")
        else:
            raise AssertionError("two residents on two devices were not refused")

        for scope, resident in ((cpu, on_gpu), (gpu, on_cpu)):
            try:
                with scope:
                    add_two(resident, out)
            except PlacementError as error:
                assert "krn never copies for you" in str(error), str(error)
                log.info("[inspect] scope %s with a resident of the other device: refused", scope.token)
            else:
                raise AssertionError(f"scope {scope.token} accepted a resident of another device")

    host_out = np.zeros_like(source)
    with cpu:
        add_two(source, host_out)
    np.testing.assert_array_equal(host_out, source + 2)
    log.info("[device %s] host arrays under the scope of %s run there", cpu.target.arch, cpu.token)

    with gpu:
        add_two(on_gpu, out)
    np.testing.assert_array_equal(out.numpy(), source + 2)
    log.info("[device %s] a scope names the device of the resident", gpu.target.arch)

    with configure(run=Run(target=cpu.target.arch)):
        assert krn.device().token == cpu.token, krn.device().token
    with configure(run=Run(target=gpu.target.arch)):
        assert krn.device().token == gpu.token, krn.device().token
    assert krn.device().token == gpu.token
    log.info("[inspect] run.target %s starts on the CPU, %s on the GPU", cpu.target.arch, gpu.target.arch)

    absent = next(
        arch for arch in ("sm_90a", "sm_120a", "apple_m4") if arch not in {d.target.arch for d in krn.devices()}
    )
    try:
        with configure(run=Run(target=absent)):
            krn.device()
    except DeviceLookupError as error:
        assert absent in str(error), str(error)
        log.info("[inspect] run.target %s, which no visible device has: refused, names the architecture", absent)
    else:
        raise AssertionError(f"run.target {absent} found a device")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
