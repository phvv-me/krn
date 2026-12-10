"""Five ways to launch one kernel refuse each defect with the same exception and the same message, and give the same
bytes when they succeed

A kernel can be launched as `kernel(x, out)`, with `launch=Items(n)`, through `device.launcher(...)`, through its
`bind(...)` call, or through `submit(...)`. For a float64 array for an f32 parameter, an output that aliases the input
and a read-only output, every route raises the same exception type with the same message, and the good launch gives the
same bytes on every route. An array from the other device of the Mac is refused on every route, but the routes do not
agree on the type yet: the call raises PlacementError and the other four raise AccessError. The example reports that
split and does not assert one type, so the gap stays visible.

Milestone: 8
Topics: launch routes, one validation path, refusal messages shared by routes, identical bytes across routes
Needs: 107_language_refuse_bad_arguments_on_every_route
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError, DeviceError

log = logging.getLogger("836_launch_five_routes_refuse_the_same_defects")

N = 4


@kernel
def scale(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = x[i] * 2.0


def routes(device: krn.host.Device, kern, *arguments):
    """The five launch routes, each as a thunk that launches and syncs."""
    with device:
        launcher = device.launcher(kern, Items(N))
        return {
            "call": lambda: (kern(*arguments, launch=Items(N)), device.sync()),
            "launcher": lambda: (launcher(*arguments), device.sync()),
            "bind": lambda: (launcher.bind(*arguments)(), device.sync()),
            "submit": lambda: (launcher.submit(*arguments), device.sync()),
        }


def outcome(thunk) -> tuple[str, str] | None:
    """The exception type and message a thunk raises, or None when it runs."""
    try:
        thunk()
    except (TypeError, CaptureError, DeviceError) as error:  # the table compares what each route raises
        return type(error).__name__, str(error).splitlines()[0]
    return None


def check_defect(name: str, device: krn.host.Device, kern, *arguments) -> None:
    results = {route: outcome(thunk) for route, thunk in routes(device, kern, *arguments).items()}
    assert all(results[route] is not None for route in results), (name, results)
    assert len(set(results.values())) == 1, (name, results)
    log.info("[device %s] %s refused on all five routes: %s", device.target.arch, name, next(iter(results.values())))


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    x = krn.tensor(np.arange(N, dtype=np.float32), device=device)
    out = krn.zeros(N, dtype=T.f32, device=device)
    ref = np.arange(N, dtype=np.float32) * 2
    for route in routes(device, scale, x, out):
        out_route = krn.zeros(N, dtype=T.f32, device=device)
        routes_out = routes(device, scale, x, out_route)[route]
        routes_out()
        np.testing.assert_array_equal(out_route.numpy(), ref, err_msg=route)
    log.info("[device %s] a good launch gives the same bytes on all five routes", device.target.arch)

    check_defect("an aliased output", device, scale, x, x)
    check_defect(
        "a float64 array for an f32 parameter",
        device,
        scale,
        krn.tensor(np.arange(N, dtype=np.float64), device=device),
        out,
    )
    frozen = np.zeros(N, np.float32)
    frozen.setflags(write=False)
    check_defect("a read-only output", device, scale, x, frozen)

    others = [other for other in krn.devices() if other.target.arch != device.target.arch]
    if others:
        foreign = krn.tensor(np.arange(N, dtype=np.float32), device=others[0])
        mismatch = {route: outcome(thunk) for route, thunk in routes(device, scale, foreign, out).items()}
        assert all(result is not None for result in mismatch.values()), mismatch
        kinds = sorted({result[0] for result in mismatch.values() if result is not None})
        log.info("[device %s] an array from another device is refused on every route, as %s", device.target.arch, kinds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
