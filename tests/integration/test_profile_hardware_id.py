"""A profile names the card that ran its work: a profile of a launch on the default device carries that device's
identity token, the token survives save and load, and a profile written before the token existed loads with none."""

import json

import numpy as np
import pytest

import krn
from krn import Items, T, Vector, items, kernel
from krn.profile import Profile, Profiler


@kernel
def copy_each(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]


@pytest.mark.hardware
def test_a_profile_of_a_launch_names_the_card_and_keeps_it_through_save_and_load(tmp_path) -> None:
    device = krn.device()
    host = np.arange(257, dtype=np.uint32)
    dx = krn.tensor(host, device=device)
    out = krn.zeros(host.size, dtype=T.u32, device=device)

    def work() -> None:
        copy_each(dx, out, launch=Items(host.size))
        device.sync()

    _, profile = Profiler.capture(work)
    assert profile.hardware_id == device.token
    path = tmp_path / "profile.json"
    profile.save(path)
    assert Profile.load(path).hardware_id == device.token


def test_a_profile_written_before_the_token_existed_loads_with_none(tmp_path) -> None:
    path = tmp_path / "old.json"
    profile = Profile()
    profile.save(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document.pop("hardware_id", None)
    path.write_text(json.dumps(document), encoding="utf-8")
    assert Profile.load(path).hardware_id == ""
