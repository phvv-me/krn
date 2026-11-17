"""The portable table, against each device's measured denormal behavior: float32 add is portable where the target has
measured its subnormals and does not flush them, so a measured CPU has it and the Apple GPU (which flushes subnormal
adds) and the unmeasured NVIDIA and AMD targets do not. Integer arithmetic has no subnormals and is portable everywhere.
The transcendental functions, rsqrt and the other non-portable operations are absent from the table."""

import krn
from krn.compiler.dtypes import F32, sint
from krn.facts.portability import PORTABLE
from krn.facts.targets import Target

ADD_F32_ON_DEVICE = {"neon": True, "apple_m4": False}
NOT_PORTABLE = {"exp", "exp2", "exp10", "log", "log2", "log10", "pow", "rsqrt", "sinpi", "tanpi", "atan", "atan2"}


def test_add_f32_is_portable_where_subnormals_are_measured_and_not_flushed() -> None:
    assert PORTABLE["add"].covers(F32, Target.of("avx512"))
    assert not PORTABLE["add"].covers(F32, Target.of("apple_m4"))
    assert not PORTABLE["add"].covers(F32, Target.of("sm_90a"))
    assert not PORTABLE["add"].covers(F32, Target.of("gfx942"))


def test_each_device_covers_add_f32_as_its_measured_denormal_data_says() -> None:
    for device in krn.devices():
        arch = str(device.target.arch)
        assert PORTABLE["add"].covers(F32, device.target) == ADD_F32_ON_DEVICE[arch], arch


def test_integer_arithmetic_is_portable_on_every_target_and_non_portable_functions_are_absent() -> None:
    assert PORTABLE["integer"].covers(sint(32), Target.of("sm_90a"))
    assert PORTABLE["integer"].covers(sint(32), Target.of("gfx942"))
    assert not PORTABLE.keys() & NOT_PORTABLE
