"""Readings are taken fresh and timestamped in UTC, and a field a device does not report raises instead of reading as
zero

`device.readings()` takes a new sample on each call, so a later call has a later `taken_at`, an aware UTC datetime. An
interval must be positive and finite, so 0 is refused by its own message, and an interval of 0.1 seconds is recorded
on the reading. A field a device does not report, such as the free memory of an Apple GPU, raises a TargetError that
names the field and the device, so an unread value is never taken for zero. A device that reports the field gives a
positive number.

Milestone: 8
Topics: device readings, timestamps, sampling intervals, unavailable fields
Needs: 820_launch_read_profiler_notices_and_device_readings
"""

import logging
from datetime import UTC, timedelta

import krn
from krn.errors import TargetError

log = logging.getLogger("828_launch_read_device_readings_with_timestamps")


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        first = device.readings()
        second = device.readings()
        assert first.taken_at.tzinfo is not None and first.taken_at.utcoffset() == timedelta(0), first.taken_at
        assert first.taken_at.tzinfo == UTC and second.taken_at > first.taken_at, (first.taken_at, second.taken_at)
        assert device.readings(interval=0.1).interval == 0.1
        try:
            device.readings(interval=0)
        except ValueError as error:
            assert "interval must be positive and finite" in str(error), str(error)
        else:
            raise AssertionError("an interval of 0 was accepted")

        try:
            free = device.readings().memory_free
        except TargetError as error:
            assert "memory_free_bytes" in str(error), str(error)
            log.info("%s memory_free is not reported here: the reading raises, naming the field", level)
        else:
            assert free > 0, free
            log.info("%s memory_free %d bytes", level, free)
        log.info("%s two readings taken %s and %s", level, first.taken_at.isoformat(), second.taken_at.isoformat())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
