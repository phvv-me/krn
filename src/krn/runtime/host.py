"""host: everything the Python program around the kernels uses, grouped so that it does not crowd the kernel language.

from krn import host

host.Device.current()     the device kernels launch on, found from the machine, never registered
host.device(selector)     the device at an index of krn.devices(), or of a device token, one object per device
host.Stream, host.Event   in-order queues and awaitable points in them
host.Graph                recorded launches that replay with one call
host.Settings             immutable grouped settings snapshots
host.Ladder               precision ladders
host.System.detect()      machine inventory and compiler target
"""

from krn.backends import Backend
from krn.frontend.pipeline import (
    Channel,
    Lane,
    Latest,
    Memory,
    Move,
    Moved,
    Place,
    Slot,
    Ticket,
    Transfer,
    join,
    route,
)
from krn.frontend.precision import Ladder, Resolution, Route
from krn.hw.enums import DeviceKind
from krn.hw.system import System

from ..errors import BackendUnavailable
from .api import Device, Event, Graph, Stream, current_stream, default_device, device
from .compile_options import Opt
from .launcher import Bound, Launcher
from .settings import Policy, Settings

__all__ = [
    "Backend",
    "BackendUnavailable",
    "Bound",
    "Channel",
    "Device",
    "DeviceKind",
    "Event",
    "Graph",
    "Ladder",
    "Lane",
    "Latest",
    "Launcher",
    "Memory",
    "Move",
    "Moved",
    "Opt",
    "Place",
    "Policy",
    "Resolution",
    "Route",
    "Settings",
    "Slot",
    "Stream",
    "System",
    "Ticket",
    "Transfer",
    "current_stream",
    "default_device",
    "device",
    "join",
    "route",
]
