"""The device objects a stream keeps alive until the device passes the marker after the work that reads them."""


class Retained:
    """A device object held until the work that reads it is done. The keeper needs the reference only, so the
    contract is the holding itself and no method."""
