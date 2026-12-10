import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(message)s")


def outer():
    from ctypes import c_uint32 as u32

    def inner():
        ret: u32 = 0
        return ret

    return inner


logging.info("%s free variables of inner: %s", sys.version.split()[0], outer().__code__.co_freevars)
