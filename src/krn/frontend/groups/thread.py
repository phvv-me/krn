from ..declarations import intercepted_by_capture
from ..scopes import Dim3


def index() -> Dim3:
    """Coordinates of this thread inside its block."""
    intercepted_by_capture("thread.index")


def fence_proxy_async() -> None:
    """Order this thread's generic-proxy accesses before its async-proxy ones, such as a bulk copy (sm_90a)."""
    intercepted_by_capture("thread.fence_proxy_async")
