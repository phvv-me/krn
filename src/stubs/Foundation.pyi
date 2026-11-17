"""The part of PyObjC's Foundation used by the Apple profiler and the Metal runtime: the `NSRange` a counter buffer
resolves a span with, and the `NSURL` a metallib is loaded from."""

class NSRange:
    location: int
    length: int

class NSURL:
    @staticmethod
    def fileURLWithPath_(path: str) -> NSURL: ...

class NSProcessInfo:
    @classmethod
    def processInfo(cls) -> NSProcessInfo: ...
    def isLowPowerModeEnabled(self) -> bool: ...

def NSMakeRange(location: int, length: int) -> NSRange: ...
