"""The part of PyObjC's Foundation used by the Apple profiler, the Metal runtime and the Neural Engine: the `NSRange` a
counter buffer resolves a span with, the `NSURL` a metallib is loaded from, and the objects a MIL program and an
IOSurface are described with."""

from collections.abc import Mapping

class NSObject: ...

class NSNumber:
    @classmethod
    def numberWithUnsignedLongLong_(cls, value: int) -> NSNumber: ...

class NSDictionary:
    @classmethod
    def dictionary(cls) -> NSDictionary: ...
    @classmethod
    def dictionaryWithDictionary_(cls, source: Mapping[str, int | NSNumber]) -> NSDictionary: ...

class NSData:
    @classmethod
    def dataWithBytes_length_(cls, data: bytes, length: int) -> NSData: ...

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
def NSTemporaryDirectory() -> str: ...
