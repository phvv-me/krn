"""The part of PyObjC's Foundation used by the Apple profiler and the Metal runtime: the
`NSURL` a metallib is loaded from, and the dictionaries IOReport answers with."""

from collections.abc import Sequence

class NSDictionary:
    def __getitem__(self, key: str) -> Sequence[NSDictionary]: ...

class NSRange:
    location: int
    length: int

class NSURL:
    @staticmethod
    def fileURLWithPath_(path: str) -> NSURL: ...

def NSMakeRange(location: int, length: int) -> NSRange: ...
