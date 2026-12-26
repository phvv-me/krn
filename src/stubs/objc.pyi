"""The part of PyObjC's objc that `krn.lang.apple.npu` calls to reach the private Neural Engine framework, with the
three private classes it looks up (`lookUpClass` answers each of them by name), and the autorelease pool the Metal
runtime drains around a vendor's encoding."""

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Literal, TypedDict, overload

from Foundation import NSData, NSDictionary

_C_OUT: bytes

class objc_object:
    def __init__(self, *, c_void_p: int) -> None: ...

class NSBundle: ...

class _ANERequest(objc_object):
    @classmethod
    def requestWithInputs_inputIndices_outputs_outputIndices_weightsBuffer_perfStats_procedureIndex_(
        cls,
        inputs: Sequence[objc_object],
        input_indices: Sequence[int],
        outputs: Sequence[objc_object],
        output_indices: Sequence[int],
        weights: None,
        stats: None,
        procedure: int,
    ) -> _ANERequest: ...

class _ANEInMemoryModelDescriptor(objc_object):
    @classmethod
    def modelWithMILText_weights_optionsPlist_(
        cls, text: NSData, weights: NSDictionary, options: None
    ) -> _ANEInMemoryModelDescriptor | None: ...

class _ModelDescription(TypedDict):
    kANEFModelInputSymbolsArrayKey: Sequence[str]
    kANEFModelOutputSymbolsArrayKey: Sequence[str]

class _ModelAttributes(TypedDict):
    ANEFModelDescription: _ModelDescription

class _ANEInMemoryModel(objc_object):
    @classmethod
    def inMemoryModelWithDescriptor_(cls, descriptor: _ANEInMemoryModelDescriptor) -> _ANEInMemoryModel: ...
    def hexStringIdentifier(self) -> str: ...
    def modelAttributes(self) -> _ModelAttributes: ...
    def compileWithQoS_options_error_(
        self, qos: int, options: Mapping[str, int], error: None
    ) -> tuple[bool, str | None]: ...
    def loadWithQoS_options_error_(
        self, qos: int, options: Mapping[str, int], error: None
    ) -> tuple[bool, str | None]: ...
    def evaluateWithQoS_options_request_error_(
        self, qos: int, options: Mapping[str, int], request: _ANERequest, error: None
    ) -> tuple[bool, str | None]: ...
    def unloadWithQoS_error_(self, qos: int, error: None) -> tuple[bool, str | None]: ...

def autorelease_pool() -> AbstractContextManager[None]: ...
def loadBundle(name: str, module_globals: Mapping[str, int], *, bundle_path: str) -> NSBundle: ...
@overload
def lookUpClass(name: Literal["_ANEInMemoryModel"]) -> type[_ANEInMemoryModel]: ...
@overload
def lookUpClass(name: Literal["_ANEInMemoryModelDescriptor"]) -> type[_ANEInMemoryModelDescriptor]: ...
@overload
def lookUpClass(name: Literal["_ANERequest"]) -> type[_ANERequest]: ...
def pyobjc_id(value: NSDictionary | objc_object) -> int: ...
def registerMetaDataForSelector(
    class_name: bytes, selector: bytes, metadata: Mapping[str, Mapping[int, Mapping[str, bytes | bool | int]]]
) -> None: ...
