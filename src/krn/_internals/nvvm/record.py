"""The error record of an NVVM kernel that can fail: the envelope of `krn._internals.records` as a packed struct, and
`_krn_report`, the module function that claims the next slot of the launch's buffer and copies a failed lane's record
there.

The buffer is the transport of `krn.exceptions.transport`: the claim counter at byte 0, the flags at byte 4, the
capacity at byte 8, then `capacity` records. A lane builds its record in its own memory and reports it once, from the
kernel's return block, so the copy is of a complete record. A claim past the capacity stores nothing, and the claim that
wraps the counter sets the saturated flag, as the host expects.

On AIR the same record and the same function are printed with typed pointers: the buffer is an `i8` pointer that each
access bitcasts to the word it reads or writes, and the record is reached through a typed pointer to its struct.
"""

from krn._internals.records.envelope import VERSION, RecordKind, envelope_size
from krn.exceptions.transport import COUNTER_MAX, FLAG_SATURATED, HEADER_BYTES

from .dialect import Dialect
from .function import Function

TYPE = "%krn.record"
REPORT = "_krn_report"
# The packed fields in the envelope's order, each with its index in the struct. The pad keeps `class` at byte 4.
FIELD_INDEX = {
    "version": 0,
    "kind": 1,
    "flags": 2,
    "class": 4,
    "site": 5,
    "cause_class": 6,
    "cause_site": 7,
    "seq": 8,
    "block": 9,
    "thread": 10,
    "item": 11,
    "args": 12,
}
FIELD_TYPE = {  # the LLVM type of each named field, which a typed pointer to it names
    "version": "i8",
    "kind": "i8",
    "flags": "i8",
    "class": "i16",
    "site": "i16",
    "cause_class": "i16",
    "cause_site": "i16",
    "seq": "i32",
    "block": "i32",
    "thread": "i32",
    "item": "i64",
}
ARGS = FIELD_INDEX["args"]
BUFFER = 1  # the address space of the launch's buffer, the same as its tensors'


class ErrorRecord:
    """One record of `slots` argument words: its LLVM struct type, its module function, and the GEPs that write its
    fields. Its size and field offsets are those of `envelope_dtype`."""

    def __init__(self, slots: int, dialect: Dialect) -> None:
        self.slots = slots
        self.dialect = dialect

    @property
    def size(self) -> int:
        return envelope_size(self.slots)

    def definition(self) -> str:
        """The struct type, packed so that each field sits at the byte offset the envelope gives it."""
        return f"{TYPE} = type <{{ i8, i8, i8, i8, i16, i16, i16, i16, i32, i32, i32, i64, [{self.slots} x i64] }}>"

    def field(self, function: Function, record: str, name: str) -> str:
        """The operand of a pointer to the field `name` of the record at `record`, typed as that field."""
        pointer = self.dialect.stack_pointer(FIELD_TYPE[name])
        record_type = self.dialect.stack_pointer(TYPE)
        gep = f"getelementptr inbounds {TYPE}, {record_type} {record}, i32 0, i32 {FIELD_INDEX[name]}"
        return f"{pointer} {function.compute(gep)}"

    def argument(self, function: Function, record: str, position: int) -> str:
        """The operand of a pointer to the argument word `position` of the record at `record`."""
        words_type = self.dialect.stack_pointer(f"[{self.slots} x i64]")
        words = function.compute(
            f"getelementptr inbounds {TYPE}, {self.dialect.stack_pointer(TYPE)} {record}, i32 0, i32 {ARGS}"
        )
        element = f"getelementptr inbounds [{self.slots} x i64], {words_type} {words}, i64 0, i64 {position}"
        return f"{self.dialect.stack_pointer('i64')} {function.compute(element)}"

    def report(self) -> str:
        """`_krn_report(buffer, record, block, thread)`: claims a slot with a relaxed add on the counter, sets the
        saturated flag when the claim wraps it, and copies the record, stamped with its version, kind, claim and rank,
        into the slot when the claim is below the capacity."""
        if self.dialect.typed:
            return self._air_report()
        claim_wrap = f"icmp eq i32 %claim, {COUNTER_MAX}"
        return "\n".join(
            [
                f"define internal void @{REPORT}(ptr addrspace({BUFFER}) %buffer, ptr %record, i32 %block,"
                " i32 %thread) {",
                f"  %claim = atomicrmw add ptr addrspace({BUFFER}) %buffer, i32 1 monotonic",
                f"  %wrapped = {claim_wrap}",
                "  br i1 %wrapped, label %saturate, label %room",
                "saturate:",
                f"  %flags = getelementptr i8, ptr addrspace({BUFFER}) %buffer, i64 4",
                f"  %unused = atomicrmw or ptr addrspace({BUFFER}) %flags, i32 {FLAG_SATURATED} monotonic",
                "  br label %room",
                "room:",
                f"  %capacity.at = getelementptr i8, ptr addrspace({BUFFER}) %buffer, i64 8",
                f"  %capacity = load i32, ptr addrspace({BUFFER}) %capacity.at, align 4",
                "  %fits = icmp ult i32 %claim, %capacity",
                "  br i1 %fits, label %write, label %done",
                "write:",
                "  %index = zext i32 %claim to i64",
                f"  %offset = mul i64 %index, {self.size}",
                f"  %records = getelementptr i8, ptr addrspace({BUFFER}) %buffer, i64 {HEADER_BYTES}",
                f"  %slot = getelementptr i8, ptr addrspace({BUFFER}) %records, i64 %offset",
                f"  %word = load {TYPE}, ptr %record, align 8",
                f"  %stamped = insertvalue {TYPE} %word, i8 {VERSION}, {FIELD_INDEX['version']}",
                f"  %kinded = insertvalue {TYPE} %stamped, i8 {RecordKind.ERROR.value}, {FIELD_INDEX['kind']}",
                f"  %sequenced = insertvalue {TYPE} %kinded, i32 %claim, {FIELD_INDEX['seq']}",
                f"  %blocked = insertvalue {TYPE} %sequenced, i32 %block, {FIELD_INDEX['block']}",
                f"  %threaded = insertvalue {TYPE} %blocked, i32 %thread, {FIELD_INDEX['thread']}",
                f"  store {TYPE} %threaded, ptr addrspace({BUFFER}) %slot, align 8",
                "  br label %done",
                "done:",
                "  ret void",
                "}",
            ]
        )

    def _air_report(self) -> str:
        """`_krn_report` on AIR: the same claim, flags and copy as `report`, through typed pointers. The buffer is
        bytes, so each word is reached by a byte offset and bitcast to its type; the record is copied as one struct."""
        buffer = self.dialect.pointer(BUFFER)
        word = f"i32 addrspace({BUFFER})*"
        slot_type = f"{TYPE} addrspace({BUFFER})*"
        return "\n".join(
            [
                f"define internal void @{REPORT}({buffer} %buffer, {TYPE}* %record, i32 %block, i32 %thread) {{",
                f"  %counter = bitcast {buffer} %buffer to {word}",
                f"  %claim = atomicrmw add {word} %counter, i32 1 monotonic",
                f"  %wrapped = icmp eq i32 %claim, {COUNTER_MAX}",
                "  br i1 %wrapped, label %saturate, label %room",
                "saturate:",
                f"  %flags.at = getelementptr i8, {buffer} %buffer, i64 4",
                f"  %flags = bitcast {buffer} %flags.at to {word}",
                f"  %unused = atomicrmw or {word} %flags, i32 {FLAG_SATURATED} monotonic",
                "  br label %room",
                "room:",
                f"  %capacity.at = getelementptr i8, {buffer} %buffer, i64 8",
                f"  %capacity.p = bitcast {buffer} %capacity.at to {word}",
                f"  %capacity = load i32, {word} %capacity.p, align 4",
                "  %fits = icmp ult i32 %claim, %capacity",
                "  br i1 %fits, label %write, label %done",
                "write:",
                "  %index = zext i32 %claim to i64",
                f"  %offset = mul i64 %index, {self.size}",
                f"  %records = getelementptr i8, {buffer} %buffer, i64 {HEADER_BYTES}",
                f"  %slot.at = getelementptr i8, {buffer} %records, i64 %offset",
                f"  %slot = bitcast {buffer} %slot.at to {slot_type}",
                f"  %word.value = load {TYPE}, {TYPE}* %record, align 8",
                f"  %stamped = insertvalue {TYPE} %word.value, i8 {VERSION}, {FIELD_INDEX['version']}",
                f"  %kinded = insertvalue {TYPE} %stamped, i8 {RecordKind.ERROR.value}, {FIELD_INDEX['kind']}",
                f"  %sequenced = insertvalue {TYPE} %kinded, i32 %claim, {FIELD_INDEX['seq']}",
                f"  %blocked = insertvalue {TYPE} %sequenced, i32 %block, {FIELD_INDEX['block']}",
                f"  %threaded = insertvalue {TYPE} %blocked, i32 %thread, {FIELD_INDEX['thread']}",
                f"  store {TYPE} %threaded, {slot_type} %slot, align 8",
                "  br label %done",
                "done:",
                "  ret void",
                "}",
            ]
        )
