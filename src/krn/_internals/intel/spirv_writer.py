"""The child process that writes the SPIR-V of one module with LLVM's SPIR-V backend, loaded by its path with nothing of
krn imported, so it starts in a tenth of a second (`spirv.spirv`)."""

import json
import sys

import llvmlite.binding as llvm

CODEGEN_LEVEL = 0


def serve() -> None:
    """Write the module the request on standard input names: its SPIR-V after a `w`, or the verifier's refusal after
    an `r`."""
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    request = json.loads(sys.stdin.buffer.read())
    try:
        kind, payload = b"w", _written(request["module"], request["triple"], request["extensions"])
    except RuntimeError as error:
        kind, payload = b"r", str(error).encode()
    sys.stdout.buffer.write(kind + payload)


def _written(module: str, triple: str, extensions: list[str]) -> bytes:
    """The SPIR-V of `module`, with the extensions set as the option of LLVM's process they are.

    The constants are folded first: the backend stops where it folds one itself and a coordinate names the same
    constant as its dimension (docs/upstream/llvm-spirv-foldimm-unreachable)."""
    llvm.set_option("krn", f"-spirv-ext={','.join(f'+{name}' for name in extensions)}")
    machine = llvm.Target.from_triple(triple).create_target_machine(opt=CODEGEN_LEVEL)
    parsed = llvm.parse_assembly(module)
    parsed.verify()
    passes = llvm.create_new_module_pass_manager()
    passes.add_sccp_pass()
    if "__spirv_GroupNonUniformShuffle" in module:
        passes.add_instruction_combine_pass()
    passes.run(parsed, llvm.create_pass_builder(machine, llvm.PipelineTuningOptions(speed_level=0)))
    parsed.verify()
    return machine.emit_object(parsed)
