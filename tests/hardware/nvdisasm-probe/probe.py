"""Why the env's nvdisasm answers `--version` with nothing on a Miyabi-G compute node while it answers on the login
node: each candidate krn finds, run as krn runs it and with HOME moved, with its exit code and both streams."""

import logging
import os
import subprocess
import tempfile

from krn._internals.cuda import disassembler, toolkit

logging.basicConfig(level=logging.INFO, format="%(message)s")


def run(tool: str, env: dict[str, str] | None, label: str) -> None:
    try:
        result = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=120, check=False, env=env)
    except (OSError, subprocess.TimeoutExpired) as failed:
        logging.info("%s %s: %r", label, tool, failed)
        return
    logging.info(
        "%s %s: exit %d\n  stdout %r\n  stderr %r", label, tool, result.returncode, result.stdout, result.stderr
    )


candidates = [
    str(tool)
    for tool in (disassembler._wheel_tool(), toolkit.newest(disassembler.NVDISASM), disassembler._on_path())
    if tool is not None
]
logging.info("candidates %s", candidates)
with tempfile.TemporaryDirectory() as home:
    for tool in candidates:
        run(tool, None, "as krn runs it")
        run(tool, {**os.environ, "HOME": home}, "HOME moved")
        run(tool, {"PATH": "/usr/bin:/bin"}, "bare env")
logging.info("krn's pick: %s", disassembler.nvdisasm("sm_90a"))
