"""The child process of every Mojo version. The host builds it with the version's folder on the import path:
`mojo build driver.mojo -I <folder> -o <binary> --fp-mode contract=off` (exact float32: no fused multiply-add), and runs it as
`<binary> <work> key=value...`, where `work` holds `in/<name>.bin` and the key=value pairs are the size's constants.

Each version's `_mojo.mojo` defines one struct `Job` with:
- `__init__(out self, work: String, constants: Dict[String, String]) raises`, which loads `work/in/<name>.bin` and stages
  the inputs on the device;
- `launch(mut self) raises`, which enqueues the version's kernels, with no copies and no synchronize;
- `write_outputs(mut self, work: String) raises`, which copies the device outputs back and writes `work/out/<name>.bin`
  as raw float32, C order.

The host writes one JSON command per line to stdin and reads one JSON line per command from stdout:
- `init` replies `{"device_timed": false, "flush": "none"}`: the host flushes the caches with its own timer;
- `call` synchronizes the device, times one `launch` to its completion, and replies `{"host_ns": <int>, "device_ns": null}`;
- `batch` with `calls` times that many back-to-back launches between two synchronizes, and replies the same shape;
- `outputs` writes the outputs and replies `{"outputs": {"ran_on": "gpu" | "cpu", "device": "<name>"}}`;
- `quit` exits. A failed command replies `{"error": "<message>"}`, which the host raises.
"""

from std.io.io import _fdopen
from std.sys import argv, stdin
from std.time import perf_counter_ns

from _mojo import Job


def command(line: String) -> String:
    var parts = line.split('"')
    return String(parts[3]) if len(parts) > 3 else String("")


def calls(line: String) raises -> Int:
    var tail = String(line[byte = line.find('"calls":') + 8 :])
    return atol(String(String(tail.split("}")[0]).split(",")[0]).strip())


def reply(mut job: Job, work: String, line: String, cmd: String) raises -> String:
    if cmd == "init":
        return '{"device_timed": false, "flush": "none"}'
    if cmd == "call":
        job.ctx.synchronize()
        var began = perf_counter_ns()
        job.launch()
        job.ctx.synchronize()
        return '{"host_ns": ' + String(perf_counter_ns() - began) + ', "device_ns": null}'
    if cmd == "batch":
        var count = calls(line)
        job.ctx.synchronize()
        var began = perf_counter_ns()
        for _ in range(count):
            job.launch()
        job.ctx.synchronize()
        return '{"host_ns": ' + String(perf_counter_ns() - began) + ', "device_ns": null}'
    if cmd == "outputs":
        job.write_outputs(work)
        var ran_on = "cpu" if job.ctx.api() == "cpu" else "gpu"
        return '{"outputs": {"ran_on": "' + ran_on + '", "device": "' + job.ctx.name() + '"}}'
    raise Error("unknown command " + cmd)


def main() raises:
    var args = argv()
    var work = String(args[1])
    var constants = Dict[String, String]()
    for arg in args[2:]:
        var pair = String(arg).split("=")
        constants[String(pair[0])] = String(pair[1])
    var job = Job(work, constants)
    # one stream over stdin for the child's whole life: Mojo 1.2's `input()` opens a stream on a fresh duplicate of
    # stdin each call and never closes it, so the child ran out of descriptors after about 1000 commands (fixed
    # upstream by commit 26b974c8c of modular/modular, after 1.2)
    var commands = _fdopen["r"](stdin)
    while True:
        var line: String
        try:
            line = commands.readline()
        except:
            break
        if not line:
            break
        var cmd = command(line)
        if cmd == "quit":
            break
        try:
            print(reply(job, work, line, cmd), flush=True)
        except e:
            print('{"error": "' + String(e).replace('"', "'") + '"}', flush=True)
