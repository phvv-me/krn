# The child process of every Julia version. The host starts it as `julia --project=<drivers> child.jl <version.jl> <work>
# key=value...`, with the drivers' project, and talks to it as to the Mojo child: one JSON command per line on stdin, one
# JSON reply per line on stdout. A version runs in a process of its own, so the device memory it holds goes with the
# process, and no version's arrays meet the collector of another's session.
#
# `init` replies `{"device_timed": false, "flush": "none"}`: the host flushes the caches with its own timer. `call`
# synchronizes the device, then times one `run!` to its completion and replies `{"host_ns": <int>, "device_ns": null}`.
# `batch` with `calls` times that many back-to-back launches between two synchronizes and replies the same shape.
# `outputs` writes the outputs and replies `{"outputs": {"ran_on": "gpu", "device": "<name>"}}`. `quit` exits. A failed
# command replies `{"error": "<message>"}`, which the host raises.
#
# A version writes `share("<name>", ...)` where it uses what versions repeat verbatim: each name is a file of
# `common/jl` beside the example folders, included at that line as if the version had written it.

module Kernel
    include(joinpath(@__DIR__, "driver.jl"))
    share(names...) = foreach(name -> include(joinpath(dirname(dirname(ARGS[1])), "common", "jl", name * ".jl")), names)
    include(ARGS[1])
end

const WORK = ARGS[2]
const CONSTANTS = Dict{String,String}()
for arg in ARGS[3:end]
    key, value = split(arg, "="; limit=2)
    CONSTANTS[key] = value
end
const JOB = Kernel.Job(WORK, CONSTANTS)

function reply(line::AbstractString)
    cmd = match(r"\"cmd\":\s*\"(\w+)\"", line).captures[1]
    if cmd == "init"
        return "{\"device_timed\": false, \"flush\": \"none\"}"
    elseif cmd == "call"
        Kernel.synchronize_device()
        began = time_ns()
        Kernel.run!(JOB)
        return "{\"host_ns\": $(time_ns() - began), \"device_ns\": null}"
    elseif cmd == "batch"
        calls = parse(Int, match(r"\"calls\":\s*(\d+)", line).captures[1])
        Kernel.synchronize_device()
        began = time_ns()
        for _ in 1:calls
            Kernel.launch!(JOB)
        end
        Kernel.synchronize_device()
        return "{\"host_ns\": $(time_ns() - began), \"device_ns\": null}"
    elseif cmd == "outputs"
        Kernel.write_outputs(JOB, WORK)
        ran_on, device = Kernel.placement()
        return "{\"outputs\": {\"ran_on\": \"$ran_on\", \"device\": \"$device\"}}"
    end
    error("unknown command $cmd")
end

for line in eachline(stdin)
    occursin("\"quit\"", line) && break
    try
        println(reply(line))
    catch failure
        message = replace(sprint(showerror, failure), '"' => '\'', '\n' => ' ')
        println("{\"error\": \"$message\"}")
    end
    flush(stdout)
end
