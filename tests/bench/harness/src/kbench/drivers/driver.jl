# The Julia side of every Julia version. The child process (child.jl) includes this file into the version's module before
# the version file, so `run!` and `placement` sit beside the version's `launch!` and its `Job`. A timed sample is `run!(job)`:
# the launch inside the device's `@sync`, so the call returns once its work is done, and the host's protocol times that
# call like any other.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    run!(job) = Metal.@sync launch!(job)
    placement() = ("gpu", string(Metal.device().name))
    synchronize_device() = Metal.synchronize()
else
    run!(job) = CUDA.@sync launch!(job)
    placement() = ("gpu", CUDA.name(CUDA.device()))
    synchronize_device() = CUDA.synchronize()
end
