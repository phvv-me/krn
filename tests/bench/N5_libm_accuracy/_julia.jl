# Correctness folder N5 (libm accuracy) in Julia: the sine of each float32 value in [-1000, 1000] by Julia's precise sin on the device, one
# thread an element, with no fast-math switch set (the Mojo version's form). The target's own precise sine is the row the folder checks
# against the ULP bound its device states. The arithmetic around it is exact IEEE float32.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256

function precise_sin!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = sin(x[i])
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
end

Job(work, ::AbstractDict) = begin
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(precise_sin!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
