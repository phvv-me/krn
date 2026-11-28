# Correctness folder M3 (bulk copy) in Julia: a direct copy of the integer part of each value, one thread a value. Metal has no bulk copy
# into shared memory and no tensor memory accelerator in this language, so the version is the plain idiom features.md names for M3 (the
# Mojo version's form), a direct copy from global memory. The integer parts are exact in float32.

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

function copy_parts!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = floor(x[i])
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, ::AbstractDict) = begin
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "values.bin")))))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(copy_parts!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
