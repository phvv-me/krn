# Correctness folder M2 (mbarrier phases) in Julia: each integer part doubled, then plus one, as two phases of kernels on one stream. Metal
# has no mbarrier here, so the first launch stores the doubled values and the second adds one, which is how the folder's torch and Mojo
# versions stand in for the barrier. The values are integers below 2^12, exact in float32.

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

function double_phase!(doubled, values)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(values)
        @inbounds doubled[i] = 2f0 * floor(values[i])
    end
    return nothing
end

function add_phase!(y, doubled)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(doubled)
        @inbounds y[i] = doubled[i] + 1f0
    end
    return nothing
end

struct Job{X}
    values::X
    doubled::X
    y::X
end

Job(work, ::AbstractDict) = begin
    values = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "values.bin")))))
    Job(values, similar(values), similar(values))
end

function launch!(job::Job)
    groups = cld(length(job.values), THREADS)
    launch(double_phase!, THREADS, groups, job.doubled, job.values)
    launch(add_phase!, THREADS, groups, job.y, job.doubled)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
