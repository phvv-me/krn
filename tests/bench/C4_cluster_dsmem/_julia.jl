# Correctness folder C4 (cluster and distributed shared memory) in Julia: each block takes its partner block's integer parts, the
# partner of block b being b xor 1, as a cluster of two consecutive blocks pairs. Neither Metal nor this CUDA launch uses a
# thread-block cluster here, so each thread gathers the partner block's value from global memory, the plain idiom features.md
# names for C4 (the Mojo version's form). The integer parts are exact in float32 for values below 1024.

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

function exchange!(y, values)
    t, b = lid().x, wid().x
    partner = ((b - 1) ⊻ 1) + 1
    @inbounds y[t, b] = floor(values[t, partner])
    return nothing
end

struct Job{X,Y}
    values::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    threads, blocks = parse(Int, constants["threads"]), parse(Int, constants["blocks"])
    values = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "values.bin")))), threads, blocks))
    Job(values, similar(values))
end

function launch!(job::Job)
    launch(exchange!, size(job.y, 1), size(job.y, 2), job.y, job.values)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
