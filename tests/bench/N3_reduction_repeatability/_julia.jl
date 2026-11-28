# Correctness folder N3 (reduction repeatability) in Julia: the float32 sum of each row, one threadgroup of 256 threads per row, each thread
# summing its strided columns in a fixed order, then merged by a shared-memory tree, so every launch adds the terms in the
# same order and repeats the same bits (the Mojo version's form, with the tree of the softmax template). The row sums are float32
# accumulations within the folder's bound.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    shared(T, dims) = MtlThreadGroupArray(T, dims)
    sync() = threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256

function row_sums!(y, x)
    tid, row = lid().x, wid().x
    part = shared(Float32, (THREADS,))
    s = 0f0
    for j in tid:THREADS:size(x, 1)
        s += @inbounds x[j, row]
    end
    @inbounds part[tid] = s
    sync()
    for h in (128, 64, 32, 16, 8, 4, 2, 1)
        if tid <= h
            @inbounds part[tid] += part[tid + h]
        end
        sync()
    end
    if tid == 1
        @inbounds y[row] = part[1]
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    rows, cols = parse(Int, constants["rows"]), parse(Int, constants["cols"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), cols, rows))
    Job(x, Dev(zeros(Float32, rows)))
end

function launch!(job::Job)
    launch(row_sums!, THREADS, length(job.y), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
