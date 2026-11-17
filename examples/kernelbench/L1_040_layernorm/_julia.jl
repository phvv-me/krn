# KernelBench level 1, problem 40 in Julia: LayerNorm over each sample, one threadgroup of 256 threads per sample. The mean and the
# centered sum of squares are strided sums reduced through threadgroup memory (a tree over the lanes, then a final pass that
# leaves the total in a slot no lane overwrites before every lane has read it). NumPy's C-order (batch, N) is Julia's (N, batch).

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
const EPS = 1f-5

function block_total(part, tid, value)
    part[tid] = value
    sync()
    if tid == 1
        total = 0f0
        for k in 1:THREADS
            total += part[k]
        end
        part[THREADS + 1] = total
    end
    sync()
    return part[THREADS + 1]
end

function layernorm!(y, x)
    b, tid = wid().x, lid().x
    n = size(x, 1)
    nf = Float32(n)
    part = shared(Float32, (THREADS + 1,))
    s = 0f0
    for i in tid:THREADS:n
        s += x[i, b]
    end
    mean = block_total(part, tid, s) / nf
    q = 0f0
    for i in tid:THREADS:n
        d = x[i, b] - mean
        q += d * d
    end
    scale = 1f0 / sqrt(block_total(part, tid, q) / nf + EPS)
    for i in tid:THREADS:n
        y[i, b] = (x[i, b] - mean) * scale
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    batch = parse(Int, constants["batch"])
    sample = parse(Int, constants["features"]) * parse(Int, constants["dim1"]) * parse(Int, constants["dim2"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), sample, batch))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(layernorm!, THREADS, size(job.x, 2), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
