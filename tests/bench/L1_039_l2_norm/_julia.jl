# KernelBench level 1, problem 39 in Julia: L2 normalization over dimension 1, one threadgroup of 256 threads per row. Each thread
# streams the row's values at its stride and sums their squares, and SIMD-group shuffle trees give the row total (NVIDIA's "Faster
# Parallel Reductions on Kepler"). The row is then read again and written times its inverse norm. NumPy's C-order (batch, dim) is
# Julia's (dim, batch), so a row is a column.

share("backend", "device_shuffle_down")

const THREADS = 256
const WARPS = THREADS ÷ 32

share("block_total")

function l2_rows!(y, x)
    tid, b = lid().x, wid().x
    dim = size(x, 1)
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in tid:THREADS:dim
        v = @inbounds x[i, b]
        s += v * v
    end
    scale = 1f0 / sqrt(block_total(part, tid, s))
    for i in tid:THREADS:dim
        @inbounds y[i, b] = x[i, b] * scale
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
end

Job(work, constants::AbstractDict) = begin
    batch, dim = parse(Int, constants["batch"]), parse(Int, constants["dim"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), dim, batch))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(l2_rows!, THREADS, size(job.x, 2), job.y, job.x)
    return job
end

share("write_y")