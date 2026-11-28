# GPU MODE problem 7 in Julia: the transpose of an m by n matrix through 32 by 32 tiles in threadgroup memory, a threadgroup of 32 by 8
# threads moving four rows of a tile each. Loads walk the input's contiguous axis and stores walk the output's, so both coalesce. The
# tile's leading axis is padded to 33 so the transposed reads hit distinct banks. NumPy's C-order (m, n) is Julia's (n, m), and the
# output (n, m) in C-order is Julia's (m, n), so the copy transposes the matrix in Julia's own indices.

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

const TILE = 32
const ROWS = 8

function transpose_tiles!(y, x)
    tile = shared(Float32, (TILE + 1, TILE))
    tx, ty = lid().x, lid().y
    b0, a0 = (wid().x - 1) * TILE, (wid().y - 1) * TILE
    for k in 0:TILE ÷ ROWS - 1
        b, a = b0 + tx, a0 + ty + k * ROWS
        if b <= size(x, 1) && a <= size(x, 2)
            @inbounds tile[tx, ty + k * ROWS] = x[b, a]
        end
    end
    sync()
    for k in 0:TILE ÷ ROWS - 1
        a, b = a0 + tx, b0 + ty + k * ROWS
        if a <= size(y, 1) && b <= size(y, 2)
            @inbounds y[a, b] = tile[ty + k * ROWS, tx]
        end
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
end

Job(work, constants::AbstractDict) = begin
    m, n = parse(Int, constants["m"]), parse(Int, constants["n"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), n, m))
    Job(x, similar(x, m, n))
end

function launch!(job::Job)
    launch(transpose_tiles!, (TILE, ROWS), (cld(size(job.x, 1), TILE), cld(size(job.x, 2), TILE)), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
