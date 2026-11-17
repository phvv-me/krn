# KernelBench level 1, problem 1 in Julia: C = A @ B of float32 matrices, one 16 by 16 tile of C per threadgroup, K walked in
# 16-wide steps through threadgroup memory. NumPy's C-order (M, K) is Julia's (K, M) reinterpreted, so the product is computed
# as Cᵀ = Bᵀ Aᵀ and stored in the same bytes. Loads outside M, N or K read zero.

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

const TILE = 16

function matmul!(ct, bt, at)
    tx, ty = lid().x, lid().y
    n0, m0 = (wid().x - 1) * TILE, (wid().y - 1) * TILE
    n, m = n0 + tx, m0 + ty
    bs = shared(Float32, (TILE, TILE))
    as = shared(Float32, (TILE, TILE))
    acc = 0f0
    for k0 in 0:TILE:size(at, 1) - 1
        bs[tx, ty] = n <= size(bt, 1) && k0 + ty <= size(bt, 2) ? bt[n, k0 + ty] : 0f0
        as[ty, tx] = k0 + ty <= size(at, 1) && m0 + tx <= size(at, 2) ? at[k0 + ty, m0 + tx] : 0f0
        sync()
        for kk in 1:TILE
            acc += bs[tx, kk] * as[kk, ty]
        end
        sync()
    end
    if n <= size(ct, 1) && m <= size(ct, 2)
        ct[n, m] = acc
    end
    return nothing
end

function product!(ct, bt, at)
    launch(matmul!, (TILE, TILE), (cld(size(bt, 1), TILE), cld(size(at, 2), TILE)), ct, bt, at)
    return ct
end

struct Job{A,B,C}
    at::A
    bt::B
    c::C
end

Job(work, constants::AbstractDict) = begin
    m, n, k = parse(Int, constants["m"]), parse(Int, constants["n"]), parse(Int, constants["k"])
    at = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "a.bin")))), k, m))
    bt = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "b.bin")))), n, k))
    Job(at, bt, similar(bt, Float32, n, m))
end

function launch!(job::Job)
    product!(job.c, job.bt, job.at)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(job.c))
