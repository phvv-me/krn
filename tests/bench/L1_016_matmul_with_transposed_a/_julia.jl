# KernelBench level 1, problem 16 in Julia: C = A.T @ B with A stored as (K, M), float32. NumPy's C-order (K, M) is Julia's (M, K) reinterpreted,
# so A is read in its stored layout and never transposed: on Apple GPUs its fragments are loaded transposed from that layout. Each simdgroup
# of a threadgroup of four computes a 32 by 32 block of a 64 by 64 block of C from 8 by 8 simdgroup matrices. The product is computed as
# Cᵀ = Bᵀ Aᵀ in the same bytes, and Job zero-pads to the block sizes.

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
    const PAD_N, PAD_M, PAD_K = 64, 64, 8
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
    const PAD_N, PAD_M, PAD_K = 1, 1, 1
end

const TILE = 16
const BLOCK = 4 * TILE
const STEP = 16

# The input file read as a column-major matrix of `dims`, zero-padded to `padded` with a unit third axis.
padded(path, dims, padded_dims) = begin
    host = zeros(Float32, padded_dims..., 1)
    host[1:dims[1], 1:dims[2], 1] = reshape(collect(reinterpret(Float32, read(path))), dims)
    host
end

struct Job{A,B,C}
    am::A
    bt::B
    c::C
    n::Int
    m::Int
end

@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    # The B-role fragment of K by M is the transpose of the 8 by 8 block of the stored (M, K) matrix at (m, k): Val(false) loads that transpose.
    function simd_at!(ct, bt, am)
        sg = (Int(lid().x) - 1) ÷ 32
        n0 = (Int(wid().x) - 1) * 64 + 32 * (sg % 2)
        m0 = (Int(wid().y) - 1) * 64 + 32 * (sg ÷ 2)
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        for k in 0:8:size(am, 2) - 1
            a = ntuple(i -> simdgroup_load(bt, (n0 + 8 * (i - 1) + 1, k + 1)), Val(4))
            b = ntuple(j -> simdgroup_load(am, (m0 + 8 * (j - 1) + 1, k + 1), Val(false)), Val(4))
            acc = mma(acc, a, b)
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            simdgroup_store(acc[idx], ct, (n0 + 8 * (ti - 1) + 1, m0 + 8 * (tj - 1) + 1))
        end
        return nothing
    end

    function launch!(job::Job)
        launch(simd_at!, 128, (cld(size(job.bt, 1), 64), cld(size(job.am, 1), 64)), job.c, job.bt, job.am)
        return job
    end
else
    @inline outer_muladd(acc, a, b) = ntuple(i -> ntuple(j -> muladd(a[i], b[j], acc[i][j]), 4), 4)

    @inline function block_product(bt, am, n0, m0, p, k_lo, k_hi)
        tx, ty = lid().x, lid().y
        t = tx + TILE * (ty - 1) - 1
        bs = shared(Float32, (BLOCK, STEP))
        as = shared(Float32, (BLOCK, STEP))
        acc = ntuple(_ -> ntuple(_ -> 0f0, 4), 4)
        for k0 in k_lo:STEP:k_hi
            for r in 0:3
                e = t + TILE * TILE * r
                bn, bk = e % BLOCK + 1, e ÷ BLOCK + 1
                @inbounds bs[bn, bk] = n0 + bn <= size(bt, 1) && k0 + bk - 1 <= k_hi ? bt[n0 + bn, k0 + bk - 1, p] : 0f0
                @inbounds as[bn, bk] = m0 + bn <= size(am, 1) && k0 + bk - 1 <= k_hi ? am[m0 + bn, k0 + bk - 1, p] : 0f0
            end
            sync()
            for kk in 1:STEP
                a = ntuple(i -> @inbounds(bs[tx + TILE * (i - 1), kk]), 4)
                b = ntuple(j -> @inbounds(as[ty + TILE * (j - 1), kk]), 4)
                acc = outer_muladd(acc, a, b)
            end
            sync()
        end
        return acc
    end

    function matmul_at!(ct, bt, am)
        tx, ty = lid().x, lid().y
        n0, m0, p = (wid().x - 1) * BLOCK, (wid().y - 1) * BLOCK, wid().z
        acc = block_product(bt, am, n0, m0, p, 1, size(am, 2))
        for i in 1:4, j in 1:4
            n, m = n0 + tx + TILE * (i - 1), m0 + ty + TILE * (j - 1)
            if n <= size(ct, 1) && m <= size(ct, 2)
                @inbounds ct[n, m, p] = acc[i][j]
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(matmul_at!, (TILE, TILE), (cld(size(job.bt, 1), BLOCK), cld(size(job.am, 1), BLOCK), 1), job.c, job.bt, job.am)
        return job
    end
end

Job(work, constants::AbstractDict) = begin
    m, n, k = parse(Int, constants["m"]), parse(Int, constants["n"]), parse(Int, constants["k"])
    kp, mp, np = cld(k, PAD_K) * PAD_K, cld(m, PAD_M) * PAD_M, cld(n, PAD_N) * PAD_N
    am = Dev(padded(joinpath(work, "in", "a.bin"), (m, k), (mp, kp)))
    bt = Dev(padded(joinpath(work, "in", "b.bin"), (n, k), (np, kp)))
    Job(am, bt, similar(bt, Float32, np, mp, 1), n, m)
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(job.c, 1:job.n, 1:job.m, 1)))
