# KernelBench level 1, problem 14 in Julia: C = triu(A @ B) of two N by N matrices. A block wholly below the diagonal skips its K walk and
# writes zeros; the blocks on and above it compute the product and zero the entries below the diagonal, as the Mojo version does. On Apple
# GPUs each fragment is staged through its simdgroup's scratch so that each entry is kept or zeroed by position. NumPy's C-order is Julia's
# reinterpreted, so C is computed as Cᵀ = Bᵀ Aᵀ and stored in the same bytes.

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
    at::A
    bt::B
    c::C
    n::Int
    m::Int
end

@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    # Each fragment of a simdgroup is stored to its 8 by 8 scratch region, then each lane writes the entries it keeps: those on or above the
    # diagonal, n >= m in Julia's (column, row) indices. A block wholly below the diagonal skips its K walk.
    function simd_triu!(ct, bt, at)
        sg = (Int(lid().x) - 1) ÷ 32
        lane = (Int(lid().x) - 1) % 32
        n0, m0 = (Int(wid().x) - 1) * 64, (Int(wid().y) - 1) * 64
        kend = n0 + 64 <= m0 ? 0 : size(at, 1)
        scratch = shared(Float32, (8, 32))
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        for k in 0:8:kend - 1
            a = ntuple(i -> simdgroup_load(bt, (n0 + 32 * (sg % 2) + 8 * (i - 1) + 1, k + 1)), Val(4))
            b = ntuple(j -> simdgroup_load(at, (k + 1, m0 + 32 * (sg ÷ 2) + 8 * (j - 1) + 1)), Val(4))
            acc = mma(acc, a, b)
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            row0 = n0 + 32 * (sg % 2) + 8 * (ti - 1)
            col0 = m0 + 32 * (sg ÷ 2) + 8 * (tj - 1)
            simdgroup_barrier(Metal.MemoryFlagThreadGroup)
            simdgroup_store(acc[idx], scratch, (1, 8 * sg + 1))
            simdgroup_barrier(Metal.MemoryFlagThreadGroup)
            for r in 0:1
                e = lane + 32 * r
                i, j = e % 8, e ÷ 8
                n, m = row0 + i + 1, col0 + j + 1
                @inbounds ct[n, m, 1] = n >= m ? scratch[i + 1, 8 * sg + j + 1] : 0f0
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(simd_triu!, 128, (cld(size(job.bt, 1), 64), cld(size(job.at, 2), 64)), job.c, job.bt, job.at)
        return job
    end
else
    @inline outer_muladd(acc, a, b) = ntuple(i -> ntuple(j -> muladd(a[i], b[j], acc[i][j]), 4), 4)

    @inline function block_product(bt, at, n0, m0, p, k_lo, k_hi)
        tx, ty = lid().x, lid().y
        t = tx + TILE * (ty - 1) - 1
        bs = shared(Float32, (BLOCK, STEP))
        as = shared(Float32, (STEP, BLOCK))
        acc = ntuple(_ -> ntuple(_ -> 0f0, 4), 4)
        for k0 in k_lo:STEP:k_hi
            for r in 0:3
                e = t + TILE * TILE * r
                bn, bk = e % BLOCK + 1, e ÷ BLOCK + 1
                ak, am = e % STEP + 1, e ÷ STEP + 1
                @inbounds bs[bn, bk] = n0 + bn <= size(bt, 1) && k0 + bk - 1 <= k_hi ? bt[n0 + bn, k0 + bk - 1, p] : 0f0
                @inbounds as[ak, am] = k0 + ak - 1 <= k_hi && m0 + am <= size(at, 2) ? at[k0 + ak - 1, m0 + am, p] : 0f0
            end
            sync()
            for kk in 1:STEP
                a = ntuple(i -> @inbounds(bs[tx + TILE * (i - 1), kk]), 4)
                b = ntuple(j -> @inbounds(as[kk, ty + TILE * (j - 1)]), 4)
                acc = outer_muladd(acc, a, b)
            end
            sync()
        end
        return acc
    end

    function matmul_upper!(ct, bt, at)
        tx, ty = lid().x, lid().y
        n0, m0, p = (wid().x - 1) * BLOCK, (wid().y - 1) * BLOCK, wid().z
        k_hi = n0 + BLOCK <= m0 ? 0 : size(at, 1)
        acc = block_product(bt, at, n0, m0, p, 1, k_hi)
        for i in 1:4, j in 1:4
            n, m = n0 + tx + TILE * (i - 1), m0 + ty + TILE * (j - 1)
            if n <= size(ct, 1) && m <= size(ct, 2)
                @inbounds ct[n, m, p] = n >= m ? acc[i][j] : 0f0
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(matmul_upper!, (TILE, TILE), (cld(size(job.bt, 1), BLOCK), cld(size(job.at, 2), BLOCK), 1), job.c, job.bt, job.at)
        return job
    end
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["n"])
    kp, mp, np = cld(n, PAD_K) * PAD_K, cld(n, PAD_M) * PAD_M, cld(n, PAD_N) * PAD_N
    at = Dev(padded(joinpath(work, "in", "a.bin"), (n, n), (kp, mp)))
    bt = Dev(padded(joinpath(work, "in", "b.bin"), (n, n), (np, kp)))
    Job(at, bt, similar(bt, Float32, np, mp, 1), n, n)
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(job.c, 1:job.n, 1:job.m, 1)))
