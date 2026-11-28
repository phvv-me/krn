# KernelBench-style 2:4 structured sparse product in Julia: C = prune_2_4(A) @ B with A and B rounded to float16. Metal has no sparse tensor-core
# instruction, so the version is the dense product of the pruned A, as the Mojo version is. Job prunes and rounds once, outside the timed call,
# as torch's setup does: each A element is kept when it is one of the two largest magnitudes of its group of four along K (ties to the earlier
# entry). Products of two float16 values are exact in float32, and the blocked GEMM of L1_001 sums them in float32.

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
const THREADS = 256
const GROUP = 4
const KEEP = 2

# The input file read as a column-major matrix of `dims`, zero-padded to `padded` with a unit third axis.
padded(path, dims, padded_dims) = begin
    host = zeros(Float32, padded_dims..., 1)
    host[1:dims[1], 1:dims[2], 1] = reshape(collect(reinterpret(Float32, read(path))), dims)
    host
end

@inline rounded16(x::Float32) = Float32(Float16(x))

# The pruned value of A at (k, m), with k along the group's row: the rank of the value among its group of four.
@inline function pruned(at, k, m)
    base = k - (k - 1) % GROUP
    v = rounded16(@inbounds at[k, m, 1])
    rank = 0
    for i in 0:GROUP-1
        w = rounded16(@inbounds at[base + i, m, 1])
        if abs(w) > abs(v) || (abs(w) == abs(v) && base + i < k)
            rank += 1
        end
    end
    return rank < KEEP ? v : 0f0
end

function prune_2_4!(out, at)
    e = (wid().x - 1) * THREADS + lid().x
    if e <= length(out)
        k, m = (e - 1) % size(at, 1) + 1, (e - 1) ÷ size(at, 1) + 1
        @inbounds out[e] = pruned(at, k, m)
    end
    return nothing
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

    # Each simdgroup loads its 8 by 8 fragments of the prepared inputs straight from device memory, K in steps of 8.
    function simd_matmul!(ct, bt, at)
        sg = (Int(lid().x) - 1) ÷ 32
        n0 = (Int(wid().x) - 1) * 64 + 32 * (sg % 2)
        m0 = (Int(wid().y) - 1) * 64 + 32 * (sg ÷ 2)
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        for k in 0:8:size(at, 1) - 1
            a = ntuple(i -> simdgroup_load(bt, (n0 + 8 * (i - 1) + 1, k + 1)), Val(4))
            b = ntuple(j -> simdgroup_load(at, (k + 1, m0 + 8 * (j - 1) + 1)), Val(4))
            acc = mma(acc, a, b)
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            simdgroup_store(acc[idx], ct, (n0 + 8 * (ti - 1) + 1, m0 + 8 * (tj - 1) + 1))
        end
        return nothing
    end

    function launch!(job::Job)
        launch(simd_matmul!, 128, (cld(size(job.bt, 1), 64), cld(size(job.at, 2), 64)), job.c, job.bt, job.at)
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

    function matmul!(ct, bt, at)
        tx, ty = lid().x, lid().y
        n0, m0, p = (wid().x - 1) * BLOCK, (wid().y - 1) * BLOCK, wid().z
        acc = block_product(bt, at, n0, m0, p, 1, size(at, 1))
        for i in 1:4, j in 1:4
            n, m = n0 + tx + TILE * (i - 1), m0 + ty + TILE * (j - 1)
            if n <= size(ct, 1) && m <= size(ct, 2)
                @inbounds ct[n, m, p] = acc[i][j]
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(matmul!, (TILE, TILE), (cld(size(job.bt, 1), BLOCK), cld(size(job.at, 2), BLOCK), 1), job.c, job.bt, job.at)
        return job
    end
end

Job(work, constants::AbstractDict) = begin
    m, n, k = parse(Int, constants["m"]), parse(Int, constants["n"]), parse(Int, constants["k"])
    kp, mp, np = cld(k, PAD_K) * PAD_K, cld(m, PAD_M) * PAD_M, cld(n, PAD_N) * PAD_N
    a = Dev(padded(joinpath(work, "in", "a.bin"), (k, m), (kp, mp)))
    at = similar(a)
    launch(prune_2_4!, THREADS, cld(length(a), THREADS), at, a)
    bt = Dev(Float32.(Float16.(padded(joinpath(work, "in", "b.bin"), (n, k), (np, kp)))))
    Job(at, bt, similar(bt, Float32, np, mp, 1), n, m)
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(job.c, 1:job.n, 1:job.m, 1)))
