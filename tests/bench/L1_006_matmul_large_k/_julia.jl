# KernelBench level 1, problem 6 in Julia: C = A @ B with a large inner dimension K, split over K across threadgroups. Each split walks at most
# 8192 values of K and writes a partial block, a second kernel adds the splits in ascending order. On Apple GPUs the partials are 64 by 64
# blocks of 8 by 8 simdgroup matrices, and Job zero-pads to the block sizes. NumPy's C-order is Julia's reinterpreted, so the product is
# computed as Cᵀ = Bᵀ Aᵀ and stored in the same bytes.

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

const THREADS = 256
const SPLIT = 8192

# The input file read as a column-major matrix of `dims`, zero-padded to `padded` with a unit third axis.
padded(path, dims, padded_dims) = begin
    host = zeros(Float32, padded_dims..., 1)
    host[1:dims[1], 1:dims[2], 1] = reshape(collect(reinterpret(Float32, read(path))), dims)
    host
end

struct Job{A,B,C,P}
    at::A
    bt::B
    c::C
    part::P
    n::Int
    m::Int
end

@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    # Split s walks K from (s - 1) * kc on and writes column block s of part; each simdgroup loads its 8 by 8 fragments from device memory.
    function simd_split!(part, bt, at, kc, kp, mp)
        sg = (Int(lid().x) - 1) ÷ 32
        s = Int(wid().z) - 1
        n0 = (Int(wid().x) - 1) * 64 + 32 * (sg % 2)
        m0 = (Int(wid().y) - 1) * 64 + 32 * (sg ÷ 2)
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        for k in s * kc:8:min((s + 1) * kc, kp) - 1
            a = ntuple(i -> simdgroup_load(bt, (n0 + 8 * (i - 1) + 1, k + 1)), Val(4))
            b = ntuple(j -> simdgroup_load(at, (k + 1, m0 + 8 * (j - 1) + 1)), Val(4))
            acc = mma(acc, a, b)
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            simdgroup_store(acc[idx], part, (n0 + 8 * (ti - 1) + 1, s * mp + m0 + 8 * (tj - 1) + 1))
        end
        return nothing
    end

    function launch!(job::Job)
        kp, mp = size(job.at, 1), size(job.at, 2)
        splits = size(job.part, 3)
        launch(simd_split!, 128, (cld(size(job.bt, 1), 64), cld(mp, 64), splits),
               reshape(job.part, size(job.part, 1), :), job.bt, job.at, SPLIT, kp, mp)
        launch(sum_splits!, THREADS, cld(length(job.c), THREADS), reshape(job.c, :), reshape(job.part, :, splits))
        return job
    end
else
    const TILE = 16
    const BLOCK = 4 * TILE
    const STEP = 16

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

    function split_partial!(partial, bt, at)
        n0, m0, s = (wid().x - 1) * BLOCK, (wid().y - 1) * BLOCK, wid().z
        acc = block_product(bt, at, n0, m0, 1, (s - 1) * SPLIT + 1, min(s * SPLIT, size(at, 1)))
        tx, ty = lid().x, lid().y
        for i in 1:4, j in 1:4
            n, m = n0 + tx + TILE * (i - 1), m0 + ty + TILE * (j - 1)
            if n <= size(partial, 1) && m <= size(partial, 2)
                @inbounds partial[n, m, s] = acc[i][j]
            end
        end
        return nothing
    end

    function launch!(job::Job)
        splits = size(job.part, 3)
        launch(split_partial!, (TILE, TILE), (cld(size(job.bt, 1), BLOCK), cld(size(job.at, 2), BLOCK), splits), job.part, job.bt, job.at)
        launch(sum_splits!, THREADS, cld(length(job.c), THREADS), job.c, reshape(job.part, :, splits))
        return job
    end
end

function sum_splits!(c, part)
    e = (wid().x - 1) * THREADS + lid().x
    if e <= length(c)
        total = 0f0
        for s in 1:size(part, 2)
            total += @inbounds part[e, s]
        end
        @inbounds c[e] = total
    end
    return nothing
end

Job(work, constants::AbstractDict) = begin
    m, n, k = parse(Int, constants["m"]), parse(Int, constants["n"]), parse(Int, constants["k"])
    kp, mp, np = cld(k, PAD_K) * PAD_K, cld(m, PAD_M) * PAD_M, cld(n, PAD_N) * PAD_N
    at = Dev(padded(joinpath(work, "in", "a.bin"), (k, m), (kp, mp)))
    bt = Dev(padded(joinpath(work, "in", "b.bin"), (n, k), (np, kp)))
    Job(at, bt, similar(bt, Float32, np, mp, 1), similar(bt, Float32, np, mp, cld(k, SPLIT)), n, m)
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(job.c, 1:job.n, 1:job.m, 1)))
