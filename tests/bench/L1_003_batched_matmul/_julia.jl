# KernelBench level 1, problem 3 in Julia: C[p] = A[p] @ B[p] over a batch. Each batch's matrices sit side by side as column blocks of one 2D array,
# so on Apple GPUs a threadgroup of four simdgroups computes a 64 by 64 block of C[p] from 8 by 8 simdgroup matrices, with the batch on the
# grid's third axis. Job zero-pads each batch to the block sizes. NumPy's C-order (batch, M, K) is Julia's (K, M, batch) reinterpreted, so each
# product is computed as Cᵀ = Bᵀ Aᵀ and stored in the same bytes.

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

# The batched input file read as a column-major (rows, cols, batch) array, zero-padded per batch to `padded`.
padded(path, dims, padded_dims) = begin
    host = zeros(Float32, padded_dims...)
    host[1:dims[1], 1:dims[2], 1:dims[3]] = reshape(collect(reinterpret(Float32, read(path))), dims)
    host
end

struct Job{A,B,C}
    at::A
    bt::B
    c::C
    n::Int
    m::Int
    batch::Int
end

@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    # Batch p occupies columns (p - 1) * kp of bt and (p - 1) * mp of at and ct; each simdgroup loads its 8 by 8 fragments from device memory.
    function simd_matmul!(ct, bt, at, kp, mp)
        sg = (Int(lid().x) - 1) ÷ 32
        p = Int(wid().z) - 1
        n0 = (Int(wid().x) - 1) * 64 + 32 * (sg % 2)
        m0 = (Int(wid().y) - 1) * 64 + 32 * (sg ÷ 2)
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        for k in 0:8:kp - 1
            a = ntuple(i -> simdgroup_load(bt, (n0 + 8 * (i - 1) + 1, p * kp + k + 1)), Val(4))
            b = ntuple(j -> simdgroup_load(at, (k + 1, p * mp + m0 + 8 * (j - 1) + 1)), Val(4))
            acc = mma(acc, a, b)
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            simdgroup_store(acc[idx], ct, (n0 + 8 * (ti - 1) + 1, p * mp + m0 + 8 * (tj - 1) + 1))
        end
        return nothing
    end

    # The batches are column blocks of 2D views of the 3D arrays, so the kernel takes one matrix per operand.
    function launch!(job::Job)
        kp, mp = size(job.at, 1), size(job.at, 2)
        launch(simd_matmul!, 128, (cld(size(job.bt, 1), 64), cld(mp, 64), job.batch),
               reshape(job.c, size(job.c, 1), :), reshape(job.bt, size(job.bt, 1), :), reshape(job.at, kp, :), kp, mp)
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
        launch(matmul!, (TILE, TILE), (cld(size(job.bt, 1), BLOCK), cld(size(job.at, 2), BLOCK), job.batch), job.c, job.bt, job.at)
        return job
    end
end

Job(work, constants::AbstractDict) = begin
    batch, m, n, k = (parse(Int, constants[key]) for key in ("batch", "m", "n", "k"))
    kp, mp, np = cld(k, PAD_K) * PAD_K, cld(m, PAD_M) * PAD_M, cld(n, PAD_N) * PAD_N
    at = Dev(padded(joinpath(work, "in", "a.bin"), (k, m, batch), (kp, mp, batch)))
    bt = Dev(padded(joinpath(work, "in", "b.bin"), (n, k, batch), (np, kp, batch)))
    Job(at, bt, similar(bt, Float32, np, mp, batch), n, m, batch)
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(reshape(job.c, size(job.c, 1), :, job.batch), 1:job.n, 1:job.m, :)))
