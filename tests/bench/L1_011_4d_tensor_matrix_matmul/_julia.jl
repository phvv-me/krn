# KernelBench level 1, problem 11 in Julia: C[b, i, j, k] = sum over l of A[b, i, j, l] * B[l, k]. The leading three axes of A flatten into
# one matrix of b * i * j rows, so the contraction is one GEMM. On Apple GPUs a threadgroup of four simdgroups computes a 64 by 64 block of C
# from 8 by 8 simdgroup matrices, and Job zero-pads to the block sizes. NumPy's C-order is Julia's reinterpreted, so the product is computed
# as Cᵀ = Bᵀ Aᵀ and stored in the same bytes.

share("backend", "device_shared_matmul", "padded")

struct Job{A,B,C}
    at::A
    bt::B
    c::C
    n::Int
    m::Int
end

share("simd_matmul")

Job(work, constants::AbstractDict) = begin
    batch, i, j, l, k = (parse(Int, constants[key]) for key in ("b", "i", "j", "l", "k"))
    rows = batch * i * j
    kp, mp, np = cld(l, PAD_K) * PAD_K, cld(rows, PAD_M) * PAD_M, cld(k, PAD_N) * PAD_N
    at = Dev(padded(joinpath(work, "in", "a.bin"), (l, rows), (kp, mp)))
    bt = Dev(padded(joinpath(work, "in", "b.bin"), (k, l), (np, kp)))
    Job(at, bt, similar(bt, Float32, np, mp, 1), k, rows)
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(job.c, 1:job.n, 1:job.m, 1)))
