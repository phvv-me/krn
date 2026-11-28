# KernelBench level 1, problem 10 in Julia: C = A @ B of a 3D tensor A of N by M by K and a matrix B of K by L. The leading axes of A flatten
# into one matrix of N * M rows, so the product is one GEMM. On Apple GPUs a threadgroup of four simdgroups computes a 64 by 64 block of C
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
    n, m, k, l = (parse(Int, constants[key]) for key in ("n", "m", "k", "l"))
    rows = n * m
    kp, mp, np = cld(k, PAD_K) * PAD_K, cld(rows, PAD_M) * PAD_M, cld(l, PAD_N) * PAD_N
    at = Dev(padded(joinpath(work, "in", "a.bin"), (k, rows), (kp, mp)))
    bt = Dev(padded(joinpath(work, "in", "b.bin"), (l, k), (np, kp)))
    Job(at, bt, similar(bt, Float32, np, mp, 1), l, rows)
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(job.c, 1:job.n, 1:job.m, 1)))
