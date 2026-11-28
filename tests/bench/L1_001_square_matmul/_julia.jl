# KernelBench level 1, problem 1 in Julia: C = A @ B of float32 matrices. On Apple GPUs a threadgroup of four simdgroups computes a 64 by 64
# block of C from 8 by 8 simdgroup matrices, each simdgroup a 32 by 32 block as 4 by 4 accumulators. Job zero-pads to the block sizes, so the
# kernels need no edge guards. NumPy's C-order (M, K) is Julia's (K, M) reinterpreted, so the product is computed as Cᵀ = Bᵀ Aᵀ in the same bytes.

share("backend", "device_shared_matmul", "padded")

struct Job{A,B,C}
    at::A
    bt::B
    c::C
    n::Int
    m::Int
end

share("simd_matmul", "job_matmul")

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(view(job.c, 1:job.n, 1:job.m, 1)))
