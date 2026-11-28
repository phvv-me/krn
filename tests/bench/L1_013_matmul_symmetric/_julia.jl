# KernelBench level 1, problem 13 in Julia: C = A @ B of two float32 N by N matrices drawn as full, non-symmetric inputs, as L1_001. On Apple GPUs a
# threadgroup of four simdgroups computes a 64 by 64 block of C from 8 by 8 simdgroup matrices. Job zero-pads to the block sizes, so the
# kernel needs no edge guards. NumPy's C-order is Julia's reinterpreted, so the product is computed as Cᵀ = Bᵀ Aᵀ and stored in the same bytes.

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
