# KernelBench level 1, problem 8 in Julia: C = A @ B of irregular shapes (ragged on every axis at kb and mid), as L1_001. On Apple GPUs a
# threadgroup of four simdgroups computes a 64 by 64 block of C from 8 by 8 simdgroup matrices. Job zero-pads every axis to the block sizes,
# so the edge blocks need no guards. NumPy's C-order is Julia's reinterpreted, so the product is computed as Cᵀ = Bᵀ Aᵀ and stored in the same bytes.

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
