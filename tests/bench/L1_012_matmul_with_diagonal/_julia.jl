# KernelBench level 1, problem 12 in Julia: C = diag(A) @ B, where A holds the diagonal of an N by N matrix and B is N by M. No dot product is
# taken: each thread scales one element of B by the diagonal entry of its row, in 16 by 16 tiles of threads. NumPy's C-order (N, M) is
# Julia's (M, N), so a row of B is a column.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const TILE = 16

function scale_rows!(c, a, b)
    j = (wid().x - 1) * TILE + lid().x
    i = (wid().y - 1) * TILE + lid().y
    if j <= size(b, 1) && i <= size(b, 2)
        @inbounds c[j, i] = a[i] * b[j, i]
    end
    return nothing
end

struct Job{A,B,C}
    a::A
    b::B
    c::C
end

Job(work, constants::AbstractDict) = begin
    n, m = parse(Int, constants["n"]), parse(Int, constants["m"])
    a = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "a.bin")))))
    b = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "b.bin")))), m, n))
    Job(a, b, similar(b))
end

function launch!(job::Job)
    launch(scale_rows!, (TILE, TILE), (cld(size(job.b, 1), TILE), cld(size(job.b, 2), TILE)), job.c, job.a, job.b)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "c.bin"), Array(job.c))
