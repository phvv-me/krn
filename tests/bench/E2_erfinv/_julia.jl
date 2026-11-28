# KernelBench-style inverse error function of a flat float32 vector, one thread per element, on the schedule of the Triton
# vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device erfinv. The body is Giles'
# single-precision approximation (M. Giles, "Approximating the erfinv function", 2010): a polynomial in w = -log((1 - x)(1 + x))
# on w < 5, and a polynomial in sqrt(w) - 3 beyond, multiplied by x.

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

const THREADS = 256

@inline function erfinv32(x::Float32)
    w = -log((1f0 - x) * (1f0 + x))
    if w < 5f0
        w -= 2.5f0
        p = 2.81022636f-08
        p = 3.43273939f-07 + p * w
        p = -3.5233877f-06 + p * w
        p = -4.39150654f-06 + p * w
        p = 2.1858087f-04 + p * w
        p = -1.25372503f-03 + p * w
        p = -4.17768164f-03 + p * w
        p = 2.46640727f-01 + p * w
        p = 1.50140941f+00 + p * w
    else
        w = sqrt(w) - 3f0
        p = -2.00214257f-04
        p = 1.00950558f-04 + p * w
        p = 1.34934322f-03 + p * w
        p = -3.67342844f-03 + p * w
        p = 5.73950773f-03 + p * w
        p = -7.6224613f-03 + p * w
        p = 9.43887047f-03 + p * w
        p = 1.00167406f+00 + p * w
        p = 2.83297682f+00 + p * w
    end
    return p * x
end

function erfinv_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = erfinv32(x[i])
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["n"])
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x, n))
end

function launch!(job::Job)
    launch(erfinv_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
