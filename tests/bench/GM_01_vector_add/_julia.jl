# GPU MODE problem 1 in Julia, VectorAdd: out = a + b on two float32 vectors of n elements, one thread per element, on the
# schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Float32 addition is correctly
# rounded on Metal and on CUDA.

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

function add_elementwise!(y, a, b)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(y)
        @inbounds y[i] = a[i] + b[i]
    end
    return nothing
end

struct Job{A,B,Y}
    a::A
    b::B
    y::Y
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["n"])
    a = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "a.bin")))))
    b = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "b.bin")))))
    Job(a, b, similar(a, n))
end

function launch!(job::Job)
    launch(add_elementwise!, THREADS, cld(length(job.y), THREADS), job.y, job.a, job.b)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
