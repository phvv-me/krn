# Correctness folder F4 in Julia: each float32 subnormal of both signs, read from its bit pattern and copied, and multiplied by two in
# float32 arithmetic, the multiply being the one the folder checks (the Mojo version's form). The copy is a bit move and keeps the
# subnormal. The product is float arithmetic, which a target that flushes float32 subnormals (the Apple GPU) returns as zero, so the
# check fails on those columns as the folder intends.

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
const COLUMNS = 4

function scale!(y, positive, negative)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        up = reinterpret(Float32, @inbounds positive[i])
        down = reinterpret(Float32, @inbounds negative[i])
        @inbounds y[1, i] = up
        @inbounds y[2, i] = up * 2f0
        @inbounds y[3, i] = down
        @inbounds y[4, i] = down * 2f0
    end
    return nothing
end

struct Job{P,Y}
    positive::P
    negative::P
    y::Y
end

Job(work, ::AbstractDict) = begin
    positive = Dev(collect(reinterpret(UInt32, read(joinpath(work, "in", "positive.uint32.bin")))))
    negative = Dev(collect(reinterpret(UInt32, read(joinpath(work, "in", "negative.uint32.bin")))))
    Job(positive, negative, Dev(zeros(Float32, COLUMNS, length(positive))))
end

function launch!(job::Job)
    launch(scale!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.positive, job.negative)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
