# Correctness folder F3 in Julia: each float16 pattern, widened to float32 (exact), with its copysign(1, x), its sign bit, its zero test
# and its NaN test, the signs taken with copysign and the sign bit of the pattern so both zeros keep their sign (the Mojo version's
# form). A NaN row carries NaN in the two sign columns, since the sign of a NaN is unspecified, and its NaN test is 1.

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

function signs!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        pattern = @inbounds codes[i]
        value = Float32(reinterpret(Float16, pattern))
        nan = isnan(value)
        @inbounds y[1, i] = nan ? NaN32 : copysign(1f0, value)
        @inbounds y[2, i] = nan ? NaN32 : Float32(pattern >> 0x000f)
        @inbounds y[3, i] = value == 0f0 ? 1f0 : 0f0
        @inbounds y[4, i] = nan ? 1f0 : 0f0
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(Float32, COLUMNS, length(codes))))
end

function launch!(job::Job)
    launch(signs!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
