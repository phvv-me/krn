# Correctness folder N2 (rounding modes) in Julia: the five rounding functions of each float16 pattern, widened to float32 (exact), by the
# library's floor, ceil, trunc and round to nearest with ties to even, and a round half away from zero as copysign(floor(|x| + 1/2), x),
# exact because |x| + 1/2 fits float32 for every float16 value (the Mojo version's form). Each result takes the sign of its input, so a zero
# result keeps the sign the pattern carries, as IEEE 754 rounds it. NaN and the infinities pass through.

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
const COLUMNS = 5

function round_all!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        v = Float32(reinterpret(Float16, @inbounds codes[i]))
        @inbounds y[1, i] = copysign(floor(v), v)
        @inbounds y[2, i] = copysign(ceil(v), v)
        @inbounds y[3, i] = copysign(trunc(v), v)
        @inbounds y[4, i] = copysign(round(v), v)
        @inbounds y[5, i] = copysign(floor(abs(v) + 0.5f0), v)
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
    launch(round_all!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
