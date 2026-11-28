# Correctness folder F1 in Julia: each 16-bit pattern as float16 widened to float32 (exact), float16 narrowed to bfloat16 with ties to
# even and widened back, and the bfloat16 pattern widened to float32. The float16 widening is the hardware conversion, the bfloat16
# steps are integer operations on the bits (the Mojo version's form), and the results are written as their float32 bit patterns, so
# no float arithmetic flushes a subnormal bfloat16 value on the Apple GPU.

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
const COLUMNS = 3

function convert!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        pattern = @inbounds codes[i]
        half = reinterpret(Float16, pattern)
        wide = reinterpret(UInt32, Float32(half))
        narrow = (wide + 0x00007fff + ((wide >> 0x00000010) & 0x00000001)) & 0xffff0000
        if isnan(half)
            narrow = 0x7fc00000
        end
        @inbounds y[1, i] = wide
        @inbounds y[2, i] = narrow
        @inbounds y[3, i] = UInt32(pattern) << 0x00000010
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(UInt32, COLUMNS, length(codes))))
end

function launch!(job::Job)
    launch(convert!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
