# Correctness folder F1 (integers) in Julia: each 16-bit pattern narrowed to int8 by keeping its low eight bits, and read as int16 and
# converted to float16. The int16 value is exact in float32, so the float16 conversion rounds once, to nearest with ties to even,
# as the folder's reference does (the Mojo version's form). Both columns are written as float32, which holds every int8 and float16.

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
const COLUMNS = 2

function convert!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        pattern = @inbounds codes[i]
        narrow = reinterpret(Int8, unsafe_trunc(UInt8, pattern))
        signed = reinterpret(Int16, pattern)
        @inbounds y[1, i] = Float32(narrow)
        @inbounds y[2, i] = Float32(Float16(Float32(signed)))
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
    launch(convert!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
