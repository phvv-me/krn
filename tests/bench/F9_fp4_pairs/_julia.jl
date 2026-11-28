# Correctness folder F9 (fp4 pairs) in Julia: each byte holds two E2M1 codes, the low nibble first. Each nibble is decoded by the OCP MX
# closed form in integer fields, the magnitude (1 + M / 2) * 2^(E - 1) scaled exactly by a power of two built from bits, or M / 2 for
# the subnormal exponent 0, and its sign bit negates it, so code 8 gives -0.0 (the Mojo version's form). Julia has no 4-bit float type
# here, so the nibbles are read by integer arithmetic.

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

@inline pow2(k::Int32) = reinterpret(Float32, (k + Int32(127)) << Int32(23))

@inline function e2m1(code::Int32)
    exponent = (code >> Int32(1)) & Int32(3)
    mantissa = code & Int32(1)
    magnitude = exponent == 0 ? Float32(mantissa) * 0.5f0 : Float32(Int32(2) + mantissa) * pow2(exponent - Int32(2))
    return code >= Int32(8) ? -magnitude : magnitude
end

function decode_pairs!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        byte = Int32(@inbounds codes[i])
        @inbounds y[1, i] = e2m1(byte & Int32(0xf))
        @inbounds y[2, i] = e2m1(byte >> Int32(4))
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(read(joinpath(work, "in", "codes.uint8.bin")))
    Job(codes, Dev(zeros(Float32, COLUMNS, length(codes))))
end

function launch!(job::Job)
    launch(decode_pairs!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
