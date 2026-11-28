# Correctness folder F8 in Julia: each fp8 code of the four families (e4m3fn, e4m3fnuz, e5m2, e5m2fnuz) decoded to float32 from its
# fields in closed form. Julia has no float8 type in this project, so each code is split into its sign, exponent and mantissa, and the
# value is the full significand times a power of two, exact in float32 (the closed form of common.py, where the Mojo version reads the
# language's float8 dtypes). The four families are decoded in one kernel, one thread a code.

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
const FAMILIES = 4
const FN = Int32(0)     # NaN is the all-ones magnitude, no infinity
const FNUZ = Int32(1)   # NaN is the 0x80 code, no negative zero
const IEEE = Int32(2)   # all-ones exponent is infinity or NaN

@inline pow2(k::Int32) = reinterpret(Float32, (k + Int32(127)) << Int32(23))

@inline function fp8_decode(code::Int32, exponent_bits::Int32, mantissa_bits::Int32, bias::Int32, style::Int32)
    top = (Int32(1) << exponent_bits) - Int32(1)
    mantissa_top = (Int32(1) << mantissa_bits) - Int32(1)
    exponent = (code >> mantissa_bits) & top
    mantissa = code & mantissa_top
    if (style == FNUZ && code == Int32(128)) || (style == FN && exponent == top && mantissa == mantissa_top)
        return NaN32
    end
    if style == IEEE && exponent == top
        mantissa == 0 && return code >= Int32(128) ? -Inf32 : Inf32
        return NaN32
    end
    significand = exponent == 0 ? mantissa : mantissa + (Int32(1) << mantissa_bits)
    value = Float32(significand) * pow2(max(exponent, Int32(1)) - bias - mantissa_bits)
    return code >= Int32(128) ? -value : value
end

function decode!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        code = Int32(@inbounds codes[i])
        @inbounds y[1, i] = fp8_decode(code, Int32(4), Int32(3), Int32(7), FN)
        @inbounds y[2, i] = fp8_decode(code, Int32(4), Int32(3), Int32(8), FNUZ)
        @inbounds y[3, i] = fp8_decode(code, Int32(5), Int32(2), Int32(15), IEEE)
        @inbounds y[4, i] = fp8_decode(code, Int32(5), Int32(2), Int32(16), FNUZ)
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(read(joinpath(work, "in", "codes.uint8.bin")))
    Job(codes, Dev(zeros(Float32, FAMILIES, length(codes))))
end

function launch!(job::Job)
    launch(decode!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
