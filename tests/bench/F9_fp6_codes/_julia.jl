# Correctness folder F9 (fp6 codes) in Julia: each of the 64 codes of E2M3 and E3M2 decoded by the OCP MX closed form, its significand
# scaled exactly by a power of two built from bits, and re-encoded from the decoded value: the binade from the float32 exponent field,
# the mantissa rounded to nearest with ties to even, and the fields rebuilt (the Mojo version's form). Julia has no 6-bit float type
# here, so both directions are integer and float32 arithmetic. Each row holds the value and the code of E2M3, then of E3M2.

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

@inline pow2(k::Int32) = reinterpret(Float32, (k + Int32(127)) << Int32(23))

@inline function fp6_decode(code::Int32, exponent_bits::Int32, mantissa_bits::Int32, bias::Int32)
    exponent = (code >> mantissa_bits) & ((Int32(1) << exponent_bits) - Int32(1))
    mantissa = code & ((Int32(1) << mantissa_bits) - Int32(1))
    significand = exponent == 0 ? mantissa : mantissa + (Int32(1) << mantissa_bits)
    magnitude = Float32(significand) * pow2(max(exponent, Int32(1)) - bias - mantissa_bits)
    return (code >> (exponent_bits + mantissa_bits)) == Int32(1) ? -magnitude : magnitude
end

@inline function fp6_encode(value::Float32, exponent_bits::Int32, mantissa_bits::Int32, bias::Int32)
    magnitude = abs(value)
    binade = max(unsafe_trunc(Int32, reinterpret(UInt32, magnitude) >> 0x00000017) - Int32(127), Int32(1) - bias)
    steps = unsafe_trunc(Int32, round(magnitude * pow2(mantissa_bits - binade)))
    code = ((binade + bias - Int32(1)) << mantissa_bits) + steps
    sign = signbit(value) ? Int32(1) << (exponent_bits + mantissa_bits) : Int32(0)
    return code | sign
end

function roundtrip!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        code = Int32(@inbounds codes[i])
        value = fp6_decode(code, Int32(2), Int32(3), Int32(1))
        @inbounds y[1, i] = value
        @inbounds y[2, i] = Float32(fp6_encode(value, Int32(2), Int32(3), Int32(1)))
        value = fp6_decode(code, Int32(3), Int32(2), Int32(3))
        @inbounds y[3, i] = value
        @inbounds y[4, i] = Float32(fp6_encode(value, Int32(3), Int32(2), Int32(3)))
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
    launch(roundtrip!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
