# Correctness folder F5 (division) in Julia: the floor quotient and remainder of each int8 pair, the high byte of a pattern the dividend
# and the low byte the divisor, with Julia's floor division fld and floor modulus mod (the Mojo version's form). The two refused pairs,
# a zero divisor and the signed minimum over -1, are not divided: the divisor is replaced by one so no lane faults, and their row is NaN.

share("backend", "device")

const THREADS = 256
const COLUMNS = 2

function divide!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        pattern = @inbounds codes[i]
        dividend = Int32(reinterpret(Int8, unsafe_trunc(UInt8, pattern >> 0x0008)))
        divisor = Int32(reinterpret(Int8, unsafe_trunc(UInt8, pattern)))
        refused = divisor == 0 || (dividend == -128 && divisor == -1)
        safe = refused ? Int32(1) : divisor
        @inbounds y[1, i] = refused ? NaN32 : Float32(fld(dividend, safe))
        @inbounds y[2, i] = refused ? NaN32 : Float32(mod(dividend, safe))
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
    launch(divide!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

share("write_y")