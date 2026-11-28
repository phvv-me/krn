# Correctness folder F2 in Julia: each float16 pattern, read as float16, widened to float32, and its absolute value and negation taken
# in float16 with the language's own abs and unary minus, then widened (the Mojo version's form). NaN stays NaN and infinity keeps
# its sign. The payload of a NaN is not part of the contract, and the check compares every NaN equal to any other.

share("backend", "device")

const THREADS = 256
const COLUMNS = 3

function convert!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        value = reinterpret(Float16, @inbounds codes[i])
        @inbounds y[1, i] = Float32(value)
        @inbounds y[2, i] = Float32(abs(value))
        @inbounds y[3, i] = Float32(-value)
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

share("write_y")