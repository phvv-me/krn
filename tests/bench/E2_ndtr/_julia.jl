# KernelBench-style standard normal cumulative distribution of a flat float32 vector, one thread per element, on the schedule of
# the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device erfc, so the body
# is ndtr(x) = erfc(-x / sqrt 2) / 2 with fdlibm's s_erf.c erfc in float32, as in E2_erfc's erfc version.

share("backend", "device")

const THREADS = 256

share("erfc32")

function ndtr_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = 0.5f0 * erfc32(-x[i] * 0.7071067811865476f0)
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_n")

function launch!(job::Job)
    launch(ndtr_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")