# KernelBench-style complementary error function of a flat float32 vector, one thread per element, on the schedule of the
# Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device erfc. The body is
# fdlibm's s_erf.c erfc (Sun Microsystems, after Cody's rational forms), with its coefficients rounded to float32 and the
# square in the exponent split as fdlibm splits it, so z * z is exact and the tail keeps its relative accuracy.

share("backend", "device")

const THREADS = 256

share("erfc32")

function erfc_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = erfc32(x[i])
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_n")

function launch!(job::Job)
    launch(erfc_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")