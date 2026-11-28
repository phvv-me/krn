# KernelBench-style elementwise square root of a flat float32 vector, one thread per element, on the schedule of the Triton
# vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). The square root is correctly rounded in IEEE 754
# on Metal and on CUDA, so the body is the library's own function.

share("backend", "device")

const THREADS = 256

function sqrt_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = sqrt(x[i])
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_n")

function launch!(job::Job)
    launch(sqrt_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")