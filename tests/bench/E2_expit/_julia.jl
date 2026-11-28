# KernelBench-style logistic sigmoid expit(x) = 1 / (1 + exp(-x)) of a flat float32 vector, one thread per element, on the
# schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal and CUDA provide exp
# for Float32, and the form saturates to 0 and 1 without overflow in float32, so the body needs no special function.

share("backend", "device")

const THREADS = 256

function expit_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = 1f0 / (1f0 + exp(-x[i]))
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_n")

function launch!(job::Job)
    launch(expit_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")