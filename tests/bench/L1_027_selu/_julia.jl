# KernelBench level 1, problem 27 in Julia: the scaled exponential linear unit with the standard constants, one thread per element
# of the flat float32 input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision
# v3.9.0). The negative branch uses expm1, which Metal provides for Float32, so it keeps its relative accuracy near zero.

share("backend", "device")

const THREADS = 256
const SCALE = 1.0507009873554805f0
const ALPHA = 1.6732632423543772f0

function selu_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = SCALE * (v > 0f0 ? v : ALPHA * expm1(v))
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(selu_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")