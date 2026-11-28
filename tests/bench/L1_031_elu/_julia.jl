# KernelBench level 1, problem 31 in Julia: the exponential linear unit with alpha 1, x for x > 0 and expm1(x) otherwise, one
# thread per element of the flat float32 input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
# revision v3.9.0). The negative branch uses expm1, which Metal provides for Float32, so it keeps its relative accuracy near zero.

share("backend", "device")

const THREADS = 256

function elu_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = v > 0f0 ? v : expm1(v)
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(elu_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")