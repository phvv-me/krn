# KernelBench level 1, problem 28 in Julia: the piecewise linear sigmoid, clamp of x / 6 + 1/2 to [0, 1], one thread per element
# of the flat float32 input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision
# v3.9.0). The clamp is a select, so the only rounding is the division and the addition.

share("backend", "device")

const THREADS = 256

function hard_sigmoid_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i] / 6f0 + 0.5f0
        @inbounds y[i] = min(max(v, 0f0), 1f0)
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(hard_sigmoid_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")