# KernelBench level 1, problem 29 in Julia: softplus max(x, 0) + log(1 + exp(-|x|)), computed stably, one thread per element of
# the flat float32 input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision
# v3.9.0). The exponent is never positive, and Metal provides log1p for Float32.

share("backend", "device")

const THREADS = 256

function softplus_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = max(v, 0f0) + log1p(exp(-abs(v)))
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(softplus_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")