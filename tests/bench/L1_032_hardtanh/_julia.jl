# KernelBench level 1, problem 32 in Julia: hardtanh, x clamped to [-1, 1], one thread per element of the flat float32 input,
# on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). The clamp is a
# select, so no value is rounded.

share("backend", "device")

const THREADS = 256

function hardtanh_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = min(max(x[i], -1f0), 1f0)
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(hardtanh_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")