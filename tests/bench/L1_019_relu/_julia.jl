# KernelBench level 1, problem 19 in Julia: the rectified linear unit max(x, 0), one thread per element of the flat float32
# input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). max is exact.

share("backend", "device")

const THREADS = 256

function relu_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = max(x[i], 0f0)
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(relu_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")