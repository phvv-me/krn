# KernelBench level 1, problem 20 in Julia: the leaky rectified linear unit with negative slope 0.01, one thread per element of
# the flat float32 input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision
# v3.9.0). The branch selects x or 0.01 x, so the only rounding is the product.

share("backend", "device")

const THREADS = 256

function leaky_relu_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = v > 0f0 ? v : 0.01f0 * v
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(leaky_relu_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")