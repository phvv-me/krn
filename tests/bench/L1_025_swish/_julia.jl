# KernelBench level 1, problem 25 in Julia: the Swish activation x / (1 + exp(-x)), one thread per element of the flat float32
# input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal and CUDA
# provide exp for Float32, and the form saturates without overflow in float32.

share("backend", "device")

const THREADS = 256

function swish_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = v / (1f0 + exp(-v))
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(swish_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")