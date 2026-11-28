# KernelBench level 1, problem 22 in Julia: the hyperbolic tangent, one thread per element of the flat float32 input, on the
# schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal and CUDA provide tanh
# for Float32, so the body is the library's own function.

share("backend", "device")

const THREADS = 256

function tanh_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = tanh(x[i])
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(tanh_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")