# KernelBench level 1, problem 30 in Julia: softsign x / (1 + |x|), one thread per element of the flat float32 input, on the
# schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Division is correctly
# rounded on Metal and on CUDA, and the denominator is at least one, so nothing overflows.

share("backend", "device")

const THREADS = 256

function softsign_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = v / (1f0 + abs(v))
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(softsign_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")