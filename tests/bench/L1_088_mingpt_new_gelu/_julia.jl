# KernelBench level 1, problem 88 in Julia: MinGPT's NewGELU, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), one thread per
# element. tanh is the Metal device intrinsic (and CUDA's on the cards), with no fastmath.

share("backend", "device_shared")

const THREADS = 256
const SQRT_2_OVER_PI = 0.79788456080286535588f0

function new_gelu!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = x[i]
        y[i] = 0.5f0 * v * (1f0 + tanh(SQRT_2_OVER_PI * (v + 0.044715f0 * v * v * v)))
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_batch_dim")

function launch!(job::Job)
    launch(new_gelu!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

share("write_y")