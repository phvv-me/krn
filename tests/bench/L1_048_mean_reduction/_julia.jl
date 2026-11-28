# KernelBench level 1, problem 48 in Julia: the mean over the middle axis. One thread per output element and a serial fold over the
# reduced axis in float32, divided once at the end. NumPy's C-order (batch, dim1, dim2) is Julia's (dim2, dim1, batch), so the reduced
# axis is the second one and the output is a (dim2, batch) matrix, whose bytes are the C-order (batch, dim2).

share("backend", "device")

const THREADS = 256

function mean_dim1!(y, x)
    o = (wid().x - 1) * THREADS + lid().x
    if o <= length(y)
        j = (o - 1) % size(x, 1) + 1
        b = (o - 1) ÷ size(x, 1) + 1
        acc = 0f0
        for i in 1:size(x, 2)
            acc += @inbounds x[j, i, b]
        end
        @inbounds y[j, b] = acc / Float32(size(x, 2))
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_reduce_dim")

function launch!(job::Job)
    launch(mean_dim1!, THREADS, cld(length(job.y), THREADS), job.y, job.x)
    return job
end

share("write_y")