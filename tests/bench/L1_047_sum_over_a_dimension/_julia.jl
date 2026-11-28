# KernelBench level 1, problem 47 in Julia: the sum over the middle axis, kept as an axis of length one. One thread per output
# element and a serial fold over the reduced axis. NumPy's C-order (batch, dim1, dim2) is Julia's (dim2, dim1, batch), so the
# reduced axis is the second one and the output is a (dim2, batch) matrix whose bytes are the C-order (batch, 1, dim2).

share("backend", "device_shared")

const THREADS = 256

function sum_dim1!(y, x)
    o = (wid().x - 1) * THREADS + lid().x
    if o <= length(y)
        j = (o - 1) % size(x, 1) + 1
        b = div(o - 1, size(x, 1)) + 1
        acc = 0f0
        for i in 1:size(x, 2)
            acc += @inbounds x[j, i, b]
        end
        @inbounds y[o] = acc
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_reduce_dim")

function launch!(job::Job)
    launch(sum_dim1!, THREADS, cld(length(job.y), THREADS), job.y, job.x)
    return job
end

share("write_y")