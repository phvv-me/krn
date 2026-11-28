# KernelBench level 1, problem 53 in Julia: the minimum over the middle axis. One thread per output element and a serial fold over the
# reduced axis, started from the axis's first value, so no sentinel can win. NumPy's C-order (batch, dim1, dim2) is Julia's
# (dim2, dim1, batch), so the reduced axis is the second one and the output is a (dim2, batch) matrix, whose bytes are the C-order
# (batch, dim2).

share("backend", "device")

const THREADS = 256

function min_dim1!(y, x)
    o = (wid().x - 1) * THREADS + lid().x
    if o <= length(y)
        j = (o - 1) % size(x, 1) + 1
        b = (o - 1) ÷ size(x, 1) + 1
        best = @inbounds x[j, 1, b]
        for i in 2:size(x, 2)
            best = min(best, @inbounds x[j, i, b])
        end
        @inbounds y[j, b] = best
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

share("job_reduce_dim")

function launch!(job::Job)
    launch(min_dim1!, THREADS, cld(length(job.y), THREADS), job.y, job.x)
    return job
end

share("write_y")