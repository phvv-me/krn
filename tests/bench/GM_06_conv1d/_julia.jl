# GPU MODE problem 6 in Julia: the valid 1D correlation out[i] = sum over j of x[i + j - 1] * w[j], one thread per output element that
# folds the filter's taps in order. Adjacent threads read adjacent inputs, so the loads of each tap coalesce across the threadgroup,
# and the filter is read from device memory in the same order by every thread. Correlation, not convolution: the filter is not flipped,
# as deep-learning frameworks define it.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256

function correlate!(y, x, w)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(y)
        acc = 0f0
        for j in 1:length(w)
            acc += @inbounds x[i + j - 1] * w[j]
        end
        @inbounds y[i] = acc
    end
    return nothing
end

struct Job{X}
    x::X
    w::X
    y::X
end

Job(work, constants::AbstractDict) = begin
    n, k = parse(Int, constants["n"]), parse(Int, constants["k"])
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    w = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "w.bin")))))
    Job(x, w, similar(x, n - k + 1))
end

function launch!(job::Job)
    launch(correlate!, THREADS, cld(length(job.y), THREADS), job.y, job.x, job.w)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
