# GPU MODE problem 4 in Julia, Grayscale: the ITU-R BT.601 luma 0.299 r + 0.587 g + 0.114 b of n RGB pixels, one thread per
# pixel, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). C-order (n, 3)
# is Julia's (3, n), so a pixel's three channels are one column.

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

function grayscale_elementwise!(y, rgb)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(y)
        @inbounds y[i] = 0.299f0 * rgb[1, i] + 0.587f0 * rgb[2, i] + 0.114f0 * rgb[3, i]
    end
    return nothing
end

struct Job{X,Y}
    rgb::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["n"])
    rgb = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "rgb.bin")))), 3, n))
    Job(rgb, similar(rgb, n))
end

function launch!(job::Job)
    launch(grayscale_elementwise!, THREADS, cld(length(job.y), THREADS), job.y, job.rgb)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
