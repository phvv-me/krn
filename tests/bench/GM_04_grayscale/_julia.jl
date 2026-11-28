# GPU MODE problem 4 in Julia, Grayscale: the ITU-R BT.601 luma 0.299 r + 0.587 g + 0.114 b of n RGB pixels, one thread per
# pixel, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). C-order (n, 3)
# is Julia's (3, n), so a pixel's three channels are one column.

share("backend", "device")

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

share("write_y")