# KernelBench level 1, problem 85 in Julia: a depthwise 2D convolution of a non-square plane with an asymmetric 3 by 7 kernel, stride 1, padding 0, one group per channel.
# Each threadgroup takes one output plane and a 32 by 32 tile of it: the input tile with its halo is staged once in threadgroup memory, the kernel's
# taps are held in registers, and each of 16 by 16 threads computes a 2 by 2 block of outputs. Channels-first C-order input is Julia's (W, H, 1, C, N).

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    shared(T, dims) = MtlThreadGroupArray(T, dims)
    sync() = threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const TILE = 16
const OUT = 2 * TILE
const KERNEL = (3, 7)
const PADDING = (0, 0)
const SPAN = (OUT + KERNEL[1] - 1, OUT + KERNEL[2] - 1)

function depthwise!(y, x, w, mult)
    tx, ty = Int(lid().x) - 1, Int(lid().y) - 1
    ox0, oy0 = (Int(wid().x) - 1) * OUT, (Int(wid().y) - 1) * OUT
    plane = Int(wid().z) - 1
    oc, n = plane % size(y, 4), plane ÷ size(y, 4)
    ic = oc ÷ mult
    width, height = size(x, 1), size(x, 2)
    tile = shared(Float32, (SPAN[2], SPAN[1]))
    t = ty * TILE + tx
    for e in t:TILE * TILE:SPAN[1] * SPAN[2] - 1
        r, c = divrem(e, SPAN[2])
        iy, ix = oy0 + r - PADDING[1], ox0 + c - PADDING[2]
        v = 0 <= iy < height && 0 <= ix < width ? @inbounds(x[ix + 1, iy + 1, 1, ic + 1, n + 1]) : 0f0
        @inbounds tile[c + 1, r + 1] = v
    end
    sync()
    taps = ntuple(q -> @inbounds(w[(q - 1) % KERNEL[2] + 1, (q - 1) ÷ KERNEL[2] + 1, 1, 1, oc + 1]), Val(KERNEL[1] * KERNEL[2]))
    for i in 0:1, j in 0:1
        acc = 0f0
        for kh in 0:KERNEL[1] - 1, kw in 0:KERNEL[2] - 1
            acc = muladd(taps[kh * KERNEL[2] + kw + 1], @inbounds(tile[2 * tx + j + kw + 1, 2 * ty + i + kh + 1]), acc)
        end
        ow, oh = ox0 + 2 * tx + j, oy0 + 2 * ty + i
        if ow < size(y, 1) && oh < size(y, 2)
            @inbounds y[ow + 1, oh + 1, 1, oc + 1, n + 1] = acc
        end
    end
    return nothing
end

struct Job{X,W,Y}
    x::X
    w::W
    y::Y
    mult::Int
end

Job(work, constants::AbstractDict) = begin
    n, c, m, h, w = (parse(Int, constants[key]) for key in ("batch", "channels", "multiplier", "height", "width"))
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, 1, c, n))
    wt = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "w.bin")))), KERNEL[2], KERNEL[1], 1, 1, c * m))
    ow, oh = w + 2 * PADDING[2] - KERNEL[2] + 1, h + 2 * PADDING[1] - KERNEL[1] + 1
    Job(x, wt, similar(x, Float32, ow, oh, 1, c * m, n), m)
end

function launch!(job::Job)
    launch(depthwise!, (TILE, TILE), (cld(size(job.y, 1), OUT), cld(size(job.y, 2), OUT), size(job.y, 4) * size(job.y, 5)), job.y, job.x, job.w, job.mult)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
