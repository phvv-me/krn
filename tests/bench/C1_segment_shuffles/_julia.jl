# Correctness folder C1 (segments) in Julia: the warp shuffles inside every sub-warp segment of 2, 4, 8, 16 and 32 lanes, against
# the closed form. Each lane runs the full-warp shuffles (the source read, then the xor masks, the up and the down deltas) and
# keeps the value they return only when its source lane is inside its segment, else its own value (the Mojo version's form).
# The source lane of a shuffle is 1-based on both backends, so the wrappers below add one to a 0-based lane.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    shuffle_idx(v, lane) = simd_shuffle(v, Int16(lane))
    shuffle_xor(v, mask) = simd_shuffle_xor(v, Int16(mask))
    shuffle_up(v, delta) = simd_shuffle_up(v, Int16(delta))
    shuffle_down(v, delta) = simd_shuffle_down(v, Int16(delta))
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shuffle_idx(v, lane) = shfl_sync(0xffffffff, v, lane)
    shuffle_xor(v, mask) = shfl_xor_sync(0xffffffff, v, mask)
    shuffle_up(v, delta) = shfl_up_sync(0xffffffff, v, delta)
    shuffle_down(v, delta) = shfl_down_sync(0xffffffff, v, delta)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const WARP = 32
const WIDTHS = 5
const STEPS = 32
const PER_WIDTH = 1 + 3 * STEPS

function segment_shuffles!(y, codes)
    t = (wid().x - 1) * THREADS + lid().x
    if t <= size(y, 2)
        value = UInt32(@inbounds codes[t])
        lane = (t - 1) % WARP
        for k in 0:WIDTHS-1
            width = 2 << k
            base = lane ÷ width * width
            column = k * PER_WIDTH + 1
            source = base + (Int(value) & (WARP - 1)) % width
            @inbounds y[column, t] = Float32(shuffle_idx(value, source + 1))
            for step in 0:STEPS-1
                @inbounds y[column + 1 + step, t] = Float32(ifelse(base <= (lane ⊻ step) < base + width, shuffle_xor(value, step), value))
                @inbounds y[column + 1 + STEPS + step, t] = Float32(ifelse(lane - step >= base, shuffle_up(value, step), value))
                @inbounds y[column + 1 + 2 * STEPS + step, t] = Float32(ifelse(lane + step < base + width, shuffle_down(value, step), value))
            end
        end
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, constants::AbstractDict) = begin
    threads = parse(Int, constants["threads"])
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(Float32, WIDTHS * PER_WIDTH, threads)))
end

function launch!(job::Job)
    launch(segment_shuffles!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
