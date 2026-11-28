# KernelBench level 1, problem 100 in Julia: the hinge loss, in two kernels with no atomics. Each threadgroup of 256 threads walks a
# grid-stride share of the elements, adding max(0, 1 - p t) into a float32 sum, and a SIMD-group shuffle tree with one partial per SIMD
# group in threadgroup memory gives the group's partial (NVIDIA's "Faster Parallel Reductions on Kepler"). One threadgroup then sums the
# partials and divides by the element count once. Element i of the predictions pairs with element i of the targets.

share("backend", "device_shuffle_down")

const THREADS = 256
const WARPS = THREADS ÷ 32
const MAX_GROUPS = 1024

share("block_total")

function hinge_partials!(partials, p, t)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in (wid().x - 1) * THREADS + tid:length(partials) * THREADS:length(p)
        s += max(0f0, 1f0 - @inbounds(p[i]) * @inbounds(t[i]))
    end
    total = block_total(part, tid, s)
    if tid == 1
        partials[wid().x] = total
    end
    return nothing
end

share("mean_partials")

function launch!(job::Job)
    groups = length(job.partials)
    launch(hinge_partials!, THREADS, groups, job.partials, job.p, job.t)
    launch(mean_partials!, THREADS, 1, job.y, job.partials, Float32(length(job.p)))
    return job
end

share("write_y")