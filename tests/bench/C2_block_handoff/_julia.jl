# Correctness folder C2 (block hand-off) in Julia: the inclusive scan of each block's 256 integer parts through threadgroup memory,
# in eight Hillis-Steele steps with a stride of 1, 2, 4 up to 128. Each step reads the neighbor's slot into a register, a
# barrier orders every read before any store, the store refills the thread's own slot, and a second barrier orders it before
# the next step (the Mojo version's form). Every sum stays below 2^24, so the float32 output is exact.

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

const THREADS = 256
const STEPS = 8

function block_scan!(y, values)
    tid, b = lid().x, wid().x
    slots = shared(Int32, (THREADS,))
    @inbounds slots[tid] = unsafe_trunc(Int32, floor(values[tid, b]))
    sync()
    for step in 0:STEPS-1
        offset = 1 << step
        neighbour = Int32(0)
        if tid > offset
            neighbour = @inbounds slots[tid - offset]
        end
        sync()
        @inbounds slots[tid] += neighbour
        sync()
    end
    @inbounds y[tid, b] = Float32(slots[tid])
    return nothing
end

struct Job{X,Y}
    values::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    blocks = parse(Int, constants["blocks"])
    values = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "values.bin")))), THREADS, blocks))
    Job(values, similar(values))
end

function launch!(job::Job)
    launch(block_scan!, THREADS, size(job.values, 2), job.y, job.values)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
