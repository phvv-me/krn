# Correctness folder M1 (async copy pipeline) in Julia: the sum of each row's 8-column tiles, one thread a (row, column) pair, which walks
# its column of every tile in order with plain global reads (the Mojo version's form: Metal exposes no asynchronous copy into shared
# memory here, so there is no stage count to vary). The integer parts are summed in float32, exact below 2^24.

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
const TILE = 8

function tile_sums!(y, values)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(y)
        lane = (i - 1) % TILE + 1
        row = (i - 1) ÷ TILE + 1
        total = 0f0
        for k in lane:TILE:size(values, 1)
            total += floor(@inbounds values[k, row])
        end
        @inbounds y[i] = total
    end
    return nothing
end

struct Job{X,Y}
    values::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    rows, cols = parse(Int, constants["rows"]), parse(Int, constants["cols"])
    values = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "values.bin")))), cols, rows))
    Job(values, Dev(zeros(Float32, TILE, rows)))
end

function launch!(job::Job)
    launch(tile_sums!, THREADS, cld(length(job.y), THREADS), job.y, job.values)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
