# Correctness folder C3 (grid sync) in Julia: every item stores its integer part plus one, then every item sums what each block stored
# at its position. Metal has no grid barrier, so the boundary between the two launches stands in for grid.sync, as in the Mojo and
# Triton versions: the second launch starts after every store of the first. The sums are integers below 2^24, exact in float32.

share("backend", "device")

const THREADS = 256

function stamp!(stored, values)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(values)
        @inbounds stored[i] = floor(values[i]) + 1f0
    end
    return nothing
end

function sum_blocks!(y, stored)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(stored)
        position = (i - 1) % THREADS + 1
        total = 0f0
        for b in 0:length(stored) ÷ THREADS - 1
            total += @inbounds stored[b * THREADS + position]
        end
        @inbounds y[i] = total
    end
    return nothing
end

struct Job{X,S,Y}
    values::X
    stored::S
    y::Y
end

Job(work, ::AbstractDict) = begin
    values = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "values.bin")))))
    Job(values, similar(values), similar(values))
end

function launch!(job::Job)
    groups = cld(length(job.values), THREADS)
    launch(stamp!, THREADS, groups, job.stored, job.values)
    launch(sum_blocks!, THREADS, groups, job.y, job.stored)
    return job
end

share("write_y")