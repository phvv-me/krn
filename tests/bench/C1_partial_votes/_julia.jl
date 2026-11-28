# Correctness folder C1 in Julia: ballot, all and any under every partial member mask of a 32-lane warp, against the closed form.
# Each lane computes its participation and predicate, then votes over the whole SIMD-group: the member mask is the vote of
# participation and the ballot the vote of member and predicate, so no vote runs under a partial mask (the Mojo version's form).
# All is ballot equal to the mask, any is ballot nonzero, and every lane writes the three values.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    lane() = thread_index_in_simdgroup() - 0x00000001
    ballot(pred) = UInt32(simd_ballot(pred) & 0x00000000ffffffff)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    lane() = UInt32(laneid()) - 0x00000001
    ballot(pred) = vote_ballot_sync(0xffffffff, pred)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const WARP = 32
const VOTES = 3

function warp_votes!(votes, codes)
    t = (wid().x - 1) * THREADS + lid().x
    if t <= size(votes, 2)
        code = UInt32(@inbounds codes[(t - 1) ÷ WARP + 1])
        j = lane()
        member = j >= 0x00000010 || ((code >> j) & 0x00000001) == 0x00000001
        predicate = ((code >> ((j + 0x00000005) % 0x00000010)) & 0x00000001) == 0x00000001
        mask = ballot(member)
        bits = ballot(member && predicate)
        @inbounds votes[1, t] = bits
        @inbounds votes[2, t] = bits == mask ? 0x00000001 : 0x00000000
        @inbounds votes[3, t] = bits != 0x00000000 ? 0x00000001 : 0x00000000
    end
    return nothing
end

struct Job{V,C}
    codes::C
    votes::V
end

Job(work, constants::AbstractDict) = begin
    threads = parse(Int, constants["threads"])
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(UInt32, VOTES, threads)))
end

function launch!(job::Job)
    launch(warp_votes!, THREADS, cld(size(job.votes, 2), THREADS), job.votes, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.uint32.bin"), Array(job.votes))
