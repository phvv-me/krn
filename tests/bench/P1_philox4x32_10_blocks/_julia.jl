# Correctness folder P1 (Philox) in Julia: Philox-4x32-10 of each counter block, one thread a block, from the Random123 definition (Salmon,
# Moraes, Dror and Shaw, SC11). The counter and key words are the folder's affine maps of the pattern, built in the kernel. Each round
# takes the high and low words of two 32-bit products, computed as 64-bit integers, and the key steps by the Weyl constants before every
# round after the first (the Mojo version's form). All four words are written as uint32.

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
const WORDS = 4
const M0 = 0xd2511f53
const M1 = 0xcd9e8d57
const W0 = 0x9e3779b9
const W1 = 0xbb67ae85

@inline function philox(c0::UInt32, c1::UInt32, c2::UInt32, c3::UInt32, k0::UInt32, k1::UInt32)
    for round in 0:9
        if round > 0
            k0 += W0
            k1 += W1
        end
        p0 = UInt64(c0) * UInt64(M0)
        p1 = UInt64(c2) * UInt64(M1)
        c0, c1, c2, c3 = (unsafe_trunc(UInt32, p1 >> 0x20) ⊻ c1 ⊻ k0, unsafe_trunc(UInt32, p1),
                          unsafe_trunc(UInt32, p0 >> 0x20) ⊻ c3 ⊻ k1, unsafe_trunc(UInt32, p0))
    end
    return c0, c1, c2, c3
end

function philox_blocks!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        k = @inbounds codes[i]
        key0 = (k ⊻ 0xa4093822) * 0x9e3779b1
        key1 = (k + 0x299f31d0) * 0x85ebca77
        r0, r1, r2, r3 = philox(k * 0x9e3779b9 + 0x243f6a88, k * 0x85ebca6b + 0x13198a2e,
                                k * 0xc2b2ae35 + 0x03707344, k * 0x27d4eb2f + 0x165667b1, key0, key1)
        @inbounds y[1, i] = r0
        @inbounds y[2, i] = r1
        @inbounds y[3, i] = r2
        @inbounds y[4, i] = r3
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt32, read(joinpath(work, "in", "codes.uint32.bin")))))
    Job(codes, Dev(zeros(UInt32, WORDS, length(codes))))
end

function launch!(job::Job)
    launch(philox_blocks!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.uint32.bin"), Array(job.y))
