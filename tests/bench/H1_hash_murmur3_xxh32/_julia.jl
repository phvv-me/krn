# Correctness folder H1 in Julia: murmur3_32 and xxh32 of each 16-bit key as its four little-endian bytes, at seed 0 and at the seed
# 0x9E3779B1, one thread a key. The published steps of MurmurHash3_x86_32 (Austin Appleby) and XXH32 (Yann Collet) run on UInt32
# values, whose products and sums wrap to 32 bits, with every literal a UInt32 so no step widens. Each key writes its four hashes as uint32.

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
const HASHES = 4
const SEED = 0x9e3779b1
const MURMUR_C1 = 0xcc9e2d51
const MURMUR_C2 = 0x1b873593
const PRIME32_2 = 0x85ebca77
const PRIME32_3 = 0xc2b2ae3d
const PRIME32_4 = 0x27d4eb2f
const PRIME32_5 = 0x165667b1

@inline rotl(value::UInt32, shift::Int) = (value << shift) | (value >> (32 - shift))

@inline function murmur3_32(key::UInt32, seed::UInt32)
    k = rotl(key * MURMUR_C1, 15) * MURMUR_C2
    h = rotl(seed ⊻ k, 13) * 0x00000005 + 0xe6546b64
    h = h ⊻ 0x00000004
    h = h ⊻ (h >> 0x00000010)
    h = h * 0x85ebca6b
    h = h ⊻ (h >> 0x0000000d)
    h = h * 0xc2b2ae35
    return h ⊻ (h >> 0x00000010)
end

@inline function xxh32(key::UInt32, seed::UInt32)
    h = seed + PRIME32_5 + 0x00000004
    h = rotl(h + key * PRIME32_3, 17) * PRIME32_4
    h = h ⊻ (h >> 0x0000000f)
    h = h * PRIME32_2
    h = h ⊻ (h >> 0x0000000d)
    h = h * PRIME32_3
    return h ⊻ (h >> 0x00000010)
end

function hash_keys!(y, keys)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        key = @inbounds keys[i]
        @inbounds y[1, i] = murmur3_32(key, 0x00000000)
        @inbounds y[2, i] = xxh32(key, 0x00000000)
        @inbounds y[3, i] = murmur3_32(key, SEED)
        @inbounds y[4, i] = xxh32(key, SEED)
    end
    return nothing
end

struct Job{Y,K}
    keys::K
    y::Y
end

Job(work, ::AbstractDict) = begin
    keys = Dev(collect(reinterpret(UInt32, read(joinpath(work, "in", "keys.uint32.bin")))))
    Job(keys, Dev(zeros(UInt32, HASHES, length(keys))))
end

function launch!(job::Job)
    launch(hash_keys!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.keys)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.uint32.bin"), Array(job.y))
