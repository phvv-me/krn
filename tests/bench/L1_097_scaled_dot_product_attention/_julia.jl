# KernelBench level 1, problem 97 in Julia: scaled dot-product attention softmax(Q K^T / sqrt(E)) V, in three kernels over every (batch,
# head) pair. A 16 by 16 tiled matrix product (threadgroup memory, one output per thread, sixteen-wide steps along the contraction) forms
# the scores transposed, so each query's scores are a contiguous column. One threadgroup per query reduces its softmax, and the same tiled
# product then forms W V. NumPy's C-order (batch, heads, seq, emb) is Julia's (emb, seq, heads, batch) in one flat array per tensor.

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
    shfl_down(v, d) = simd_shuffle_down(v, d)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    shfl_down(v, d) = shfl_down_sync(0xffffffff, v, d)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const TILE = 16
const THREADS = 256
const WARPS = THREADS ÷ 32

# C(r, c) = alpha * sum over kk of A(r, kk) B(kk, c) for one batch element g, with A and B read through their strides: A(r, kk) is
# a[(r - 1) sar + (kk - 1) sak + 1 + g sga] and B(kk, c) is b[(kk - 1) sbk + (c - 1) sbc + 1 + g sgb], C(r, c) likewise.
function gemm_batched!(c, a, b, alpha, m, n, k, sar, sak, sbk, sbc, scr, scc, sga, sgb, sgc)
    tx, ty = lid().x, lid().y
    r0, c0 = (wid().x - 1) * TILE, (wid().y - 1) * TILE
    g = wid().z - 1
    as = shared(Float32, (TILE, TILE))
    bs = shared(Float32, (TILE, TILE))
    acc = 0f0
    for k0 in 0:TILE:k-1
        r, kk = r0 + tx, k0 + ty
        @inbounds as[tx, ty] = r <= m && kk <= k ? a[(r - 1) * sar + (kk - 1) * sak + 1 + g * sga] : 0f0
        kb, cc = k0 + tx, c0 + ty
        @inbounds bs[tx, ty] = kb <= k && cc <= n ? b[(kb - 1) * sbk + (cc - 1) * sbc + 1 + g * sgb] : 0f0
        sync()
        for q in 1:TILE
            acc += @inbounds(as[tx, q]) * @inbounds(bs[q, ty])
        end
        sync()
    end
    r, cc = r0 + tx, c0 + ty
    if r <= m && cc <= n
        @inbounds c[(r - 1) * scr + (cc - 1) * scc + 1 + g * sgc] = alpha * acc
    end
    return nothing
end

function block_reduce(op, part, tid, v)
    for d in (16, 8, 4, 2, 1)
        v = op(v, shfl_down(v, d))
    end
    sync()
    if (tid - 1) % 32 == 0
        part[(tid - 1) ÷ 32 + 1] = v
    end
    sync()
    total = @inbounds part[1]
    for k in 2:WARPS
        total = op(total, @inbounds part[k])
    end
    return total
end

# The softmax over the keys of one query: the scores of query i of batch element g are the contiguous run of s values at its offset.
function softmax_queries!(scores, s)
    tid, i, g = lid().x, wid().x, wid().z - 1
    base = s * (i - 1) + s * s * g
    part = shared(Float32, (WARPS,))
    m = -Inf32
    for j in tid:THREADS:s
        m = max(m, @inbounds scores[base + j])
    end
    m = block_reduce(max, part, tid, m)
    total = 0f0
    for j in tid:THREADS:s
        e = exp(@inbounds(scores[base + j]) - m)
        @inbounds scores[base + j] = e
        total += e
    end
    total = block_reduce(+, part, tid, total)
    for j in tid:THREADS:s
        @inbounds scores[base + j] /= total
    end
    return nothing
end

struct Job{X}
    q::X
    k::X
    v::X
    scores::X
    out::X
    seq::Int
    emb::Int
    heads::Int
    batch::Int
end

Job(work, constants::AbstractDict) = begin
    batch, heads = parse(Int, constants["batch"]), parse(Int, constants["heads"])
    seq, emb = parse(Int, constants["seq"]), parse(Int, constants["emb"])
    input(name) = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", name * ".bin")))))
    q = input("q")
    Job(q, input("k"), input("v"), similar(q, seq * seq * heads * batch), similar(q), seq, emb, heads, batch)
end

function launch!(job::Job)
    s, e, groups = job.seq, job.emb, job.heads * job.batch
    scale = 1f0 / sqrt(Float32(e))
    # scores[j, i] = scale * sum over emb of k[emb, j] q[emb, i]
    launch(gemm_batched!, (TILE, TILE), (cld(s, TILE), cld(s, TILE), groups),
        job.scores, job.k, job.q, scale, s, s, e, e, 1, 1, e, 1, s, s * e, s * e, s * s)
    launch(softmax_queries!, THREADS, (s, 1, groups), job.scores, s)
    # out[emb, i] = sum over seq of v[emb, j] scores[j, i]
    launch(gemm_batched!, (TILE, TILE), (cld(e, TILE), cld(s, TILE), groups),
        job.out, job.v, job.scores, 1f0, e, s, s, 1, e, 1, s, 1, e, e * s, s * s, e * s)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.out))
