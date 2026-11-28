@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    # Each simdgroup loads its 8 by 8 fragments straight from device memory, K in steps of 8.
    function simd_matmul!(ct, bt, at)
        sg = (Int(lid().x) - 1) ÷ 32
        n0 = (Int(wid().x) - 1) * 64 + 32 * (sg % 2)
        m0 = (Int(wid().y) - 1) * 64 + 32 * (sg ÷ 2)
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        for k in 0:8:size(at, 1) - 1
            a = ntuple(i -> simdgroup_load(bt, (n0 + 8 * (i - 1) + 1, k + 1)), Val(4))
            b = ntuple(j -> simdgroup_load(at, (k + 1, m0 + 8 * (j - 1) + 1)), Val(4))
            acc = mma(acc, a, b)
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            simdgroup_store(acc[idx], ct, (n0 + 8 * (ti - 1) + 1, m0 + 8 * (tj - 1) + 1))
        end
        return nothing
    end

    function launch!(job::Job)
        launch(simd_matmul!, 128, (cld(size(job.bt, 1), 64), cld(size(job.at, 2), 64)), job.c, job.bt, job.at)
        return job
    end
else
    const TILE = 16
    const BLOCK = 4 * TILE
    const STEP = 16

    @inline outer_muladd(acc, a, b) = ntuple(i -> ntuple(j -> muladd(a[i], b[j], acc[i][j]), 4), 4)

    @inline function block_product(bt, at, n0, m0, p, k_lo, k_hi)
        tx, ty = lid().x, lid().y
        t = tx + TILE * (ty - 1) - 1
        bs = shared(Float32, (BLOCK, STEP))
        as = shared(Float32, (STEP, BLOCK))
        acc = ntuple(_ -> ntuple(_ -> 0f0, 4), 4)
        for k0 in k_lo:STEP:k_hi
            for r in 0:3
                e = t + TILE * TILE * r
                bn, bk = e % BLOCK + 1, e ÷ BLOCK + 1
                ak, am = e % STEP + 1, e ÷ STEP + 1
                @inbounds bs[bn, bk] = n0 + bn <= size(bt, 1) && k0 + bk - 1 <= k_hi ? bt[n0 + bn, k0 + bk - 1, p] : 0f0
                @inbounds as[ak, am] = k0 + ak - 1 <= k_hi && m0 + am <= size(at, 2) ? at[k0 + ak - 1, m0 + am, p] : 0f0
            end
            sync()
            for kk in 1:STEP
                a = ntuple(i -> @inbounds(bs[tx + TILE * (i - 1), kk]), 4)
                b = ntuple(j -> @inbounds(as[kk, ty + TILE * (j - 1)]), 4)
                acc = outer_muladd(acc, a, b)
            end
            sync()
        end
        return acc
    end

    function matmul!(ct, bt, at)
        tx, ty = lid().x, lid().y
        n0, m0, p = (wid().x - 1) * BLOCK, (wid().y - 1) * BLOCK, wid().z
        acc = block_product(bt, at, n0, m0, p, 1, size(at, 1))
        for i in 1:4, j in 1:4
            n, m = n0 + tx + TILE * (i - 1), m0 + ty + TILE * (j - 1)
            if n <= size(ct, 1) && m <= size(ct, 2)
                @inbounds ct[n, m, p] = acc[i][j]
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(matmul!, (TILE, TILE), (cld(size(job.bt, 1), BLOCK), cld(size(job.at, 2), BLOCK), 1), job.c, job.bt, job.at)
        return job
    end
end
