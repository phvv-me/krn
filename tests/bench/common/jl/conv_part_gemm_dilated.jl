@static if Sys.isapple()
    @inline mma(acc, a, b) = ntuple(idx -> simdgroup_multiply_accumulate(a[(idx - 1) % 4 + 1], b[(idx - 1) ÷ 4 + 1], acc[idx]), Val(16))

    function conv!(y, x, w, tab, sub::Sub)
        t = Int(lid().x) - 1
        sg = t ÷ 32
        r0, c0 = 32 * (sg % 2), 32 * (sg ÷ 2)
        p0, m0 = (Int(wid().x) - 1) * 64, (Int(wid().y) - 1) * 64
        plane = prod(Int.(sub.dims))
        pixels = Int(size(x, 5)) * plane
        ps = shared(Float32, (64 + 4, 16))
        scratch = shared(Float32, (8, 32))
        acc = ntuple(_ -> ntuple(_ -> VecElement{Float32}(0f0), Val(64)), Val(16))
        bn = t % 64
        p = p0 + bn
        img, jx, jy, jz = locate(p, plane, sub)
        base = input_base(x, sub, img, jx, jy, jz)
        for k0 in 0:STEP:length(tab) - 1
            for r in 0:7
                e = t + 128 * r
                bk = e ÷ 64
                v = p < pixels ? @inbounds(x[base + tab[k0 + bk + 1] + 1]) : 0f0
                @inbounds ps[bn + 1, bk + 1] = v
            end
            sync()
            for ks in 0:8:STEP - 1
                a = ntuple(i -> simdgroup_load(ps, (r0 + 8 * (i - 1) + 1, ks + 1)), Val(4))
                b = ntuple(j -> simdgroup_load(w, (k0 + ks + 1, m0 + c0 + 8 * (j - 1) + 1)), Val(4))
                acc = mma(acc, a, b)
            end
            sync()
        end
        for idx in 1:16
            ti, tj = (idx - 1) % 4 + 1, (idx - 1) ÷ 4 + 1
            row0 = p0 + r0 + 8 * (ti - 1)
            col0 = m0 + c0 + 8 * (tj - 1)
            simdgroup_barrier(Metal.MemoryFlagThreadGroup)
            simdgroup_store(acc[idx], scratch, (1, 8 * sg + 1))
            simdgroup_barrier(Metal.MemoryFlagThreadGroup)
            for r in 0:1
                e = t % 32 + 32 * r
                i, j = e % 8, e ÷ 8
                pp, co = row0 + i, col0 + j
                if pp < pixels && co < sub.cout_g
                    img2, jx2, jy2, jz2 = locate(pp, plane, sub)
                    @inbounds y[output_index(y, sub, img2, jx2, jy2, jz2, Int(sub.cout) + co)] = scratch[i + 1, 8 * sg + j + 1]
                end
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(zero_fill!, THREADS, cld(length(job.y), THREADS), job.y, job.zmask)
        for part in job.parts
            pixels = Int(size(job.x, 5)) * prod(Int.(part.sub.dims))
            if pixels > 0
                launch(conv!, 128, (cld(pixels, 64), cld(part.sub.cout_g, 64)), job.y, job.x, part.w, part.tab, part.sub)
            end
        end
        return job
    end
else
    function conv!(y, x, w, tab, sub::Sub)
        tx, ty = lid().x, lid().y
        t = tx + TILE * (ty - 1) - 1
        m0, p0 = (wid().y - 1) * BLOCK, (wid().x - 1) * BLOCK
        plane = prod(Int.(sub.dims))
        pixels = Int(size(x, 5)) * plane
        ps = shared(Float32, (BLOCK, STEP))
        ws = shared(Float32, (STEP, BLOCK))
        acc = ntuple(_ -> ntuple(_ -> 0f0, 4), 4)
        bn = t % BLOCK
        p = p0 + bn
        img, jx, jy, jz = locate(p, plane, sub)
        base = input_base(x, sub, img, jx, jy, jz)
        for k0 in 0:STEP:length(tab) - 1
            for r in 0:3
                e = t + TILE * TILE * r
                am, ak = e ÷ STEP, e % STEP
                @inbounds ws[ak + 1, am + 1] = w[k0 + ak + 1, m0 + am + 1]
                bk = e ÷ BLOCK
                v = p < pixels ? @inbounds(x[base + tab[k0 + bk + 1] + 1]) : 0f0
                @inbounds ps[bn + 1, bk + 1] = v
            end
            sync()
            for kk in 1:STEP
                a = ntuple(i -> @inbounds(ps[tx + TILE * (i - 1), kk]), 4)
                b = ntuple(j -> @inbounds(ws[kk, ty + TILE * (j - 1)]), 4)
                acc = outer_muladd(acc, a, b)
            end
            sync()
        end
        for i in 1:4, j in 1:4
            p = p0 + tx - 1 + TILE * (i - 1)
            co = m0 + ty - 1 + TILE * (j - 1)
            if p < pixels && co < sub.cout_g
                img, jx, jy, jz = locate(p, plane, sub)
                @inbounds y[output_index(y, sub, img, jx, jy, jz, Int(sub.cout) + co)] = acc[i][j]
            end
        end
        return nothing
    end

    function launch!(job::Job)
        launch(zero_fill!, THREADS, cld(length(job.y), THREADS), job.y, job.zmask)
        for part in job.parts
            pixels = Int(size(job.x, 5)) * prod(Int.(part.sub.dims))
            if pixels > 0
                launch(conv!, (TILE, TILE), (cld(pixels, BLOCK), cld(part.sub.cout_g, BLOCK), 1), job.y, job.x, part.w, part.tab, part.sub)
            end
        end
        return job
    end
end
