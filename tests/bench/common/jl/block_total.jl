function block_total(part, tid, v)
    for d in (16, 8, 4, 2, 1)
        v += shfl_down(v, d)
    end
    sync()
    if (tid - 1) % 32 == 0
        part[(tid - 1) ÷ 32 + 1] = v
    end
    sync()
    total = 0f0
    for k in 1:WARPS
        total += @inbounds part[k]
    end
    return total
end
