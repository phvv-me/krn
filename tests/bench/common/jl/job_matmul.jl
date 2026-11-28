Job(work, constants::AbstractDict) = begin
    m, n, k = parse(Int, constants["m"]), parse(Int, constants["n"]), parse(Int, constants["k"])
    kp, mp, np = cld(k, PAD_K) * PAD_K, cld(m, PAD_M) * PAD_M, cld(n, PAD_N) * PAD_N
    at = Dev(padded(joinpath(work, "in", "a.bin"), (k, m), (kp, mp)))
    bt = Dev(padded(joinpath(work, "in", "b.bin"), (n, k), (np, kp)))
    Job(at, bt, similar(bt, Float32, np, mp, 1), n, m)
end
