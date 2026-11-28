Job(work, constants::AbstractDict) = begin
    n, c, o = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels"))
    kd, kh, kw, d, h, w = (parse(Int, constants[key]) for key in ("kernel_d", "kernel_h", "kernel_w", "depth", "height", "width"))
    lo = ((kw - 1) * DILATION[3] - TRANSPOSED_PADDING[3], (kh - 1) * DILATION[2] - TRANSPOSED_PADDING[2], (kd - 1) * DILATION[1] - TRANSPOSED_PADDING[1])
    hi = (lo[1] + OUT_PADDING[3], lo[2] + OUT_PADDING[2], lo[3] + OUT_PADDING[1])
    xhost = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, d, c, n)
    xp = zeros(Float32, w + lo[1] + hi[1], h + lo[2] + hi[2], d + lo[3] + hi[3], c, n)
    xp[lo[1] + 1:lo[1] + w, lo[2] + 1:lo[2] + h, lo[3] + 1:lo[3] + d, :, :] = xhost
    wf = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "w.bin")))), kw, kh, kd, o, c)
    wmat = reshape(permutedims(reverse(wf; dims=(1, 2, 3)), (1, 2, 3, 5, 4)), kw * kh * kd * c, o)
    ow, oh, od = extent(size(xp, 1), 0, DILATION[3], kw, 1), extent(size(xp, 2), 0, DILATION[2], kh, 1), extent(size(xp, 3), 0, DILATION[1], kd, 1)
    x = Dev(xp)
    Job(x, Dev(padded_matrix(wmat)), Dev(reduction_table(c, kd, kh, kw, size(xp, 1), size(xp, 2), size(xp, 3))), similar(x, Float32, ow, oh, od, o, n))
end
