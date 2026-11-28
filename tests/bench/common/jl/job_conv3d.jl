Job(work, constants::AbstractDict) = begin
    n, c, o = (parse(Int, constants[key]) for key in ("batch", "in_channels", "out_channels"))
    kd, kh, kw, d, h, w = (parse(Int, constants[key]) for key in ("kernel_d", "kernel_h", "kernel_w", "depth", "height", "width"))
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), w, h, d, c, n))
    wt = Dev(padded_weights(joinpath(work, "in", "w.bin"), c * kd * kh * kw, o))
    od = extent(d, PADDING[1], DILATION[1], kd, STRIDE[1])
    oh = extent(h, PADDING[2], DILATION[2], kh, STRIDE[2])
    ow = extent(w, PADDING[3], DILATION[3], kw, STRIDE[3])
    Job(x, wt, Dev(reduction_table(c, kd, kh, kw, w, h, d)), similar(x, Float32, ow, oh, od, o, n))
end
