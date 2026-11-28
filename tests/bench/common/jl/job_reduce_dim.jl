Job(work, constants::AbstractDict) = begin
    batch, dim1, dim2 = parse(Int, constants["batch"]), parse(Int, constants["dim1"]), parse(Int, constants["dim2"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), dim2, dim1, batch))
    Job(x, similar(x, Float32, dim2, batch))
end
