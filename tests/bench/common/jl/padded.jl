# The input file read as a column-major matrix of `dims`, zero-padded to `padded` with a unit third axis.
padded(path, dims, padded_dims) = begin
    host = zeros(Float32, padded_dims..., 1)
    host[1:dims[1], 1:dims[2], 1] = reshape(collect(reinterpret(Float32, read(path))), dims)
    host
end
