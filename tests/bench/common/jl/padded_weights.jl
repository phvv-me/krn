# The weights as a (reduction, output channel) matrix, zero-padded to 16 reduction rows and 64 output channels.
padded_weights(path, depth, cout) = begin
    host = zeros(Float32, cld(depth, STEP) * STEP, cld(cout, BLOCK) * BLOCK)
    host[1:depth, 1:cout] = reshape(collect(reinterpret(Float32, read(path))), depth, cout)
    host
end
