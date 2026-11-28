# A matrix zero-padded to 16 reduction rows and 64 output channels.
padded_matrix(mat) = begin
    host = zeros(Float32, cld(size(mat, 1), STEP) * STEP, cld(size(mat, 2), BLOCK) * BLOCK)
    host[1:size(mat, 1), 1:size(mat, 2)] = mat
    host
end
