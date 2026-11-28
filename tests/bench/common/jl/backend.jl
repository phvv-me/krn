@static if Sys.isapple()
    using Metal
else
    using CUDA
end
