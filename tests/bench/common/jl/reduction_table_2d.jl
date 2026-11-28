# Per reduction index (channel, kernel row, kernel column), in the weights' order: the offset of its input element from the first element
# of its pixel's window, its row offset and its column offset (for the bounds test).
function reduction_table(c, kh, kw, width, height)
    tab = Matrix{Int32}(undef, 3, c * kh * kw)
    for kg in 0:c * kh * kw - 1
        ch, rest = divrem(kg, kh * kw)
        u, s = divrem(rest, kw)
        tab[1, kg + 1] = ch * width * height + u * DILATION[2] * width + s * DILATION[3]
        tab[2, kg + 1] = u * DILATION[2]
        tab[3, kg + 1] = s * DILATION[3]
    end
    tab
end
