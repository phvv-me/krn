# Correctness folder N2 (directed arithmetic) in Julia: each float32 add and multiply rounded to nearest, its exact error in float32 (Knuth's
# TwoSum for the sum, and fma for the product, whose error is representable), and one step toward the named side wherever that error
# points (the Mojo version's form). Julia offers no per-operation rounding mode on the Apple GPU, so the directed results are the plain
# idiom features.md names for N2. Zero signs follow IEEE 754 as the folder's reference states.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const COLUMNS = 6

@inline rounded_down(nearest::Float32, error::Float32) = error < 0f0 ? prevfloat(nearest) : nearest
@inline rounded_up(nearest::Float32, error::Float32) = error > 0f0 ? nextfloat(nearest) : nearest

function directed!(y, a, b)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        x = @inbounds a[i]
        z = @inbounds b[i]
        total = x + z
        virtual = total - x
        total_error = (x - (total - virtual)) + (z - virtual)
        product = x * z
        product_error = fma(x, z, -product)
        zero_sign = signbit(x) || signbit(z) ? -1f0 : 1f0
        total_down = total == 0f0 ? copysign(0f0, zero_sign) : rounded_down(total, total_error)
        @inbounds y[1, i] = total_down
        @inbounds y[2, i] = rounded_up(total, total_error)
        @inbounds y[3, i] = total > 0f0 ? rounded_down(total, total_error) : rounded_up(total, total_error)
        @inbounds y[4, i] = rounded_down(product, product_error)
        @inbounds y[5, i] = rounded_up(product, product_error)
        @inbounds y[6, i] = product > 0f0 ? rounded_down(product, product_error) : rounded_up(product, product_error)
    end
    return nothing
end

struct Job{A,Y}
    a::A
    b::A
    y::Y
end

Job(work, ::AbstractDict) = begin
    a = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "a.bin")))))
    b = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "b.bin")))))
    Job(a, b, Dev(zeros(Float32, COLUMNS, length(a))))
end

function launch!(job::Job)
    launch(directed!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.a, job.b)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
