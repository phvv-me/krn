# KernelBench-style complementary error function of a flat float32 vector, one thread per element, on the schedule of the
# Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device erfc. The body is
# fdlibm's s_erf.c erfc (Sun Microsystems, after Cody's rational forms), with its coefficients rounded to float32 and the
# square in the exponent split as fdlibm splits it, so z * z is exact and the tail keeps its relative accuracy.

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

@inline function erfc32(x::Float32)
    ax = abs(x)
    if ax < 0.84375f0
        z = x * x
        y = (1.28379167095512558561f-01 + z * (-3.25042107247001499370f-01 + z * (-2.84817495755985104766f-02 +
            z * (-5.77027029648944159157f-03 + z * -2.37630166566501626084f-05)))) /
            (1f0 + z * (3.97917223959155352819f-01 + z * (6.50222499887672944485f-02 + z * (5.08130628187576562776f-03 +
            z * (1.32494738004321644526f-04 + z * -3.96022827877536812320f-06)))))
        return x < 0.25f0 ? 1f0 - (x + x * y) : 0.5f0 - (x * y + (x - 0.5f0))
    elseif ax < 1.25f0
        s = ax - 1f0
        p = -2.36211856075265944077f-03 + s * (4.14856118683748331666f-01 + s * (-3.72207876035701323847f-01 +
            s * (3.18346619901161753674f-01 + s * (-1.10894694282396677476f-01 + s * (3.54783043256182359371f-02 +
            s * -2.16637559486879084300f-03)))))
        q = 1f0 + s * (1.06420880400844228286f-01 + s * (5.40397917702171048937f-01 + s * (7.18286544141962662868f-02 +
            s * (1.26171219808761642112f-01 + s * (1.36370839120290507362f-02 + s * 1.19844998467991074170f-02)))))
        return x >= 0f0 ? 1f0 - 8.45062911510467529297f-01 - p / q : 1f0 + (8.45062911510467529297f-01 + p / q)
    elseif ax < 28f0
        s = 1f0 / (ax * ax)
        if ax < 2.857142857f0
            R = -9.86494403484714822705f-03 + s * (-6.93858572707181764372f-01 + s * (-1.05586262253232909814f+01 +
                s * (-6.23753324503260060396f+01 + s * (-1.62396669462573470355f+02 + s * (-1.84605092906711035994f+02 +
                s * (-8.12874355063065934246f+01 + s * -9.81432934416914548592f+00))))))
            S = 1f0 + s * (1.96512716674392571292f+01 + s * (1.37657754143519042600f+02 + s * (4.34565877475229228821f+02 +
                s * (6.45387271733267880336f+02 + s * (4.29008140027567833386f+02 + s * (1.08635005541779435134f+02 +
                s * (6.57024977031928170135f+00 + s * -6.04244152148580987438f-02)))))))
        else
            R = -9.86494292470009928597f-03 + s * (-7.99283237680523006574f-01 + s * (-1.77579549177547519889f+01 +
                s * (-1.60636384855821916062f+02 + s * (-6.37566443368389627722f+02 + s * (-1.02509074142813614411f+03 +
                s * -4.83519191608651397019f+02)))))
            S = 1f0 + s * (3.03380607434824582924f+01 + s * (3.25792512996573918826f+02 + s * (1.53672958608443695994f+03 +
                s * (3.19985821950859553908f+03 + s * (2.55305040643316442583f+03 + s * (4.74528541206955367215f+02 +
                s * -2.24409524465858183362f+01))))))
        end
        z = reinterpret(Float32, reinterpret(UInt32, ax) & 0xfffff000)
        r = exp(-z * z - 0.5625f0) * exp((z - ax) * (z + ax) + R / S)
        return x > 0f0 ? r / ax : 2f0 - r / ax
    else
        return x > 0f0 ? 0f0 : 2f0
    end
end

function erfc_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = erfc32(x[i])
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["n"])
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x, n))
end

function launch!(job::Job)
    launch(erfc_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
