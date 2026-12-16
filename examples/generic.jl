# generic.jl: code written over element types, as generic numerical Julia is

function scaled_sum(x::AbstractVector)
    T = eltype(x)
    s = zero(T)
    for v in x
        s += v / T(2)
    end
    return s
end

function tol_for(x)
    T = float(typeof(x))
    return sqrt(eps(T)) * max(abs(x), one(T))
end

function mix(a, b)
    u, v = promote(a, b)
    S = promote_type(typeof(a), typeof(b))
    return u + v + zero(S) + (typemax(Int) > 0 ? 1 : 0)
end

function newton_sqrt(a::Real)
    x = float(a)
    T = typeof(x)
    for _ in 1:50
        xn = (x + a / x) / 2
        abs(xn - x) <= 4 * eps(T) * abs(xn) && return xn
        x = xn
    end
    return x
end

function clampsum(x::Vector{T}) where {T<:Real}
    S = promote_type(T, Float64)
    acc = zero(S)
    for v in x
        acc += clamp(S(v), zero(S), oneunit(S))
    end
    return acc
end

println(scaled_sum([1.0, 2.0, 3.0]))
println(tol_for(4.0), " ", tol_for(4))
println(mix(1, 2.5))
println(newton_sqrt(2), " ", newton_sqrt(10.0))
println(clampsum([0.5, 2.0, -1.0, 0.25]), " ", clampsum([1, 0, 3]))
