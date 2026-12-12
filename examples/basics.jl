# basics.jl: a tour of the Julia subset handled by julia_to_fortran.py

const TOL = 1.0e-10

struct Point
    x::Float64
    y::Float64
end

"Euclidean length of a point."
function radius(p::Point)
    return sqrt(p.x^2 + p.y^2)
end

# mean and standard deviation: a function returning two values
function stats(x::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(x)
    m = sum(x) / n
    v = zero(T)
    for xi in x
        v += (xi - m)^2
    end
    v /= (n - 1)
    return m, sqrt(v)
end

# mutating function: y = a*x + y
function axpy!(a, x::Vector{Float64}, y::Vector{Float64})
    @inbounds for i in eachindex(x)
        y[i] += a * x[i]
    end
    return y
end

scale(x::Vector{Float64}; factor=2.0) = factor .* x

function count_pos(x::Vector{Float64})
    k = 0
    for i in 1:length(x)
        if x[i] > 0.0
            k += 1
        elseif x[i] == 0.0
            continue
        end
    end
    return k
end

function cumsum_loop(x)
    y = similar(x)
    s = 0.0
    for i in eachindex(x)
        s += x[i]
        y[i] = s
    end
    return y
end

function matvec(A::Matrix{Float64}, x::Vector{Float64})
    m, n = size(A)
    y = zeros(m)
    for j in 1:n, i in 1:m
        y[i] += A[i, j] * x[j]
    end
    return y
end

clamp01(t) = t < 0 ? 0.0 : (t > 1 ? 1.0 : t)

function first_index_above(x, thresh)
    for i in eachindex(x)
        x[i] > thresh && return i
    end
    return 0
end

function bisect(a::Float64, b::Float64; tol=1e-12, maxiter::Int=200)
    # root of x^3 - 2 on [a, b]
    fa = a^3 - 2
    for iter in 1:maxiter
        c = (a + b) / 2
        fc = c^3 - 2
        if abs(fc) < tol || (b - a) / 2 < tol
            return c
        end
        if sign(fc) == sign(fa)
            a, fa = c, fc
        else
            b = c
        end
    end
    return (a + b) / 2
end

x = [3.0, -1.0, 4.0, 1.0, -5.0, 9.0]
m, s = stats(x)
println("mean = ", m, " sd = ", s)
y = zeros(6)
axpy!(2.0, x, y)
println(y)
println(scale(x; factor=0.5))
println(count_pos(x))
println(cumsum_loop(x))
A = [1.0 2.0; 3.0 4.0; 5.0 6.0]
println(matvec(A, [1.0, -1.0]))
println(A * [1.0, -1.0])
p = Point(3.0, 4.0)
println(radius(p))
println(clamp01(1.7), " ", clamp01(-0.2), " ", clamp01(0.25))
sq = [i^2 for i in 1:5]
println(sq)
println(sum(abs2, x), " ", maximum(abs, x), " ", x' * x)
println(maximum(x), " ", minimum(x), " ", 7 ÷ 2, " ", 7 / 2, " ", mod(-7, 3), " ", rem(-7, 3))
println(first_index_above(x, 3.5))
println(bisect(0.0, 2.0), " ", 2^(1/3))
z = x[2:end-1] .* 2 .+ 1
println(z, " ", length(z), " ", TOL)
