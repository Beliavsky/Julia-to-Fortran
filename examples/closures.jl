# closures.jl: anonymous functions, functions as arguments, local functions

function stats_pos(x::Vector{Float64}, thresh::Float64)
    npos = count(v -> v > thresh, x)
    s2 = sum(v -> v^2, x)
    big = filter(v -> v > thresh, x)
    idx = findall(v -> v < 0, x)
    first_neg = findfirst(v -> v < 0, x)
    m = maximum(v -> abs(v - thresh), x)
    return npos, s2, sum(big), sum(idx), first_neg, m
end

# a local function that captures a variable (a closure)
function shifted_norm(x::Vector{Float64}, c::Float64)
    shift(v) = v - c
    sq = y -> y * y
    t = 0.0
    for v in x
        t += sq(shift(v))
    end
    return sqrt(t)
end

# a function passed as an argument
function newton(f, df, x0::Float64; tol=1e-12, maxiter=50)
    x = x0
    for k in 1:maxiter
        dx = f(x) / df(x)
        x -= dx
        abs(dx) < tol && break
    end
    return x
end

cubic(x) = x^3 - 2x - 5
dcubic(x) = 3x^2 - 2

function apply_twice(g, x::Float64)
    return g(g(x))
end

halve(x) = x / 2

x = [1.5, -2.0, 3.0, 0.5, -0.25, 4.0]
npos, s2, sbig, sidx, fneg, m = stats_pos(x, 1.0)
println(npos, " ", s2, " ", sbig, " ", sidx, " ", fneg, " ", m)
println(shifted_norm(x, 0.5))
println(newton(cubic, dcubic, 2.0))
println(apply_twice(halve, 10.0))
println(apply_twice(t -> t^2 + 1, 2.0))
y = map(v -> 2v + 1, x)
println(y)
println(any(v -> v > 3.5, x), " ", all(v -> v > -3, x))
z = map(x, y) do a, b
    a * b
end
println(z)
