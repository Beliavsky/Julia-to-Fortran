# funargs.jl: functions passed as arguments (as numerical libraries take
# them), f.(x) on a vector, evalpoly, |>, oneunit, isinteger

function bisect(f, a, b; tol = 1e-12)
    fa = f(a)
    while b - a > tol
        m = (a + b) / 2
        fm = f(m)
        if sign(fm) == sign(fa)
            a, fa = m, fm
        else
            b = m
        end
    end
    return (a + b) / 2
end

function trapz(f, a, b, n::Int)
    xs = collect(range(a, b; length = n + 1))
    ys = f.(xs)
    h = (b - a) / n
    return h * (sum(ys) - (ys[1] + ys[end]) / 2)
end

p(x) = @evalpoly(x, 1.0, -2.0, 0.5)
g(x) = exp(-x) * x

println(bisect(x -> x^2 - 2, 0.0, 2.0))
println(bisect(cos, 0.0, 3.0))
println(trapz(sin, 0.0, pi, 1000))
println(trapz(g, 0.0, 1.0, 200))
println(p(3.0), " ", evalpoly(2.0, (1.0, 1.0, 1.0)), " ", 3.0 |> sqrt)
println(oneunit(2.5), " ", isinteger(4.0), " ", isinteger(4.5))
