# roots_check.jl: root finding with Roots.jl, translated with --prune
include(PKG_ENTRY)
using .Roots

f(x) = x^3 - 2x - 5
g(x) = cos(x) - x
println(find_zero(f, (2.0, 3.0), Bisection()))
println(find_zero(g, (0.0, 1.0), Bisection()))
println(find_zero(f, (2.0, 3.0)))
println(find_zero(g, 0.5, Roots.Secant()))
