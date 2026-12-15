# roots_driver.jl: root finding with Roots.jl for --infer
using Roots
f(x) = x^3 - 2x - 5
println(find_zero(f, (2.0, 3.0), Bisection()))
println(find_zero(f, (2.0, 3.0), Roots.A42()))
println(find_zero(f, 2.0))
println(find_zero(f, 2.0, Roots.Secant()))
println(find_zero((f, x -> 3x^2 - 2), 2.0, Roots.Newton()))
println(find_zero(cos, (0.0, 2.0), Roots.Brent()))
println(fzero(sin, 3.0))
println(find_zeros(x -> sin(x), 0.0, 10.0))
