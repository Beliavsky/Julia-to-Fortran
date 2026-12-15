# quadgk_driver.jl: integrals with QuadGK.jl for --infer
using QuadGK
println(quadgk(sin, 0.0, pi)[1])
println(quadgk(x -> exp(-x^2), -Inf, Inf)[1])
println(quadgk(x -> 1 / sqrt(x), 0.0, 1.0)[1])
println(quadgk(x -> x^2, 0.0, 1.0, 2.0; rtol = 1e-10)[1])
x, w = gauss(5)
println(sum(w .* x .^ 2))
xk, wk, wg = kronrod(7)
println(sum(wk))
I, E, segs = quadgk_count(x -> cos(10x), 0.0, 1.0)
println(I)
