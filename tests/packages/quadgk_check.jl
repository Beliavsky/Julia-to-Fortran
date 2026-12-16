# quadgk_check.jl: integrals with QuadGK.jl, translated with --prune
include(PKG_ENTRY)
using .QuadGK

h(x) = exp(-x^2)
p(x) = x^3 - x + 1
println(quadgk(sin, 0.0, 3.0)[1])
println(quadgk(h, 0.0, 2.0)[1])
println(quadgk(p, -1.0, 2.0)[1])
x, w = gauss(5)
println(sum(w), " ", sum(w .* x .^ 2))
