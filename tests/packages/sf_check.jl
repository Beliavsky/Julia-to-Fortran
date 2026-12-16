# sf_check.jl: SpecialFunctions.jl functions implemented in Julia, translated
# with --prune (the package path is filled in by check_packages.py)
include(PKG_ENTRY)
using .SpecialFunctions

for x in (0.3, 1.5, 4.25)
    println(digamma(x), " ", trigamma(x), " ", erfinv(x / 5), " ", erfcinv(x / 5))
    println(besselj0(x), " ", besselj1(x), " ", bessely0(x), " ", bessely1(x))
    println(sinint(x), " ", cosint(x))
end
println(ellipk(0.5), " ", ellipe(0.5), " ", zeta(3.0), " ", eta(2.0))
