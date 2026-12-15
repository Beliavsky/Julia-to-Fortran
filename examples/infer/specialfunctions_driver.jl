# specialfunctions_driver.jl: special functions for --infer
using SpecialFunctions
for x in (0.3, 1.5, 4.25)
    println(gamma(x), " ", loggamma(x), " ", digamma(x), " ", trigamma(x))
    println(erf(x), " ", erfc(x), " ", erfcx(x), " ", erfinv(x / 5), " ", erfcinv(x / 5))
    println(beta(x, 2.0), " ", logbeta(x, 2.0), " ", expint(x), " ", zeta(x + 1.0))
    println(besselj0(x), " ", besselj1(x), " ", bessely0(x), " ", gamma_inc(2.0, x)[1])
end
println(ellipk(0.5), " ", ellipe(0.5), " ", polygamma(2, 3.0), " ", sinint(2.0), " ", cosint(2.0))
