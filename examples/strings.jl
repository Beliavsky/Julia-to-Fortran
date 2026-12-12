# strings.jl: string building, interpolation, @printf/@sprintf with an io
# argument, and symbols
using Printf

function describe(x::Float64, n::Int)
    s = "n=" * string(n)
    t = "x is $x and n+1 is $(n + 1)"
    return s * "; " * t
end

function report(io, a, b)
    @printf(io, "a = %d, b = %.3f\n", a, b)
    println(io, "done ", a + 1)
end

label(k) = k == 1 ? :first : :other

function header(width)
    return "=" ^ width
end

println(describe(1.5, 3))
report(stdout, 7, 2.5)
s = @sprintf("%5.2f|%d", 3.14159, 42)
println(s)
println(label(1) == :first, " ", label(2) == :first, " ", length("hello"), " ", length(header(4)))
