# precisions.jl: methods for several precisions or integer types (all
# real(dp) or integer(ik) in Fortran: the Float64 and Int methods are kept)

half(x::Float32) = x / 3.0f0          # wrong on purpose: must not be chosen
half(x::Float64) = x / 2
half(x::BigFloat) = x / 4

twice(n::Int32) = n * 3
twice(n::Integer) = 2n

scale(x::AbstractFloat, k::Int) = x * k
scale(x::Float16, k::Int) = x * k * 0

println(half(3.0), " ", twice(21), " ", scale(1.5, 4))
