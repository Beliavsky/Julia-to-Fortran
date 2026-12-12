# edges.jl: names that differ only in case, a ternary whose untaken branch
# would index out of bounds, and a long comment line that has to be wrapped to fit within Fortran's limit of 132 characters per line

function safe_get(x::Vector{Float64}, i::Int)
    # the branch not taken must not be evaluated (x[0] is out of bounds)
    return 2 * (i >= 1 ? x[i] : 0.0) + 1
end

function case_names(A::Matrix{Float64}, a::Float64)
    B = A .* a
    b = sum(B)
    return b
end

x = [1.5, 2.5]
println(safe_get(x, 2), " ", safe_get(x, 0))
println(case_names([1.0 2.0; 3.0 4.0], 2.0))
