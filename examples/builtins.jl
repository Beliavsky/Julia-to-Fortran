# builtins.jl: more Base, LinearAlgebra and SparseArrays functions
using LinearAlgebra, SparseArrays

struct Box
    n::Int
    w::Vector{Float64}
end
Box(n::Int, scale::Float64) = Box(n, fill(scale, n))

function copy_like(b::Box)
    # typeof(b)(...) constructs a value of the same type
    return typeof(b)(b.n + 1, 2.0)
end

function describe(b::Box)
    return "object of type " * string(typeof(b))
end

function sum_squares(x::Vector{Float64})
    total = 0.0
    foreach(v -> (total += v^2), x)
    return total
end

function keep_positive!(x::Vector{Float64})
    filter!(v -> v > 0, x)
    return x
end

function blend!(y::Vector{Float64}, A::Matrix{Float64}, x::Vector{Float64})
    mul!(y, A, x, 2.0, 0.5)     # y = 2*A*x + 0.5*y
    return y
end

x = [3.0, -1.0, 2.0, -4.0, 5.0]
println(sum_squares(x))
println(keep_positive!(copy(x)))
b = copy_like(Box(2, 1.0))
println(b.n, " ", sum(b.w), " ", length(describe(b)) > 0)
println(collect(2:5), " ", collect([1.5, 2.5]))
A = [4.0 1.0; 9.0 3.0]
println(vec(Symmetric(A)), " ", vec(Symmetric(A, :L)))
v = [1.0, 2.0, 2.0, 4.0, 7.0]
println(searchsortedfirst(v, 2.0), " ", searchsortedlast(v, 2.0), " ", searchsortedfirst(v, 9.0))
println(searchsortedfirst([1, 3, 5], 4))
println(blend!([1.0, 1.0], A, [1.0, -1.0]))
S = sparse([1.0 0.0; 0.0 2.0])
println(nnz(S), " ", S * [1.0, 1.0])
S.nzval[1] = 0.0
dropzeros!(S)
println(nnz(S), " ", LinearAlgebra.checksquare(A))
println(rpad("ab", 4) * "|", lpad("7", 3))
println(String("abc") == "abc")
