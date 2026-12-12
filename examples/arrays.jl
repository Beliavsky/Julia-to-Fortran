# arrays.jl: views and aliases, growing arrays, sorting, dense and sparse
# linear algebra
using LinearAlgebra, SparseArrays

# a view shares memory with its parent: changes through it reach x
function views_demo!(x)
    head = view(x, 1:3)
    head .*= 2
    tail = @view x[4:end]
    tail .+= 100
    return sum(head) + sum(tail)
end

# plain assignment of an array also shares memory in Julia
function alias_demo!(work)
    buf = work
    buf[1] = -1.0
    return work[1]
end

# linear indexing into a matrix
function lin_index(A)
    s = 0.0
    for k in 1:length(A)
        s += k * A[k]
    end
    return s
end

function grow()
    v = Float64[]
    for i in 1:5
        push!(v, i^2)
    end
    last_value = pop!(v)
    insert!(v, 2, -1.0)
    deleteat!(v, 1)
    return v, last_value
end

# ranges stored as values, as in Clarabel's composite cone
struct Blocks
    rngs::Vector{UnitRange{Int}}
end

function block_sums!(b::Blocks, z)
    s = zeros(length(b.rngs))
    for (k, r) in enumerate(b.rngs)
        s[k] = sum(view(z, r))
        for i in r
            z[i] *= 2
        end
    end
    return s
end

function untyped_growth(n)
    v = []
    for i in 1:n
        push!(v, 2i)
    end
    return sum(v)
end

A = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
b = [1.0, 2.0, 3.0]
x = [1.0, 2.0, 3.0, 4.0, 5.0]
println(views_demo!(x), " ", x)
w = [5.0, 6.0]
println(alias_demo!(w), " ", w)
println(lin_index(A))
v, lv = grow()
println(v, " ", lv)
println(untyped_growth(4))
M = [i + 10j for i in 1:2, j in 1:3]
println(vec(M))
println(A \ b)
println(inv(A) * b)
println(det(A), " ", tr(A))
println(diag(A))
L = cholesky(A).L
println(vec(L))
E = Matrix(1.0I, 2, 2)
println(vec(E), " ", vec(Diagonal([2.0, 3.0])))
println(sort([3.0, 1.0, 2.0]), " ", sortperm([3.0, 1.0, 2.0]))
iv = [5, 3, 8, 1]
sort!(iv)
println(iv)
S = sparse([1, 2, 3, 1], [1, 2, 3, 3], [4.0, 3.0, 2.0, 1.0], 3, 3)
println(S * b, " ", S' * b)
println(S[1, 3], " ", S[2, 1], " ", nnz(S))
println(vec(Matrix(triu(S))), " ", vec(Matrix(tril(S))))
println(findall(x .> 100.0), " ", findfirst(x .> 100.0))
println(cumprod([1.0, 2.0, 3.0]))
println(vec(hcat([1.0, 2.0], [3.0, 4.0])))
println(vec(kron([1.0 2.0], [1.0, 1.0])))
# concatenation of matrices, solves with several right-hand sides, triu/tril
B2 = [1.0 2.0; 3.0 4.0]
C2 = [5.0 6.0; 7.0 8.0]
println(vec([B2 C2]), " ", vec([B2; C2]), " ", vec([B2 C2; C2 B2]))
println(vec(hcat(B2, [9.0, 10.0])), " ", vec(vcat(B2, C2, B2)))
println(vec(A \ [1.0 0.0; 2.0 1.0; 3.0 0.5]))
println(vec(triu(A)), " ", vec(tril(A, -1)), " ", vec(triu(A, 1)))
T2 = copy(A)
tril!(T2)
println(vec(T2))
# least squares: A \ b for a non-square A
function line_fit(t, y)
    X = hcat(ones(length(t)), t)
    return X \ y
end
tt = [0.0, 1.0, 2.0, 3.0, 4.0]
yy = [1.1, 2.9, 5.2, 7.1, 8.8]
println(line_fit(tt, yy))
W = [1.0 2.0 3.0; 4.0 5.0 6.5]       # fewer rows than columns: minimum-norm solution
println(W \ [1.0, 2.0])
println(vec([1.0 0.0; 1.0 1.0; 1.0 2.0] \ [1.0 2.0; 2.0 2.5; 2.9 3.1]))
blk = Blocks([1:2, 3:5])
zz = [1.0, 2.0, 3.0, 4.0, 5.0]
println(block_sums!(blk, zz), " ", zz, " ", length(blk.rngs[2]), " ", last(blk.rngs[1]))
