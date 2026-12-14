# driver_qdldl.jl: factor and solve a quasi-definite KKT-like matrix with the
# QDLDL package (as Clarabel does), with an explicit ordering, and print the
# results.
using SparseArrays, LinearAlgebra
using .QDLDL

# K = [P A'; A -I] with P = [4 1 0; 1 3 0.5; 0 0.5 2], A = [1 1 0; 0 1 1]
# (upper triangle, built from (row, column, value) triplets)
rows = [1, 1, 2, 2, 3, 1, 2, 4, 2, 3, 5]
cols = [1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5]
vals = [4.0, 1.0, 3.0, 0.5, 2.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0]
K = sparse(rows, cols, vals, 5, 5)
perm = [5, 3, 1, 4, 2]
b = [1.0, -2.0, 3.0, 0.5, -1.0]

F = qdldl(K; perm = perm)
x = solve(F, b)
println("x ", x)
println("positive inertia ", positive_inertia(F))

# change the (1,1) entry, the first stored value of K, and factor again
update_values!(F, [1], [5.0])
refactor!(F)
x2 = solve(F, b)
println("x2 ", x2)

# solve in place
x3 = copy(b)
solve!(F, x3)
println("x3 ", x3)

# a factorization with dynamic regularization: the signs of the pivots
signs = [1, 1, 1, -1, -1]
F2 = qdldl(K; perm = perm, Dsigns = signs, regularize_eps = 1e-12, regularize_delta = 1e-7)
println("x4 ", solve(F2, b), " regularized ", regularized_entries(F2))
