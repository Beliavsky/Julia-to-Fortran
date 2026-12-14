# driver_kkt.jl: assemble Clarabel's KKT matrix for a small problem with a
# nonnegative cone and a second-order cone of dimension 6 (which Clarabel
# expands sparsely), in both upper and lower triangular form, and print the
# sparsity pattern and the index maps into it.

function show_kkt(P, A, cones, shape)
    K, map = _assemble_kkt_matrix(P, A, cones, shape)
    println("colptr ", K.colptr)
    println("rowval ", K.rowval)
    println("nnz ", length(K.nzval))
    println("map.P ", map.P)
    println("map.A ", map.A)
    println("map.Hsblocks ", map.Hsblocks)
    println("map.diagP ", map.diagP)
    println("map.diag_full ", map.diag_full)
end

# P (upper triangle) and A for 3 variables and 8 constraints
P = sparse([1, 1, 2, 3], [1, 2, 2, 3], [4.0, 1.0, 3.0, 2.0], 3, 3)
A = sparse([1, 2, 3, 4, 5, 6, 7, 8, 3, 5],
           [1, 2, 1, 2, 3, 1, 2, 3, 3, 1],
           [1.0, 1.0, -1.0, 2.0, 1.0, 0.5, -0.5, 1.0, 2.0, 1.5], 8, 3)
cones = make_composite(AbstractCone{Float64}[NonnegativeCone{Float64}(2),
                                             SecondOrderCone{Float64}(6)])
println("numel ", cones.numel, " degree ", cones.degree)
show_kkt(P, A, cones, :triu)
show_kkt(P, A, cones, :tril)
