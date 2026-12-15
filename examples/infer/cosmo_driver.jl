# cosmo_driver.jl: solve small problems with COSMO so that
#   python julia_to_fortran.py <COSMO.jl/src/COSMO.jl> --infer examples/infer/cosmo_driver.jl
# can use the types Julia inferred for the solver's methods.
#
# It uses the installed COSMO (] add COSMO). That must be the same version as
# the source being translated, so that line numbers match.

using COSMO
using SparseArrays, LinearAlgebra

function solve_quiet(P, q, constraints; kwargs...)
    model = COSMO.Model()
    settings = COSMO.Settings(verbose = false, eps_abs = 1e-7, eps_rel = 1e-7; kwargs...)
    assemble!(model, P, q, constraints, settings = settings)
    res = COSMO.optimize!(model)
    println(res.status, " ", round(res.obj_val, digits = 5))
    return res
end

# COSMO's constraints are A*x + b in K.

# LP: minimize x + y subject to x + y >= 1, x >= 0, y >= 0
solve_quiet(spzeros(2, 2), [1.0, 1.0],
            [COSMO.Constraint([1.0 1.0], [-1.0], COSMO.Nonnegatives),
             COSMO.Constraint(Matrix(1.0I, 2, 2), zeros(2), COSMO.Nonnegatives)])

# QP with an equality and a box: minimize x'x/2 - x1 subject to x1 + x2 = 1, 0 <= x <= 0.8
solve_quiet(sparse(1.0I, 2, 2), [-1.0, 0.0],
            [COSMO.Constraint([1.0 1.0], [-1.0], COSMO.ZeroSet),
             COSMO.Constraint(Matrix(1.0I, 2, 2), zeros(2), COSMO.Box(zeros(2), fill(0.8, 2)))])

# SOCP: minimize t subject to ||(x1 - 1, x2 - 2)|| <= t
solve_quiet(spzeros(3, 3), [0.0, 0.0, 1.0],
            [COSMO.Constraint([0.0 0.0 1.0; 1.0 0.0 0.0; 0.0 1.0 0.0], [0.0, -1.0, -2.0],
                              COSMO.SecondOrderCone)])

# SDP: maximize the smallest eigenvalue t of a fixed matrix M (M - t*I psd),
# with the matrix variable in the scaled triangle form
M = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
tri(X) = [X[i, j] * (i == j ? 1.0 : sqrt(2.0)) for j in 1:3 for i in 1:j]
solve_quiet(spzeros(1, 1), [-1.0],
            [COSMO.Constraint(reshape(-tri(Matrix(1.0I, 3, 3)), 6, 1), tri(M), COSMO.PsdConeTriangle)])

# a larger sparse SDP, so that the chordal decomposition applies (COSMO
# 0.8.11's default compact transformation fails on it under Julia 1.13 with
# "row indices I[k] must satisfy 1 <= I[k] <= m", so the standard one)
n = 6
B = spdiagm(0 => fill(4.0, n), 1 => fill(1.0, n - 1), -1 => fill(1.0, n - 1))
solve_quiet(spzeros(1, 1), [-1.0],
            [COSMO.Constraint(reshape(-vec(Matrix(1.0I, n, n)), n * n, 1), vec(Matrix(B)), COSMO.PsdCone)];
            compact_transformation = false)

# exponential and power cones
#   maximize x subject to (x, 1, 2) in the exponential cone: x <= log(2)
solve_quiet(spzeros(1, 1), [-1.0],
            [COSMO.Constraint(reshape([1.0, 0.0, 0.0], 3, 1), [0.0, 1.0, 2.0], COSMO.ExponentialCone)])
#   maximize z subject to (1, 4, z) in the power cone with alpha = 0.5: |z| <= 2
solve_quiet(spzeros(1, 1), [-1.0],
            [COSMO.Constraint(reshape([0.0, 0.0, 1.0], 3, 1), [1.0, 4.0, 0.0], COSMO.PowerCone(0.5))])
