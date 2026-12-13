# clarabel_driver.jl: solve small problems with Clarabel so that
#   python julia_to_fortran.py <Clarabel.jl/src/Clarabel.jl> --infer examples/infer/clarabel_driver.jl
# can use the types Julia inferred for the solver's methods.
#
# It uses the installed Clarabel (] add Clarabel). That must be the same
# version as the source being translated, so that line numbers match.

using Clarabel
using SparseArrays, LinearAlgebra

function solve_quiet(P, q, A, b, cones)
    settings = Clarabel.Settings(verbose=false)
    solver = Clarabel.Solver(P, q, A, b, cones, settings)
    sol = Clarabel.solve!(solver)
    println(sol.status, " ", sol.obj_val)
    return sol
end

# LP: minimize x + y subject to x + y >= 1, x >= 0, y >= 0
solve_quiet(spzeros(2, 2), [1.0, 1.0],
            sparse([-1.0 -1.0; -1.0 0.0; 0.0 -1.0]), [-1.0, 0.0, 0.0],
            [Clarabel.NonnegativeConeT(3)])

# QP with an equality: minimize x'x/2 - x1 subject to x1 + x2 = 1
solve_quiet(sparse(1.0I, 2, 2), [-1.0, 0.0],
            sparse([1.0 1.0]), [1.0],
            [Clarabel.ZeroConeT(1)])

# SOCP: minimize t subject to ||(x1 - 1, x2 - 2)|| <= t
#   rows: (t, x1 - 1, x2 - 2) in the second-order cone, written as b - A z
solve_quiet(spzeros(3, 3), [0.0, 0.0, 1.0],
            sparse([0.0 0.0 -1.0; -1.0 0.0 0.0; 0.0 -1.0 0.0]), [0.0, -1.0, -2.0],
            [Clarabel.SecondOrderConeT(3)])

# exponential and power cones
#   maximize x subject to (x, 1, 2) in the exponential cone: x <= log(2)
solve_quiet(spzeros(1, 1), [-1.0],
            sparse(reshape([-1.0, 0.0, 0.0], 3, 1)), [0.0, 1.0, 2.0],
            [Clarabel.ExponentialConeT()])
#   maximize z subject to (1, 4, z) in the power cone with alpha = 0.5: |z| <= 2
solve_quiet(spzeros(1, 1), [-1.0],
            sparse(reshape([0.0, 0.0, -1.0], 3, 1)), [1.0, 4.0, 0.0],
            [Clarabel.PowerConeT(0.5)])

# PSD cone: minimize the trace of X subject to X >= [2 1; 1 2] (in svec form)
s2 = sqrt(2.0)
solve_quiet(spzeros(3, 3), [1.0, 0.0, 1.0],
            sparse(-1.0I, 3, 3), [-2.0, -s2, -2.0],
            [Clarabel.PSDTriangleConeT(2)])
