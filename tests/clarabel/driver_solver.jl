# driver_solver.jl: solve small problems with Clarabel's interior point
# method and print the results: a QP and an LP with a zero cone (an
# equality), a nonnegative cone and a second-order cone.
using SparseArrays, LinearAlgebra

function show_solution(sol)
    println("status ", Int(sol.status))
    println("iterations ", Int(sol.iterations))
    println("objective ", sol.obj_val, " ", sol.obj_val_dual)
    println("x ", sol.x)
    println("z ", sol.z)
    println("s ", sol.s)
    println("residuals ", sol.r_prim, " ", sol.r_dual)
end

# x1 + x2 + x3 = 1, x >= -1, norm(x) <= 2
A = sparse([1, 1, 1, 2, 3, 4, 6, 7, 8],
           [1, 2, 3, 1, 2, 3, 1, 2, 3],
           [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], 8, 3)
b = [1.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0]
cones = SupportedCone[ZeroConeT(1), NonnegativeConeT(3), SecondOrderConeT(4)]
q = [-1.0, 2.0, -3.0]
settings = Settings(verbose = false, presolve_enable = false)

# a QP: P (upper triangle) = [2 0.5 0; 0.5 1 0; 0 0 0.5]
P = sparse([1, 1, 2, 3], [1, 2, 2, 3], [2.0, 0.5, 1.0, 0.5], 3, 3)
solver = Solver(P, q, A, b, cones, settings)
sol = solve!(solver)
show_solution(sol)

# an LP
P0 = spzeros(3, 3)
solver = Solver(P0, q, A, b, cones, settings)
sol = solve!(solver)
show_solution(sol)
