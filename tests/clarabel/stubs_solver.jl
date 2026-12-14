# stubs_solver.jl: stubs that need Clarabel's types (see header_solver.jl);
# the test sets presolve_enable = false
function Presolver{T}(A, b, cones, settings) where {T}
    error("presolve is not part of this test")
    return Presolver{T}(SupportedCone[], nothing, 0, 0, 0.0)
end
is_reduced(presolver::Presolver) = false

# the linear solver's description (name, threads, nonzeros) is for printing
kktsolver_linear_solver_info(kktsolver::AbstractKKTSolver) = LinearSolverInfo()
