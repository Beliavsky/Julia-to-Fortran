# driver_kktsolve.jl: Clarabel's operations on a composite cone (a
# nonnegative cone and a second-order cone of dimension 6) and its direct LDL
# KKT solver with QDLDL: scale the cones at a point (s, z), assemble and
# factor the KKT matrix, solve, and print the results.
using SparseArrays, LinearAlgebra

# P (upper triangle) and A for 3 variables and 8 constraints
P = sparse([1, 1, 2, 3], [1, 2, 2, 3], [4.0, 1.0, 3.0, 2.0], 3, 3)
A = sparse([1, 2, 3, 4, 5, 6, 7, 8, 3, 5],
           [1, 2, 1, 2, 3, 1, 2, 3, 3, 1],
           [1.0, 1.0, -1.0, 2.0, 1.0, 0.5, -0.5, 1.0, 2.0, 1.5], 8, 3)
cones = make_composite(AbstractCone{Float64}[NonnegativeCone{Float64}(2),
                                             SecondOrderCone{Float64}(6)])
settings = Settings{Float64}()
(m, n) = (8, 3)

# a point in the interior of the cones
s = [1.0, 2.0, 3.0, 0.5, -0.4, 0.3, 0.2, -0.1]
z = [0.5, 1.5, 2.0, -0.3, 0.2, 0.6, -0.4, 0.1]
mu = dot(s, z) / degree(cones)
println("mu ", mu)
(alpha, beta) = margins(cones, z, PrimalCone)
println("margins ", alpha, " ", beta)

ok = update_scaling!(cones, s, z, mu, PrimalDual)
println("scaling ok ", ok)
Hs = zeros(cones.rng_blocks[end].stop)
get_Hs!(cones, Hs)
println("Hs ", Hs)

# a step and the step length and barrier along it
ds = [-0.5, 0.1, -1.0, 0.2, 0.3, -0.2, 0.1, 0.0]
dz = [0.2, -1.0, -0.5, 0.1, -0.1, 0.2, 0.3, -0.2]
(az, as) = step_length(cones, dz, ds, z, s, settings, 1.0)
println("step length ", az, " ", as)
println("barrier ", compute_barrier(cones, z, s, dz, ds, 0.5 * az))

# the KKT solver
kkt = DirectLDLKKTSolver{Float64}(P, A, cones, m, n, settings)
println("Dsigns ", kkt.Dsigns)
ok = kktsolver_update!(kkt, cones)
println("factor ok ", ok)
println("regularizer ", kkt.diagonal_regularizer)
println("KKT values ", kkt.KKT.nzval)

rhsx = [1.0, -2.0, 0.5]
rhsz = [0.3, -0.1, 1.0, 0.2, -0.5, 0.4, 0.0, 0.7]
kktsolver_setrhs!(kkt, rhsx, rhsz)
x = zeros(n)
zsol = zeros(m)
ok = kktsolver_solve!(kkt, x, zsol)
println("solve ok ", ok)
println("x ", x)
println("z ", zsol)

# change P and solve again
Pnew = copy(P)
Pnew.nzval .*= 2.0
kktsolver_update_P!(kkt, Pnew)
ok = kktsolver_update!(kkt, cones)
ok = kktsolver_solve!(kkt, x, zsol)
println("x2 ", x)
println("z2 ", zsol)
