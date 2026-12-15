# krylov_driver.jl: small solves with Krylov.jl for --infer
using Krylov, LinearAlgebra, SparseArrays
A = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
b = [1.0, 2.0, 3.0]
S = sparse([1.0 2.0 0.0; 0.0 3.0 1.0; 1.0 0.0 4.0])
for (name, f, M) in [("cg", cg, A), ("minres", minres, A), ("cr", cr, A), ("symmlq", symmlq, A),
                     ("gmres", gmres, S), ("bicgstab", bicgstab, S), ("cgs", cgs, S),
                     ("diom", diom, S), ("dqgmres", dqgmres, S), ("fom", fom, S)]
    x, stats = f(M, b)
    println(name, " ", stats.solved, " ", round(norm(M * x - b), sigdigits = 2))
end
R = [1.0 2.0; 3.0 4.0; 5.0 7.0]
c = [1.0, 2.0, 2.0]
for (name, f) in [("lsqr", lsqr), ("lsmr", lsmr), ("cgls", cgls), ("craig", craig)]
    out = f(name == "craig" ? R' : R, name == "craig" ? [1.0, 2.0] : c)
    println(name, " ", out[end].solved)
end
