# setup.jl: create the Julia environment tests/env that tests/clarabel's
# qdldl_test runs in (it needs the AMD and QDLDL packages).
#   julia --startup-file=no tests/env/setup.jl
# Pkg.offline uses packages already in your depot (for example installed with
# Clarabel); without it Pkg may download them.
using Pkg
Pkg.offline(get(ENV, "J2F_OFFLINE", "1") == "1")
Pkg.activate(@__DIR__)
Pkg.add(["AMD", "QDLDL"])
