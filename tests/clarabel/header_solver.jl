# header_solver.jl: the module-level definitions of Clarabel.jl (from its
# Clarabel.jl file), and stubs for the parts of the package that this test
# leaves out: chordal decomposition (only for PSD cones), presolve (only for
# constraints with infinite bounds) and printing (the test sets verbose =
# false; it also sets presolve_enable = false). None of the stubs is reached when the test runs.
using SparseArrays, LinearAlgebra, Printf

const DefaultFloat = Float64
const DefaultInt   = Int64
const Option{T} = Union{Nothing,T}

# Clarabel's code calls some functions as Clarabel.f(...)
# j2f: skip
const Clarabel = @__MODULE__

# Clarabel keeps this in a let block with getter and setter functions
const _INFINITY_DEFAULT = 1e20
get_infinity() = _INFINITY_DEFAULT

# ---- stubs
struct ChordalInfo{T}
    dummy::DefaultInt
end
function ChordalInfo(A, b, cones, settings)
    error("chordal decomposition is not part of this test")
    return ChordalInfo{Float64}(0)
end
is_decomposed(chordal_info::ChordalInfo) = false
function decomp_augment!(chordal_info::ChordalInfo, P, q, A, b, settings)
    error("chordal decomposition is not part of this test")
    return (P, q, A, b, SupportedCone[])
end
function decomp_reverse!(chordal_info::ChordalInfo, variables, cones, settings)
    error("chordal decomposition is not part of this test")
    return variables
end

function presolve(presolver, A, b, cones)
    error("presolve is not part of this test")
    return (A, b, cones)
end
function reverse_presolve!(presolver, solution, variables)
    error("presolve is not part of this test")
end

print_banner(verbose) = nothing
info_print_configuration(info, settings, data, cones) = nothing
info_print_status_header(info, settings) = nothing
info_print_status(info, settings) = nothing
info_print_footer(info, settings) = nothing

# the LAPACK eigen and SVD engines of utils/dense_algebra.jl are only for PSD
# cones, which this test does not use
mutable struct SVDEngine{T <: AbstractFloat}
    n::DefaultInt
end
SVDEngine{T}(dims::Tuple{DefaultInt,DefaultInt}) where {T} = SVDEngine{T}(dims[1])
mutable struct EigEngine{T <: AbstractFloat}
    n::DefaultInt
end
