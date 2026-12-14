# header.jl: the definitions Clarabel's cone operation files expect from the
# rest of the package, kept to what the nonnegative and second-order cones
# need. make_cone_test.py adds the cone structs and math helpers copied from
# the Clarabel source, then include()s the cone operation files themselves.
using LinearAlgebra

const DefaultInt = Int
const DefaultFloat = Float64
const Option{T} = Union{Nothing,T}

abstract type AbstractCone{T <: AbstractFloat} end

@enum PrimalOrDualCone begin
    PrimalCone
    DualCone
end

@enum ScalingStrategy begin
    PrimalDual = 0
    Dual = 1
end

# the settings the cone operations read (defaults as in Clarabel)
Base.@kwdef struct Settings{T}
    linesearch_backtrack_step::T = 0.8
    min_terminate_step_length::T = 1e-4
    static_regularization_enable::Bool = true
    static_regularization_constant::T = 1e-8
    static_regularization_proportional::T = eps()^2
    dynamic_regularization_eps::T = 1e-13
    dynamic_regularization_delta::T = 2e-7
    iterative_refinement_enable::Bool = true
    iterative_refinement_reltol::T = 1e-13
    iterative_refinement_abstol::T = 1e-12
    iterative_refinement_max_iter::DefaultInt = 10
    iterative_refinement_stop_ratio::T = 5
end

# only named in a Union in the cone operation files
struct PSDTriangleCone{T} <: AbstractCone{T}
    n::DefaultInt
end

# Clarabel stores the 3x3 data of exponential and power cones in StaticArrays;
# plain arrays behave the same for the operations tested here. These are for
# Julia only: the translator handles SVector, SArray and the cones' matrix and
# vector type parameters itself.
# j2f: skip
CONE3D_M3T_TYPE(T) = Matrix{T}
# j2f: skip
CONE3D_V3T_TYPE(T) = Vector{T}
# j2f: skip
SVector(x::AbstractVector) = copy(x)
# j2f: skip
SVector(xs::Real...) = collect(xs)
# j2f: skip
SArray(x) = x
