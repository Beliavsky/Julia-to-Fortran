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

# the cone operations tested here do not read the settings
struct Settings{T}
end

# only named in a Union in coneops_symmetric_common.jl
struct PSDTriangleCone{T} <: AbstractCone{T}
    n::DefaultInt
end
