# header3d.jl: for the exponential and power cone test, where the generalized
# power cone is only named in a Union
struct GenPowerCone{T} <: AbstractCone{T}
    dim::DefaultInt
end
