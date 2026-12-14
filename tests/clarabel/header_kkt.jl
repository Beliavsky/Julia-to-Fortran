# header_kkt.jl: what the KKT assembly test needs beyond header.jl.
#
# Clarabel's CompositeCone builds its cones from the user's cone
# specifications through a Dict from types to types (ConeDict); the KKT
# assembly only uses the resulting fields, so this test builds a
# CompositeCone with the same fields directly. Its iteration methods are the
# same as Clarabel's.
using SparseArrays

# Clarabel's code calls some functions as Clarabel.f(...)
# j2f: skip
const Clarabel = @__MODULE__

# Clarabel's @conedispatch expands a call into an if-chain over the cone types
# for speed; plain dynamic dispatch gives the same results
# j2f: skip
macro conedispatch(ex)
    esc(ex)
end

struct CompositeCone{T} <: AbstractCone{T}
    cones::Vector{AbstractCone{T}}
    numel::DefaultInt
    degree::DefaultInt
    rng_cones::Vector{UnitRange{DefaultInt}}
    rng_blocks::Vector{UnitRange{DefaultInt}}
    _is_symmetric::Bool
end

# as in Clarabel's compositecone_type.jl
Base.getindex(S::CompositeCone{T}, i::DefaultInt) where {T} = S.cones[i]
Base.iterate(S::CompositeCone{T}) where{T} = iterate(S.cones)
Base.iterate(S::CompositeCone{T}, state) where{T} = iterate(S.cones, state)
Base.length(S::CompositeCone{T}) where{T} = length(S.cones)

function make_composite(cones::Vector{AbstractCone{Float64}})
    rng_cones = UnitRange{DefaultInt}[]
    rng_blocks = UnitRange{DefaultInt}[]
    start = 1
    bstart = 1
    deg = 0
    for cone in cones
        nv = numel(cone)
        push!(rng_cones, start:(start + nv - 1))
        start += nv
        nb = Hs_is_diagonal(cone) ? nv : triangular_number(nv)
        push!(rng_blocks, bstart:(bstart + nb - 1))
        bstart += nb
        deg += degree(cone)
    end
    return CompositeCone{Float64}(cones, start - 1, deg, rng_cones, rng_blocks, true)
end
