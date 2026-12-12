# stats.jl: part of the multifile example
mean(x::Vector{Float64}) = sum(x) / length(x)

function stdev(x::Vector{Float64})
    c = center(x)  # defined in vectors.jl
    return sqrt(sum(c .^ 2) / length(x))
end

zscores(x::Vector{Float64}) = center(x) ./ stdev(x)
