# vectors.jl: part of the multifile example
norm1(x::Vector{Float64}) = sum(abs, x)

function center(x::Vector{Float64})
    m = mean(x)    # defined in stats.jl: files may refer to each other
    return x .- m
end
