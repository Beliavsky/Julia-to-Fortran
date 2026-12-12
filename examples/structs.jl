# structs.jl: constructors, keyword structs, enums, type aliases and
# fields that may be nothing

const DefaultFloat = Float64
const DefaultInt = Int

@enum Color begin
    Red
    Green
    Blue
end

# inner constructor that checks its arguments
struct Interval{T}
    lo::T
    hi::T
    function Interval{T}(lo, hi) where {T}
        lo <= hi || throw(DomainError(lo, "lo > hi"))
        new(lo, hi)
    end
end
# outer constructor that only fills in the type parameter
Interval(lo, hi) = Interval{DefaultFloat}(lo, hi)

width(iv::Interval) = iv.hi - iv.lo

mutable struct Counter
    n::DefaultInt
    total::DefaultFloat
    Counter() = new(0, 0.0)
end

function add!(c::Counter, x)
    c.n += 1
    c.total += x
    return c
end

Base.@kwdef struct Settings
    maxiter::Int = 100
    tol::Float64 = 1e-8
    verbose::Bool = false
end

struct Workspace
    x::Vector{Float64}
    y::Vector{Float64}
    function Workspace(n::Int)
        x = zeros(n)
        y = ones(n)
        new(x, y)
    end
end

# outer constructor with a different number of arguments
Interval(width::Float64) = Interval(0.0, width)

mutable struct Node
    value::Float64
    data::Union{Nothing, Vector{Float64}}
end

function datasum(nd::Node)
    if nd.data === nothing
        return 0.0
    end
    return sum(nd.data)
end

function colorcode(c::Color)
    if c == Red
        return 10
    elseif c == Green
        return 20
    end
    return 30
end

iv = Interval(1.0, 3.5)
println(width(iv), " ", width(Interval(2.0)))
c = Counter()
add!(c, 2.5)
add!(c, 4.0)
println(c.n, " ", c.total)
s = Settings(tol=1e-6)
println(s.maxiter, " ", s.tol, " ", s.verbose)
s2 = Settings()
println(s2.maxiter, " ", s2.tol)
w = Workspace(3)
println(sum(w.x), " ", sum(w.y))
nd = Node(1.0, nothing)
println(datasum(nd))
nd.data = [1.0, 2.0, 3.0]
println(datasum(nd))
println(colorcode(Green), " ", Int(Blue))
