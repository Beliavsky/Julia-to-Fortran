# shapes.jl: abstract types, subtypes, dispatch on the first argument,
# vectors of an abstract type, and isa tests

abstract type Shape end

struct Circle <: Shape
    r::Float64
end

struct Rect <: Shape
    w::Float64
    h::Float64
end

mutable struct Square <: Shape
    side::Float64
    nscaled::Int
end

area(c::Circle) = pi * c.r^2
area(r::Rect) = r.w * r.h
area(s::Square) = s.side^2

perimeter(c::Circle) = 2 * pi * c.r
perimeter(r::Rect) = 2 * (r.w + r.h)
# no perimeter method for Square: it uses the method for Shape
perimeter(s::Shape) = -1.0

# a method on the abstract type that dispatches inside
describe(s::Shape) = area(s) / perimeter(s)

function scale!(s::Square, f)
    s.side *= f
    s.nscaled += 1
    return nothing
end
scale!(s::Shape, f) = nothing    # other shapes are not scaled

function total_area(shapes::Vector{Shape})
    t = 0.0
    for s in shapes
        t += area(s)
    end
    return t
end

function scale_all!(shapes::Vector{Shape}, f)
    for s in shapes
        scale!(s, f)
    end
end

function count_kind(shapes::Vector{Shape})
    nc = 0
    nr = 0
    for s in shapes
        if s isa Circle
            nc += 1
        elseif s isa Rect
            nr += 1
        end
    end
    return nc, nr
end

shapes = Shape[Circle(1.0), Rect(2.0, 3.0), Square(2.0, 0)]
push!(shapes, Circle(0.5))
println(total_area(shapes))
for s in shapes
    println(area(s), " ", perimeter(s))
end
scale_all!(shapes, 3.0)
println(total_area(shapes))
println(describe(shapes[2]))
nc, nr = count_kind(shapes)
println(nc, " ", nr)
c = Circle(2.0)
println(area(c), " ", describe(c))
