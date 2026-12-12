# control.jl: try/catch/finally, @goto/@label, early returns from loops

function safe_div(a, b)
    result = 0.0
    try
        if b == 0.0
            error("division by zero")
        end
        result = a / b
    catch e
        result = -1.0
    finally
        result += 0.5
    end
    return result
end

function has_pair(x, target)
    for i in eachindex(x)
        for j in i+1:length(x)
            if x[i] + x[j] == target
                @goto found
            end
        end
    end
    return 0
    @label found
    return 1
end

# returns from inside a loop and changes its argument
function first_neg!(x)
    for i in eachindex(x)
        if x[i] < 0
            x[i] = 0.0
            return i
        end
    end
    return 0
end

function collatz(n)
    steps = 0
    while n != 1
        n = iseven(n) ? n ÷ 2 : 3n + 1
        steps += 1
    end
    return steps
end

println(safe_div(6.0, 3.0))
println(has_pair([1.0, 4.0, 6.0], 10.0), " ", has_pair([1.0, 4.0, 6.0], 3.0))
v = [1.0, -2.0, 3.0, -4.0]
println(first_neg!(v), " ", v)
println(collatz(27))
