# infer_lib.jl: functions with no type annotations and no calls in this file.
# Without --infer the translator must guess their types; with
#   python julia_to_fortran.py examples/infer/infer_lib.jl --infer examples/infer/infer_driver.jl
# it uses the types Julia inferred when the driver called them.

function weighted_count(w, flags)
    s = zero(eltype(w))
    n = 0
    for i in eachindex(w)
        if flags[i]
            s += w[i]
            n += 1
        end
    end
    return s, n
end

function cumulative!(out, v)
    acc = 0
    for i in eachindex(v)
        acc += v[i]
        out[i] = acc
    end
    return out
end
