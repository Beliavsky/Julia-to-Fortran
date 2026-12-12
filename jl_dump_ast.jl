# jl_dump_ast.jl -- parse a Julia source file and print its syntax tree as JSON.
#
# Usage: julia --startup-file=no jl_dump_ast.jl file.jl [out.json]
#
# The tree is Julia's own surface Expr tree (from Meta.parseall), so the Python
# side never has to parse Julia. Comments are recovered with the JuliaSyntax
# tokenizer and emitted separately as [line, text] pairs.
#
# JSON encoding of nodes:
#   Expr          -> {"h": head, "a": [args...]}
#   Symbol        -> {"s": "name"}
#   LineNumberNode-> {"ln": line}
#   Int literal   -> {"i": "123"}
#   Float64       -> {"f": "1.0e-8"}
#   Float32       -> {"f32": "1.5"}
#   Bool          -> true / false
#   String        -> "text"
#   Char          -> {"c": "x"}
#   QuoteNode     -> {"q": node}
#   nothing       -> null
#   other         -> {"other": "repr", "type": "T"}
#
# Only the @. macro is expanded here (into dotted operators); other macros are
# kept as macrocall nodes for the translator to handle or flag.

const JS = Base.JuliaSyntax

function json_str(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif c < ' '
            print(io, "\\u", string(UInt16(c), base=16, pad=4))
        else
            print(io, c)
        end
    end
    print(io, '"')
end

function emit(io::IO, x)
    if x isa Expr
        print(io, "{\"h\":")
        json_str(io, string(x.head))
        print(io, ",\"a\":[")
        for (k, a) in enumerate(x.args)
            k > 1 && print(io, ',')
            emit(io, a)
        end
        print(io, "]}")
    elseif x isa Symbol
        print(io, "{\"s\":")
        json_str(io, string(x))
        print(io, '}')
    elseif x isa LineNumberNode
        print(io, "{\"ln\":", x.line, '}')
    elseif x isa Bool
        print(io, x ? "true" : "false")
    elseif x isa Integer
        print(io, "{\"i\":\"", x, "\"}")
    elseif x isa Float64
        print(io, "{\"f\":")
        json_str(io, repr(x))
        print(io, '}')
    elseif x isa Float32
        print(io, "{\"f32\":")
        json_str(io, string(Float64(x)))
        print(io, '}')
    elseif x isa AbstractString
        json_str(io, x)
    elseif x isa Char
        print(io, "{\"c\":")
        json_str(io, string(x))
        print(io, '}')
    elseif x isa QuoteNode
        print(io, "{\"q\":")
        emit(io, x.value)
        print(io, '}')
    elseif x === nothing
        print(io, "null")
    elseif x isa GlobalRef
        print(io, "{\"s\":")
        json_str(io, string(x.name))
        print(io, '}')
    else
        print(io, "{\"other\":")
        json_str(io, repr(x))
        print(io, ",\"type\":")
        json_str(io, string(typeof(x)))
        print(io, '}')
    end
end

# Expand @. (parsed as @__dot__) in place; leave every other macro alone.
function expand_dot_macros(x)
    if x isa Expr
        if x.head == :macrocall && x.args[1] in (Symbol("@__dot__"), Symbol("@."))
            return expand_dot_macros(macroexpand(Main, x; recursive=false))
        end
        return Expr(x.head, map(expand_dot_macros, x.args)...)
    end
    return x
end

function comments(src::AbstractString)
    out = Tuple{Int,String}[]
    bytes = codeunits(src)          # token ranges are byte ranges
    for t in JS.tokenize(src)
        if JS.kind(t) == JS.K"Comment"
            r = t.range
            line = count(==(UInt8('\n')), view(bytes, 1:first(r)-1)) + 1
            push!(out, (line, rstrip(String(bytes[r]), '\r')))
        end
    end
    return out
end

function main(args)
    isempty(args) && error("usage: julia jl_dump_ast.jl file.jl [out.json]")
    path = args[1]
    src = read(path, String)
    ex = expand_dot_macros(Meta.parseall(src; filename=path))
    io = IOBuffer()
    print(io, "{\"file\":")
    json_str(io, path)
    print(io, ",\"ast\":")
    emit(io, ex)
    print(io, ",\"comments\":[")
    for (k, (line, text)) in enumerate(comments(src))
        k > 1 && print(io, ',')
        print(io, '[', line, ',')
        json_str(io, text)
        print(io, ']')
    end
    print(io, "]}\n")
    s = String(take!(io))
    if length(args) >= 2
        write(args[2], s)
    else
        print(stdout, s)
    end
end

main(ARGS)
