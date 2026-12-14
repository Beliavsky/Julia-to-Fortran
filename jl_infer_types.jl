# jl_infer_types.jl -- run a Julia script and report the concrete types Julia
# inferred for the methods it called.
#
# Usage: julia --startup-file=no jl_infer_types.jl script.jl [out.json]
#
# Methods of installed packages the script loads are reported too if the
# package names are in the environment variable J2F_MODULES (comma-separated).
#
# The script is executed (include'd into a fresh module), so only use this on
# code you trust. Afterwards every method defined by the script, or by modules
# it defines, is examined: each specialization that was compiled (because it
# was called) gives the concrete argument types, and code_typed gives the
# types of its local variables and its return type.
#
# Output: JSON list of
#   {"name": f, "file": path, "line": n,
#    "args": [[name, type], ...], "locals": [[name, type], ...], "ret": type}
# where a type is
#   {"k": "real"|"integer"|"logical"|"complex"|"string"|"nothing"|"function"|
#         "struct"|"abstract"|"array"|"other", "name": ..., "rank": ..., "elem": type}

function json_str(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c < ' '
            print(io, "\\u", string(UInt16(c), base=16, pad=4))
        else
            print(io, c)
        end
    end
    print(io, '"')
end

function describe(io::IO, @nospecialize(T))
    if T isa Core.Const
        T = typeof(T.val)
    end
    if T === Union{}
        # the empty type is a subtype of every type: it says nothing
        print(io, "{\"k\":\"other\",\"name\":\"Union{}\"}")
        return
    end
    if T isa Union || !(T isa Type)
        # Union{Nothing, X} -> X when there is one other type
        if T isa Union
            parts = Base.uniontypes(T)
            others = [t for t in parts if t !== Nothing && t !== Missing]
            if length(others) == 1
                return describe(io, others[1])
            end
        end
        print(io, "{\"k\":\"other\",\"name\":")
        json_str(io, string(T))
        print(io, "}")
        return
    end
    k, name = "other", string(T)
    if T <: Bool
        k = "logical"
    elseif T <: AbstractFloat
        k = "real"
    elseif T <: Integer
        k = "integer"
    elseif T <: Complex
        k = "complex"
    elseif T <: AbstractString || T <: Symbol || T <: AbstractChar
        k = "string"
    elseif T === Nothing
        k = "nothing"
    elseif T <: Function
        k = "function"
        name = string(nameof(T))
    elseif T <: AbstractArray && nameof(T) === :Diagonal
        # a Diagonal matrix (stored by the translation as its diagonal vector)
        k = "diagonal"
        name = "Diagonal"
    elseif T <: AbstractArray && nameof(T) in (:Symmetric, :Hermitian) &&
           nameof(T.parameters[end]) === :SparseMatrixCSC
        # Symmetric of a sparse matrix (j2f_sym_csc)
        k = "struct"
        name = "SymmetricSparse"
    elseif T <: AbstractArray && nameof(T) in (:SparseMatrixCSC, :SparseVector)
        # a sparse matrix is a struct (sparse_csc), not a dense array
        k = "struct"
        name = string(nameof(T))
    elseif T <: AbstractArray
        print(io, "{\"k\":\"array\",\"rank\":", ndims(T), ",\"elem\":")
        describe(io, eltype(T))
        print(io, ",\"name\":")
        json_str(io, string(nameof(T)))
        print(io, "}")
        return
    elseif isstructtype(T) || isabstracttype(T)
        k = isabstracttype(T) ? "abstract" : "struct"
        name = string(nameof(T))
        # Julia's own types (Core.Box holds a variable captured and assigned
        # by a closure) are qualified so they never match a package's types
        if parentmodule(T) in (Core, Base) && !(name in ("Any", "Real", "Integer",
                                                         "AbstractFloat", "Signed", "Unsigned"))
            name = string(parentmodule(T)) * "." * name
        end
    end
    print(io, "{\"k\":")
    json_str(io, k)
    print(io, ",\"name\":")
    json_str(io, name)
    print(io, "}")
end

function describe_safe(io::IO, @nospecialize(T))
    # a type that describe() cannot handle is reported as "other", never as
    # half-written JSON
    buf = IOBuffer()
    try
        describe(buf, T)
    catch
        buf = IOBuffer()
        print(buf, "{\"k\":\"other\",\"name\":\"?\"}")
    end
    write(io, take!(buf))
end

function user_modules(root::Module)
    mods = Module[root]
    for nm in names(root; all=true)
        isdefined(root, nm) || continue
        v = getfield(root, nm)
        if v isa Module && v !== root && parentmodule(v) === root
            append!(mods, user_modules(v))
        end
    end
    return mods
end

function main(args)
    isempty(args) && error("usage: julia jl_infer_types.jl script.jl [out.json]")
    script = abspath(args[1])
    sandbox = Module(:J2FInfer)
    Core.eval(sandbox, :(include(x) = Base.include($sandbox, x)))
    redirect_stdout(devnull) do
        Base.include(sandbox, script)
    end
    io = IOBuffer()
    # the methods the script defined exist only in a newer world than this
    # running function: look at them through invokelatest
    Base.invokelatest(report, io, sandbox)
    s = String(take!(io))
    if length(args) >= 2
        write(args[2], s)
    else
        print(stdout, s)
    end
end

function report(io::IO, sandbox::Module)
    print(io, "[")
    first = true
    # modules defined by the script, plus loaded packages named in J2F_MODULES
    # (e.g. J2F_MODULES=Clarabel when the script does `using Clarabel`)
    mods = user_modules(sandbox)
    wanted = filter(!isempty, strip.(split(get(ENV, "J2F_MODULES", ""), ",")))
    for m in Base.loaded_modules_array()
        if string(nameof(m)) in wanted
            append!(mods, user_modules(m))
        end
    end
    seen = Set{Any}()
    for mod in mods
        for nm in names(mod; all=true)
            isdefined(mod, nm) || continue
            f = getfield(mod, nm)
            (f isa Function || f isa Type) || continue
            for m in methods(f)
                m.module === mod || continue
                m in seen && continue
                push!(seen, m)
                argnames = Base.method_argnames(m)
                for mi in Base.specializations(m)
                    mi isa Core.MethodInstance || continue
                    st = mi.specTypes
                    st isa DataType || continue
                    ps = st.parameters
                    first || print(io, ",")
                    first = false
                    print(io, "{\"name\":")
                    json_str(io, string(m.name))
                    print(io, ",\"file\":")
                    json_str(io, string(m.file))
                    print(io, ",\"line\":", m.line, ",\"args\":[")
                    for k in 2:min(length(ps), length(argnames))
                        k > 2 && print(io, ",")
                        print(io, "[")
                        json_str(io, string(argnames[k]))
                        print(io, ",")
                        describe_safe(io, ps[k])
                        print(io, "]")
                    end
                    print(io, "],\"locals\":[")
                    try
                        ci, rt = Base.code_typed_by_type(st; optimize=false)[1]
                        firstl = true
                        for (sn, stype) in zip(ci.slotnames, ci.slottypes)
                            s = string(sn)
                            (startswith(s, "#") || s == "") && continue
                            firstl || print(io, ",")
                            firstl = false
                            print(io, "[")
                            json_str(io, s)
                            print(io, ",")
                            describe_safe(io, stype)
                            print(io, "]")
                        end
                        print(io, "],\"ret\":")
                        describe_safe(io, rt)
                    catch
                        print(io, "],\"ret\":null")
                    end
                    print(io, "}")
                end
            end
        end
    end
    print(io, "]\n")
end

main(ARGS)
