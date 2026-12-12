# julia-to-fortran

A partial Julia to Fortran translator written in Python. It is meant as an aid
for manual translation of numerical Julia packages (such as
[QDLDL.jl](https://github.com/osqp/QDLDL.jl) and
[Clarabel.jl](https://github.com/oxfordcontrol/Clarabel.jl)) to modern
Fortran: it translates the routine parts (loops, arithmetic, indexing,
broadcasting, structs, argument handling) and marks everything else with
`! TODO(j2f): ...` comments, keeping the original comments in place.

## How it works

Julia does the parsing. `jl_dump_ast.jl` runs `Meta.parseall` on a source file
and prints Julia's own syntax tree (`Expr`) as JSON, with comments recovered by
the JuliaSyntax tokenizer. `julia_to_fortran.py` reads that tree and writes
Fortran 2008. Nothing in the translated code is executed during translation.

```
python julia_to_fortran.py file.jl            # writes file.f90
python julia_to_fortran.py file.jl -o out.f90
python julia_to_fortran.py file.jl --stdout
```

Julia is found from `--julia`, the `JULIA` environment variable, `julia` on the
PATH, or `c:\programs\Julia-1.13.5\bin\julia.exe`. `include("...")` files are
followed, so translating a package's main file translates the whole package.

Top-level definitions go into a module; top-level statements go into a main
program that uses it, so a script with a test driver translates into a program
that can be compiled and run.

## What is translated

* functions, including one-line `f(x) = ...` definitions and implicit returns
* `for` loops over ranges (`a:b`, `a:s:b`, `eachindex`, `axes`, `reverse`,
  `nzrange`), over array elements, `enumerate` and `zip`; `while`, `break`,
  `continue`; `if`/`elseif`/`else`; `c ? a : b`; `cond && stmt`
* `&&` and `||` conditions that index arrays or call functions are evaluated in
  steps, because Fortran's `.and.` and `.or.` do not short-circuit
* scalar and array arithmetic, broadcasting (`.+`, `.*=`, `f.(x)`, `@.`),
  `x' * y`, matrix products (`matmul`), indexing with `end`, ranges, masks,
  `view`
* mutating `f!` functions become subroutines with `intent(inout)` arguments;
  functions returning tuples become subroutines with `intent(out)` arguments,
  and `a, b = f(x)` becomes `call f(x, a, b)`
* keyword and default arguments become `optional` arguments; an argument whose
  default is `nothing` becomes optional, and `x === nothing` becomes
  `.not. present(x)`
* `struct` / `mutable struct` become derived types (named `<Name>_t`);
  `SparseMatrixCSC` becomes a `sparse_csc` derived type
* methods with the same name become specific procedures under a generic
  interface
* type parameters (`where {T<:AbstractFloat}`) map to `real(dp)`, integer type
  parameters to `integer`
* many Base and LinearAlgebra functions: `zeros`, `ones`, `fill`, `similar`,
  `length`, `size`, `sum`, `maximum`, `dot`, `norm`, `abs2`, `sign`, `mod`,
  `div`, `zero(T)`, `eps(T)`, `floatmax(T)`, `copyto!`, `fill!`, `push!`,
  `mul!`, `println`, `@printf`, `@assert`, `error`, ...
* Unicode names are transliterated (`αmax` becomes `alphamax`); names that
  clash with Fortran intrinsics or (case-insensitively) with each other are
  renamed

## Types

Fortran needs a declared type for every variable, which Julia code often does
not give. Types come from, in order:

1. annotations (`x::Vector{Float64}`, `n::Int`, `where {T}` parameters),
2. the types of the arguments at call sites in the same package,
3. how an argument is used: indexed (an array), used as an index or loop bound
   (an integer), or its fields match exactly one struct,
4. local inference from assignments, iterated over the whole package until
   the types stop changing.

Anything still unknown is declared `real(dp)` with a `! j2f:` note.

## Things to watch in the output

* Julia arrays are references: `y = x` and `y = view(x, ...)` alias `x`, while
  the Fortran assignment copies. The translator marks these assignments.
* `c ? a : b` inside an expression becomes `merge(a, b, c)`, which evaluates
  both branches (statement-level ternaries become `if` blocks).
* Abstract types, multiple dispatch over abstract types, closures,
  anonymous functions, `isa`/`typeof`, `try`/`catch`, and MathOptInterface
  methods are not translated; they are marked with TODO comments.

## Tools

* `run_tests.py`: for each `examples/*.jl`, runs it with Julia, translates
  it, compiles it with gfortran (`-std=f2018 -fcheck=all`), runs it, and
  compares all numbers printed by the two programs.
* `proc_errors.py file.f90`: compiles a translation with
  `gfortran -fsyntax-only` and lists each procedure with its number of
  compile errors and TODO marks, to show where manual work is needed.

## Results so far

* `examples/basics.jl` and `examples/ldl.jl` (a QDLDL-style sparse LDL'
  factorization) translate with no TODO marks, compile, and give the same
  results as Julia.
* QDLDL.jl (746 lines): the numerical kernels (`QDLDL_etree`,
  `QDLDL_factor`, `QDLDL_Lsolve`, `QDLDL_Ltsolve`, `QDLDL_solve`, `permute`)
  translate nearly or fully; the high-level API (which relies on AMD, `Ref`,
  `Diagonal`, `triu`) needs manual work.
* Clarabel.jl (whole package): about 700 procedures. About 220 compile with no
  errors and no TODO marks; the rest are marked where they need attention.
