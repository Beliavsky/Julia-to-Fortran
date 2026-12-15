# julia-to-fortran

A partial Julia to Fortran translator written in Python. It is meant as an aid
for manual translation of numerical Julia packages (such as
[QDLDL.jl](https://github.com/osqp/QDLDL.jl) and
[Clarabel.jl](https://github.com/oxfordcontrol/Clarabel.jl)) to modern
Fortran: it translates the routine parts and marks everything else with
`! TODO(j2f): ...` comments, keeping the original comments in place.

## How it works

Julia does the parsing. `jl_dump_ast.jl` runs `Meta.parseall` on a source file
and prints Julia's own syntax tree (`Expr`) as JSON, with comments recovered by
the JuliaSyntax tokenizer. `julia_to_fortran.py` reads that tree and writes
Fortran 2008. Nothing in the translated code is executed during translation
(unless you ask for `--infer`).

```
python julia_to_fortran.py file.jl            # writes file.f90
python julia_to_fortran.py file.jl -o out.f90
python julia_to_fortran.py file.jl --stdout
python julia_to_fortran.py Pkg/src/Pkg.jl --exclude "MOI_wrapper/*" --split outdir
```

Julia is found from `--julia`, the `JULIA` environment variable, `julia` on the
PATH, or `c:\programs\Julia-1.13.5\bin\julia.exe`. `include("...")` files are
followed, so translating a package's main file translates the whole package.

Top-level definitions go into a module; top-level statements go into a main
program that uses it, so a script with a test driver translates into a program
that can be compiled and run.

### Options

| option | effect |
|---|---|
| `--only GLOB`, `--exclude GLOB` | translate only / skip included files matching GLOB (relative to the main file's folder, or a file name). A file not matching `--only` is still followed for its own `include`s. |
| `--split DIR` | write one Fortran file per Julia file: a module with the types, constants, helpers and interfaces of all procedures, plus a submodule per Julia file with its procedure bodies (and `main.f90`). Files that call each other then need no circular `use`. |
| `--infer [SCRIPT]` | run SCRIPT (default: the source itself) in Julia and use the concrete types Julia inferred for the methods it called (see below). **This executes the code.** |
| `--replace NAME=PROC` | call the Fortran procedure PROC wherever the Julia function NAME is called, and do not translate NAME (for example `--replace _get_amd_ordering=j2f_amd` for QDLDL, whose AMD ordering is a C library) |
| `--real-kind single\|double\|quad` | kind of `real(dp)`; Julia's `Float64` is `double` |
| `--int32` | translate Julia's `Int` as default `integer` instead of the 64-bit `integer(ik)` (for example to call a library that takes default integers) |
| `--debug` | stop at the first internal error instead of writing a TODO |

Julia's `Int` is 64 bits, so integers become `integer(ik)`, with
`ik = selected_int_kind(18)` declared next to `dp`; no compiler option is
needed. Where Fortran requires integer kinds to match (actual arguments,
`mod`/`max`/`min`/`merge`, array constructors, `allocate(..., source=)`),
default-kind integers such as literals and `size()` results are given the
kind ik (`3_ik`, `int(size(a), ik)`, `[integer(ik) :: 1, n]`).

## What is translated

**Procedures and control flow**
* functions, one-line `f(x) = ...` definitions, implicit returns
* `for` loops over ranges (`a:b`, `a:s:b`, `eachindex`, `axes`, `reverse`,
  `nzrange`, stored ranges), over array elements, `enumerate`, `zip`; `while`,
  `break`, `continue`, `if`/`elseif`/`else`, `cond && stmt`, `@goto`/`@label`
* `&&`/`||` conditions that index arrays or call functions are evaluated in
  steps, since Fortran's `.and.`/`.or.` do not short-circuit; likewise
  `c ? a : b` inside an expression evaluates only the branch taken
* mutating `f!` functions become subroutines with `intent(inout)` arguments;
  functions returning tuples become subroutines with `intent(out)` arguments
* keyword and default arguments become `optional` arguments; an argument
  defaulting to `nothing` is tested with `present()`
* `try`/`catch`/`finally`: an `error`/`throw` written in the try block leaves
  it (a named `block` and `exit`) and runs the catch block, where `err isa T`
  tests the exception's type; errors raised inside called procedures still
  stop the program
* `let` and `begin` blocks (also as values); script variables that functions
  use become module (global) variables; varargs `f(xs...)` and splatting;
  recursion (`recursive`); functions returning several values used as values
* functions that return closures (`x -> a*x + b` capturing `a`, `b`) become
  structs of the captured values with a callable method

**Types**
* `struct`/`mutable struct` become derived types `<Name>_t`; inner and outer
  constructors become functions (`new(...)` sets the fields); `@kwdef`
  defaults become component default values and keyword calls use the
  structure constructor's keywords
* `abstract type` becomes an abstract derived type and `struct S <: A`
  extends it; methods of one function that dispatch on the first argument
  within a type hierarchy become **type-bound procedures** (with a default
  at the root that stops with an error when no method for the abstract type
  exists), called as `x%f(...)`
* `Vector{AbstractType}` becomes an array of box types holding
  `class(...), allocatable` values; `if x isa T ... elseif x isa U` becomes
  `select type`
* `@enum` values become integer constants; `const T = Float64` is a type alias
* `Base.:+` and other operator methods on structs become `interface
  operator(+)`; callable structs `(f::T)(x)`, custom `getindex`/`setindex!`/
  `lastindex`, and `Base.iterate` methods (loops and `collect`) translate
* heterogeneous and named tuples become one variable per component
* `Dict{K,V}` (keys and values of Int, Float64, String, Bool) becomes a
  generated derived type with keys and values in insertion order (Julia's
  iteration order is unspecified); `Set` becomes a vector without repeats;
  vectors of vectors become arrays of a derived type; `Rational` becomes
  `j2f_rational` with its operators; `Dates.Date` its day number
* `Union{Nothing, X}` fields stored as allocatable are tested with
  `allocated()` and set to `nothing` by deallocating
* type parameters (`where {T<:AbstractFloat}`) map to `real(dp)`, integer type
  parameters to `integer`; StaticArrays types map to arrays
* `SparseMatrixCSC` becomes a `sparse_csc` derived type; a stored `UnitRange`
  becomes `j2f_unit_range`

**Arrays and memory**
* scalar and array arithmetic, broadcasting (`.+`, `.*=`, `f.(x)`, `@.`),
  `x' * y`, `matmul`, indexing with `end`, ranges, masks, linear indexing of
  matrices, 2-D comprehensions
* `y = view(x, ...)`, `y = @view x[...]` and `y = x` become **associate**
  blocks (when `y` is not reassigned), so changes through `y` reach `x` as in
  Julia; element loops over arrays of structs use associate too; `reshape`,
  `vec` and `transpose` views are translated in terms of the array they view
* broadcasting expands singleton dimensions (a vector against a matrix, a
  `1 x n` row, `reshape(x, 1, n, 1)`) with `spread`, when the shapes are
  evident from the code
* `zeros`, `ones`, `fill`, `similar`, `x = []` then `push!`, `pop!`,
  `insert!`, `deleteat!`, `resize!`, `empty!`, `sort`, `sort!`, `sortperm`,
  `findall`, `findfirst`, `cumsum`, `cumprod`, `hcat`, ...
* concatenation of matrices: `[A B]`, `[A; B]`, `[A B; C D]`, `hcat`, `vcat`
  (vectors count as columns)
* dense linear algebra `A \ b` and `A \ B` (least squares for a non-square
  `A` with full rank: minimum norm when it has fewer rows than columns), `inv`, `det`, `tr`, `diag`,
  `Diagonal`, `kron`, `I`, `cholesky(A).L`, `triu`, `tril`, `triu!`, `tril!`
  via small self-contained helpers (no LAPACK needed; each says which LAPACK
  routine to use instead)
* sparse `sparse(I, J, V, m, n)`, `spzeros`, `A*x`, `A'*x`, `A[i, j]`, `triu`,
  `tril`, `Matrix(A)`

**Functions as values**
* anonymous functions given to `count`, `sum`, `map`, `filter`, `findall`,
  `findfirst`, `any`, `all`, `maximum`, `minimum` are applied to whole arrays
  elementwise; `do` blocks likewise
* local one-expression functions and lambdas assigned to variables are inlined
  where called (so closures see their captured variables)
* local functions with several statements, and closures used as values,
  become internal procedures of the enclosing procedure (`contains`), which
  see its variables by host association just as a Julia closure does
* a function passed to a translated procedure becomes a procedure argument,
  with the interface of the function passed (an abstract interface when it
  is an internal procedure); a lambda that captures nothing becomes a module
  function

**Strings and I/O**
* `println`, `print`, `@printf` (formats converted), also with an `io`
  argument; `@sprintf` into a string; `string(x)` and `"$x"`; `*` and `^` on
  strings; symbols such as `:triu` become character constants
* output as Julia prints it: floats in Julia's shortest form (`2.5`,
  `1.0e-5`), `true`/`false`, vectors as `[1, 2, 3]`
* `Vector{String}` becomes an array of `j2f_string`; `split`, `join`, `strip`,
  `replace`, `startswith`, `occursin`, `uppercase`, `parse`, `tryparse`,
  `readline`, `ARGS`, UTF-8 aware `length`/indexing/`nextind`, `Char`
* `IOBuffer` (print into it, `readline`, `eachline`, `eof`, `take!`),
  `readdlm`/`writedlm`, `mktemp() do path, io` (an in-memory buffer)

**Numerics**
* math (`log1p`, `expm1`, `gcd`, `binomial`, `sinpi`, `nextfloat`, `clamp`,
  rounding to even, ...), complex numbers (`im`, `angle`, `conj`, adjoint),
  `Statistics` (`mean`, `median`, `var`, `std`, `cov`, `cor`, `quantile`,
  reductions with `dims`), `LinearAlgebra` factorizations (`cholesky`, `lu`,
  `qr`, symmetric `eigen`, `svd`, `rank`, `cross`, `norm`, matrix powers)
  without LAPACK, random numbers with generator objects (`rand`, `randn`,
  `randperm`, `shuffle!`; a different stream from Julia's)
* Julia's `Int` is 64 bits, and so are the translated integers (`integer(ik)`)

**Also**: a `# j2f: skip` comment on the line before a definition marks it as
Julia-only (not translated); Unicode names are transliterated (`αmax` becomes `alphamax`); names
that clash with Fortran intrinsics or (case-insensitively) with each other
are renamed, with a note; procedures that can be `pure` are marked `pure`;
long lines are continued and long comments wrapped.

## Types

Fortran needs a declared type for every variable, which Julia code often does
not give. Types come from, in order:

1. annotations (`x::Vector{Float64}`, `n::Int`, `where {T}` parameters),
2. with `--infer`, the concrete types Julia inferred when running the code:
   `jl_infer_types.jl` reports for each compiled method specialization its
   argument types, its local variables' types (`code_typed`) and its return
   type,
3. the types of the arguments at call sites in the same package (including
   calls through procedure arguments),
4. how an argument is used: indexed (an array), used as an index or loop bound
   (an integer), or its fields match exactly one struct,
5. local inference from assignments, iterated over the whole package.

Anything still unknown is declared `real(dp)` with a `! j2f:` note.
`--infer` is most useful for a library with no calls of its own: write a short
driver script that calls it, as in `examples/infer/`:

```
python julia_to_fortran.py examples/infer/infer_lib.jl --infer examples/infer/infer_driver.jl
```

## Things to watch in the output

* An alias assigned more than once (`y = x` and later `y = z`) is copied, not
  associated; such assignments are marked.
* `try`/`catch` catches only errors raised in the try block itself; errors in
  called procedures stop the program.
* Methods of one function that become type-bound procedures must have
  matching signatures; the translator unifies their argument types and
  intents and gives the dummy arguments the same names.
* Not translated (marked with TODO comments): BigInt/BigFloat, user macros,
  `missing`, variables whose type changes, fixed-width integer wraparound
  (`Int8`, `UInt8`), shared references between elements (`fill([0], 3)`,
  shallow `copy` of nested arrays), MathOptInterface and `show` methods.

## Tools

* `run_tests.py [--infer] [--split]`: for each `examples/*.jl`, runs it with
  Julia, translates it, compiles it with gfortran (`-std=f2018 -fcheck=all`),
  runs it, and compares all numbers printed by the two programs; `--infer`
  and `--split` also test those modes.
* `tests/clarabel/make_test.py path/to/Clarabel.jl/src [--qdldl-src
  path/to/QDLDL.jl/src] [--infer] [--only NAME]`: checks translated Clarabel
  code numerically. Its tests are built from Clarabel's own source files: the
  cone operations (nonnegative and second-order cones; exponential and power
  cones), the assembly of the sparse KKT matrix, the direct LDL KKT solver,
  the whole interior point solver (`solver_test`: `Solver(P, q, A, b, cones,
  settings)` and `solve!` on a QP and an LP with zero, nonnegative and
  second-order cones), and the QDLDL package that Clarabel factors its KKT
  systems with. Each test runs in Julia, is translated, compiled and run, and
  every printed number is compared. The package sources are read from your
  copies; they are not part of this repository. A test may include a copy of
  a file with listed changes, and stubs for parts it leaves out: the solver
  tests use QDLDL directly instead of choosing the LDL solver from a `Symbol`
  setting, and `solver_test` stubs chordal decomposition, presolve and
  printing (none of which these problems reach) and leaves out the per-type
  cone counts used only for printing. `solver_test` compares to a relative
  1e-7, not 1e-9: the Fortran orders the KKT matrix with `j2f_amd` instead of
  the AMD library, and Julia's own results move by as much under a different
  ordering. The tests that use packages run Julia in the environment
  `tests/env` (create it with `julia tests/env/setup.jl`; it uses the AMD,
  QDLDL, StaticArrays and TimerOutputs packages already installed with
  Clarabel).
* `proc_errors.py file.f90`: compiles a translation with
  `gfortran -fsyntax-only` and lists each procedure with its number of
  compile errors and TODO marks, to show where manual work is needed.
* `package_report.py path/to/Package/src/Package.jl --infer driver.jl
  --project env`: translates a whole package and counts its procedures, those
  that compile and those that also have no TODO marks, and lists the most
  frequent compile errors and TODO marks (the constructs to work on next).
  `examples/infer/` has drivers for Krylov, QuadGK, Roots, SpecialFunctions,
  Loess and COSMO.

## Results so far

* A corpus of 200 general Julia test programs (scalars, control flow,
  functions, arrays, matrices, strings and I/O, types and collections, math,
  linear algebra, statistics and random numbers, algorithms, numerical
  methods, modules and advanced features, applied programs): 191 translate,
  compile and print the same output as Julia. The rest use BigInt/BigFloat,
  macros, `missing`, `Int8`/`UInt8` wraparound, type-changing variables or
  shared mutable references.

* The ten examples (basics, a QDLDL-style LDL' factorization, abstract
  types, structs, closures, arrays and linear algebra, control flow, strings,
  a multi-file package, edge cases) translate, compile, and give the same
  results as Julia, with and without `--infer` and `--split`.
* QDLDL.jl (746 lines): 18 TODO marks. The numerical kernels
  (`QDLDL_etree`, `QDLDL_factor`, `QDLDL_Lsolve`, `QDLDL_Ltsolve`,
  `QDLDL_solve`, the permutations) and the workspace constructor compile; the
  high-level API (AMD ordering, `Diagonal`, `triu` of dense matrices) needs
  manual work.
* Clarabel.jl's interior point solver runs in Fortran translated from
  Clarabel's own source: setup (cone collapsing and construction, problem
  data, Ruiz equilibration, KKT assembly), the default start, and the main
  loop (residuals, scaling, KKT update and solves, step length, centering,
  termination checks, solution post-processing) solve a QP and an LP with
  the same iterations and results as Julia (`tests/clarabel/solver_test`).
  The cone operations for the nonnegative, second-order, exponential and
  power cones, the KKT assembly and LDL solver, and the QDLDL package's sparse
  LDL' factorization have their own tests. QDLDL's AMD ordering is replaced
  by `j2f_amd`, a plain minimum-degree ordering.
* Clarabel.jl as a whole, without the MathOptInterface, JSON, Python and
  printing files and with `--infer` (driver: `examples/infer/clarabel_driver.jl`):
  about 710 procedures, of which about 500 compile with no errors and about
  450 also have no TODO marks. Most of the rest is the chordal decomposition
  (sets, dictionaries, iterators) and code around MathOptInterface.
