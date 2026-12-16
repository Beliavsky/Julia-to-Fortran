#!/usr/bin/env python3
"""julia_to_fortran.py -- a partial Julia to Fortran 2008 translator.

Julia itself parses the source (jl_dump_ast.jl dumps Julia's Expr tree as
JSON), and this program translates that tree. It handles the numerical subset
of Julia that is common in packages such as QDLDL.jl and Clarabel.jl:
functions, loops, conditionals, scalar and array arithmetic, broadcasting,
indexing, structs, keyword and default arguments, multiple return values and
mutating ("!") functions. Anything it cannot translate is marked with a
"! TODO(j2f): ..." comment so that the output is a starting point for a
manual port rather than a finished program.

Usage:
    python julia_to_fortran.py file.jl [-o file.f90] [--julia path/to/julia]

Top-level definitions (functions, structs, constants) go into a Fortran
module; top-level statements go into a main program that uses the module.
"""

import argparse
import copy
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j2f_helpers  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_JULIA = r"c:\programs\Julia-1.13.5\bin\julia.exe"


# --------------------------------------------------------------------------
# Running Julia to get the syntax tree
# --------------------------------------------------------------------------

def find_julia(opt=None):
    for c in (opt, os.environ.get("JULIA"), shutil.which("julia"), DEFAULT_JULIA):
        if c and Path(c).exists():
            return c
    raise SystemExit("cannot find julia: use --julia or set the JULIA environment variable")


def infer_types(julia, script, modules=()):
    """Run script in Julia (jl_infer_types.jl) and return the concrete types
    of the methods it called: {function name: [entries]}. Methods of the
    loaded packages named in modules are included (for a driver script that
    does `using Pkg` on the package being translated)."""
    cmd = [julia, "--startup-file=no", "--history-file=no",
           str(HERE / "jl_infer_types.jl"), str(script)]
    env = dict(os.environ)
    env["J2F_MODULES"] = ",".join(modules)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
    if r.returncode != 0:
        raise SystemExit(f"julia failed to run {script} for type inference:\n{r.stderr}")
    out = {}
    for e in json.loads(r.stdout):
        name = e["name"]
        m = re.fullmatch(r"#(.+)#\d+", name)   # body of a function with keyword arguments
        if m:
            name = m.group(1)
            e["kwbody"] = True
        elif name.startswith("#"):
            continue
        out.setdefault(name, []).append(e)
    return out


AST_CACHE = HERE / "build" / "ast_cache"


def dump_ast(julia, path):
    """The syntax tree (and comments) of a Julia file, parsed by Julia. Kept in
    build/ast_cache by the hash of the file and of jl_dump_ast.jl, as
    starting Julia for each file of a package dominates repeated runs."""
    import hashlib
    dumper = HERE / "jl_dump_ast.jl"
    h = hashlib.sha1(Path(path).read_bytes() + dumper.read_bytes()).hexdigest()
    cached = AST_CACHE / f"{h}.json"
    if cached.exists():
        try:
            return json.loads(cached.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    cmd = [julia, "--startup-file=no", "--history-file=no", str(dumper), str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"julia failed to parse {path}:\n{r.stderr}")
    d = json.loads(r.stdout)
    try:
        AST_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(r.stdout, encoding="utf-8")
        os.replace(tmp, cached)
    except OSError:
        pass
    return d


# --------------------------------------------------------------------------
# Syntax tree helpers
# --------------------------------------------------------------------------

def is_expr(n, *heads):
    return isinstance(n, dict) and "h" in n and (not heads or n["h"] in heads)


def hd(n):
    return n["h"] if is_expr(n) else None


def A(n):
    return n["a"]


def is_sym(n, name=None):
    return isinstance(n, dict) and "s" in n and (name is None or n["s"] == name)


def is_line(n):
    return isinstance(n, dict) and "ln" in n


def is_int(n):
    return isinstance(n, dict) and "i" in n


def is_float(n):
    return isinstance(n, dict) and ("f" in n or "f32" in n)


def is_str(n):
    return isinstance(n, str)


def stmts_of(n):
    """Statements of a block (or a single statement), line nodes included."""
    if is_expr(n, "block"):
        return A(n)
    return [n]


def real_stmts(n):
    return [s for s in stmts_of(n) if not is_line(s)]


# IrrationalConstants.jl (used by SpecialFunctions, StatsFuns ...) and
# Base.MathConstants: Fortran expressions of real(dp) values
IRRATIONALS = {
    "twoπ": "2 * pi", "fourπ": "4 * pi", "halfπ": "pi / 2", "quartπ": "pi / 4",
    "invπ": "1 / pi", "twoinvπ": "2 / pi", "fourinvπ": "4 / pi", "inv2π": "1 / (2 * pi)",
    "inv4π": "1 / (4 * pi)", "sqrt2": "sqrt(2.0_dp)", "sqrt3": "sqrt(3.0_dp)", "sqrtπ": "sqrt(pi)",
    "sqrt2π": "sqrt(2 * pi)", "sqrt4π": "sqrt(4 * pi)", "sqrthalfπ": "sqrt(pi / 2)",
    "invsqrt2": "1 / sqrt(2.0_dp)", "invsqrtπ": "1 / sqrt(pi)", "invsqrt2π": "1 / sqrt(2 * pi)",
    "loghalf": "log(0.5_dp)", "logtwo": "log(2.0_dp)", "logten": "log(10.0_dp)", "logπ": "log(pi)",
    "log2π": "log(2 * pi)", "log4π": "log(4 * pi)", "γ": "0.57721566490153286_dp",
    "eulergamma": "0.57721566490153286_dp", "golden": "(1 + sqrt(5.0_dp)) / 2",
    "φ": "(1 + sqrt(5.0_dp)) / 2", "catalan": "0.91596559417721901_dp",
}


def horner(x, coefs):
    """c0 + x*(c1 + x*(c2 + ...)) as a Julia AST: evalpoly(x, (c0, c1, ...))."""
    acc = coefs[-1]
    for c in reversed(coefs[:-1]):
        acc = {"h": "call", "a": [{"s": "+"}, c, {"h": "call", "a": [{"s": "*"}, x, acc]}]}
    return acc


def normalize(n):
    """Rewrite constructs that are shorthand for others, everywhere in an AST:
    x |> f becomes f(x); @evalpoly(x, c...) and evalpoly(x, (c...)) become
    Horner's rule."""
    if isinstance(n, list):
        return [normalize(x) for x in n]
    if not isinstance(n, dict):
        return n
    if "a" in n:
        n["a"] = [normalize(x) for x in n["a"]]
    h = n.get("h")
    if h == "call" and n["a"] and is_sym(n["a"][0], "|>") and len(n["a"]) == 3:
        f, x = n["a"][2], n["a"][1]
        if is_expr(f, "->"):
            return n     # an anonymous function: left for the translator
        return {"h": "call", "a": [f, x]}
    if h == "macrocall" and n["a"] and (qname(n["a"][0]) or "") == "@evalpoly":
        rest = [a for a in n["a"][1:] if not is_line(a)]
        if len(rest) >= 2:
            return horner(rest[0], rest[1:])
    if h == "call" and len(n["a"]) == 3 and (qname(n["a"][0]) or "") == "evalpoly" \
            and is_expr(n["a"][2], "tuple") and n["a"][2]["a"]:
        return horner(n["a"][1], n["a"][2]["a"])
    return n


def qname(n):
    """Name of a function reference: f, Base.f, LinearAlgebra.f -> 'f'."""
    if is_sym(n):
        return n["s"]
    if is_expr(n, ".") and len(A(n)) == 2 and isinstance(A(n)[1], dict) and "q" in A(n)[1]:
        q = A(n)[1]["q"]
        if is_sym(q):
            return q["s"]
    return None


def is_called(body, name):
    """True if body calls name: name(...) or name.(...)."""
    return any(call_name(x) == name or (is_expr(x, ".") and len(A(x)) == 2 and is_sym(A(x)[0], name)
                                        and is_expr(A(x)[1], "tuple"))
               for x in walk(body))


def call_name(n):
    if is_expr(n, "call"):
        return qname(A(n)[0])
    return None


def split_call_args(n):
    """Positional and keyword arguments of a call node."""
    pos, kw = [], []
    for a in A(n)[1:]:
        if is_expr(a, "parameters"):
            for p in A(a):
                if is_expr(p, "kw"):
                    kw.append((A(p)[0]["s"], A(p)[1]))
                elif is_sym(p):
                    kw.append((p["s"], p))
        elif is_expr(a, "kw"):
            kw.append((A(a)[0]["s"], A(a)[1]))
        else:
            pos.append(a)
    return pos, kw


def walk(n):
    """Yield every node of a tree, not descending into nested functions."""
    yield n
    if is_expr(n):
        if hd(n) in ("function", "->"):
            return
        for a in A(n):
            yield from walk(a)
    elif isinstance(n, dict) and "q" in n:
        yield from walk(n["q"])


def jstr(n, depth=0):
    """Rough Julia rendering of a node, for messages."""
    if depth > 6:
        return "..."
    if is_sym(n):
        return n["s"]
    if is_int(n):
        return n["i"]
    if is_float(n):
        return n.get("f", n.get("f32"))
    if is_str(n):
        return json.dumps(n)
    if isinstance(n, bool):
        return "true" if n else "false"
    if n is None:
        return "nothing"
    if isinstance(n, dict) and "q" in n:
        return ":" + jstr(n["q"], depth + 1)
    if is_expr(n):
        h, a = hd(n), A(n)
        r = lambda x: jstr(x, depth + 1)
        if h == "call":
            return f"{r(a[0])}({', '.join(r(x) for x in a[1:])})"
        if h == "ref":
            return f"{r(a[0])}[{', '.join(r(x) for x in a[1:])}]"
        if h == ".":
            if len(a) == 2 and isinstance(a[1], dict) and "q" in a[1]:
                return f"{r(a[0])}.{r(a[1]['q'])}"
            return f"{r(a[0])}.({', '.join(r(x) for x in A(a[1]))})" if is_expr(a[1], "tuple") else "..."
        if h in ("=", "+=", "-=", "*=", "/=", ".=", "&&", "||", "::"):
            return f"{r(a[0])} {h} {r(a[1])}"
        if h == "tuple":
            return f"({', '.join(r(x) for x in a)})"
        if h == "vect":
            return f"[{', '.join(r(x) for x in a)}]"
        if h == "curly":
            return f"{r(a[0])}{{{', '.join(r(x) for x in a[1:])}}}"
        return f"<{h}>"
    return "?"


# --------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------

TRANSLIT = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ϵ": "epsilon",
    "ε": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta", "ι": "iota",
    "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi",
    "ρ": "rho", "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi",
    "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
    "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda", "Ξ": "Xi",
    "Π": "Pi", "Σ": "Sigma", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega",
    "∇": "grad", "∂": "d", "′": "p", "″": "pp", "ℓ": "l",
    "ᵢ": "i", "ⱼ": "j", "ₖ": "k", "ₙ": "n", "ₘ": "m", "ₓ": "x",
    "\u0302": "hat", "\u0304": "bar", "\u0303": "tilde", "\u0307": "dot",
    "!": "",
}
for _d in range(10):
    TRANSLIT["₀₁₂₃₄₅₆₇₈₉"[_d]] = str(_d)
    TRANSLIT["⁰¹²³⁴⁵⁶⁷⁸⁹"[_d]] = str(_d)

# Names a translated identifier must not take: Fortran keywords and the
# intrinsics this translator emits (a variable named "sum" would hide sum()).
FORTRAN_AVOID = set("""
abs acos aimag aint all allocatable allocate allocated anint any asin associate
atan block call case ceiling char character class close cmplx common complex
conjg contains continue cos cosh count cycle data deallocate dim dimension do
dot_product double dp elemental else elseif end entry epsilon error exit exp
floor format function go goto huge hypot iand ieee_is_finite ieee_is_nan
ieee_value ieor if implicit in include index inout int integer intent interface
ior kind lbound len log log10 logical matmul max maxloc maxval merge min minloc
minval mod module modulo nint none norm2 not null open optional out pack parameter
pointer precision present print private procedure product program public pure
rank read real recursive reshape result return save select sign sin sinh size
spacing spread sqrt stop subroutine sum tan tanh target then tiny transpose trim
type ubound use value where while write
achar acosh adjustl adjustr asinh atan2 atanh bessel_j0 bessel_j1 bge bit_size
btest cpu_time cshift date_and_time dble digits dprod eoshift erf erfc
exponent findloc fraction gamma iachar ibclr ibits ibset ichar
image_index is_contiguous ishft ishftc lge lgt lle llt log_gamma maskl maskr merge_bits
move_alloc nearest new_line parity popcnt radix random_number
random_seed range repeat rrspacing scale scan selected_int_kind selected_real_kind
set_exponent shape shifta shiftl shiftr storage_size system_clock trailz
transfer unpack verify
""".split())


# intrinsic procedures (beyond those in FORTRAN_AVOID) that pure code may call
PURE_INTRINSICS = set("""
findloc norm2 repeat trim adjustl adjustr len_trim ieee_is_nan ieee_is_finite ieee_value
abs sqrt exp log log10 sin cos tan asin acos atan sinh cosh tanh erf erfc gamma hypot
merge pack spread reshape size shape sum product maxval minval maxloc minloc any all count
dot_product matmul transpose real int nint aint anint floor ceiling mod modulo sign min max
epsilon huge tiny spacing allocated present cmplx conjg aimag iand ior ieor not shiftl shifta
lbound ubound kind len achar iachar char ichar index scan verify new_line move_alloc
""".split())


def translit(name):
    out = []
    prev_ascii_alnum = False
    for ch in name:
        if ch in TRANSLIT:
            t = TRANSLIT[ch]
            if len(t) > 1 and prev_ascii_alnum and not t.isdigit():
                out.append("_")
            out.append(t)
            prev_ascii_alnum = bool(t) and t[-1].isalnum()
        elif ch.isascii() and (ch.isalnum() or ch == "_"):
            out.append(ch)
            prev_ascii_alnum = ch.isalnum()
        else:
            out.append("_")
            prev_ascii_alnum = False
    s = re.sub(r"_+", "_", "".join(out))
    if not s or not s[0].isalpha():
        s = "v" + s
    return s[:63]


# --------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------

BASE_ORDER = {"logical": 0, "integer": 1, "real": 2, "complex": 3}


class Ty:
    """A Fortran type: base type, rank, derived type name, and whether it is
    polymorphic (class(...)); a polymorphic array is an array of box types."""
    __slots__ = ("base", "rank", "dname", "poly")

    def __init__(self, base, rank=0, dname=None, poly=False):
        self.base, self.rank, self.dname, self.poly = base, rank, dname, poly

    def __eq__(self, o):
        return isinstance(o, Ty) and (self.base, self.rank, self.dname, self.poly) == \
            (o.base, o.rank, o.dname, o.poly)

    def __hash__(self):
        return hash((self.base, self.rank, self.dname, self.poly))

    def __repr__(self):
        return f"Ty({self.base},{self.rank},{self.dname}{',poly' if self.poly else ''})"

    def elem(self):
        return Ty(self.base, 0, self.dname, self.poly)

    def r(self, rank):
        return Ty(self.base, rank, self.dname, self.poly)

    def mono(self):
        return Ty(self.base, self.rank, self.dname, False)

    @property
    def known(self):
        return self.base not in ("unknown", "none")

    def decl(self, dummy=False):
        b = self.base
        if b == "integer":
            return "integer(ik)" if INT64 else "integer"
        if b == "logical":
            return "logical"
        if b == "complex":
            return "complex(dp)"
        if b == "character":
            return "character(len=*)" if dummy else "character(len=:), allocatable"
        if b == "derived":
            if self.poly:
                if self.rank > 0:
                    return f"type({box_name(self.dname)})"
                return f"class({self.dname})" if dummy else f"class({self.dname}), allocatable"
            return f"type({self.dname})"
        return "real(dp)"


REAL, INT, LOG, CPLX, STR = Ty("real"), Ty("integer"), Ty("logical"), Ty("complex"), Ty("character")
UNK, NONE = Ty("unknown"), Ty("none")

# derived type name -> parent type name, for the types of the program being
# translated (set by the translator; used to unify types of a hierarchy)
TYPE_PARENT = {}


def box_name(dname):
    """Name of the box type that holds one polymorphic value of type dname."""
    return (dname[:-2] if dname.endswith("_t") else dname) + "_box"


def type_ancestors(dname):
    out = [dname]
    while out[-1] in TYPE_PARENT:
        out.append(TYPE_PARENT[out[-1]])
    return out


def common_ancestor(d1, d2):
    a1 = type_ancestors(d1)
    for d in type_ancestors(d2):
        if d in a1:
            return d
    return None


def unify(a, b):
    if a is None or not a.known:
        return b if b is not None else a
    if b is None or not b.known:
        return a
    if a == b:
        return a
    rank = max(a.rank, b.rank)
    if a.base == "derived" and b.base == "derived":
        if a.dname == b.dname:
            return Ty("derived", rank, a.dname, a.poly or b.poly)
        anc = common_ancestor(a.dname, b.dname)
        if anc is not None:
            return Ty("derived", rank, anc, True)
    if {a.dname, b.dname} & {"sparse_csc"} and {a.rank, b.rank} == {0, 2} \
            and "real" in (a.base, b.base):
        return a if a.dname == "sparse_csc" else b   # an AbstractMatrix that is sparse
    if (a.base == "derived") != (b.base == "derived"):
        return a    # a struct and a number cannot be merged: keep the first
    if a.base in BASE_ORDER and b.base in BASE_ORDER:
        base = a.base if BASE_ORDER[a.base] >= BASE_ORDER[b.base] else b.base
        if base == "logical":
            base = "integer"
        return Ty(base, rank)
    return a.r(rank)


def promote(a, b):
    """Result type of arithmetic between a and b."""
    if not a.known:
        return b.r(max(a.rank, b.rank)) if b.known else UNK
    if not b.known:
        return a
    base_a = "integer" if a.base == "logical" else a.base
    base_b = "integer" if b.base == "logical" else b.base
    if base_a in BASE_ORDER and base_b in BASE_ORDER:
        base = base_a if BASE_ORDER[base_a] >= BASE_ORDER[base_b] else base_b
    else:
        base = base_a
    return Ty(base, max(a.rank, b.rank))


FLOAT_NAMES = {"Float64", "Float32", "Float16", "AbstractFloat", "Real", "Number",
               "BigFloat", "Any"}
INT_NAMES = {"Int", "Int64", "Int32", "Int16", "Int8", "UInt", "UInt64", "UInt32",
             "Integer", "Signed", "Unsigned", "Csize_t", "Cint", "BlasInt"}
VEC_NAMES = {"Vector", "AbstractVector", "DenseVector", "StridedVector", "SubArray",
             "SVector", "MVector", "SizedVector"}          # (StaticArrays too)
MAT_NAMES = {"Matrix", "AbstractMatrix", "DenseMatrix", "StridedMatrix", "Symmetric",
             "SMatrix", "MMatrix", "SizedMatrix"}
ARR_NAMES = {"Array", "AbstractArray", "DenseArray", "StridedArray"}
RANGE_TYPES = {"UnitRange", "AbstractUnitRange", "OneTo"}
# annotations that allow sparse matrices too: a hint, refined from the calls
WEAK_MATRIX = {"AbstractMatrix", "AbstractArray", "AbstractVecOrMat"}

# result types of helpers that can stand in for Julia functions (--replace)
REPLACE_TYPES = {"j2f_amd": Ty("integer", 1)}

# a Diagonal matrix is stored as its diagonal vector, tagged with this dname
DIAGONAL = Ty("real", 1, "diagonal")

# Vector{String}: an array of j2f_string (STRING_TYPE)
STRV = Ty("derived", 1, "j2f_string")

STRING_TYPE = """\
type :: j2f_string
   ! an element of a Julia Vector{String}
   character(len=:), allocatable :: s
end type j2f_string"""

FORTRAN_OPERATORS = {"+": ("+", "add"), "-": ("-", "sub"), "*": ("*", "mul"), "/": ("/", "div"),
                     "^": ("**", "pow"), "==": ("==", "eq"), "<": ("<", "lt"), "<=": ("<=", "le"),
                     ">": (">", "gt"), ">=": (">=", "ge")}

# LinearAlgebra factorizations: type -> (definition, {field: (component code, Ty)})
FACTORIZATIONS = {
    "j2f_chol": ("""type :: j2f_chol
   ! a Julia Cholesky factorization: A = L*L'
   real(dp), allocatable :: L(:,:)
end type j2f_chol""", {"L": ("%L", Ty("real", 2)), "U": ("transpose", Ty("real", 2))}),
    "j2f_lu": ("""type :: j2f_lu
   ! a Julia LU factorization with partial pivoting: A(p,:) = L*U
   real(dp), allocatable :: L(:,:), U(:,:)
   integer, allocatable :: p(:)
   integer :: sgn = 1
end type j2f_lu""", {"L": ("%L", Ty("real", 2)), "U": ("%U", Ty("real", 2)), "p": ("%p", Ty("integer", 1))}),
    "j2f_qr": ("""type :: j2f_qr
   ! a Julia QR factorization (thin): A = Q*R
   real(dp), allocatable :: a(:,:), Q(:,:), R(:,:)
end type j2f_qr""", {"Q": ("%Q", Ty("real", 2)), "R": ("%R", Ty("real", 2))}),
    "j2f_eig": ("""type :: j2f_eig
   ! a Julia Eigen factorization of a symmetric matrix
   real(dp), allocatable :: values(:), vectors(:,:)
end type j2f_eig""", {"values": ("%values", Ty("real", 1)), "vectors": ("%vectors", Ty("real", 2))}),
    "j2f_svd": ("""type :: j2f_svd
   ! a Julia SVD: A = U*Diagonal(S)*Vt
   real(dp), allocatable :: U(:,:), S(:), V(:,:)
end type j2f_svd""", {"U": ("%U", Ty("real", 2)), "S": ("%S", Ty("real", 1)), "V": ("%V", Ty("real", 2)),
                      "Vt": ("vt", Ty("real", 2))}),
}

# a TimerOutputs.TimerOutput (see TIMER_TYPE)
TIMER = Ty("derived", 0, "j2f_timer")

REAL_KINDS = {"double": "kind(1.0d0)", "single": "kind(1.0)", "quad": "selected_real_kind(33)"}

# Julia's Int is 64 bits: integers are integer(ik) with ik a 64-bit kind
# (--int32 gives default integers instead). Set by Translator.translate.
INT64 = True


def ik_arg():
    """', ik' for intrinsics that take a kind (int, nint, floor, ...), or ''."""
    return ", ik" if INT64 else ""


def ikify(text):
    """Declarations 'integer, ...' / 'integer :: ...' in fixed code (helpers,
    helper types) as integer(ik), when integers are 64-bit."""
    if not INT64:
        return text
    return re.sub(r"\binteger(\s*(?:,|::))", r"integer(ik)\1", text)

TIMER_TYPE = """\
type :: j2f_timer
   ! a TimerOutputs.TimerOutput: here only the clock count when it was made
   ! (or last reset)
   integer(selected_int_kind(18)) :: start = 0
end type j2f_timer"""

UNIT_RANGE_TYPE = """\
type :: j2f_unit_range
   ! a Julia UnitRange{Int} stored as a value: first:last
   integer :: first = 1, last = 0
end type j2f_unit_range"""


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------

P_OR, P_AND, P_NOT, P_CMP, P_CAT, P_UNARY, P_ADD, P_MUL, P_POW, P_ATOM = 1, 2, 3, 4, 5, 5.5, 6, 7, 8, 10


class E:
    __slots__ = ("code", "ty", "prec")

    def __init__(self, code, ty, prec=P_ATOM):
        self.code, self.ty, self.prec = code, ty, prec

    def __repr__(self):
        return f"E({self.code!r},{self.ty})"


def paren(e, min_prec):
    return f"({e.code})" if e.prec < min_prec else e.code


def fmt_real(s):
    """Julia Float64 repr -> Fortran real(dp) literal."""
    if s in ("Inf", "-Inf", "NaN"):
        return None
    neg = s.startswith("-")
    s = s.lstrip("-")
    if "e" in s:
        m, e = s.split("e")
        if "." not in m:
            m += ".0"
        out = f"{m}e{e}_dp"
    else:
        if "." not in s:
            s += ".0"
        out = f"{s}_dp"
    return ("-" + out) if neg else out


def as_real(e):
    """Convert an expression to real(dp) if it is integer."""
    if e.ty.base == "integer" or e.ty.base == "logical":
        if re.fullmatch(r"-?\d+", e.code):
            return E(e.code + ".0_dp", REAL.r(e.ty.rank), P_UNARY if e.code.startswith("-") else P_ATOM)
        return E(f"real({e.code}, dp)", REAL.r(e.ty.rank))
    return e


def fstring(s):
    """A Fortran character constant for Julia string s (control characters
    such as tab and newline are joined in as achar(n))."""
    parts, cur = [], ""
    for ch in s:
        if ord(ch) < 32 or ord(ch) == 127:
            if cur:
                parts.append('"' + cur.replace('"', '""') + '"')
                cur = ""
            parts.append(f"achar({ord(ch)})")
        else:
            cur += ch
    if cur or not parts:
        parts.append('"' + cur.replace('"', '""') + '"')
    return " // ".join(parts)


# --------------------------------------------------------------------------
# Program structure
# --------------------------------------------------------------------------

class Param:
    def __init__(self, jname, tynode, default=None, keyword=False):
        self.jname = jname
        self.tynode = tynode
        self.default = default
        self.keyword = keyword
        self.ty = None          # declared or inferred type
        self.declared = False   # type came from an annotation
        self.callsite = None    # type seen at call sites
        self.callsite_prev = None


class Proc:
    def __init__(self, jname, params, body, where, line, file):
        self.jname = jname
        self.params = params
        self.body = body
        self.where = where      # type parameter name -> Ty
        self.line = line
        self.file = file
        self.fname = None
        self.kind = "function"  # or "subroutine"
        self.ret_param = None   # index of param returned by a ! function
        self.n_out = 0          # number of outputs for tuple returns
        self.out_names = []     # Julia names of out variables (or None)
        self.result_jname = None
        self.ret_ty = UNK
        self.out_tys = []
        self.local_tys = {}
        self.intents = {}       # param jname -> 'in' / 'inout'
        self.rebound = set()
        self.grown = set()      # params that need to be allocatable
        self.elemental = False
        self.generic = None     # generic name if one of several methods
        self.ctor_of = None     # Struct if this is a constructor of it
        self.family = None      # Family if this method is a type-bound procedure
        self.self_type = None   # Fortran type name of its first argument then
        self.sig = None         # (dummies, signature declarations, result clause)


class Struct:
    def __init__(self, jname, fields, mutable, where, line, file):
        self.jname = jname
        self.fields = fields    # list of (jname, tynode)
        self.mutable = mutable
        self.where = where
        self.line = line
        self.file = file
        self.fname = translit(jname) + "_t"
        self.ftys = {}          # field jname -> Ty
        self.fnames = {}        # field jname -> Fortran name
        self.parent = None      # Julia name of the abstract supertype, if any
        self.optional = set()   # fields that may be nothing (allocatable scalars)
        self.bindings = []      # (binding name, procedure name)


class Abstract:
    """A Julia abstract type: a Fortran abstract derived type."""
    def __init__(self, jname, parent, line, file):
        self.jname = jname
        self.parent = parent
        self.line = line
        self.file = file
        self.fname = translit(jname) + "_t"
        self.bindings = []      # (binding name, procedure name)
        self.push_used = False  # a push helper for its box type is needed


class Family:
    """Methods of one function that dispatch on the first argument's type
    within one type hierarchy: they become type-bound procedures."""
    def __init__(self, jname, binding, root):
        self.jname = jname
        self.binding = binding  # binding name (also the base procedure name)
        self.root = root        # Fortran name of the root abstract type
        self.methods = []       # Procs, each with .self_type
        self.stub = None        # name of the stub bound at the root, if needed
        self.dummy_names = []   # forced Fortran dummy names (overrides must match)
        self.param_tys = []     # unified types of the arguments after the first
        self.intents = []       # unified intents, by position
        self.ret_ty = UNK
        self.rep = None         # method whose signature the stub copies


class Var:
    def __init__(self, jname, fname, ty, role):
        self.jname, self.fname, self.ty, self.role = jname, fname, ty, role
        self.optional = False
        self.intent = None
        self.alloc = False
        self.note = None
        self.nothing_default = False


# --------------------------------------------------------------------------
# Comments
# --------------------------------------------------------------------------

class Comments:
    def __init__(self):
        self.by_file = {}

    def add(self, file, pairs):
        self.by_file[file] = sorted((ln, txt) for ln, txt in pairs)

    def take(self, file, lo, hi):
        """Remove and return comments with lo <= line <= hi."""
        lst = self.by_file.get(file, [])
        out = [c for c in lst if lo <= c[0] <= hi]
        if out:
            self.by_file[file] = [c for c in lst if not (lo <= c[0] <= hi)]
        return out


def fortran_comment_lines(text):
    t = text
    if t.startswith("#="):
        t = t[2:-2] if t.endswith("=#") else t[2:]
        return ["! " + x.rstrip() for x in t.strip("\n").split("\n")]
    return ["!" + t[1:]]


# --------------------------------------------------------------------------
# Procedure / program context
# --------------------------------------------------------------------------

class Ctx:
    def __init__(self, tr, proc, final):
        self.tr = tr
        self.proc = proc
        self.final = final
        self.vars = {}
        self.order = []
        self.lower = set(tr.global_lower)
        self.lines = []
        self.ind = 1
        self.todos = []
        self.end_stack = []
        self.loop_depth = 0
        self.file = proc.file if proc else tr.main_file
        self.line = proc.line if proc else 0
        self.lo_line = self.line
        self.hi_line = 10 ** 9
        self.tmp_n = 0
        self.lambdas = {}       # local function name -> (parameter names, body)
        self.parent = None      # host procedure's context, for an internal procedure
        self.local_funcs = {}   # local function name -> (parameter nodes, body block, line)
        self.internals_used = {}  # local function name -> Proc (internal procedure)
        self.stateful = {}      # Iterators.Stateful variable -> (array node, counter Var)

    def find_stateful(self, name):
        """(array node, counter Var) of an Iterators.Stateful variable of this
        procedure or (for an internal procedure) of its host."""
        if name in self.stateful:
            return self.stateful[name]
        if name in self.vars or self.parent is None:
            return None
        return self.parent.find_stateful(name)

    # ---- variables
    def unique(self, base):
        name = base
        k = 1
        while name.lower() in self.lower:
            k += 1
            name = f"{base}_{k}"
        self.lower.add(name.lower())
        return name

    def fname_for(self, jname):
        base = translit(jname)
        if base.lower() in FORTRAN_AVOID:
            base += "_"
        return self.unique(base)

    def lookup(self, jname):
        """A variable of this procedure or (for an internal procedure) of its
        host, which it accesses by host association like a Julia closure."""
        v = self.vars.get(jname)
        if v is None and self.parent is not None:
            v = self.parent.lookup(jname)
            if v is not None and v.role == "assoc" and getattr(v, "assoc_code", None):
                # an associate name of the host is not visible in an internal
                # procedure: use what it stands for
                v = copy.copy(v)
                v.fname = self.parent.expand_assoc(v.assoc_code)
        return v

    def expand_assoc(self, code):
        """code with a leading associate name (of this procedure or its hosts)
        replaced by what it stands for."""
        for _ in range(10):
            mt = re.match(r"(\w+)(.*)", code, re.S)
            if not mt:
                break
            hit = None
            c = self
            while c is not None and hit is None:
                hit = next((v for v in c.vars.values() if v.fname == mt.group(1) and v.role == "assoc"
                            and getattr(v, "assoc_code", None)), None)
                c = c.parent
            if hit is None:
                break
            code = hit.assoc_code + mt.group(2)
        return code

    def var(self, jname, ty=None, role="local"):
        inferred = getattr(self.proc, "inferred_locals", {}).get(jname) if self.proc else None
        v = self.vars.get(jname)
        if v is None and role == "local" and self.proc is not None and self.parent is None and (
                jname in getattr(self.proc, "globals", ()) or
                (self.proc.jname == "main" and jname in getattr(self.tr, "module_vars", ()))):
            # a Julia global: the module variable
            mt = getattr(self.tr, "main_tys", {})
            v = Var(jname, self.fname_for(jname), unify(mt.get(jname, UNK), ty) if ty
                    else mt.get(jname, UNK), "global")
            self.vars[jname] = v
            return v
        if v is None and self.parent is not None and role == "local":
            hv = self.parent.lookup(jname)
            if hv is not None:
                if ty is not None:
                    hv.ty = unify(hv.ty, ty)
                return hv
        if v is None:
            if ty is None and self.proc is not None:
                ty = self.proc.local_tys.get(jname)
            if inferred is not None and role not in ("param", "assoc"):
                ty = inferred    # Julia's own inference (--infer) decides
            v = Var(jname, self.fname_for(jname), ty or UNK, role)
            self.vars[jname] = v
            self.order.append(jname)
        elif ty is not None and not (inferred is not None and v.role not in ("param", "assoc")):
            v.ty = unify(v.ty, ty)
        return v

    def tmp(self, ty, base="tmp"):
        self.tmp_n += 1
        j = f"#{base}{self.tmp_n}"
        v = Var(j, self.unique(f"{base}{self.tmp_n}_"), ty, "local")
        self.vars[j] = v
        self.order.append(j)
        return v

    # ---- output
    def emit(self, line):
        if self.todos:
            for t in self.todos:
                self.lines.append("   " * self.ind + f"! TODO(j2f): {t}")
            self.todos = []
        self.lines.append("   " * self.ind + line)

    def todo(self, msg):
        if self.final:
            if msg not in self.todos:
                self.todos.append(msg)
            self.tr.n_todo += 1

    def flush_todos(self):
        if self.todos:
            for t in self.todos:
                self.lines.append("   " * self.ind + f"! TODO(j2f): {t}")
            self.todos = []

    def source_line(self):
        return self.tr.source_line(self.file, self.line)


# --------------------------------------------------------------------------
# The translator
# --------------------------------------------------------------------------

ELEMENTAL_MATH = {"sqrt": "sqrt", "exp": "exp", "log": "log", "log10": "log10",
                  "sin": "sin", "cos": "cos", "tan": "tan", "asin": "asin",
                  "acos": "acos", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
                  "abs": "abs", "atan": "atan", "hypot": "hypot",
                  "asinh": "asinh", "acosh": "acosh", "atanh": "atanh",
                  "erf": "erf", "erfc": "erfc", "gamma": "gamma", "conj": "conjg",
                  "real": "real", "imag": "aimag"}

STRIP_MACROS = {"@inbounds", "@views", "@view", "@simd", "@inline", "@noinline",
                "@fastmath", "@propagate_inbounds", "@inline_meta", "@polly",
                "@turbo", "@avx", "@timeit", "@time", "@elapsed", "@static",
                "@nospecialize", "@specialize", "@notimeit",
                "@conedispatch"}   # Clarabel's if-chain over cone types: dynamic dispatch instead

MUTATING_BUILTINS = {"fill!", "copyto!", "copy!", "push!", "append!", "resize!",
                     "empty!", "mul!", "lmul!", "rmul!", "ldiv!", "sort!",
                     "reverse!", "permute!", "setindex!", "pop!", "insert!",
                     "deleteat!", "axpy!", "axpby!", "map!", "broadcast!",
                     "zero!", "scale!", "randn!", "rand!", "cumsum!"}

# mutating functions whose changed (and resized) argument is not the first
MUTATED_ARG = {"filter!": 1}

# mutating functions that call_stmt translates itself
STATEMENT_BUILTINS = {"fill!", "copyto!", "copy!", "push!", "append!", "mul!", "rmul!", "lmul!",
                      "reverse!", "pop!", "insert!", "deleteat!", "empty!", "resize!",
                      "sizehint!", "sort!", "triu!", "tril!", "flush"}

GROWING_BUILTINS = {"push!", "append!", "resize!", "empty!", "insert!",
                    "deleteat!", "pop!"}

STATEMENT_CALLS = {"println", "print", "error", "throw", "show", "display",
                   "printstyled", "flush", "rethrow"}

# Fortran helper procedures (emitted when used) are in j2f_helpers.py

SPARSE_TYPE = """\
type :: sparse_csc
   ! Julia SparseMatrixCSC: compressed sparse column storage, 1-based
   integer :: m = 0, n = 0
   integer, allocatable :: colptr(:), rowval(:)
   real(dp), allocatable :: nzval(:)
end type sparse_csc

type :: j2f_sym_csc
   ! Julia Symmetric(A, uplo) of a sparse matrix: only the uplo triangle of A is used
   type(sparse_csc) :: a
   character(len=1) :: uplo = "U"
end type j2f_sym_csc"""


class Translator:
    def __init__(self, julia, main_path):
        self.julia = julia
        self.main_file = str(main_path)
        self.sources = {}
        self.comments = Comments()
        self.items = []          # top-level items in order: (kind, obj, file, line)
        self.procs = {}          # julia name -> [Proc]
        self.structs = {}        # julia name -> Struct
        self.abstracts = {}      # julia name -> Abstract
        self.families = {}       # julia function name -> Family
        self.type_aliases = {}   # julia name -> type expression (const T = Float64)
        self.param_aliases = {}  # julia name -> (parameter names, type expression)
        self.sole_impl = {}      # abstract type name -> its only concrete struct name
        self.lambda_procs = {}   # id of an anonymous function node -> Proc made from it
        self.inferred = {}       # function name -> entries from jl_infer_types.jl (--infer)
        self.internal_registry = {}  # (id of host Proc, name) -> Proc of a local function
        self.lambda_names = {}   # id of a closure node -> its internal procedure's name
        self.internal_by_dname = {}  # "host.name" -> that Proc
        self.ifaces = {}         # abstract interface name -> internal Proc it describes
        self.fn_ifaces = {}      # j2f_fn_<types> -> (argument types, result type)
        self.infer_script = None  # --infer: script to run for Julia's inferred types
        self.split = False       # --split: submodules, one per Julia file
        self.replace = {}        # --replace: Julia function name -> Fortran procedure
        self.real_kind = "double"
        self.enums = {}          # enum type name -> [value names]
        self.consts = {}         # julia name -> (fname, node, file, line)
        self.dict_consts = {}    # julia name -> [(key node, value node)] of a const Dict
        self.module_name = None
        self.script = []         # (file, line, stmt)
        self.global_lower = set()
        self.helpers = set()
        self.uses_ieee = False
        self.uses_sparse = False
        self.uses_unit_range = False
        self.uses_pi = False
        self.n_todo = 0
        self.top_todos = []
        self.debug = False
        self.only = []           # glob patterns of included files to keep
        self.exclude = []        # glob patterns of included files to skip
        self.prune = False       # keep only procedures the main program needs
        self.drop = set()        # Fortran procedures to leave out of their generics (--drop)
        self.includes_only = False

    # ---- input
    def load(self, path):
        path = Path(path)
        d = dump_ast(self.julia, path)
        key = str(path)
        self.sources[key] = path.read_text(encoding="utf-8").split("\n")
        self.comments.add(key, d["comments"])
        return key, normalize(d["ast"])

    def wanted(self, path):
        """Apply --only / --exclude glob patterns to an included file.
        Patterns match the path relative to the main file's folder (with /
        separators) or the file name alone."""
        try:
            rel = Path(path).resolve().relative_to(Path(self.main_file).resolve().parent).as_posix()
        except ValueError:
            rel = Path(path).as_posix()
        name = Path(path).name

        def hit(pat):
            return (fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat)
                    or fnmatch.fnmatch(rel, pat.rstrip("/") + "/*"))
        if any(hit(p) for p in self.exclude):
            return False
        if self.only and not any(hit(p) for p in self.only):
            return "includes"   # follow its include()s but drop its definitions
        return True

    def source_line(self, file, line):
        lines = self.sources.get(file)
        if lines and 1 <= line <= len(lines):
            return lines[line - 1].strip()
        return ""

    def collect(self, file, node, line=0):
        """Gather the top-level items of a file (and any included files)."""
        for s in A(node) if is_expr(node, "toplevel", "block") else [node]:
            if is_line(s):
                line = s["ln"]
                continue
            self.collect_item(file, s, line)

    def skip_marked(self, file, line):
        """True if the line before line has a '# j2f: skip' comment."""
        return any(ln == line - 1 and "j2f: skip" in txt
                   for ln, txt in self.comments.by_file.get(file, []))

    def collect_item(self, file, s, line):
        h = hd(s)
        if line and self.skip_marked(file, line) and h not in ("toplevel", "block", "module"):
            self.items.append(("comment", "Julia only (j2f: skip): " + self.source_line(file, line),
                               file, line))
            return
        if self.includes_only and h not in ("toplevel", "block", "module") \
                and not (h == "call" and call_name(s) == "include"):
            return
        if h in ("toplevel", "block"):
            self.collect(file, s, line)
        elif h == "module":
            name = A(s)[1]["s"]
            if self.module_name is None:
                self.module_name = name
            self.items.append(("comment", f"Julia module {name}", file, line))
            self.collect(file, A(s)[2], line)
        elif h == "function" or (h == "=" and is_function_lhs(A(s)[0])):
            self.collect_function(file, s, line)
        elif h == "struct":
            self.collect_struct(file, s, line)
        elif h == "const":
            inner = A(s)[0]
            if is_expr(inner, "=") and is_expr(A(inner)[0], "curly") and is_sym(A(A(inner)[0])[0]):
                # const Option{T} = Union{Nothing,T}: a parametric type alias
                lhs = A(inner)[0]
                params = [type_base_name(x) for x in A(lhs)[1:]]
                self.param_aliases[A(lhs)[0]["s"]] = (params, A(inner)[1])
                self.items.append(("comment", "Julia type alias: " + self.source_line(file, line), file, line))
            elif is_expr(inner, "=") and is_sym(A(inner)[0]) and self.is_type_expr(A(inner)[1]):
                # const DefaultFloat = Float64: a type alias
                self.type_aliases[A(inner)[0]["s"]] = A(inner)[1]
                self.items.append(("comment", "Julia type alias: " + self.source_line(file, line), file, line))
            elif is_expr(inner, "=") and is_sym(A(inner)[0]) and dict_pairs(A(inner)[1]) is not None:
                # const D = Dict(k1 => v1, ...): see dict_const
                jn = A(inner)[0]["s"]
                self.dict_consts[jn] = dict_pairs(A(inner)[1])
                self.items.append(("comment", f"Julia Dict constant {jn}: its lookups D[k] are "
                                   f"translated where they are used", file, line))
            elif is_expr(inner, "=") and is_sym(A(inner)[0]):
                jn = A(inner)[0]["s"]
                self.consts[jn] = [None, A(inner)[1], file, line]
                self.items.append(("const", jn, file, line))
            else:
                self.items.append(("todo", "unsupported const", file, line))
        elif h == "macro":
            self.items.append(("comment", "Julia macro definition (not translated): "
                               + self.source_line(file, line), file, line))
        elif h in ("using", "import", "export", "public"):
            self.items.append(("comment", "Julia: " + self.source_line(file, line), file, line))
        elif h == "abstract":
            name_node = A(s)[0]
            parent = None
            if is_expr(name_node, "<:"):
                name_node, parent = A(name_node)
                parent = type_base_name(parent)
            jname = type_base_name(name_node)
            if jname is None:
                self.items.append(("todo", "abstract type: " + self.source_line(file, line), file, line))
                return
            ab = Abstract(jname, parent, line, file)
            self.abstracts[jname] = ab
            self.items.append(("abstract", ab, file, line))
        elif h == "macrocall":
            m = qname(A(s)[0]) or ""
            if m in ("@doc", "Core.@doc") or m == "@doc":
                rest = [a for a in A(s)[1:] if not is_line(a)]
                if len(rest) >= 2:
                    doc = rest[0] if is_str(rest[0]) else None
                    if doc:
                        self.items.append(("doc", doc, file, line))
                    self.collect_item(file, rest[1], line)
                return
            if m in STRIP_MACROS or m in ("@kwdef", "Base.@kwdef"):
                rest = [a for a in A(s)[1:] if not is_line(a)]
                self.collect_item(file, rest[0], line)
                return
            if m == "@enum":
                self.collect_enum(file, [a for a in A(s)[1:] if not is_line(a)], line)
                return
            self.script.append((file, line, s))
            self.items.append(("script", s, file, line))
        elif h == "call" and call_name(s) == "include":
            arg = A(s)[1]
            static = static_path(arg)
            if static is not None:
                arg = static
            if is_str(arg):
                sub = Path(file).parent / arg
                w = self.wanted(sub)
                if not w:
                    self.items.append(("comment", f"skipped include(\"{arg}\")", file, line))
                    return
                key, ast = self.load(sub)
                saved = self.includes_only
                self.includes_only = (w == "includes")
                if not self.includes_only:
                    self.items.append(("comment", f"included from {arg}", key, 0))
                self.collect(key, ast)
                self.includes_only = saved
            else:
                self.items.append(("todo", "include with computed path", file, line))
        else:
            self.script.append((file, line, s))
            self.items.append(("script", s, file, line))

    def returns_nothing(self, v, p=None):
        """True if v is a call of package procedures that all return nothing,
        or (in procedure p) of an untyped argument that p elsewhere calls as a
        statement (a callback such as updateFcn)."""
        name = call_name(v)
        if p is not None and name and is_sym(A(v)[0]) and any(
                prm.jname == name and prm.tynode is None for prm in p.params):
            stmts = [x for x in walk(p.body) if is_expr(x, "block")]
            return any(call_name(st) == name and st is not v
                       for b in stmts for st in A(b))
        ms = self.procs.get(name) if name else None
        return bool(ms) and all(m.kind == "subroutine" and not m.n_out and m.ret_param is None
                                for m in ms)

    def monomorphize(self, name, params, body):
        """For an argument declared Union{A{T}, B{T}, ...} of structs whose
        fields the body uses: (argument index, the member structs that have
        those fields). Each gets its own method (a Fortran value of the common
        ancestor type would not have the fields)."""
        for k, prm in enumerate(params):
            tn = prm.tynode
            if not (is_expr(tn, "curly") and qname(A(tn)[0]) == "Union"):
                continue
            members = [type_base_name(t) for t in A(tn)[1:] if not is_sym(t, "Nothing")]
            if len(members) < 2 or not all(m in self.structs for m in members):
                continue
            used = {A(x)[1]["q"]["s"] for x in walk(body)
                    if field_access(x) and is_sym(A(x)[0], prm.jname)}
            if not used:
                continue
            have = [m for m in members if used <= {f for f, _ in self.structs[m].fields}]
            if have:
                return k, have
        return None

    def is_builtin_name(self, name):
        """True for a Base/LinearAlgebra function the translator handles itself
        (a package method of it, such as length(cones::CompositeCone), extends it)."""
        return (hasattr(self, "f_" + BUILTIN_ALIASES.get(name, name).replace("!", "_b"))
                or name in ELEMENTAL_MATH or name in HOF_NAMES or name in STATEMENT_CALLS
                or name in STATEMENT_BUILTINS or name in ("getindex", "setindex!", "iterate",
                                                          "show", "eltype", "isempty"))

    def use_user_method(self, ctx, name, pos):
        """Whether a call of name goes to the package's own methods. Methods
        that extend a Base function apply only when the first argument has a
        type they are defined for; other calls use the built-in translation."""
        ms = self.procs.get(name)
        if not ms:
            return False
        def extends(m):
            # Base.f(...) always; an unqualified method of a built-in name only
            # when it is defined for one of the package's own types
            return m.extends_qualified or (m.builtin_name and self.first_arg_type(m) is not None)
        if not all(extends(m) for m in ms):
            return True
        if not pos:
            return False
        t = self.expr(ctx, pos[0]).ty
        if t.base != "derived" or t.rank != 0:
            return False
        anc = type_ancestors(t.dname)
        for m in ms:
            st = self.first_arg_type(m)
            if st is not None and (st.fname in anc or t.dname in type_ancestors(st.fname)):
                return True
        return False

    def is_type_expr(self, n):
        """True if n is plainly a type: Float64, Int, LinearAlgebra.BlasInt,
        Vector{Float64}, or an earlier alias or struct."""
        name = type_base_name(n)
        if name is None:
            return False
        if is_expr(n, "curly"):
            return name in VEC_NAMES | MAT_NAMES | ARR_NAMES or name in self.structs
        return (name in FLOAT_NAMES or name in INT_NAMES or name in ("Bool", "String", "Char")
                or name in self.type_aliases or name in self.structs or name in self.abstracts)

    def collect_enum(self, file, args, line):
        """@enum Color Red Green Blue  (or with a begin ... end block):
        integer constants numbered from 0, and the enum type is an integer."""
        if not args:
            return
        tname = type_base_name(A(args[0])[0]) if is_expr(args[0], "::") else type_base_name(args[0])
        vals = []
        for a in args[1:]:
            for v in (real_stmts(a) if is_expr(a, "block") else [a]):
                if is_sym(v):
                    vals.append((v["s"], None))
                elif is_expr(v, "=") and is_sym(A(v)[0]):
                    vals.append((A(v)[0]["s"], A(v)[1]))
        self.enums[tname] = [v for v, _ in vals]
        self.type_aliases[tname] = {"s": "Int"}
        k = 0
        for v, val in vals:
            if val is not None and is_int(val):
                k = int(val["i"])
            self.consts[v] = [None, {"i": str(k)}, file, line]
            self.items.append(("const", v, file, line))
            k += 1

    def collect_function(self, file, s, line, ctor_of=None):
        sig, body = A(s)[0], (A(s)[1] if len(A(s)) > 1 else None)
        if body is None:
            self.items.append(("comment", "Julia: " + self.source_line(file, line), file, line))
            return
        sig0 = sig
        while is_expr(sig0, "where", "::"):
            sig0 = A(sig0)[0]
        if is_expr(sig0, "call") and qname(A(sig0)[0]) in self.replace:
            nm = qname(A(sig0)[0])
            self.items.append(("comment", f"Julia {nm} is replaced by {self.replace[nm]} "
                               f"(--replace)", file, line))
            return
        where = {}
        ret_note = None
        while is_expr(sig, "where", "::"):
            if hd(sig) == "where":
                for w in A(sig)[1:]:
                    self.add_where(where, w)
            else:
                ret_note = A(sig)[1]
            sig = A(sig)[0]
        if not is_expr(sig, "call"):
            self.items.append(("todo", "unsupported function form: " + self.source_line(file, line), file, line))
            return
        fn = A(sig)[0]
        if is_expr(fn, "::") and len(A(fn)) == 2 and type_base_name(A(fn)[1]) in self.structs:
            # (f::Affine)(x) = ...: a callable struct, call_Affine(f, x)
            tn = type_base_name(A(fn)[1])
            self.callable_structs = getattr(self, "callable_structs", set()) | {tn}
            new_sig = {"h": "call", "a": [{"s": f"call_{tn}"}, fn] + A(sig)[1:]}
            self.collect_function(file, {"h": hd(s), "a": [rewrap_signature(A(s)[0], new_sig), body]}, line)
            return
        name = qname(fn) if not is_expr(fn, "curly") else qname(A(fn)[0])
        if name is None or (is_expr(fn, ".") and qname(fn) != name) or is_expr(fn, "::"):
            self.items.append(("todo", "method on a qualified name or callable object: "
                               + self.source_line(file, line), file, line))
            return
        if (is_expr(fn, ".") or is_sym(fn)) and name in FORTRAN_OPERATORS and any(
                type_base_name(A(a)[1] if len(A(a)) == 2 else A(a)[0]) in self.structs
                for a in A(sig)[1:] if is_expr(a, "::")):
            # Base.:+(p::Point, q::Point): a function behind interface operator(+)
            fop, word = FORTRAN_OPERATORS[name]
            n0 = len(self.procs.get(f"op_{word}", []))
            self.collect_function(file, {"h": hd(s), "a": [rename_callee(A(s)[0], f"op_{word}"), body]}, line)
            for p in self.procs.get(f"op_{word}", [])[n0:]:
                p.operator = fop
                self.op_overloads = getattr(self, "op_overloads", {})
                self.op_overloads.setdefault(fop, []).append(p)
            return
        if is_expr(fn, ".") and name in OPS:
            self.items.append(("comment", f"Julia method of the operator {jstr(fn)}: not "
                               f"translated (operators are translated directly)", file, line))
            return
        if is_expr(fn, "."):
            self.items.append(("comment", f"Julia method of {jstr(fn)}: used only for "
                               f"arguments of the types it is defined for", file, line))
        # X(args...) = X{Float64}(args...) (and with ; kwargs...): calls of X
        # go to X's own constructors
        sargs = [a for a in A(sig)[1:] if not is_expr(a, "parameters")]
        rs0 = real_stmts(body) if is_expr(body, "block") else [body]
        if sargs and all(is_expr(a, "...") for a in sargs) and len(rs0) == 1:
            r0 = A(rs0[0])[0] if is_expr(rs0[0], "return") else rs0[0]
            if is_expr(r0, "call") and is_expr(A(r0)[0], "curly") and type_base_name(A(r0)[0]) == name:
                self.items.append(("comment", "Julia outer constructor (only sets the type "
                                   "parameter): " + self.source_line(file, line), file, line))
                return
        params = []
        kwsplat = None
        for a in A(sig)[1:]:
            if is_expr(a, "parameters"):
                for p in A(a):
                    if is_expr(p, "...") and is_sym(A(p)[0]):
                        kwsplat = A(p)[0]["s"]     # ; kwargs...: see drop_kwsplat
                        continue
                    params.append(make_param(p, keyword=True))
            else:
                params.append(make_param(a))
        if kwsplat is not None:
            body = drop_kwsplat(body, kwsplat)
        params = [q for q in params if q is None or not q.keyword] + \
            [q for q in params if q is not None and q.keyword]
        if any(p is None for p in params):
            self.items.append(("todo", "unsupported parameter list: " + self.source_line(file, line), file, line))
            return
        if not is_expr(body, "block"):
            body = {"h": "block", "a": [{"ln": line}, body]}
        if ctor_of is None and name in self.structs:
            ctor_of = self.structs[name]
            # Name(a, b) = Name{T}(a, b) only supplies the type parameter,
            # which the translation fixes anyway: drop it
            rs = real_stmts(body)
            if len(rs) == 1:
                r = A(rs[0])[0] if is_expr(rs[0], "return") else rs[0]
                if is_expr(r, "call") and is_expr(A(r)[0], "curly") \
                        and type_base_name(A(r)[0]) == name \
                        and [jstr(a) for a in A(r)[1:]] == [q.jname for q in params]:
                    self.items.append(("comment", "Julia outer constructor (only sets the type "
                                       "parameter): " + self.source_line(file, line), file, line))
                    return
        mono = self.monomorphize(name, params, body)
        if mono is not None:
            k, members = mono
            for jn in members:
                ps = [copy.copy(q) for q in params]
                ps[k].tynode = {"s": jn}
                pm = Proc(name, ps, body, where, line, file)
                pm.ctor_of = None
                pm.extends_qualified = False
                pm.builtin_name = False
                self.procs.setdefault(name, []).append(pm)
                self.items.append(("proc", pm, file, line))
            return
        p = Proc(name, params, body, where, line, file)
        p.ret_note = ret_note
        p.ctor_of = ctor_of
        p.extends_qualified = is_expr(fn, ".") and ctor_of is None
        p.builtin_name = self.is_builtin_name(name) and ctor_of is None
        self.procs.setdefault(name, []).append(p)
        self.items.append(("proc", p, file, line))

    def add_where(self, where, w):
        if is_expr(w, "curly") or is_expr(w, "braces"):
            for x in A(w):
                self.add_where(where, x)
            return
        if is_sym(w):
            where[w["s"]] = where_param_guess(w["s"])
        elif is_expr(w, "<:"):
            nm = A(w)[0]["s"] if is_sym(A(w)[0]) else None
            if nm:
                where[nm] = self.type_of_typenode(A(w)[1], {}) or REAL
                if where[nm].base not in ("real", "integer", "logical", "complex"):
                    where[nm] = where[nm]
        elif is_expr(w, "comparison"):
            pass

    def closures_to_structs(self):
        """A function returning x -> ... that uses the function's own
        variables (make_affine(a, b) = x -> a*x + b): the closure becomes a
        struct of those values with a callable method, as Julia implements it."""
        for name, ms in list(self.procs.items()):
            for m in list(ms):
                if m.body is None or m.ctor_of is not None:
                    continue
                rets = [r for r in walk(m.body) if is_expr(r, "return") and A(r) and is_expr(A(r)[0], "->")]
                rs = real_stmts(m.body)
                last = rs[-1] if rs else None
                lams = [A(r)[0] for r in rets] + ([last] if is_expr(last, "->") else [])
                if len(lams) != 1:
                    continue
                lam = lams[0]
                lp = lambda_parts(lam)
                if lp is None:
                    continue
                ps, body = lp
                own = {q.jname for q in m.params} | {A(x)[0]["s"] for x in walk(m.body)
                                                      if is_expr(x, "=") and is_sym(A(x)[0])}
                captured = sorted(x for x in free_symbols(body, set(ps)) if x in own)
                if not captured:
                    continue
                tn = f"Closure_{name}"
                if tn in self.structs:
                    continue
                file, line = m.file, m.line
                # the struct of captured values
                self.collect_struct(file, {"h": "struct", "a": [False, {"s": tn}, {"h": "block", "a": [
                    {"s": c} for c in captured]}]}, line)
                k = next(i for i, it in enumerate(self.items) if it[0] == "proc" and it[1] is m)
                st_item = self.items.pop()          # (collect_struct appended it)
                self.items.insert(k, st_item)
                # the function returns the struct
                ctor = {"h": "call", "a": [{"s": tn}] + [{"s": c} for c in captured]}
                for r in rets:
                    r["a"] = [ctor]
                if is_expr(last, "->"):
                    A(m.body)[A(m.body).index(last)] = {"h": "return", "a": [ctor]}
                # (f::Closure_X)(params...) = body with captured names as fields
                fsym = {"s": "#clo"}
                body2 = substitute(body, {c: {"h": ".", "a": [fsym, {"q": {"s": c}}]} for c in captured})
                body2 = substitute(body2, {"#clo": {"s": "clo"}})
                sig = {"h": "call", "a": [{"h": "::", "a": [{"s": "clo"}, {"s": tn}]}] + [{"s": q} for q in ps]}
                self.collect_function(file, {"h": "function", "a": [sig, {"h": "block", "a": [
                    {"ln": line}, body2]}]}, line)

    def collect_struct(self, file, s, line):
        mutable, name_node, body = A(s)
        where = {}
        parent = None
        if is_expr(name_node, "<:"):
            name_node, parent = A(name_node)
            parent = type_base_name(parent)
        if is_expr(name_node, "curly"):
            for w in A(name_node)[1:]:
                self.add_where(where, w)
            name_node = A(name_node)[0]
        jname = name_node["s"]
        fields = []
        defaults = {}
        ctors = []
        fline = line
        for f in stmts_of(body):
            if is_line(f):
                fline = f["ln"]
                continue
            if is_expr(f, "macrocall") and (qname(A(f)[0]) or "") in STRIP_MACROS:
                rest = [a for a in A(f)[1:] if not is_line(a)]
                f = rest[-1] if rest else f
            if is_expr(f, "::"):
                fields.append((A(f)[0]["s"], A(f)[1]))
            elif is_sym(f):
                fields.append((f["s"], None))
            elif is_expr(f, "=") and is_expr(A(f)[0], "::"):
                fn = A(A(f)[0])[0]["s"]
                fields.append((fn, A(A(f)[0])[1]))   # @kwdef default
                defaults[fn] = A(f)[1]
            elif is_expr(f, "=") and is_sym(A(f)[0]):
                fields.append((A(f)[0]["s"], None))
                defaults[A(f)[0]["s"]] = A(f)[1]
            elif is_expr(f, "function") or (is_expr(f, "=") and is_function_lhs(A(f)[0])):
                ctors.append((f, fline))
        st = Struct(jname, fields, mutable is True, where, line, file)
        st.inner_ctors = bool(ctors)
        st.parent = parent
        st.defaults = defaults
        self.structs[jname] = st
        self.items.append(("struct", st, file, line))
        for f, fl in ctors:
            self.collect_function(file, f, fl, ctor_of=st)

    # ---- types
    def abstract_ty(self, jname):
        """Type of a value declared with an abstract type: the concrete type
        if the package has only one implementation of it, else polymorphic."""
        if jname in self.sole_impl:
            return Ty("derived", 0, self.structs[self.sole_impl[jname]].fname)
        return Ty("derived", 0, self.abstracts[jname].fname, poly=True)

    def allows_nothing(self, tn):
        """True for Union{Nothing, X} or an alias such as Option{X} of it."""
        if is_expr(tn, "curly"):
            base = qname(A(tn)[0])
            if base == "Union":
                return any(is_sym(t, "Nothing") for t in A(tn)[1:])
            if base in self.param_aliases:
                ps, body = self.param_aliases[base]
                return self.allows_nothing(substitute(body, dict(zip(ps, A(tn)[1:]))))
        return False

    def find_sole_implementations(self):
        """Abstract types with exactly one concrete struct below them."""
        parent = {}
        for st in list(self.structs.values()) + list(self.abstracts.values()):
            if st.parent:
                parent[st.jname] = st.parent
        below = {}
        for st in self.structs.values():
            p = st.parent
            while p in self.abstracts:
                below.setdefault(p, []).append(st.jname)
                p = parent.get(p)
        self.sole_impl = {a: ss[0] for a, ss in below.items() if len(set(ss)) == 1}

    def type_of_typenode(self, n, where):
        """Ty for a Julia type expression, or None if unknown."""
        if n is None:
            return None
        if call_name(n) in ("eltype", "typeof", "promote_type", "float", "real", "complex", "widen"):
            return self.type_call(n, where)
        if is_sym(n):
            s = n["s"]
            if s in where:
                return where[s]
            if s in self.type_aliases:
                return self.type_of_typenode(self.type_aliases[s], where)
            if s in FLOAT_NAMES:
                return REAL
            if s in INT_NAMES:
                return INT
            if s == "Bool":
                return LOG
            if s in ("String", "AbstractString", "Symbol", "Char"):
                return STR
            if s in ("Complex", "ComplexF64", "ComplexF32"):
                return CPLX
            if s in VEC_NAMES:
                return REAL.r(1)
            if s in MAT_NAMES:
                return REAL.r(2)
            if s in RANGE_TYPES:
                self.uses_unit_range = True
                return Ty("derived", 0, "j2f_unit_range")
            if s in ("SparseMatrixCSC", "AbstractSparseMatrix"):
                self.uses_sparse = True
                return Ty("derived", 0, "sparse_csc")
            if s in ("TimerOutput", "TimerOutputs.TimerOutput"):
                self.uses_timer = True
                return TIMER
            if s in self.structs:
                return Ty("derived", 0, self.structs[s].fname)
            if s in self.abstracts:
                return self.abstract_ty(s)
            return None
        if is_expr(n, "curly"):
            base = qname(A(n)[0])
            targs = A(n)[1:]
            if base in self.param_aliases:
                ps, body = self.param_aliases[base]
                return self.type_of_typenode(substitute(body, dict(zip(ps, targs))), where)
            if base in ("Symmetric", "Hermitian") and len(targs) == 2 and is_expr(targs[1], "curly") \
                    and qname(A(targs[1])[0]) in ("SparseMatrixCSC", "AbstractSparseMatrix"):
                self.uses_sparse = True
                return Ty("derived", 0, "j2f_sym_csc")
            if base in ("Symmetric", "Hermitian") and len(targs) == 1:
                return None   # Symmetric{T} of a dense or a sparse matrix: from the calls
            if base in VEC_NAMES and targs and is_sym(targs[-1]) and targs[-1]["s"] in (
                    "String", "AbstractString", "SubString"):
                self.uses_strings = True
                return STRV
            if base in VEC_NAMES | MAT_NAMES:
                # StaticArrays put the sizes first: SVector{3,T}, MMatrix{3,3,T,9}
                eargs = [t for t in targs if not is_int(t)]
                el = self.type_of_typenode(eargs[0], where) if eargs else REAL
                rank = 1 if base in VEC_NAMES else 2
                return (el or REAL).r(rank) if (el is None or el.rank == 0) else None
            if base in ARR_NAMES:
                el = self.type_of_typenode(targs[0], where) if targs else REAL
                rank = int(targs[1]["i"]) if len(targs) > 1 and is_int(targs[1]) else 1
                return (el or REAL).r(rank)
            if base in RANGE_TYPES:
                self.uses_unit_range = True
                return Ty("derived", 0, "j2f_unit_range")
            if base in ("SparseMatrixCSC", "AbstractSparseMatrix"):
                self.uses_sparse = True
                return Ty("derived", 0, "sparse_csc")
            if base == "Complex":
                return CPLX
            if base == "Tuple" and targs and all(jstr(t) == jstr(targs[0]) for t in targs):
                # Tuple{Int,Int}: an array
                el = self.type_of_typenode(targs[0], where)
                return el.r(1) if el is not None and el.rank == 0 else None
            if base == "NTuple" and len(targs) == 2:
                el = self.type_of_typenode(targs[1], where)
                return el.r(1) if el is not None and el.rank == 0 else None
            if base == "Union":
                inner = [t for t in targs if not is_sym(t, "Nothing") and not is_sym(t, "Missing")]
                if len(inner) == 1:
                    return self.type_of_typenode(inner[0], where)
                same = {self.type_of_typenode(t, where) for t in inner}
                if len(same) == 1 and None not in same:
                    # Union{AbstractVector{T}, NTuple{3,T}}: both are vectors
                    return same.pop()
                tys = [self.type_of_typenode(t, where) for t in inner]
                if tys and all(t is not None and t.base == "derived" and t.rank == 0 for t in tys):
                    # Union{NonnegativeCone{T}, SecondOrderCone{T}}: the common ancestor
                    out = tys[0]
                    for t in tys[1:]:
                        out = unify(out, t)
                    if out.dname != tys[0].dname or len({t.dname for t in tys}) == 1:
                        return out
                return None
            if base == "Type":
                return Ty("type")
            if base == "Diagonal":
                return DIAGONAL
            if base in ("Ref", "RefValue") and targs:
                return self.type_of_typenode(targs[0], where)
            if base in self.structs:
                return Ty("derived", 0, self.structs[base].fname)
            if base in self.abstracts:
                return self.abstract_ty(base)
            return None
        if is_expr(n, "<:") and len(A(n)) == 1:
            # Vector{<:AbstractCone{T}}
            return self.type_of_typenode(A(n)[0], where)
        if is_expr(n, "."):
            return self.type_of_typenode({"s": qname(n)}, where) if qname(n) else None
        return None

    # ---- analysis
    def find_delegations(self):
        """Base.iterate(S::X) = iterate(S.f) and Base.getindex(S::X, i) = S.f[i]:
        iterating over or indexing an X means its field f."""
        for name in ("iterate", "getindex"):
            for m in list(self.procs.get(name, [])):
                st = self.first_arg_type(m)
                rs = real_stmts(m.body)
                if st is None or not rs or len(m.params) < 1:
                    continue
                e = A(rs[-1])[0] if is_expr(rs[-1], "return") else rs[-1]
                while is_expr(e, "macrocall"):
                    e = [x for x in A(e)[1:] if not is_line(x)][-1]
                x = m.params[0].jname
                f = None
                if name == "iterate" and call_name(e) == "iterate" and field_access(A(e)[1]) \
                        and is_sym(A(A(e)[1])[0], x):
                    f = A(A(e)[1])[1]["q"]["s"]
                if name == "getindex" and is_expr(e, "ref") and field_access(A(e)[0]) \
                        and is_sym(A(A(e)[0])[0], x):
                    f = A(A(e)[0])[1]["q"]["s"]
                if f is not None:
                    st.iter_field = f
                    self.procs[name].remove(m)
                    k = next(i for i, it in enumerate(self.items) if it[0] == "proc" and it[1] is m)
                    self.items[k] = ("comment", f"Julia {name} of {st.jname} delegates to its field "
                                     f"{f}: used directly", self.items[k][2], self.items[k][3])
            if name in self.procs and not self.procs[name]:
                del self.procs[name]
        for name in ("eachindex", "IndexStyle", "firstindex", "lastindex", "keys", "axes"):
            for m in list(self.procs.get(name, [])):
                st = self.first_arg_type(m)
                rs = real_stmts(m.body)
                if st is None or len(rs) != 1 or len(m.params) != 1:
                    continue
                e = A(rs[0])[0] if is_expr(rs[0], "return") else rs[0]
                if call_name(e) == name and len(A(e)) == 2 and field_access(A(e)[1]) \
                        and is_sym(A(A(e)[1])[0], m.params[0].jname):
                    st.delegates = getattr(st, "delegates", {})
                    st.delegates[name] = A(A(e)[1])[1]["q"]["s"]
                    self.procs[name].remove(m)
                    k = next(i for i, it in enumerate(self.items) if it[0] == "proc" and it[1] is m)
                    self.items[k] = ("comment", f"Julia {name} of {st.jname} delegates to its field "
                                     f"{st.delegates[name]}: used directly", self.items[k][2], self.items[k][3])
            if name in self.procs and not self.procs[name]:
                del self.procs[name]

    def setup_iterate(self, p):
        """Base.iterate(iter::X, state=init), returning (value, state) or
        nothing: a subroutine iterate(iter, state, iter_value, iter_done) that
        updates state; collect(x) and for loops over an X call it (see
        iterate_loop)."""
        sp = p.params[1]
        p.iter_protocol = True
        p.iter_init = sp.default
        sp.default = None
        if sp.tynode is None:
            d = p.iter_init
            if is_expr(d, "tuple") and all(is_int(x) for x in A(d)):
                sp.tynode = {"h": "curly", "a": [{"s": "NTuple"}, {"i": str(len(A(d)))}, {"s": "Int"}]}
            elif is_int(d):
                sp.tynode = {"s": "Int"}
        state = sp.jname
        done = {"h": "tuple", "a": [{"s": "iter_value"}, {"s": "iter_done"}]}

        def fix(n):
            if isinstance(n, list):
                return [fix(x) for x in n]
            if not isinstance(n, dict) or "h" not in n:
                return n
            if is_expr(n, "->", "function"):
                return n
            if is_expr(n, "return"):
                v = A(n)[0] if A(n) else None
                if v is None or is_sym(v, "nothing"):
                    return {"h": "block", "a": [{"h": "=", "a": [{"s": "iter_done"}, True]},
                                                {"h": "return", "a": [done]}]}
                if is_expr(v, "tuple") and len(A(v)) == 2:
                    val = A(v)[0]
                    if call_name(val) == ":" and len(A(val)) == 3:
                        # a range as a value (UnitRange)
                        val = {"h": "call", "a": [{"s": "UnitRange"}] + A(val)[1:]}
                    out = [{"h": "=", "a": [{"s": "iter_value"}, val]}]
                    if not is_sym(A(v)[1], state):
                        out.append({"h": "=", "a": [{"s": state}, A(v)[1]]})
                    out += [{"h": "=", "a": [{"s": "iter_done"}, False]}, {"h": "return", "a": [done]}]
                    return {"h": "block", "a": out}
                return n
            return {**n, "a": fix(A(n))}
        p.body = fix(p.body)

    def iterate_method(self, ty):
        """The iteration-protocol method for values of type ty, if any."""
        if ty.base != "derived" or ty.rank:
            return None
        for m in self.procs.get("iterate", []):
            if getattr(m, "iter_protocol", False):
                st = self.first_arg_type(m)
                if st is not None and getattr(st, "fname", None) == ty.dname:
                    return m
        return None

    def iterate_loop(self, ctx, it, m, body_fn):
        """do ... end do calling m (an iteration-protocol iterate) on it:
        body_fn(value E) emits the loop body."""
        if not is_simple_designator(it.code):
            tv = ctx.tmp(it.ty, "iter")
            ctx.emit(f"{tv.fname} = {it.code}")
            it = E(tv.fname, it.ty)
        dctx = Ctx(self, None, True)
        init = self.expr(dctx, m.iter_init)
        sv = ctx.tmp(m.params[1].ty if m.params[1].ty is not None and m.params[1].ty.known else init.ty,
                     "state")
        vt = m.out_tys[0] if m.out_tys and m.out_tys[0] is not None else UNK
        vv = ctx.tmp(vt, "value")
        dv = ctx.tmp(LOG, "done")
        ctx.emit(f"{sv.fname} = {init.code}")
        ctx.emit("do")
        ctx.ind += 1
        ctx.emit(f"call {m.fname}({it.code}, {sv.fname}, {vv.fname}, {dv.fname})")
        ctx.emit(f"if ({dv.fname}) exit")
        body_fn(E(vv.fname, vt))
        ctx.ind -= 1
        ctx.emit("end do")

    def find_sym_aliases(self):
        """A struct field set (in its constructor) to Symmetric(X) where X is
        given to another field: the field is a view of that field's matrix."""
        for ms in self.procs.values():
            for m in ms:
                st = m.ctor_of
                if st is None:
                    continue
                syms = {A(x)[0]["s"]: A(A(x)[1])[1] for x in walk(m.body)
                        if is_expr(x, "=") and is_sym(A(x)[0]) and call_name(A(x)[1]) in ("Symmetric", "Hermitian")
                        and len(A(A(x)[1])) >= 2}
                for x in walk(m.body):
                    if call_name(x) != "new":
                        continue
                    args = A(x)[1:]
                    fields = [f for f, _ in st.fields]
                    for k, a in enumerate(args):
                        if k < len(fields) and is_sym(a) and a["s"] in syms and is_sym(syms[a["s"]]):
                            src = syms[a["s"]]["s"]
                            g = next((fields[j] for j, b in enumerate(args) if j < len(fields)
                                      and is_sym(b, src)), None)
                            if g is not None:
                                st.sym_alias = getattr(st, "sym_alias", {})
                                st.sym_alias[fields[k]] = g

    def drop_diagonal_duplicates(self):
        """f(M::Diagonal, v) next to f(x::AbstractVector, v): a Diagonal is
        stored as its diagonal vector, so the two would have the same Fortran
        signature; the vector method serves both."""
        for name, ms in self.procs.items():
            for m in list(ms):
                pos = [q for q in m.params if not q.keyword]
                dk = [k for k, q in enumerate(pos) if type_base_name(q.tynode) == "Diagonal"]
                if not dk:
                    continue
                for other in ms:
                    op = [q for q in other.params if not q.keyword]
                    if other is m or len(op) != len(pos):
                        continue
                    if all((type_base_name(op[k].tynode) in VEC_NAMES) if k in dk
                           else jstr(op[k].tynode) == jstr(pos[k].tynode) for k in range(len(pos))):
                        ms.remove(m)
                        k = next(i for i, it in enumerate(self.items) if it[0] == "proc" and it[1] is m)
                        self.items[k] = ("comment", f"Julia method of {name} for a Diagonal matrix: the "
                                         f"vector method serves it (a Diagonal is stored as its diagonal)",
                                         self.items[k][2], self.items[k][3])
                        break

    def find_globals(self):
        """Script variables that functions use: Julia globals, declared in the
        module (a function reads them, or assigns them after 'global x')."""
        script_assigned = set()
        for _, _, st in self.script:
            for x in walk(st):
                if is_expr(x, "=", "+=", "-=", "*=", "/=") and is_sym(A(x)[0]):
                    script_assigned.add(A(x)[0]["s"])
                if is_expr(x, "tuple") and False:
                    pass
            if is_expr(st, "=") and is_expr(A(st)[0], "tuple"):
                script_assigned.update(t["s"] for t in A(A(st)[0]) if is_sym(t))
        self.module_vars = set()
        for ms in self.procs.values():
            for m in ms:
                if m.body is None:
                    continue
                declared = {a["s"] for x in walk(m.body) if is_expr(x, "global")
                            for a in [A(x)[0] if is_expr(A(x)[0], "+=", "-=", "*=", "/=", "=") else None,
                                      A(x)[0]] if a is not None and is_sym(a)}
                declared |= {A(A(x)[0])[0]["s"] for x in walk(m.body) if is_expr(x, "global")
                             and is_expr(A(x)[0], "=", "+=", "-=", "*=", "/=") and is_sym(A(A(x)[0])[0])}
                assigned = set()
                for x in walk(m.body):
                    if is_expr(x, "=", "+=", "-=", "*=", "/=", "^=", "\u00f7="):
                        t = A(x)[0]
                        if is_sym(t):
                            assigned.add(t["s"])
                        elif is_expr(t, "tuple"):
                            assigned.update(y["s"] for y in walk(t) if is_sym(y))
                        elif is_expr(t, "::") and is_sym(A(t)[0]):
                            assigned.add(A(t)[0]["s"])
                    if is_expr(x, "local"):
                        assigned.update(y["s"] for y in walk(x) if is_sym(y))
                assigned -= {A(x)[0]["s"] for x in walk(m.body) if is_expr(x, "global") and is_sym(A(x)[0])}
                params = {q.jname for q in m.params}
                used = {x["s"] for x in walk(m.body) if is_sym(x)}
                g = ((used & script_assigned) - assigned - params - set(self.procs) - set(self.consts)) | \
                    (declared & script_assigned)
                g = {n for n in g if n not in self.structs and n not in self.abstracts}
                m.globals = g
                self.module_vars |= g

    def setup(self):
        self.find_globals()
        self.drop_diagonal_duplicates()
        self.find_sole_implementations()
        self.find_delegations()
        self.find_sym_aliases()
        names = set()
        for name, st in self.structs.items():
            names.add(st.fname.lower())
        for name, ab in self.abstracts.items():
            names.add(ab.fname.lower())
            names.add(box_name(ab.fname).lower())
        # type hierarchy
        TYPE_PARENT.clear()
        for st in list(self.structs.values()) + list(self.abstracts.values()):
            if st.parent in self.abstracts:
                TYPE_PARENT[st.fname] = self.abstracts[st.parent].fname
        abstract_fnames = {ab.fname for ab in self.abstracts.values()}
        for name, methods in sorted(self.procs.items(), key=lambda kv: kv[0].startswith("_")):
            base = translit(name.lstrip("_") or name)
            if name.startswith("_") and (base.lower() in names or
                                         translit(name.lstrip("_")) in [translit(n) for n in self.procs if n != name]):
                base += "_impl"
            if base.lower() in FORTRAN_AVOID or base.lower() in names:
                base += "_jl"
            if name.endswith("!") and name[:-1] in self.procs:
                base += "_inplace"
            # methods dispatching on the first argument within a type hierarchy
            fam_methods, plain = [], []
            for m in methods:
                st = self.first_arg_type(m)
                if st is not None and type_ancestors(st.fname)[-1] in abstract_fnames:
                    m.self_type = st.fname
                    m.self_jname = st.jname
                    fam_methods.append(m)
                else:
                    plain.append(m)
            # bindings need one signature: keep the methods with the most common
            # number of arguments (a placeholder method for the abstract type
            # often has an outdated argument list) ...
            if fam_methods:
                counts = {}
                for m in fam_methods:
                    counts.setdefault(len([q for q in m.params if not q.keyword]), []).append(m)
                keep = max(counts.values(), key=lambda g: (len(g), any(
                    m.self_type not in abstract_fnames for m in g)))
                plain_extra = [m for m in fam_methods if m not in keep]
                fam_methods = keep
                plain = plain + plain_extra
            # ... and one method per type (two methods for one type are overloads)
            selfs = [m.self_type for m in fam_methods]
            if len(set(selfs)) != len(selfs):
                plain = plain + fam_methods
                fam_methods = []
            roots = {type_ancestors(m.self_type)[-1] for m in fam_methods}
            if len(fam_methods) >= 2 and len(roots) == 1:
                fam = Family(name, base, roots.pop())
                fam.methods = fam_methods
                self.families[name] = fam
                for m in fam_methods:
                    m.family = fam
                    m.fname = f"{base}_{translit(m.self_jname)}"
                    names.add(m.fname.lower())
                if not any(m.self_type == fam.root for m in fam_methods):
                    root_j = next(ab.jname for ab in self.abstracts.values() if ab.fname == fam.root)
                    fam.stub = f"{base}_{translit(root_j)}"
                    names.add(fam.stub.lower())
            else:
                plain = methods
            if len(plain) == 1:
                plain[0].fname = base
                names.add(base.lower())
            elif plain:
                names.add(base.lower())
                for k, m in enumerate(plain, 1):
                    m.fname = f"{base}_{k}"
                    m.generic = base
                    names.add(m.fname.lower())
            for m in plain:
                if getattr(m, "type_suffix", None):
                    # a clone for one binding of a ::Type{Z} argument: the
                    # calls name it (the clones have the same arguments)
                    m.fname, m.generic = f"{base}_{m.type_suffix}", None
                    names.add(m.fname.lower())
        for jn, c in self.consts.items():
            fn = translit(jn)
            if fn.lower() in FORTRAN_AVOID or fn.lower() in names:
                fn += "_c"
            c[0] = fn
            names.add(fn.lower())
        if self.module_name is None:
            stem = translit(Path(self.main_file).stem)
            self.module_name = stem + "_mod"
        else:
            self.module_name = translit(self.module_name)
            if self.module_name.lower() in names:
                self.module_name += "_mod"
        names.add(self.module_name.lower())
        names.update({"dp", "j2f_sign", "j2f_isign", "j2f_cumsum", "j2f_range",
                      "j2f_fld", "j2f_cld", "sparse_csc", "pi", "discard_"})
        self.global_lower = names
        for st in [o for k, o, f, l in self.items if k == "struct"]:
            st.optional = set()
            for fj, tn in st.fields:
                t = self.type_of_typenode(tn, st.where)
                if fj in getattr(st, "sparse_fields", ()):
                    t = Ty("derived", 0, "sparse_csc")   # AbstractMatrix given sparse values
                st.ftys[fj] = t if t is not None else UNK
                if t is not None and t.base in ("derived", "real", "integer", "logical") \
                        and t.rank == 0 and not t.poly and self.allows_nothing(tn):
                    st.optional.add(fj)     # stored as an allocatable component
                fn = translit(fj)
                if fn.lower() in FORTRAN_AVOID:
                    fn += "_"
                st.fnames[fj] = fn
        for methods in self.procs.values():
            for p in methods:
                self.setup_proc(p)
        # a function whose only returned values are calls of procedures that
        # return nothing (update_Hs ends with use_dual_scaling(K, mu)) returns
        # nothing too
        changed = True
        while changed:
            changed = False
            for methods in self.procs.values():
                for p in methods:
                    if p.kind != "function":
                        continue
                    vals = [A(r)[0] for r in walk(p.body) if is_expr(r, "return") and A(r)
                            and A(r)[0] is not None and not is_sym(A(r)[0], "nothing")]
                    if vals and all(self.returns_nothing(v, p) for v in vals):
                        p.kind = "subroutine"
                        p.result_jname = None
                        changed = True
                        continue
                    # f!(x, y) whose value is g!(x, ...) for a g! that returns
                    # its argument: f! returns its own argument x
                    if vals and p.jname.endswith("!"):
                        pnames = [q.jname for q in p.params]
                        ks = set()
                        for v in vals:
                            cn = call_name(v)
                            ms = self.procs.get(cn) if cn else None
                            rp = {m.ret_param for m in ms} if ms else {None}
                            vpos = split_call_args(v)[0] if ms else []
                            if len(rp) != 1 or None in rp or rp.pop() >= len(vpos):
                                ks = None
                                break
                            a0 = vpos[next(iter({m.ret_param for m in ms}))]
                            if not is_sym(a0) or a0["s"] not in pnames:
                                ks = None
                                break
                            ks.add(pnames.index(a0["s"]))
                        if ks and len(ks) == 1:
                            p.kind = "subroutine"
                            p.ret_param = ks.pop()
                            p.result_jname = None
                            changed = True
        # a method that returns nothing (typically a placeholder for the
        # abstract type whose body only raises an error) becomes a function
        # when the other methods of its family return a value
        for fname_j, fam in list(self.families.items()):
            outs = {m.n_out for m in fam.methods if m.n_out}
            if len(outs) > 1:
                # Dsigns returns 2 values for one type and 3 for another: no
                # common signature, so plain procedures under a generic name
                del self.families[fname_j]
                for m in fam.methods:
                    m.family = None
                    m.generic = fam.binding
        groups = [fam.methods for fam in self.families.values()]
        # (and likewise the specific procedures of one generic interface,
        # which must be all functions or all subroutines)
        by_generic = {}
        for ms in self.procs.values():
            for m in ms:
                if m.generic:
                    by_generic.setdefault(m.generic, []).append(m)
        groups.extend(by_generic.values())
        for ms in groups:
            # methods returning several values next to placeholders returning
            # nothing: give the placeholders the same output arguments
            nouts = {m.n_out for m in ms if m.n_out}
            if len(nouts) == 1:
                n = nouts.pop()
                for m in ms:
                    if m.kind == "subroutine" and not m.n_out and m.ret_param is None:
                        m.n_out = n
                        m.out_names = [None] * n
                if len({tuple(m.out_names) for m in ms}) > 1:
                    # overriding procedures need the same argument names: out1, out2, ...
                    for m in ms:
                        m.out_names = [None] * len(m.out_names)
            kinds = {m.kind for m in ms}
            if kinds == {"function", "subroutine"}:
                subs = [m for m in ms if m.kind == "subroutine"]
                if all(not m.n_out and m.ret_param is None for m in subs):
                    for m in subs:
                        m.kind = "function"
                        m.result_jname = None

    def ty_from_info(self, d):
        """Ty for a type description from jl_infer_types.jl, or None."""
        if not d:
            return None
        k, name = d.get("k"), d.get("name", "")
        if k == "real":
            return REAL
        if k == "integer":
            return INT
        if k == "logical":
            return LOG
        if k == "complex":
            return CPLX
        if k == "string":
            return STR
        if k == "diagonal":
            return DIAGONAL
        if k == "array":
            el = self.ty_from_info(d.get("elem"))
            if el is None or el.rank:
                return None
            return el.r(d.get("rank", 1))
        if k == "struct":
            if name in self.structs:
                return Ty("derived", 0, self.structs[name].fname)
            if name == "SparseMatrixCSC":
                self.uses_sparse = True
                return Ty("derived", 0, "sparse_csc")
            if name == "SymmetricSparse":
                self.uses_sparse = True
                return Ty("derived", 0, "j2f_sym_csc")
            return None
        if k == "abstract":
            # Any, Number, AbstractArray ... say nothing: leave the type to a
            # concrete specialization or to the other rules
            if name in self.abstracts:
                return self.abstract_ty(name)
            if name in ("AbstractFloat", "Real"):
                return REAL
            if name in ("Integer", "Signed", "Unsigned"):
                return INT
            return None
        if k == "function":
            fn = name.lstrip("#")
            if fn in self.procs:
                return Ty("function", 0, self.procs[fn][0].fname)
        return None

    def apply_inferred(self, p):
        """Use the types Julia inferred (--infer) for p's untyped arguments
        and for its local variables."""
        entries = self.inferred.get(p.jname, [])
        if not entries:
            return
        same_line = [e for e in entries if e["line"] == p.line]
        entries = same_line or entries
        pnames = {q.jname for q in p.params}

        def best(tys):
            # abstract types say nothing (ty_from_info gives None for them);
            # among the rest a struct type wins over an array view of it
            # (a sparse matrix also appears as an AbstractMatrix)
            tys = [t for t in tys if t is not None]
            derived = [t for t in tys if t.base == "derived"]
            out = None
            for t in (derived or tys):
                out = unify(out, t)
            return out
        for prm in p.params:
            if prm.declared and prm.ty is not None and prm.ty.base != "type":
                continue
            tys = [self.ty_from_info(a[1]) for e in entries for a in e["args"] if a[0] == prm.jname]
            numeric = {t.base for t in tys if t is not None and t.base in ("real", "integer", "logical")}
            if len(numeric) > 1:
                # specializations for several element types (permute!(x, ...)
                # with Float64 and with Int vectors): leave the argument
                # untyped, so that one procedure is made per call-site type
                continue
            t = best(tys)
            if t is not None:
                prm.ty, prm.declared = t, True
        p.inferred_locals = {}
        for e in entries:
            for nm, d in e.get("locals", []):
                if nm in pnames:
                    continue
                t = self.ty_from_info(d)
                if t is not None:
                    p.inferred_locals[nm] = unify(p.inferred_locals.get(nm), t)
        p.local_tys.update(p.inferred_locals)

    def const_int(self, n):
        """The value of an integer expression made of literals, + - * and
        fieldcount(S) for a package struct S, else None."""
        if is_int(n):
            return int(n["i"])
        if call_name(n) == "fieldcount" and len(A(n)) == 2:
            st = self.structs.get(type_base_name(A(n)[1]))
            return len(st.fields) if st is not None else None
        if call_name(n) in ("+", "-", "*") and len(A(n)) >= 2:
            vs = [self.const_int(x) for x in A(n)[1:]]
            if None in vs:
                return None
            if len(vs) == 1:
                return -vs[0] if call_name(n) == "-" else vs[0]
            r = vs[0]
            for v in vs[1:]:
                r = r + v if call_name(n) == "+" else (r - v if call_name(n) == "-" else r * v)
            return r
        return None

    def splat_items(self, n, body, depth=0):
        """The items of x... when they are known here: a tuple literal,
        ntuple(i -> c, n) with a constant n, or a local assigned one."""
        if depth > 5:
            return None
        if is_expr(n, "tuple"):
            out = []
            for x in A(n):
                if is_expr(x, "..."):
                    items = self.splat_items(A(x)[0], body, depth + 1)
                    if items is None:
                        return None
                    out.extend(items)
                else:
                    out.append(x)
            return out
        if call_name(n) == "ntuple" and len(A(n)) == 3 and is_expr(A(n)[1], "->"):
            cnt = self.const_int(A(n)[2])
            lam = A(n)[1]
            rs = real_stmts(A(lam)[1])
            if cnt is None or len(rs) != 1:
                return None
            pnames = {jstr(x) for x in (A(A(lam)[0]) if is_expr(A(lam)[0], "tuple") else [A(lam)[0]])}
            if any(is_sym(x) and x["s"] in pnames for x in walk(rs[0])):
                return None
            return [copy.deepcopy(rs[0]) for _ in range(cnt)]
        if is_sym(n):
            asg = [x for x in walk(body) if is_expr(x, "=") and is_sym(A(x)[0], n["s"])]
            if len(asg) == 1:
                return self.splat_items(A(asg[0])[1], body, depth + 1)
        return None

    def expand_splats(self, body):
        """f(xs...) with xs's items known: f(x1, x2, ...)."""
        def fix(n):
            if isinstance(n, list):
                return [fix(x) for x in n]
            if not isinstance(n, dict) or "h" not in n:
                return n
            a = [fix(x) for x in A(n)]
            if hd(n) == "call" and any(is_expr(x, "...") for x in a[1:]):
                out = [a[0]]
                for x in a[1:]:
                    items = self.splat_items(A(x)[0], body) if is_expr(x, "...") else None
                    if items is None:
                        out.append(x)
                    else:
                        out.extend(items)
                a = out
            return {**n, "a": a}
        return fix(body)

    def setup_proc(self, p):
        if any(is_expr(x, "...") for x in walk(p.body)):
            p.body = self.expand_splats(p.body)
        # SparseMatrixCSC{T,Ti}: Ti is the index type
        for prm in p.params:
            for x in walk(prm.tynode) if prm.tynode is not None else []:
                if is_expr(x, "curly") and qname(A(x)[0]) in ("SparseMatrixCSC", "AbstractSparseMatrix") \
                        and len(A(x)) >= 3 and is_sym(A(x)[2]) and A(x)[2]["s"] in p.where:
                    p.where[A(x)[2]["s"]] = INT
        # f(::Type{Z}, x): Z is bound from the calls (a type, not a value) and
        # the argument is dropped from the Fortran procedure
        if not hasattr(p, "type_params"):
            p.type_params = []
            keep = []
            k = 0
            for prm in p.params:
                tn = prm.tynode
                z = None
                if not prm.keyword and is_expr(tn, "curly") and qname(A(tn)[0]) == "Type" \
                        and len(A(tn)) == 2:
                    if is_sym(A(tn)[1]):
                        z = A(tn)[1]["s"]       # ::Type{T}
                    elif is_expr(A(tn)[1], "<:"):
                        z = prm.jname           # T::Type{<:AbstractFloat}
                elif not prm.keyword and is_sym(tn, "Type") and not prm.jname.startswith("unused_"):
                    z = prm.jname               # T::Type
                if z is not None:
                    p.type_params.append((k, z))
                    p.where.setdefault(z, REAL)
                    if z != prm.jname:
                        p.where.setdefault(prm.jname, p.where[z])
                else:
                    keep.append(prm)
                if not prm.keyword:
                    k += 1
            p.params = keep
        for prm in p.params:
            if type_base_name(prm.tynode) == "Function":
                prm.tynode = None
            t = self.type_of_typenode(prm.tynode, p.where)
            if t is not None and t.base != "type" and type_base_name(prm.tynode) in WEAK_MATRIX \
                    and t.rank == 2:
                # AbstractMatrix: dense unless the calls pass a sparse matrix
                prm.ty, prm.declared = t, False
            elif t is not None and t.base != "type":
                prm.ty, prm.declared = t, True
            elif t is not None and t.base == "type":
                prm.ty, prm.declared = Ty("type"), True
        if self.inferred:
            self.apply_inferred(p)
        rs = real_stmts(p.body)
        if rs and not p.jname.endswith("!") and is_expr(rs[-1], "=") and is_sym(A(rs[-1])[0]) \
                and not is_function_lhs(A(rs[-1])[0]):
            # a function whose last statement is x = e returns that value
            A(p.body).append({"h": "return", "a": [A(rs[-1])[0]]})
        if rs and not p.jname.endswith("!") and is_expr(rs[-1], "if"):
            x = if_assigned_var(rs[-1])
            if x is not None:
                # the value of an if-chain whose every branch ends with x = ...
                A(p.body).append({"h": "return", "a": [{"s": x}]})
        add_implicit_return(p.body, top=True)
        if p.jname == "iterate" and getattr(p, "extends_qualified", False) and len(p.params) == 2 \
                and self.first_arg_type(p) is not None and p.params[1].default is not None \
                and not getattr(p, "iter_protocol", False):
            self.setup_iterate(p)
        for r in walk(p.body):
            if is_expr(r, "return") and A(r) and call_name(A(r)[0]) == "ErrorException":
                # returning (not throwing) an ErrorException: Clarabel uses it
                # to mark code that should not be reached
                r["h"], r["a"] = "call", [{"s": "error"}] + A(A(r)[0])[1:]
            if is_expr(r, "return") and A(r) and is_expr(A(r)[0], "tuple") and A(A(r)[0]) \
                    and all(is_num_literal(x) for x in A(A(r)[0])):
                # a tuple of constants (Dsigns(::SOCExpansionMap) = (-1,1)): an array
                r["a"] = [{"h": "vect", "a": A(A(r)[0])}]
        rets = [r for r in walk(p.body) if is_expr(r, "return")]
        vals = [A(r)[0] if A(r) else None for r in rets]
        vals = [v for v in vals if v is not None and not is_sym(v, "nothing")]
        pnames = [prm.jname for prm in p.params]
        if not vals:
            p.kind = "subroutine"
            return
        if all(is_sym(v) and v["s"] in pnames for v in vals) and len({v["s"] for v in vals}) == 1 \
                and (p.jname.endswith("!") or vals[0]["s"] in mutation_info(p.body, self)[0]):
            # f!(x) returning x (or f(v, ...) that fills v and returns it)
            p.kind = "subroutine"
            p.ret_param = pnames.index(vals[0]["s"])
            return
        tuples = [v for v in vals if is_expr(v, "tuple")]
        if getattr(p, "option_result", False) or (
                not tuples and any(A(r) and is_sym(A(r)[0], "nothing") for r in rets)
                and not p.jname.endswith("!") and getattr(p, "ctor_of", None) is None):
            # returns nothing or a value (try_presolver): the value is an
            # allocatable output argument, unallocated for nothing
            p.option_result = True
            for r in rets:
                if A(r) and A(r)[0] is not None and not is_sym(A(r)[0], "nothing") \
                        and not (is_expr(A(r)[0], "tuple") and len(A(A(r)[0])) == 1):
                    r["a"] = [{"h": "tuple", "a": [A(r)[0]]}]
            p.kind = "subroutine"
            p.n_out = 1
            p.out_names = [None]
            return
        if tuples:
            p.kind = "subroutine"
            n = len(A(tuples[0]))
            p.n_out = n
            names = []
            for k in range(n):
                cands = {A(v)[k]["s"] if is_expr(v, "tuple") and len(A(v)) > k and is_sym(A(v)[k]) else None
                         for v in vals}
                c = cands.pop() if len(cands) == 1 else None
                if c is not None and (c in pnames or c in names):
                    c = None
                names.append(c)
            p.out_names = names
            return
        p.kind = "function"
        cands = {v["s"] if is_sym(v) else None for v in vals}
        c = cands.pop() if len(cands) == 1 else None
        if c is not None and c not in pnames and c not in self.consts and c != p.jname:
            p.result_jname = c

    def type_state(self):
        """A summary of the types found so far, to tell when the rounds of
        analysis have settled."""
        def t(x):
            return None if x is None else (x.base, x.rank, x.dname, x.poly)
        out = []
        for ms in self.procs.values():
            for m in ms:
                out.append((m.fname, m.kind, tuple(t(q.ty) for q in m.params),
                            tuple(t(q.callsite) for q in m.params), t(m.ret_ty),
                            tuple(t(x) for x in m.out_tys)))
        for st in self.structs.values():
            out.append((st.fname, tuple(sorted((k, t(v)) for k, v in st.ftys.items()))))
        return out

    def analyze(self):
        self.setup()
        prev = None
        for rnd in range(12):
            if rnd >= 4:
                # more rounds while types still change (a type passed down a
                # chain of calls moves one call per round)
                state = self.type_state()
                if state == prev:
                    break
                prev = state
            elif rnd == 3:
                prev = self.type_state()
            # (anonymous functions passed as values add procedures as they are met)
            all_procs = [p for ms in self.procs.values() for p in ms]
            for p in all_procs:
                # call signatures count only from the last round (earlier
                # rounds see provisional types)
                p.callsigs = set()
                p.type_calls = {}
                for prm in p.params:
                    if prm.callsite is not None:
                        prm.callsite_prev = prm.callsite
                    prm.callsite = None
            for p in all_procs:
                self.safe(self.gen_proc, p, False)
            self.safe(self.gen_main, False)
        if self.families:
            self.setup_families()
            for p in all_procs:
                self.safe(self.gen_proc, p, False)
            self.safe(self.gen_main, False)
            self.setup_families()
        if not getattr(self, "specialized", False) and self.specialize():
            # a generic function was called with arguments of different
            # element types: analyze again with one procedure per type
            self.specialized = True
            self.families = {}
            self.analyze()

    def specialize(self):
        """Clone procedures whose untyped arguments receive different element
        types at different calls (QDLDL's permute!(x, b, p) with real and with
        integer vectors): one clone per combination, under a generic name."""
        changed = False
        for name, ms in list(self.procs.items()):
            # f(::Type{Z}, ...) called with different types Z: one clone per type
            if len(ms) == 1 and len(getattr(ms[0], "type_calls", {})) > 1 \
                    and getattr(ms[0], "type_key", None) is None:
                m = ms[0]
                clones = []
                for key, bnd in sorted(m.type_calls.items(), key=lambda kv: repr(kv[0])):
                    c = copy.copy(m)
                    c.params = [copy.copy(q) for q in m.params]
                    for q in c.params:
                        q.callsite = q.callsite_prev = None
                    c.where = dict(m.where)
                    for z, t in bnd:
                        c.where[z] = t
                    c.type_key = key
                    c.type_suffix = "_".join(t.dname if t.base == "derived" else t.base
                                             for _, t in bnd) or "any"
                    c.local_tys, c.intents, c.callsigs = {}, {}, set()
                    c.generic, c.sig, c.ret_ty, c.out_tys = None, None, UNK, []
                    clones.append(c)
                k = next(i for i, it in enumerate(self.items) if it[0] == "proc" and it[1] is m)
                file, line = self.items[k][2], self.items[k][3]
                self.items[k:k + 1] = [("proc", c, file, line) for c in clones]
                self.procs[name] = clones
                changed = True
                continue
            new = []
            for m in ms:
                sigs = [sg for sg in getattr(m, "callsigs", set()) if sg]
                bases = {}
                for sg in sigs:
                    for k, b, r in sg:
                        bases.setdefault((k, r), set()).add(b)
                conflict = {k for (k, r), bs in bases.items() if len(bs) > 1}
                if not conflict or m.family is not None or m.ctor_of is not None:
                    new.append(m)
                    continue
                variants = sorted({tuple(t for t in sg if t[0] in conflict) for sg in sigs
                                   if conflict <= {t[0] for t in sg}})
                clones = []
                for var in variants:
                    c = copy.copy(m)
                    c.params = [copy.copy(q) for q in m.params]
                    ps = [q for q in c.params if not q.keyword]
                    for k, b, r in var:
                        ps[k].ty, ps[k].declared = Ty(b, r), True
                        ps[k].callsite = ps[k].callsite_prev = None
                    c.local_tys, c.intents, c.callsigs = {}, {}, set()
                    c.generic, c.sig, c.ret_ty, c.out_tys = None, None, UNK, []
                    clones.append(c)
                new.extend(clones)
                # the clones take the original's place among the items
                k = next(i for i, it in enumerate(self.items) if it[0] == "proc" and it[1] is m)
                file, line = self.items[k][2], self.items[k][3]
                self.items[k:k + 1] = [("proc", c, file, line) for c in clones]
                changed = True
            self.procs[name] = new
        return changed

    def safe(self, f, *args):
        try:
            return f(*args)
        except Exception:
            if self.debug:
                raise
            return None

    # ---- method lookup
    def first_arg_type(self, m):
        """The Struct or Abstract named by the first positional argument's
        type annotation of method m, or None."""
        pos = [p for p in m.params if not p.keyword]
        if not pos or pos[0].tynode is None:
            return None
        jn = type_base_name(pos[0].tynode)
        return self.structs.get(jn) or self.abstracts.get(jn)

    def setup_families(self):
        """After type analysis: make the signatures of each family's methods
        agree (an overriding binding must match the overridden one), and
        record the type-bound procedure bindings of every type."""
        for fam in self.families.values():
            ms = fam.methods
            npos = {len([p for p in m.params if not p.keyword]) for m in ms}
            rep = next((m for m in ms if m.self_type != fam.root), ms[0])
            fam.rep = rep
            kinds = {m.kind for m in ms}
            if len(npos) != 1 or len(kinds) != 1:
                fam.mismatch = True
            n = len(rep.params)
            fam.dummy_names = []
            for k, prm in enumerate(rep.params):
                nm = translit(prm.jname)
                if nm.lower() in FORTRAN_AVOID:
                    nm += "_"
                while nm in fam.dummy_names:
                    nm += "_"
                fam.dummy_names.append(nm)
            fam.param_tys = []
            fam.intents = []
            for k in range(n):
                t, intent = None, "in"
                for m in ms:
                    if k < len(m.params):
                        prm = m.params[k]
                        if k > 0:
                            t = unify(t, prm.ty)
                        if m.intents.get(prm.jname) == "inout":
                            intent = "inout"
                fam.param_tys.append(t)
                fam.intents.append(intent)
            for m in ms:
                for k, prm in enumerate(m.params):
                    if 0 < k < n and fam.param_tys[k] is not None and fam.param_tys[k].known:
                        prm.ty, prm.declared = fam.param_tys[k], True
            rt = UNK
            for m in ms:
                rt = unify(rt, m.ret_ty)
            fam.ret_ty = rt
            for m in ms:
                m.ret_ty = rt
        # a binding may not share a name with a component of any type in its
        # hierarchy (CompositeCone has a field degree and a method degree)
        for fam in self.families.values():
            comps = set()
            for st in self.structs.values():
                if fam.root in type_ancestors(st.fname):
                    comps.update(n.lower() for n in st.fnames.values())
            while fam.binding.lower() in comps:
                fam.binding += "_"
        # bindings of each type
        owners = {st.fname: st for st in list(self.structs.values()) + list(self.abstracts.values())}
        for o in owners.values():
            o.bindings = []
        for fam in self.families.values():
            for m in fam.methods:
                owners[m.self_type].bindings.append((fam.binding, m.fname))
            if fam.stub:
                owners[fam.root].bindings.append((fam.binding, fam.stub))

    def passed_type(self, body, name, sparse_ok=False):
        """The declared type of the procedure argument that variable name is
        passed to, if it is passed directly to a package procedure (or a copy
        of it, x = copy(name), is passed to an array argument)."""
        names = {name}
        for x in walk(body):
            if is_expr(x, "=") and is_sym(A(x)[0]) and (
                    is_sym(A(x)[1], name) or (call_name(A(x)[1]) == "copy" and len(A(A(x)[1])) == 2
                                              and is_sym(A(A(x)[1])[1], name))):
                names.add(A(x)[0]["s"])
        for x in walk(body):
            cn = call_name(x)
            if cn not in self.procs:
                continue
            pos, _ = split_call_args(x)
            for k, a in enumerate(pos):
                if is_sym(a) and a["s"] in names:
                    for m in self.procs[cn]:
                        ps = [q for q in m.params if not q.keyword]
                        if k < len(ps) and ps[k].ty is not None and ps[k].ty.known \
                                and ps[k].ty.base != "function" \
                                and (ps[k].declared or (a["s"] != name and ps[k].ty.rank > 0)
                                     or (sparse_ok and ps[k].ty.dname == "sparse_csc")):
                            return ps[k].ty
        return None

    def struct_from_fields(self, body, name):
        """The one struct that has every field accessed on variable name, if any."""
        fields = {A(x)[1]["q"]["s"] for x in walk(body)
                  if field_access(x) and is_sym(A(x)[0], name) and is_sym(A(x)[1]["q"])}
        if not fields:
            return None
        cands = [st for st in self.structs.values() if fields <= set(st.ftys)]
        return cands[0] if len(cands) == 1 else None

    def family_target(self, name, t):
        """If calling name with a first argument of type t dispatches through a
        type-bound procedure, return the Family, else None."""
        fam = self.families.get(name)
        if fam is None or t is None or t.base != "derived" or t.rank != 0:
            return None
        return fam if type_ancestors(t.dname)[-1] == fam.root else None

    def resolve(self, name, arg_tys, nkw=0):
        methods = self.procs.get(name)
        if not methods:
            return None
        fam = self.families.get(name)
        if fam is not None and arg_tys and arg_tys[0] is not None and arg_tys[0].base == "derived":
            # a method outside the family for this type (it takes another
            # number of arguments): is_dual_feasible(K::PowerCone, z, alpha)
            for m in methods:
                st = self.first_arg_type(m) if m.family is None else None
                pos = [q for q in m.params if not q.keyword]
                if st is not None and st.fname in type_ancestors(arg_tys[0].dname) \
                        and len([q for q in pos if q.default is None]) <= len(arg_tys) <= len(pos) \
                        and len(pos) != len([q for q in fam.methods[0].params if not q.keyword]):
                    return m
        if fam is not None:
            if arg_tys and self.family_target(name, arg_tys[0]):
                for d in type_ancestors(arg_tys[0].dname):
                    for m in fam.methods:
                        if m.self_type == d:
                            return m
                return fam.rep or fam.methods[0]
            plain = [m for m in methods if m.family is None]
            methods = plain or methods
        if len(methods) == 1:
            return methods[0]
        best, best_score = None, -1
        for m in methods:
            pos = [p for p in m.params if not p.keyword]
            req = [p for p in pos if p.default is None]
            if not (len(req) <= len(arg_tys) <= len(pos)):
                continue
            score = 1
            for prm, t in zip(pos, arg_tys):
                if prm.ty is not None and t is not None and t.known:
                    if prm.ty == t:
                        score += 3
                    elif prm.ty.rank == t.rank:
                        score += 1
                    else:
                        score -= 5
            if score > best_score:
                best, best_score = m, score
        return best or methods[0]

    # ---- procedure generation
    def new_ctx(self, p, final):
        ctx = Ctx(self, p, final)
        if p.fname:
            # a local variable may not have the procedure's own name (f0 = ...
            # inside function f0)
            ctx.lower.add(p.fname.lower())
        fam = p.family
        for k, prm in enumerate(p.params):
            t = prm.ty if prm.declared else (prm.callsite or prm.callsite_prev or prm.ty)
            if not prm.declared and prm.callsite is None and prm.callsite_prev is None \
                    and type_base_name(prm.tynode) in WEAK_MATRIX:
                pt = self.passed_type(p.body, prm.jname, sparse_ok=True)
                if pt is not None and pt.dname == "sparse_csc":
                    t = pt
            v = ctx.var(prm.jname, t if t is not None else UNK, role="param")
            if prm.default is not None or prm.keyword:
                v.optional = True
            if is_sym(prm.default, "nothing") or (prm.default is None and not prm.keyword and (
                    compared_with_nothing(p.body, prm.jname)
                    or (prm.tynode is not None and self.allows_nothing(prm.tynode)))):
                v.nothing_default = True
                v.optional = True
            if fam is not None:
                if k == 0:
                    # passed-object dummy: class(<its own type>)
                    v.ty = Ty("derived", 0, p.self_type, poly=True)
                if k < len(fam.dummy_names):
                    v.fname = fam.dummy_names[k]
                    ctx.lower.add(v.fname.lower())
        return ctx

    def gen_proc(self, p, final, parent=None):
        ctx = self.new_ctx(p, final)
        ctx.parent = parent
        # usage hints for untyped parameters
        for prm in p.params:
            v = ctx.vars[prm.jname]
            if v.ty.base in ("real", "integer", "logical", "unknown") and v.ty.rank == 0 \
                    and is_called(p.body, prm.jname):
                # a number is never called: this is a function (a default
                # type from a call site, or inference of a closure)
                v.ty = Ty("function")
                prm.is_fn = True
            if not v.ty.known:
                r = index_rank_hint(p.body, prm.jname)
                base = "integer" if used_as_index(p.body, prm.jname) else "real"
                st = self.struct_from_fields(p.body, prm.jname)
                if st is not None:
                    v.ty = Ty("derived", 0, st.fname)
                elif r:
                    v.ty = Ty(base, r)
                elif base == "integer":
                    v.ty = INT
                elif prm.default is not None and not is_sym(prm.default, "nothing"):
                    v.ty = self.expr(ctx, prm.default).ty
                else:
                    t = self.passed_type(p.body, prm.jname)
                    if t is not None:
                        v.ty = t
                    elif any(call_name(x) == prm.jname for x in walk(p.body)):
                        # called but never given a function here: an external procedure
                        v.ty = Ty("function")
        # out variables
        if p.kind == "subroutine" and p.n_out:
            for k, nm in enumerate(p.out_names):
                if nm is not None:
                    ctx.var(nm, UNK, role="out")
                else:
                    ctx.vars[f"#out{k}"] = Var(f"#out{k}", ctx.unique(f"out{k + 1}"), UNK, "out")
                    ctx.order.append(f"#out{k}")
            p.out_fnames = [ctx.vars[nm].fname if nm is not None else ctx.vars[f"#out{k}"].fname
                            for k, nm in enumerate(p.out_names)]
        if p.kind == "function":
            if p.result_jname:
                rv = ctx.var(p.result_jname, UNK, role="result")
            else:
                rn = ctx.unique("res")
                rv = ctx.vars["#res"] = Var("#res", rn, UNK, "result")
                ctx.order.append("#res")
            rt_note = self.type_of_typenode(p.ret_note, p.where) if getattr(p, "ret_note", None) else None
            if rt_note is not None and rt_note.base not in ("type", "unknown"):
                rv.ty = rt_note     # f(x)::T converts its value to T
        # optional arguments: body uses a local copy
        prologue_ind = ctx.ind
        ctx.lo_line = p.line
        # in a type-bound method, an argument declared with a concrete type
        # whose family-wide type is polymorphic (map::SOCExpansionMap in
        # _csc_fill_sparsecone): select that type around the body
        selects = []
        if p.family is not None:
            for prm in p.params[1:]:
                own = self.type_of_typenode(prm.tynode, p.where)
                v = ctx.vars[prm.jname]
                if own is not None and own.base == "derived" and not own.poly and own.rank == 0 \
                        and v.ty.poly and v.ty.dname != own.dname:
                    ctx.emit(f"select type ({v.fname})")
                    ctx.emit(f"type is ({own.dname})")
                    ctx.ind += 1
                    selects.append((v, v.ty))
                    v.ty = own
        self.block(ctx, p.body, top=True)
        for v, ty in reversed(selects):
            ctx.flush_todos()
            ctx.ind -= 1
            ctx.emit("class default")
            ctx.emit(f'   error stop "{p.jname}: argument {v.jname} has an unexpected type"')
            ctx.emit("end select")
            v.ty = ty
        ctx.flush_todos()
        body_lines = ctx.lines
        # internal procedures (local functions) after contains
        done = set()
        internal_texts = []
        while len(done) < len(ctx.internals_used):
            for name, ip in list(ctx.internals_used.items()):
                if name in done:
                    continue
                done.add(name)
                if parent is not None:
                    ctx.todo(f"local function {name} inside a local function: Fortran "
                             f"internal procedures cannot be nested")
                    continue
                text = self.gen_proc(ip, final, parent=ctx)
                if final and text:
                    internal_texts.append("")
                    internal_texts.extend("   " + ln for ln in text)
        if internal_texts:
            body_lines = body_lines + ["contains"] + internal_texts
        # remember types
        for jn, v in ctx.vars.items():
            if not jn.startswith("#") and v.ty.known:
                p.local_tys[jn] = v.ty
        for prm in p.params:
            v = ctx.vars[prm.jname]
            if not prm.declared:
                prm.ty = v.ty if v.ty.known else prm.ty
        # intents
        mut, reb, grown = mutation_info(p.body, self)
        if getattr(p, "iter_protocol", False):
            mut = set(mut) | {p.params[1].jname}   # the iteration state is updated in place
        p.rebound = {prm.jname for prm in p.params if prm.jname in reb and prm.jname not in mut}
        p.grown = {prm.jname for prm in p.params if prm.jname in grown}
        for prm in p.params:
            p.intents[prm.jname] = "inout" if prm.jname in mut else "in"
        if p.family is not None and p.family.intents:
            for k, prm in enumerate(p.params):
                if k < len(p.family.intents) and p.family.intents[k] == "inout":
                    p.intents[prm.jname] = "inout"
        if p.kind == "function":
            rv = ctx.vars[p.result_jname] if p.result_jname else ctx.vars["#res"]
            if rv.ty.known:
                p.ret_ty = rv.ty
        if p.n_out:
            tys = []
            for k, nm in enumerate(p.out_names):
                v = ctx.vars[nm] if nm is not None else ctx.vars[f"#out{k}"]
                tys.append(v.ty)
            p.out_tys = [t if t.known else (p.out_tys[k] if k < len(p.out_tys) else UNK)
                         for k, t in enumerate(tys)]
        if not final:
            return None
        return self.proc_text(p, ctx, body_lines)

    def proc_text(self, p, ctx, body_lines):
        out = []
        dummies = []
        decls = []
        sig = []        # declarations of the dummies and the result only
        prologue = []
        fam = p.family
        for k, prm in enumerate(p.params):
            v = ctx.vars[prm.jname]
            dname = v.fname
            optional = v.optional
            local_copy = (optional and not v.nothing_default) or prm.jname in p.rebound
            if local_copy:
                # the dummy keeps the Julia name (for keyword calls); the body uses a copy
                if fam is not None and k < len(fam.dummy_names):
                    dname = fam.dummy_names[k]
                else:
                    dname = translit(prm.jname)
                    if dname.lower() in FORTRAN_AVOID:
                        dname += "_"
                if dname == v.fname:
                    v.fname = ctx.unique(dname + "_")
                    body_lines = rename_in_lines(body_lines, dname, v.fname)
            dummies.append(dname)
            ty = v.ty
            if ty.base == "function":
                # a procedure argument, with the interface of a procedure passed to it
                internal = [self.internal_by_dname[d] for d in sorted(getattr(prm, "fvalues", set()))
                            if d in self.internal_by_dname]
                if ty.dname in self.internal_by_dname:
                    internal.insert(0, self.internal_by_dname[ty.dname])
                if internal:
                    # an internal procedure has no name outside its host:
                    # describe it with an abstract interface
                    iface = f"j2f_iface_{p.fname}_{dname}"
                    self.ifaces[iface] = internal[0]
                    dl = f"   procedure({iface}) :: {dname}"
                elif ty.dname:
                    dl = f"   procedure({ty.dname}) :: {dname}"
                elif getattr(prm, "fn_iface", None):
                    dl = f"   procedure({prm.fn_iface}) :: {dname}"
                else:
                    dl = f"   external :: {dname}   ! j2f: no call passes it a function to take the interface from"
                decls.append(dl)
                sig.append(dl)
                continue
            if not ty.known:
                decls.append(f"   ! j2f: type of argument {prm.jname} not inferred, assumed real(dp)")
                ty = REAL.r(ty.rank)
            if ty.base == "type":
                decls.append(f"   ! TODO(j2f): type argument {prm.jname} has no Fortran counterpart")
                ty = INT
            intent = p.intents.get(prm.jname, "in")
            if local_copy:
                intent = "in"
            alloc = prm.jname in p.grown
            dl = "   " + decl_line(ty, dname, intent=intent, optional=optional, dummy=True, alloc=alloc)
            if getattr(v, "target", False):
                dl = dl.replace(" :: ", ", target :: ", 1)      # a pointer may point to it
            decls.append(dl)
            sig.append(dl)
            if local_copy:
                lv = Var(prm.jname, v.fname, ty, "local")
                lv.alloc = ty.rank > 0
                decls.append("   " + decl_line(ty, v.fname, alloc=ty.rank > 0))
                if optional:
                    if prm.default is not None:
                        dctx = ctx
                        dctx.final = True
                        d = self.expr(dctx, prm.default)
                        dctx.todos = []
                        dcode = convert_to(d, ty).code
                        prologue.append(f"   {v.fname} = {dcode}")
                        prologue.append(f"   if (present({dname})) {v.fname} = {dname}")
                    else:
                        prologue.append(f"   if (present({dname})) {v.fname} = {dname}")
                        prologue.append(f"   ! TODO(j2f): required keyword argument {prm.jname} has no default")
                else:
                    prologue.append(f"   {v.fname} = {dname}")
        result_line = ""
        if p.kind == "function":
            rv = ctx.vars[p.result_jname] if p.result_jname else ctx.vars["#res"]
            rt = rv.ty if rv.ty.known else REAL
            if fam is not None and fam.ret_ty.known:
                rt = fam.ret_ty
            dl = "   " + decl_line(rt, rv.fname, alloc=rt.rank > 0)
            decls.append(dl)
            sig.append(dl)
            result_line = f" result({rv.fname})"
        if p.n_out:
            for k, nm in enumerate(p.out_names):
                v = ctx.vars[nm] if nm is not None else ctx.vars[f"#out{k}"]
                dummies.append(v.fname)
                t = v.ty if v.ty.known else REAL
                dl = "   " + decl_line(t, v.fname, intent="out",
                                      alloc=t.rank > 0 or getattr(p, "option_result", False), dummy=True)
                decls.append(dl)
                sig.append(dl)
        p.sig = (list(dummies), sig, result_line)
        for jn in ctx.order:
            v = ctx.vars[jn]
            if v.role in ("param", "result", "out", "assoc", "global"):
                continue
            t = v.ty
            if not t.known:
                decls.append(f"   ! j2f: type of {jn.lstrip('#')} not inferred, assumed real(dp)")
                t = REAL.r(t.rank)
            if t.base == "type":
                continue
            dl = "   " + decl_line(t, v.fname, alloc=t.rank > 0)
            if getattr(v, "maybe_nothing", False) and "allocatable" not in dl:
                dl = dl.replace(" :: ", ", allocatable :: ", 1)       # may be nothing
            if getattr(v, "pointer", False):
                dl = dl.replace(", allocatable", "").replace(" :: ", ", pointer :: ", 1)
            elif getattr(v, "target", False):
                dl = dl.replace(" :: ", ", target :: ", 1)
            decls.append(dl)
        prefix = ""
        if p.elemental and p.kind == "function" and fam is None:
            prefix = "elemental "
        head = f"{prefix}{p.kind} {p.fname}({', '.join(dummies)}){result_line}"
        out.extend(wrap_line(head))
        # names renamed because Fortran ignores case (A and a in one procedure)
        lowered = {}
        for jn in ctx.vars:
            if not jn.startswith("#"):
                lowered.setdefault(translit(jn).lower(), []).append(jn)
        for group in lowered.values():
            if len(group) > 1:
                renames = [f"{jn} is {ctx.vars[jn].fname}" for jn in group if ctx.vars[jn].fname != translit(jn)]
                if renames:
                    out.append(f"   ! j2f: Fortran names ignore case: {', '.join(renames)}")
        out.extend(decls)
        out.extend(prologue)
        out.extend(body_lines)
        out.append(f"end {p.kind} {p.fname}")
        return out

    def gen_main(self, final):
        if not self.script:
            return None
        if not hasattr(self, "main_tys"):
            self.main_tys = {}
        fake = Proc("main", [], None, {}, self.script[0][1], self.script[0][0])
        fake.local_tys = self.main_tys
        ctx = Ctx(self, fake, final)
        files = {f for f, _, _ in self.script}
        if len(files) == 1:
            # the script as one block (so that b = a makes b an alias of a for
            # the statements after it)
            items = []
            for file, line, s in self.script:
                items += [{"ln": line}, s]
            fake.body = {"h": "block", "a": items}
            ctx.file = self.script[0][0]
            ctx.lo_line = 0
            self.block(ctx, fake.body)
            ctx.flush_todos()
        for file, line, s in (self.script if len(files) != 1 else []):
            ctx.file = file
            if final:
                for _, txt in self.comments.take(file, ctx.lo_line, line):
                    for cl in fortran_comment_lines(txt):
                        ctx.lines.append("   " + cl)
            ctx.lo_line = line + 1
            ctx.line = line
            self.stmt(ctx, s)
            ctx.flush_todos()
        if final:
            for _, txt in self.comments.take(self.main_file, ctx.lo_line, 10 ** 9):
                for cl in fortran_comment_lines(txt):
                    ctx.lines.append("   " + cl)
        for jn, v in ctx.vars.items():
            if not jn.startswith("#") and v.ty.known:
                self.main_tys[jn] = v.ty
        if not final:
            return None
        out = ["program main", f"use {self.module_name}"]
        used_ieee = sorted(set(re.findall(r"\b(ieee_\w+)", "\n".join(ctx.lines))))
        if used_ieee:
            out.append(f"use, intrinsic :: ieee_arithmetic, only: {', '.join(used_ieee)}")
        out.append("implicit none")
        for jn in ctx.order:
            v = ctx.vars[jn]
            t = v.ty
            if t.base == "type" or v.role in ("assoc", "global"):
                continue
            if not t.known:
                out.append(f"   ! j2f: type of {jn.lstrip('#')} not inferred, assumed real(dp)")
                t = REAL.r(t.rank)
            out.append("   " + decl_line(t, v.fname, alloc=t.rank > 0))
        out.extend(ctx.lines)
        out.append("end program main")
        return out

    # ---- statements
    def block(self, ctx, node, top=False):
        stmts = stmts_of(node)
        real = [s for s in stmts if not is_line(s)]
        last = real[-1] if real else None
        self.stmt_list(ctx, stmts, last if top else None)

    def stmt_list(self, ctx, stmts, last):
        stmts = expand_tuple_assignments(stmts)
        for k, s in enumerate(stmts):
            if is_line(s):
                ctx.line = s["ln"]
                if ctx.final:
                    for _, txt in self.comments.take(ctx.file, ctx.lo_line, ctx.line):
                        for cl in fortran_comment_lines(txt):
                            ctx.emit(cl)
                    ctx.lo_line = ctx.line + 1
                continue
            alias = self.alias_assignment(ctx, s)
            if alias is not None:
                # y = view(x, ...) / y = x: in Julia y shares x's memory, so make
                # y an associate name for the rest of this block
                name, sel = alias
                v = ctx.var(name, sel.ty.mono() if not sel.ty.poly else sel.ty, role="assoc")
                v.role = "assoc"
                v.ty = sel.ty
                v.assoc_code = sel.code
                v.assoc_node = alias_source(s)
                ctx.emit(f"associate ({v.fname} => {sel.code})")
                ctx.ind += 1
                self.stmt_list(ctx, stmts[k + 1:], last)
                ctx.ind -= 1
                ctx.flush_todos()
                ctx.emit("end associate")
                return
            self.stmt(ctx, s, is_last=(s is last))

    def alias_assignment(self, ctx, s):
        """(name, selector) if statement s makes a local name share memory
        with an array (or struct) and that name is never assigned again."""
        while is_expr(s, "macrocall") and (qname(A(s)[0]) or "") in ("@views", "@inbounds"):
            views = qname(A(s)[0]) == "@views"
            rest = [a for a in A(s)[1:] if not is_line(a)]
            if not rest:
                return None
            s = rest[-1]
            if views and is_expr(s, "=") and is_expr(A(s)[1], "ref"):
                s = {"h": "=", "a": [A(s)[0], {"h": "macrocall", "a": [{"s": "@view"}, A(s)[1]]}]}
        if not is_expr(s, "=") or not is_sym(A(s)[0]) or ctx.proc is None or s.get("synth"):
            return None
        name, rhs = A(s)[0]["s"], A(s)[1]
        v = ctx.vars.get(name)
        if v is not None and v.role in ("param", "result", "out"):
            return None
        if call_name(rhs) == "peek" and len(A(rhs)) == 2 and is_sym(A(rhs)[1]) \
                and ctx.find_stateful(A(rhs)[1]["s"]) is not None and assignment_count(ctx.proc.body, name) == 1:
            e = self.f_peek(ctx, [A(rhs)[1]], [])
            return (name, e) if e is not None and is_simple_designator(e.code) else None
        if call_name(rhs) == "popfirst!" and len(A(rhs)) == 2 and is_sym(A(rhs)[1]) \
                and ctx.find_stateful(A(rhs)[1]["s"]) is not None and assignment_count(ctx.proc.body, name) == 1:
            # x = popfirst!(it): x is the element itself (changes to it reach xs)
            e = self.stateful_next(ctx, A(rhs)[1]["s"])
            return (name, e) if is_simple_designator(e.code) else None
        body = ctx.proc.body if ctx.proc.body is not None else None
        if body is None or assignment_count(body, name) != 1:
            return None
        cn = call_name(rhs)
        if cn in self.procs and is_sym(A(rhs)[0]) and self.use_user_method(ctx, cn, split_call_args(rhs)[0]):
            # b = f!(a, ...) where f! returns its argument a: b is a
            pos, kw = split_call_args(rhs)
            m = self.resolve(cn, [self.expr(ctx, x).ty for x in pos], len(kw))
            if m is not None and m.kind == "subroutine" and m.ret_param is not None \
                    and m.ret_param < len(pos) and is_sym(pos[m.ret_param]) \
                    and ctx.lookup(pos[m.ret_param]["s"]) is not None:
                sel = self.expr(ctx, pos[m.ret_param])
                if (sel.ty.rank > 0 or sel.ty.base == "derived") and is_simple_designator(sel.code):
                    self.call_stmt(ctx, rhs)
                    return name, sel
        if call_name(rhs) == "view" and len(A(rhs)) >= 3:
            sel_node = {"h": "ref", "a": A(rhs)[1:]}
        elif is_expr(rhs, "macrocall") and (qname(A(rhs)[0]) or "") == "@view":
            rest = [a for a in A(rhs)[1:] if not is_line(a)]
            sel_node = rest[-1] if rest and is_expr(rest[-1], "ref") else None
        elif is_sym(rhs) or field_access(rhs):
            sel_node = rhs
        else:
            sel_node = None
        if sel_node is None:
            return None
        if is_sym(sel_node) and sel_node["s"] not in ctx.vars:
            return None
        sel = self.expr(ctx, sel_node)
        if not (sel.ty.rank > 0 or sel.ty.base == "derived" or self.is_ref_field(ctx, sel_node)) \
                or not is_simple_designator(sel.code):
            return None
        return name, sel

    def is_ref_field(self, ctx, n):
        """Whether n is a field declared Ref{T} (Base.RefValue{T}): a mutable
        box, so a name assigned it shares it even for a scalar."""
        if not field_access(n):
            return False
        st = self.struct_of(self.expr(ctx, A(n)[0]).ty)
        if st is None:
            return False
        tn = dict(st.fields).get(A(n)[1]["q"]["s"])
        return (type_base_name(tn) or "").split(".")[-1] in ("Ref", "RefValue") if tn is not None else False

    def stmt(self, ctx, s, is_last=False):
        """Translate one statement; an internal error becomes a TODO mark."""
        saved_ind, saved_loop, saved_end = ctx.ind, ctx.loop_depth, list(ctx.end_stack)
        # types peeked in one statement stay valid until it ends (a statement
        # nested in it may change them: the enclosing one starts afresh)
        ctx.peek_store = {}
        self.cur_ctx = ctx
        try:
            self.stmt_(ctx, s, is_last)
        except RecursionError:
            raise
        except Exception as ex:  # keep going: the output is a draft for a person
            ctx.ind, ctx.loop_depth, ctx.end_stack = saved_ind, saved_loop, saved_end
            ctx.todo(f"j2f could not translate this ({type(ex).__name__}: {ex}): {ctx.source_line()}")
            ctx.flush_todos()
            if self.debug:
                raise
        finally:
            ctx.peek_store = {}

    def stmt_(self, ctx, s, is_last=False):
        h = hd(s)
        if h is None:
            if is_sym(s, "nothing") or s is None:
                return
            if is_sym(s) or is_str(s) or is_int(s) or is_float(s):
                return   # value statement with no effect
            ctx.todo("statement " + jstr(s))
            return
        if h == "block":
            self.block(ctx, s)
        elif h == "=":
            self.assign(ctx, A(s)[0], A(s)[1])
        elif h in ("+=", "-=", "*=", "/=", "^=", "÷=", "%=", "|=", "&="):
            op = h[:-1]
            rhs = {"h": "call", "a": [{"s": op}, A(s)[0], A(s)[1]]}
            self.assign(ctx, A(s)[0], rhs)
        elif h.startswith(".") and h.endswith("="):
            # broadcast assignment: x .= e, x .+= e
            op = h[1:-1]
            lhs = A(s)[0]
            rhs = A(s)[1] if op == "" else {"h": "call", "a": [{"s": "." + op}, lhs, A(s)[1]]}
            self.assign(ctx, lhs, rhs, broadcast=True)
        elif h == "for":
            self.for_loop(ctx, s)
        elif h == "while":
            cn = A(s)[0]
            if needs_short_circuit(cn):
                ctx.emit("do")
                ctx.ind += 1
                ctx.loop_depth += 1
                c = self.short_circuit(ctx, cn)
                ctx.emit(f"if (.not. {c}) exit")
            else:
                c = self.cond_no_hoist(ctx, cn)
                ctx.emit(f"do while ({c})")
                ctx.ind += 1
                ctx.loop_depth += 1
            self.block(ctx, A(s)[1])
            ctx.loop_depth -= 1
            ctx.ind -= 1
            ctx.emit("end do")
        elif h == "if":
            self.if_stmt(ctx, s)
        elif h == "return":
            self.return_stmt(ctx, A(s)[0] if A(s) else None, is_last)
        elif h == "break":
            ctx.emit("exit")
        elif h == "continue":
            ctx.emit("cycle")
        elif h in ("local", "global"):
            for a in A(s):
                if is_expr(a, "::"):
                    t = self.type_of_typenode(A(a)[1], ctx.proc.where if ctx.proc else {})
                    ctx.var(A(a)[0]["s"], t)
                elif is_expr(a, "=", "+=", "-=", "*=", "/=", "^="):
                    self.stmt(ctx, a)
                elif is_sym(a):
                    ctx.var(a["s"])
        elif h == "&&" or h == "||":
            c = self.short_circuit(ctx, A(s)[0])
            if h == "||":
                c = f".not. ({c})"
            ctx.emit(f"if ({c}) then")
            ctx.ind += 1
            self.stmt(ctx, A(s)[1])
            ctx.ind -= 1
            ctx.emit("end if")
        elif h == "macrocall":
            self.macro_stmt(ctx, s)
        elif h == "call":
            self.call_stmt(ctx, s)
        elif h == "let":
            self.stmt_list(ctx, let_statements(ctx, s), None)
        elif h == "::":
            t = self.type_of_typenode(A(s)[1], ctx.proc.where if ctx.proc else {})
            if is_sym(A(s)[0]):
                ctx.var(A(s)[0]["s"], t)
        elif h == "const":
            self.stmt(ctx, A(s)[0])
        elif h == "try":
            self.try_stmt(ctx, s)
        elif h == "function" and len(A(s)) == 2:
            lf = local_function_parts(A(s)[0], A(s)[1])
            if lf is not None:
                ctx.lambdas[lf[0]] = (lf[1], lf[2])
            self.define_local_function(ctx, A(s)[0], A(s)[1])
        elif h == "do":
            self.stmt_(ctx, do_to_call(s), is_last)
        elif h in ("function", "->"):
            ctx.todo("nested function or closure: " + ctx.source_line())
        else:
            ctx.todo(f"unsupported statement ({h}): " + ctx.source_line())
            ctx.flush_todos()

    def try_stmt(self, ctx, s):
        """try/catch/finally. Fortran has no exceptions: the try block runs as
        written (an error in it stops the program), the catch block is kept
        for a person to rework (in a block that never runs), and the finally
        block runs afterwards."""
        a = A(s)
        body = a[0]
        catch_var = a[1] if len(a) > 1 else False
        catch_blk = a[2] if len(a) > 2 else False
        finally_blk = a[3] if len(a) > 3 else False
        has_catch = catch_blk is not False and real_stmts(catch_blk) if is_expr(catch_blk, "block") \
            else catch_blk not in (False, None)
        raises = any(call_name(x) in ("error", "throw") for x in walk(body))
        if has_catch and raises:
            # error()/throw() written in the try block itself: leave the block
            # with exit and run the catch block (errors raised in procedures it
            # calls still stop the program)
            k = getattr(ctx, "n_try", 0) + 1
            ctx.n_try = k
            label = f"try{k}"
            flag = ctx.tmp(LOG, "caught")
            kind = ctx.tmp(STR, "errtype")
            msg = ctx.tmp(STR, "errmsg")
            ctx.emit(f"{flag.fname} = .false.")
            ctx.emit(f"{label}: block")
            ctx.ind += 1
            ctx.try_stack = getattr(ctx, "try_stack", []) + [(label, flag, kind, msg)]
            self.block(ctx, body)
            ctx.try_stack = ctx.try_stack[:-1]
            ctx.ind -= 1
            ctx.emit(f"end block {label}")
            ctx.emit(f"if ({flag.fname}) then")
            ctx.ind += 1
            if is_sym(catch_var):
                v = ctx.var(catch_var["s"], STR)
                v.exc_kind = kind.fname
                ctx.emit(f"{v.fname} = {msg.fname}")
            self.block(ctx, catch_blk)
            ctx.ind -= 1
            ctx.emit("end if")
            if finally_blk not in (False, None):
                self.block(ctx, finally_blk)
            return
        if has_catch:
            ctx.todo("try/catch: Fortran has no exceptions, so an error in the try block "
                     "stops the program; the catch block below never runs. Return an error "
                     "status (e.g. an integer stat argument) instead")
        self.block(ctx, body)
        if has_catch:
            cv = f" {catch_var['s']}" if is_sym(catch_var) else ""
            ctx.emit(f"if (.false.) then  ! catch{cv}")
            ctx.ind += 1
            if is_sym(catch_var):
                ctx.var(catch_var["s"], STR)
            self.block(ctx, catch_blk)
            ctx.ind -= 1
            ctx.emit("end if")
        if finally_blk not in (False, None):
            ctx.emit("! finally")
            self.block(ctx, finally_blk)

    def label_number(self, ctx, name):
        labels = ctx.__dict__.setdefault("labels", {})
        if name not in labels:
            labels[name] = 100 + 10 * len(labels)
        return labels[name]

    def cond_no_hoist(self, ctx, n):
        """A condition evaluated where statements cannot be placed before it
        (do while, else if): no temporaries for c ? a : b."""
        ctx.no_hoist = getattr(ctx, "no_hoist", 0) + 1
        try:
            return self.cond(ctx, n)
        finally:
            ctx.no_hoist -= 1

    def cond(self, ctx, n):
        if is_expr(n, "block"):
            rs = real_stmts(n)
            n = rs[-1] if rs else n
        e = self.expr(ctx, n)
        if e.ty.base not in ("logical", "unknown"):
            ctx.todo(f"condition is not logical: {jstr(n)}")
        return e.code

    def short_circuit(self, ctx, n):
        """Evaluate a && b / a || b into a logical temporary, evaluating b only
        when needed (Fortran .and. and .or. do not short-circuit)."""
        if is_expr(n, "block"):
            n = real_stmts(n)[-1]
        if not is_expr(n, "&&", "||") or not needs_short_circuit(n):
            return self.cond(ctx, n)
        t = ctx.tmp(LOG, "cond")
        left = self.short_circuit(ctx, A(n)[0])
        ctx.emit(f"{t.fname} = {left}")
        ctx.emit(f"if ({'' if hd(n) == '&&' else '.not. '}{t.fname}) then")
        ctx.ind += 1
        guards = self.guards_of(ctx, A(n)[0]) if hd(n) == "&&" else []
        saved = [(v, v.ty) for v, _ in guards]
        for v, ty in guards:
            # isa(x, T) && ...: x has type T on the right
            ctx.emit(f"select type ({v.fname})")
            ctx.emit(f"{'class' if ty.poly else 'type'} is ({ty.dname})")
            ctx.ind += 1
            v.ty = ty
        right = self.short_circuit(ctx, A(n)[1])
        ctx.emit(f"{t.fname} = {right}")
        for v, ty in reversed(saved):
            v.ty = ty
            ctx.ind -= 1
            ctx.emit("end select")
        ctx.ind -= 1
        ctx.emit("end if")
        return t.fname

    def isa_chain(self, ctx, s):
        """If s is 'if x isa T1 ... elseif x isa T2 ... [else ...] end' with one
        polymorphic variable x, return (var, [(Ty, block)], else_block)."""
        branches = []
        var = None
        node = s
        while True:
            c = A(node)[0]
            if is_expr(c, "block"):
                rs = real_stmts(c)
                c = rs[-1] if rs else c
            c = self.typeof_test(ctx, c)
            if call_name(c) != "isa" or len(A(c)) != 3 or not is_sym(A(c)[1]):
                return None
            vname = A(c)[1]["s"]
            if var is None:
                var = vname
            elif vname != var:
                return None
            jt = type_base_name(A(c)[2])
            obj = self.structs.get(jt) or self.abstracts.get(jt)
            if obj is None:
                return None
            branches.append((Ty("derived", 0, obj.fname, poly=jt in self.abstracts), A(node)[1]))
            if len(A(node)) < 3:
                return var, branches, None
            nxt = A(node)[2]
            if is_expr(nxt, "elseif"):
                node = nxt
                continue
            return var, branches, nxt

    def typeof_only_tested(self, body, name):
        """Whether variable name is used only as typeT == K or D[typeT]."""
        ok = set()
        for x in walk(body):
            if call_name(x) in ("==", "===") and len(A(x)) == 3 and is_sym(A(x)[1], name):
                ok.add(id(A(x)[1]))
            if is_expr(x, "ref") and is_sym(A(x)[0]) and A(x)[0]["s"] in self.dict_consts \
                    and len(A(x)) == 2 and is_sym(A(x)[1], name):
                ok.add(id(A(x)[1]))
            if is_expr(x, "=") and is_sym(A(x)[0], name):
                ok.add(id(A(x)[0]))
        return all(id(x) in ok for x in walk(body) if is_sym(x, name))

    def typeof_var(self, ctx, n):
        """v if n is typeof(v), or a variable assigned only typeof(v)."""
        if call_name(n) == "typeof" and len(A(n)) == 2 and is_sym(A(n)[1]):
            return A(n)[1]["s"]
        if is_sym(n) and ctx.proc is not None:
            asg = [x for x in walk(ctx.proc.body) if is_expr(x, "=") and is_sym(A(x)[0], n["s"])]
            if len(asg) == 1 and call_name(A(asg[0])[1]) == "typeof" and is_sym(A(A(asg[0])[1])[1]):
                return A(A(asg[0])[1])[1]["s"]
        return None

    def typeof_test(self, ctx, c):
        """typeof(v) == K (or typeT == K with typeT = typeof(v)), K concrete:
        the same as v isa K."""
        if call_name(c) in ("==", "===") and len(A(c)) == 3:
            v = self.typeof_var(ctx, A(c)[1])
            if v is not None and is_sym(A(c)[2]) and A(c)[2]["s"] in self.structs:
                return {"h": "call", "a": [{"s": "isa"}, {"s": v}, A(c)[2]]}
        return c

    def type_dict_ctor(self, ctx, n):
        """D[typeof(v)]{T}(args...) for a const Dict D from types to types,
        where v's type is known here (in a select type branch): the
        constructor of the type D maps v's type to."""
        f = A(n)[0]
        if not is_expr(f, "curly") or not is_expr(A(f)[0], "ref"):
            return None
        r = A(f)[0]
        if not (is_sym(A(r)[0]) and A(r)[0]["s"] in self.dict_consts and len(A(r)) == 2):
            return None
        v = self.typeof_var(ctx, A(r)[1])
        var = ctx.lookup(v) if v else None
        if var is None or var.ty.poly or var.ty.base != "derived":
            return None
        key = next((jn for jn, st in self.structs.items() if st.fname == var.ty.dname), None)
        target = next((val for k, val in self.dict_consts[A(r)[0]["s"]] if is_sym(k, key)), None)
        if target is None or not is_sym(target):
            return None
        return {"h": "call", "a": [{"h": "curly", "a": [target] + A(f)[1:]}] + A(n)[1:]}

    def select_type(self, ctx, chain):
        var, branches, els = chain
        v = ctx.vars[var]
        saved = v.ty
        ctx.emit(f"select type ({v.fname})")
        for ty, blk in branches:
            ctx.emit(f"{'class' if ty.poly else 'type'} is ({ty.dname})")
            ctx.ind += 1
            v.ty = ty
            self.block(ctx, blk)
            v.ty = saved
            ctx.ind -= 1
        if els is not None:
            used = {A(x)[1]["q"]["s"] for x in walk(els) if field_access(x) and is_sym(A(x)[0], var)}
            done = {ty.dname for ty, _ in branches}
            rest = [st for st in self.structs.values()
                    if saved.dname in type_ancestors(st.fname)[1:] and st.fname not in done]
            if used and rest:
                # the else branch uses fields of the declared (abstract) type's
                # other subtypes: one branch for each subtype that has them
                for st in rest:
                    if used <= {f for f, _ in st.fields}:
                        ctx.emit(f"type is ({st.fname})")
                        ctx.ind += 1
                        v.ty = Ty("derived", 0, st.fname)
                        self.block(ctx, els)
                        v.ty = saved
                        ctx.ind -= 1
                ctx.emit("class default")
                ctx.emit(f'   error stop "{var} has no field {", ".join(sorted(used))}"')
            else:
                ctx.emit("class default")
                ctx.ind += 1
                self.block(ctx, els)
                ctx.ind -= 1
        ctx.emit("end select")

    def if_stmt(self, ctx, s, kw="if"):
        a = A(s)
        if kw == "if":
            chain = self.isa_chain(ctx, s)
            if chain is not None:
                v = ctx.vars.get(chain[0])
                if v is not None and v.ty.poly:
                    self.select_type(ctx, chain)
                    return
        if needs_short_circuit(a[0]):
            if kw != "if":
                # else if with a short-circuit condition: nest it in the else branch
                ctx.emit("else")
                ctx.ind += 1
                self.if_stmt(ctx, s)
                ctx.ind -= 1
                ctx.emit("end if")
                return
            c = self.short_circuit(ctx, a[0])
        elif kw != "if":
            c = self.cond_no_hoist(ctx, a[0])
        else:
            c = self.cond(ctx, a[0])
        ctx.emit(f"{kw} ({c}) then")
        ctx.ind += 1
        self.guarded_block(ctx, self.guards_of(ctx, a[0]), a[1])
        ctx.ind -= 1
        if len(a) > 2:
            e = a[2]
            if is_expr(e, "elseif"):
                self.if_stmt(ctx, e, kw="else if")
                return
            ctx.emit("else")
            ctx.ind += 1
            self.block(ctx, e)
            ctx.ind -= 1
        ctx.emit("end if")

    def return_stmt(self, ctx, val, is_last):
        p = ctx.proc
        if p is None or p.jname == "main":
            ctx.emit("stop")
            return
        if val is None or is_sym(val, "nothing"):
            if getattr(p, "option_result", False) and "#out0" in ctx.vars:
                o = ctx.vars["#out0"].fname
                ctx.emit(f"if (allocated({o})) deallocate({o})")
            if not is_last:
                ctx.emit("return")
            return
        if p.kind == "subroutine" and p.ret_param is not None:
            if is_expr(val, "call"):
                # return g!(x, ...) where g! returns x: call it
                self.call_stmt(ctx, val)
            if not is_last:
                ctx.emit("return")
            return
        if p.kind == "subroutine" and p.n_out:
            if not is_expr(val, "tuple") or len(A(val)) != p.n_out:
                ctx.todo("return value does not match the other returns: " + jstr(val))
                ctx.emit("return")
                return
            items = A(val)
            vals = []
            for k, item in enumerate(items):
                nm = p.out_names[k]
                if nm is not None and is_sym(item, nm):
                    continue
                target = ctx.vars[nm] if nm is not None else ctx.vars[f"#out{k}"]
                e = self.expr(ctx, item)
                target.ty = unify(target.ty, e.ty)
                vals.append((target, e))
            for target, e in vals:
                ctx.emit(f"{target.fname} = {convert_to(e, target.ty).code}")
            if not is_last:
                ctx.emit("return")
            return
        if is_expr(val, "=") and is_sym(A(val)[0]):
            # return x = e
            self.assign(ctx, A(val)[0], A(val)[1])
            val = A(val)[0]
        if p.kind == "function":
            if p.result_jname and is_sym(val, p.result_jname):
                if not is_last:
                    ctx.emit("return")
                return
            rv = ctx.vars["#res"] if "#res" in ctx.vars else ctx.vars[p.result_jname]
            if is_new_call(val) and getattr(p, "ctor_of", None):
                st = p.ctor_of
                rv.ty = Ty("derived", 0, st.fname)
                self.new_assign(ctx, rv.fname, st, split_call_args(val)[0])
            elif is_expr(val, "if"):
                # ternary return: expand into an if block
                self.if_assign(ctx, val, lambda e: (setattr(rv, "ty", unify(rv.ty, e.ty)),
                                                    f"{rv.fname} = {convert_to(e, rv.ty).code}")[1])
            else:
                e = self.expr(ctx, val)
                rv.ty = unify(rv.ty, e.ty)
                ctx.emit(f"{rv.fname} = {convert_to(e, rv.ty).code}")
            if not is_last:
                ctx.emit("return")
            return
        if is_expr(val, "call") and self.returns_nothing(val, ctx.proc):
            # return f(x) where f returns nothing: call it, then return
            self.call_stmt(ctx, val)
            if not is_last:
                ctx.emit("return")
            return
        ctx.todo("return value in a subroutine: " + jstr(val))
        ctx.emit("return")

    def if_assign(self, ctx, n, make, kw="if"):
        """Emit c ? a : b (possibly nested) as an if block; make(E) gives the assignment."""
        a = A(n)
        c = self.cond(ctx, a[0]) if kw == "if" else self.cond_no_hoist(ctx, a[0])
        ctx.emit(f"{kw} ({c}) then")
        ctx.ind += 1
        self.emit_value(ctx, a[1], make)
        ctx.ind -= 1
        if len(a) > 2:
            e = a[2]
            if is_expr(e, "elseif"):
                self.if_assign(ctx, e, make, kw="else if")
                return
            ctx.emit("else")
            ctx.ind += 1
            self.emit_value(ctx, e, make)
            ctx.ind -= 1
        ctx.emit("end if")

    def emit_value(self, ctx, n, make):
        rs = real_stmts(n) if is_expr(n, "block") else [n]
        for s in rs[:-1]:
            self.stmt(ctx, s)
        v = rs[-1]
        if is_expr(v, "if"):
            self.if_assign(ctx, v, make)
        elif is_expr(v, "call") and call_name(v) in ("error", "throw"):
            self.call_stmt(ctx, v)
        elif is_expr(v, "return"):
            self.stmt(ctx, v)
        else:
            line = make(self.expr(ctx, v))
            if line:
                ctx.emit(line)

    def for_loop(self, ctx, s):
        spec, body = A(s)
        specs = [x for x in A(spec) if not is_line(x)] if is_expr(spec, "block") else [spec]
        closers = []
        pre = []
        for sp in specs:
            if not is_expr(sp, "=", "in"):
                ctx.todo("unsupported loop: " + ctx.source_line())
                continue
            var, it = A(sp)
            closers.extend(self.loop_header(ctx, var, it, pre))
        ctx.loop_depth += 1
        for line in pre:
            ctx.emit(line)
        self.block(ctx, body)
        ctx.loop_depth -= 1
        for c in reversed(closers):
            ctx.ind -= 1
            ctx.emit(c)

    def iterable(self, ctx, n):
        """An array to iterate over for n: n itself, or for a struct whose
        Base.iterate/getindex delegate to one of its fields (CompositeCone ->
        its cones), that field."""
        e = self.expr(ctx, n)
        st = self.struct_of(e.ty) if e.ty.rank == 0 else None
        if st is not None and getattr(st, "iter_field", None):
            return self.expr(ctx, {"h": ".", "a": [n, {"q": {"s": st.iter_field}}]})
        return e

    def is_var_code(self, ctx, code):
        """Whether code starts with a variable (of this procedure or a host),
        not a function reference."""
        mt = re.match(r"(\w+)", code)
        if not mt:
            return False
        root = mt.group(1).lower()
        c = ctx
        while c is not None:
            if any(v.fname.lower() == root for v in c.vars.values()):
                return True
            c = c.parent
        return False

    def bind_element(self, ctx, jname, arr, idx, pre, closers):
        """Make loop variable jname refer to element idx of array arr. Elements
        of derived types are bound with associate, so that changes made
        through the loop variable reach the array, as with Julia's references;
        other elements are copied."""
        if arr.ty.dname == "j2f_string":
            xv = ctx.var(jname, STR)
            pre.append(f"{xv.fname} = {arr.code}({idx})%s")
            return
        if (arr.ty.dname or "").startswith("j2f_vec_"):
            eb = {"i": "integer", "r": "real", "l": "logical"}[arr.ty.dname[-1]]
            v = ctx.var(jname, Ty(eb, 1), role="assoc")
            v.role = "assoc"
            v.ty = Ty(eb, 1)
            ctx.emit(f"associate ({v.fname} => {arr.code}({idx})%v)")
            ctx.ind += 1
            closers.append("end associate")
            return
        if arr.ty.base == "derived":
            sel = f"{arr.code}({idx})" + ("%x" if arr.ty.poly else "")
            v = ctx.var(jname, arr.ty.elem(), role="assoc")
            v.role = "assoc"
            ctx.emit(f"associate ({v.fname} => {sel})")
            ctx.ind += 1
            closers.append("end associate")
        else:
            xv = ctx.var(jname, arr.ty.elem() if arr.ty.known else UNK)
            pre.append(f"{xv.fname} = {arr.code}({idx})")

    def loop_header(self, ctx, var, it, pre):
        """Open do loops (and associate blocks) for 'var in it'; return the
        statements that close them, innermost last."""
        closers = []
        if is_expr(var, "tuple") and len(A(var)) == 2 and all(is_sym(v) for v in A(var)):
            itn = A(it)[1] if call_name(it) == "pairs" and len(A(it)) == 2 else it
            d = self.peek(ctx, itn) if (is_sym(itn) or field_access(itn)) and getattr(self, "dict_types", None) \
                else E("", UNK)
            kv = self.dict_kv(d.ty)
            if kv:
                # for (k, v) in d: its keys and values in insertion order
                iv = ctx.tmp(INT, "i")
                ctx.emit(f"do {iv.fname} = 1, size({d.code}%keys)")
                ctx.ind += 1
                closers.append("end do")
                for jn, comp, base in ((A(var)[0]["s"], "keys", kv[0]), (A(var)[1]["s"], "vals", kv[1])):
                    xv = ctx.var(jn, Ty(base))
                    pre.append(f"{xv.fname} = {d.code}%{comp}({iv.fname})" + ("%s" if base == "character" else ""))
                return closers
        if is_expr(var, "tuple") and call_name(it) == "enumerate" and len(A(var)) == 2 \
                and all(is_sym(v) for v in A(var)):
            k, x = A(var)
            arr = self.iterable(ctx, A(it)[1])
            kv = ctx.var(k["s"], INT, role="loop")
            ctx.emit(f"do {kv.fname} = 1, size({arr.code})")
            ctx.ind += 1
            closers.append("end do")
            self.bind_element(ctx, x["s"], arr, kv.fname, pre, closers)
            return closers
        if is_expr(var, "tuple") and call_name(it) == "zip" and all(is_sym(v) for v in A(var)):
            arrs = [self.iterable(ctx, a) for a in A(it)[1:]]
            iv = ctx.tmp(INT, "i")
            ctx.emit(f"do {iv.fname} = 1, size({arrs[0].code})")
            ctx.ind += 1
            closers.append("end do")
            for v, arr in zip(A(var), arrs):
                self.bind_element(ctx, v["s"], arr, iv.fname, pre, closers)
            return closers
        if not is_sym(var):
            ctx.todo("unsupported loop variable: " + ctx.source_line())
            return closers
        rng = self.range_bounds(ctx, it)
        if rng is not None:
            lo, hi, step = rng
            v = ctx.var(var["s"], INT, role="loop")
            if v.ty.base != "integer":
                ctx.todo(f"loop variable {var['s']} is not an integer")
            ctx.emit(f"do {v.fname} = {lo}, {hi}" + (f", {step}" if step not in (None, "1") else ""))
            ctx.ind += 1
            closers.append("end do")
            return closers
        if is_sym(var) and call_name(it) == "CartesianIndices" and len(A(it)) == 2:
            # for I in CartesianIndices(a): nested loops, the first index innermost
            arr = self.expr(ctx, A(it)[1])
            ivs = [ctx.var(f"{var['s']}_{d + 1}", INT) for d in range(max(arr.ty.rank, 1))]
            for d in reversed(range(len(ivs))):
                ctx.emit(f"do {ivs[d].fname} = 1, size({arr.code}, {d + 1})")
                ctx.ind += 1
                closers.append("end do")
            ctx.tuple_vars = getattr(ctx, "tuple_vars", {})
            ctx.tuple_vars[var["s"]] = [(None, v) for v in ivs]
            return closers
        # iterate over the elements of an array
        arr = self.iterable(ctx, it)
        m = self.iterate_method(arr.ty) if is_sym(var) else None
        if m is not None:
            # a type with Base.iterate: call it until it is done
            if not (is_simple_designator(arr.code) and self.is_var_code(ctx, arr.code)):
                tv = ctx.tmp(arr.ty, "iter")
                ctx.emit(f"{tv.fname} = {arr.code}")
                arr = E(tv.fname, arr.ty)
            dctx = Ctx(self, None, True)
            init = self.expr(dctx, m.iter_init)
            st_ty = m.params[1].ty if m.params[1].ty is not None and m.params[1].ty.known else init.ty
            sv = ctx.tmp(st_ty, "state")
            dv = ctx.tmp(LOG, "done")
            vt = m.out_tys[0] if m.out_tys and m.out_tys[0] is not None else UNK
            xv = ctx.var(var["s"], vt)
            ctx.emit(f"{sv.fname} = {init.code}")
            ctx.emit("do")
            ctx.ind += 1
            ctx.emit(f"call {m.fname}({arr.code}, {sv.fname}, {xv.fname}, {dv.fname})")
            ctx.emit(f"if ({dv.fname}) exit")
            closers.append("end do")
            return closers
        if arr.ty.rank >= 1 or not arr.ty.known:
            iv = ctx.tmp(INT, "i")
            if arr.ty.rank > 1 and arr.ty.known:
                # the elements in memory (column-major) order
                tv = ctx.tmp(arr.ty.r(1), "elems")
                ctx.emit(f"{tv.fname} = reshape({arr.code}, [size({arr.code})])")
                arr = E(tv.fname, arr.ty.r(1))
            elif (not is_simple_designator(arr.code) or not self.is_var_code(ctx, arr.code)) and arr.ty.known:
                tv = ctx.tmp(arr.ty, "elems")
                ctx.emit(f"{tv.fname} = {arr.code}")
                arr = E(tv.fname, arr.ty)
            elif not is_simple_designator(arr.code):
                ctx.todo("loop over an expression: " + jstr(it))
            ctx.emit(f"do {iv.fname} = 1, size({arr.code})")
            ctx.ind += 1
            closers.append("end do")
            self.bind_element(ctx, var["s"], arr, iv.fname, pre, closers)
            return closers
        ctx.todo("unsupported loop: " + ctx.source_line())
        return closers

    def range_bounds(self, ctx, it):
        """(lo, hi, step) strings for an integer range expression, else None."""
        name = call_name(it)
        if name == ":":
            a = A(it)[1:]
            es = [self.expr(ctx, x) for x in a]
            if any(e.ty.base == "real" for e in es):
                ctx.todo("loop over a real-valued range")
            if len(es) == 2:
                return es[0].code, es[1].code, None
            return es[0].code, es[2].code, es[1].code
        if name in ("eachindex", "LinearIndices"):
            arr = self.expr(ctx, A(it)[1])
            return "1", f"size({arr.code})", None
        if name == "axes":
            arr = self.expr(ctx, A(it)[1])
            if len(A(it)) > 2:
                d = self.expr(ctx, A(it)[2])
                return "1", f"size({arr.code}, {d.code})", None
            if arr.ty.rank <= 1:
                return "1", f"size({arr.code})", None
            return None
        if name == "OneTo":
            e = self.expr(ctx, A(it)[1])
            return "1", e.code, None
        if name == "nzrange":
            m = self.expr(ctx, A(it)[1])
            j = self.expr(ctx, A(it)[2])
            jc = paren(j, P_ADD + 0.5)
            return f"{m.code}%colptr({j.code})", f"{m.code}%colptr({jc} + 1) - 1", None
        if name == "reverse" and len(A(it)) == 2:
            r = self.range_bounds(ctx, A(it)[1])
            if r is not None and r[2] is None:
                return r[1], r[0], "-1"
        if is_expr(it, "call") and name in ("range",):
            ctx.todo("range(...) loop")
        if is_sym(it) or field_access(it) or is_expr(it, "ref"):
            e = self.expr(ctx, it)
            if is_unit_range(e.ty) and e.ty.rank == 0:
                return f"{e.code}%first", f"{e.code}%last", None
        return None

    def assign(self, ctx, lhs, rhs, broadcast=False):
        if is_expr(lhs, "ref") and len(A(lhs)) == 1:
            lhs = A(lhs)[0]        # x[] = v for a zero-dimensional array (a scalar)
        vw = self.view_of(ctx, lhs, rhs)
        if vw is not None:
            # a view: its uses are translated in terms of the array it views
            ctx.views = getattr(ctx, "views", {})
            ctx.views[lhs["s"]] = vw
            return
        if is_expr(lhs, "ref") and is_sym(A(lhs)[0]) and A(lhs)[0]["s"] in getattr(ctx, "views", {}):
            node = self.view_index(ctx, A(lhs)[0]["s"], A(lhs)[1:])
            if node is not None:
                self.assign(ctx, node, rhs, broadcast)
                return
        if is_sym(lhs) and ctx.proc is not None and ctx.proc.body is not None:
            sh = self.static_shape(ctx, rhs) if assignment_count(ctx.proc.body, lhs["s"]) == 1 else None
            if sh is not None:
                ctx.var(lhs["s"]).shape_hint = sh
        if self.tuple_var_assign(ctx, lhs, rhs):
            return
        if is_expr(lhs, "ref") and len(A(lhs)) >= 2 and "setindex!" in self.procs:
            bt = self.peek(ctx, A(lhs)[0]).ty
            if self.user_method_for("setindex!", bt) is not None:
                # x[i] = v with the package's setindex! for x's type
                args = [A(lhs)[0], rhs] + self.custom_index_args(ctx, A(lhs)[0], bt, A(lhs)[1:])
                self.call_stmt(ctx, {"h": "call", "a": [{"s": "setindex!"}] + args})
                return
        if is_expr(lhs, "tuple") and call_name(rhs) == "Tuple" and len(A(rhs)) == 2 and is_sym(A(rhs)[1]):
            rhs = A(rhs)[1]       # Tuple(I) of a Cartesian index
        if is_expr(lhs, "tuple") and is_sym(rhs) and self.tuple_parts(ctx, rhs["s"]) is not None:
            # a, b, c = t for a tuple held as separate variables
            parts = self.tuple_parts(ctx, rhs["s"])
            for t, (_, v) in zip(A(lhs), parts):
                if not is_sym(t, "_"):
                    tv = self.lhs(ctx, t, v.ty)
                    ctx.emit(f"{tv.code} = {convert_to(E(v.fname, v.ty), tv.ty).code}")
            return
        if is_expr(lhs, "ref") and len(A(lhs)) == 2 and getattr(self, "dict_types", None) \
                and self.dict_kv(self.peek(ctx, A(lhs)[0]).ty):
            d = self.expr(ctx, A(lhs)[0])
            kv = self.dict_kv(d.ty)
            if kv:
                k, v = self.expr(ctx, A(lhs)[1]), self.expr(ctx, rhs)
                self.helpers.add(f"{d.ty.dname}_set")
                ctx.emit(f"call {d.ty.dname}_set({d.code}, {k.code}, {convert_to(v, Ty(kv[1])).code})")
                return
        if is_expr(lhs, "ref") and self.masked_assign(ctx, lhs, rhs):
            return
        if is_expr(lhs, "tuple"):
            self.tuple_assign(ctx, A(lhs), rhs)
            return
        if is_sym(lhs) and julia_literal_type(rhs) is not None:
            ctx.var(lhs["s"]).julia_type = julia_literal_type(rhs)
        if is_sym(lhs) and call_name(rhs) == "typeof" and ctx.proc is not None \
                and self.typeof_only_tested(ctx.proc.body, lhs["s"]):
            return   # typeT = typeof(x), used only in tests that become select type
        if is_sym(lhs) and ctx.proc is not None and lhs["s"] not in ctx.vars \
                and assignment_count(ctx.proc.body, lhs["s"]) == 1 \
                and self.is_type_node(rhs, ctx.proc.where) and not is_expr(rhs, "curly") \
                and not (is_sym(rhs) and rhs["s"] not in ctx.proc.where and rhs["s"] not in FLOAT_NAMES
                         and rhs["s"] not in INT_NAMES):
            # T = eltype(x), T = Float64 ...: a type for zero(T), T(x), eps(T)
            t = self.type_of_typenode(rhs, ctx.proc.where)
            if t is not None:
                ctx.proc.where[lhs["s"]] = t.elem() if call_name(rhs) == "eltype" or t.rank == 0 else t
                return
        if is_expr(lhs, "::"):
            t = self.type_of_typenode(A(lhs)[1], ctx.proc.where if ctx.proc else {})
            if is_sym(A(lhs)[0]):
                ctx.var(A(lhs)[0]["s"], t)
            lhs = A(lhs)[0]
        if is_function_lhs(lhs):
            lf = local_function_parts(lhs, rhs)
            if lf is not None:
                ctx.lambdas[lf[0]] = (lf[1], lf[2])   # inlined where it is called
            self.define_local_function(ctx, lhs, rhs)
            return
        if is_sym(lhs) and re.fullmatch(r"(M|Mat|V|Vec)\d*T", lhs["s"]) and is_expr(rhs, "call") \
                and ctx.lookup(lhs["s"]) is None:
            return      # a type computed for a type parameter (M3T = ...): no value
        if is_sym(lhs) and is_expr(rhs, "->"):
            lp = lambda_parts(rhs)
            if lp is not None:
                ctx.lambdas[lhs["s"]] = lp
            ps = A(rhs)[0]
            pnodes = A(ps) if is_expr(ps, "tuple") else [ps]
            call = {"h": "call", "a": [lhs] + pnodes}
            self.define_local_function(ctx, call, A(rhs)[1])
            return
        if is_expr(rhs, "=") and is_sym(lhs):
            # chained assignment a = b = e
            self.assign(ctx, A(rhs)[0], A(rhs)[1])
            rhs = A(rhs)[0]
        if is_sym(lhs) and is_new_call(rhs) and getattr(ctx.proc, "ctor_of", None):
            st = ctx.proc.ctor_of
            v = ctx.var(lhs["s"], Ty("derived", 0, st.fname))
            self.new_assign(ctx, v.fname, st, split_call_args(rhs)[0])
            return
        if is_expr(rhs, "macrocall") and (qname(A(rhs)[0]) or "") in ("@sprintf", "Printf.@sprintf"):
            self.sprintf_assign(ctx, lhs, [a for a in A(rhs)[1:] if not is_line(a)])
            return
        if is_sym(lhs) and call_name(rhs) == "Stateful" and len(A(rhs)) == 2:
            # it = Iterators.Stateful(xs): a counter over xs
            cv = ctx.tmp(INT, "next")
            ctx.stateful[lhs["s"]] = (A(rhs)[1], cv)
            ctx.emit(f"{cv.fname} = 0")
            return
        if call_name(rhs) == "popfirst!" and len(A(rhs)) == 2 and is_sym(A(rhs)[1]) \
                and ctx.find_stateful(A(rhs)[1]["s"]) is not None:
            e = self.stateful_next(ctx, A(rhs)[1]["s"])
            t = self.lhs(ctx, lhs, e.ty)
            if t.ty.poly and t.ty.rank == 0:
                ctx.emit(f"if (allocated({t.code})) deallocate({t.code})")
                ctx.emit(f"allocate({t.code}, source={e.code})")
            else:
                ctx.emit(f"{t.code} = {e.code}")
            return
        if call_name(rhs) in ("pop!", "popfirst!") and len(A(rhs)) == 2:
            a = self.expr(ctx, A(rhs)[1])
            t = self.lhs(ctx, lhs, a.ty.elem())
            if call_name(rhs) == "pop!":
                ctx.emit(f"{t.code} = {a.code}(size({a.code}))")
                ctx.emit(f"{a.code} = {a.code}(1:size({a.code}) - 1)")
            else:
                ctx.emit(f"{t.code} = {a.code}(1)")
                ctx.emit(f"{a.code} = {a.code}(2:)")
            return
        if is_sym(lhs) and (is_expr(rhs, "vect") and not A(rhs) or
                            (is_expr(rhs, "ref") and is_sym(A(rhs)[0], "Any") and len(A(rhs)) == 1)):
            # x = []: the element type comes from what is pushed later
            v = ctx.var(lhs["s"])
            if not v.ty.known:
                v.ty = Ty("unknown", 1)
            if ctx.loop_depth > 0:
                ctx.emit(f"if (allocated({v.fname})) deallocate({v.fname})")
            ctx.emit(f"allocate({v.fname}(0))")
            return
        if call_name(rhs) in ctx.lambdas and is_sym(A(rhs)[0]):
            ps, body = ctx.lambdas[call_name(rhs)]
            pos, kw = split_call_args(rhs)
            if len(ps) == len(pos) and not kw:
                sub = substitute(body, dict(zip(ps, pos)))
                if is_expr(sub, "if"):
                    self.assign(ctx, lhs, sub, broadcast)
                    return
        if is_sym(rhs, "nothing") and is_sym(lhs):
            v = ctx.var(lhs["s"])
            if v.role not in ("param", "assoc"):
                v.maybe_nothing = True
                ctx.emit(f"if (allocated({v.fname})) deallocate({v.fname})")
                return
        if is_sym(rhs, "nothing") and is_expr(lhs, ".") and field_access(lhs):
            t = self.expr(ctx, lhs)
            if self.may_be_nothing(ctx, lhs, t):
                ctx.emit(f"if (allocated({t.code})) deallocate({t.code})")
                return
        # allocation forms
        if is_sym(lhs) or is_expr(lhs, "."):
            if self.alloc_assign(ctx, lhs, rhs):
                return
            if self.box_array_assign(ctx, lhs, rhs):
                return
        if is_sym(lhs) and is_expr(rhs, "if") and not broadcast and self.pointer_alias(ctx, lhs, rhs):
            return
        if is_expr(rhs, "if") and not broadcast and any(
                is_sym(b, "nothing") or is_expr(b, "call") for b in A(rhs)[1:]):
            self.stmt_(ctx, ternary_to_if(lhs, rhs))
            return
        if is_expr(rhs, "if") and not broadcast:
            target = self.lhs(ctx, lhs, None)
            if target is not None:
                def make(e, target=target, lhs=lhs):
                    t = self.lhs(ctx, lhs, e.ty)
                    code = convert_to(e, t.ty).code
                    return None if code == t.code else f"{t.code} = {code}"
                self.if_assign(ctx, rhs, make)
                return
        # call to a user subroutine whose value is a returned argument
        cn = call_name(rhs)
        if cn is not None and cn in self.procs and is_sym(lhs) and any(
                getattr(m, "option_result", False) for m in self.procs[cn]):
            v = ctx.var(lhs["s"])
            if v.role not in ("param", "assoc"):
                v.maybe_nothing = True
            self.tuple_assign(ctx, [lhs], rhs)
            return
        if cn is not None and cn in self.procs and self.use_user_method(ctx, cn, split_call_args(rhs)[0]):
            pos, kw = split_call_args(rhs)
            m = self.resolve(cn, [self.expr(ctx, a).ty for a in pos], len(kw))
            if m is not None and m.kind == "subroutine" and m.ret_param is not None:
                self.call_stmt(ctx, rhs)
                if m.ret_param < len(pos):
                    src = self.expr(ctx, pos[m.ret_param])
                    t = self.lhs(ctx, lhs, src.ty)
                    if t.code != src.code:
                        ctx.emit(f"{t.code} = {src.code}")
                return
            if m is not None and m.kind == "subroutine" and m.n_out:
                ctx.todo(f"{cn} returns {m.n_out} values but its result is assigned to one variable")
        e = self.expr(ctx, rhs)
        t = self.lhs(ctx, lhs, e.ty, broadcast=broadcast)
        if t is None:
            return
        if t.ty.poly and t.ty.rank == 0 and e.ty.base == "derived" and not broadcast:
            # polymorphic target: (re)allocate it with the value's dynamic type
            v = ctx.vars.get(lhs["s"]) if is_sym(lhs) else None
            if v is not None and v.role in ("param", "assoc"):
                ctx.todo(f"assignment to the polymorphic argument {jstr(lhs)}")
                ctx.emit(f"{t.code} = {e.code}")
                return
            ctx.emit(f"if (allocated({t.code})) deallocate({t.code})")
            ctx.emit(f"allocate({t.code}, source={e.code})")
            return
        if not broadcast and is_sym(lhs) and e.ty.rank > 0 and (
                is_sym(rhs) or call_name(rhs) in ("view", "reshape", "vec", "transpose")
                or (is_expr(rhs, "macrocall") and (qname(A(rhs)[0]) or "") in ("@view", "@views"))):
            ctx.todo(f"in Julia {jstr(lhs)} shares memory with {jstr(rhs)} (an alias); "
                     f"this assignment copies, so later changes to one do not reach the other")
        code = convert_to(e, t.ty).code
        ctx.emit(f"{t.code} = {code}")

    def lhs(self, ctx, n, ty, broadcast=False):
        if is_sym(n):
            v = ctx.var(n["s"], ty if (ty is not None and not broadcast) else None)
            if broadcast and not v.ty.known and ty is not None:
                v.ty = ty
            return E(v.fname, v.ty)
        if is_expr(n, "ref", "."):
            if is_expr(n, ".") and not field_access(n):
                ctx.todo("unsupported assignment target " + jstr(n))
                return E(jstr(n), UNK)
            e = self.expr(ctx, n)
            if is_expr(n, ".") and not e.ty.known and ty is not None:
                pass
            return e
        ctx.todo("unsupported assignment target " + jstr(n))
        return None

    def tuple_assign(self, ctx, targets, rhs):
        cn = call_name(rhs)
        if cn == "promote" and len(A(rhs)) - 1 == len(targets) \
                and not any(is_expr(x, "...") for x in A(rhs)[1:]):
            # u, v = promote(a, b): the values converted to their common type
            es = [self.expr(ctx, x) for x in A(rhs)[1:]]
            t = es[0].ty
            for e in es[1:]:
                t = promote(t, e.ty)
            for tg, e in zip(targets, es):
                if not is_sym(tg, "_"):
                    tv = self.lhs(ctx, tg, t)
                    ctx.emit(f"{tv.code} = {convert_to(e, t).code}")
            return
        # m, n = size(A)
        if cn == "size" and len(A(rhs)) == 2:
            arr = self.expr(ctx, A(rhs)[1])
            for k, t in enumerate(targets, 1):
                if is_sym(t, "_"):
                    continue
                tv = self.lhs(ctx, t, INT)
                if arr.ty.dname == "j2f_sym_csc":
                    arr = E(f"{arr.code}%a", Ty("derived", 0, "sparse_csc"))
                if arr.ty.dname == "sparse_csc":
                    ctx.emit(f"{tv.code} = {arr.code}%{'mn'[k - 1]}")
                else:
                    ctx.emit(f"{tv.code} = size({arr.code}, {k})")
            return
        if cn == "divrem":
            a, b = (self.expr(ctx, x) for x in A(rhs)[1:3])
            q = self.lhs(ctx, targets[0], INT)
            r = self.lhs(ctx, targets[1], INT)
            ctx.emit(f"{q.code} = {paren(a, P_MUL)} / {paren(b, P_MUL + 0.5)}")
            ctx.emit(f"{r.code} = mod({a.code}, {b.code})")
            return
        if cn in ("findmax", "findmin"):
            arr = self.expr(ctx, A(rhs)[1])
            f = "max" if cn == "findmax" else "min"
            v = self.lhs(ctx, targets[0], arr.ty.elem())
            i = self.lhs(ctx, targets[1], INT)
            ctx.emit(f"{v.code} = {f}val({arr.code})")
            ctx.emit(f"{i.code} = {f}loc({arr.code}, 1)")
            return
        if cn == "extrema":
            arr = self.expr(ctx, A(rhs)[1])
            lo = self.lhs(ctx, targets[0], arr.ty.elem())
            hi = self.lhs(ctx, targets[1], arr.ty.elem())
            ctx.emit(f"{lo.code} = minval({arr.code})")
            ctx.emit(f"{hi.code} = maxval({arr.code})")
            return
        if cn is not None and cn in self.procs and self.use_user_method(ctx, cn, split_call_args(rhs)[0]):
            pos, kw = split_call_args(rhs)
            arg_es = [self.expr(ctx, a) for a in pos]
            m = self.resolve(cn, [e.ty for e in arg_es], len(kw))
            if m is not None and m.n_out == len(targets):
                outs = []
                for k, t in enumerate(targets):
                    oty = m.out_tys[k] if k < len(m.out_tys) else None
                    if is_sym(t, "_"):
                        tv = ctx.tmp(oty or UNK, "discard")
                        outs.append(tv.fname)
                    else:
                        outs.append(self.lhs(ctx, t, oty).code)
                callee, args, m = self.proc_call(ctx, cn, pos, kw, arg_es)
                # an output that is also an input (A, p = f(A)) gets a temporary:
                # Fortran forbids passing one variable to both
                after = []
                for k, o in enumerate(outs):
                    if any(o == a or a.endswith("=" + o) for a in args):
                        oty = m.out_tys[k] if k < len(m.out_tys) else UNK
                        tv = ctx.tmp(oty, "out")
                        after.append(f"{o} = {tv.fname}")
                        outs[k] = tv.fname
                names = getattr(m, "out_fnames", None)
                if names and len(names) == len(outs):
                    # by keyword: the callee may have optional arguments before them
                    outs = [f"{nm}={o}" for nm, o in zip(names, outs)]
                ctx.emit(wrap_call(f"call {callee}", args + outs))
                for ln in after:
                    ctx.emit(ln)
                return
            ctx.todo(f"{cn} does not return {len(targets)} values")
        if is_expr(rhs, "tuple") and len(A(rhs)) == len(targets):
            es = [self.expr(ctx, x) for x in A(rhs)]
            lhs_names = {base_symbol(t) for t in targets} - {None}
            used = any(x in lhs_names for r in A(rhs) for x in value_symbols(r))
            if used:
                tmps = []
                for e in es:
                    tv = ctx.tmp(e.ty, "tmp")
                    ctx.emit(f"{tv.fname} = {e.code}")
                    tmps.append(E(tv.fname, e.ty))
                es = tmps
            for t, e in zip(targets, es):
                tv = self.lhs(ctx, t, e.ty)
                ctx.emit(f"{tv.code} = {convert_to(e, tv.ty).code}")
            return
        e = self.expr(ctx, rhs)
        if e.ty.rank == 1 and e.ty.base in ("integer", "real", "logical"):
            # (a, b) = v for a tuple held as an array
            src = e.code
            if not is_simple_designator(src):
                tv = ctx.tmp(e.ty, "tup")
                ctx.emit(f"{tv.fname} = {src}")
                src = tv.fname
            for k, t in enumerate(targets, 1):
                if is_sym(t, "_"):
                    continue
                tv = self.lhs(ctx, t, e.ty.elem())
                ctx.emit(f"{tv.code} = {src}({k})")
            return
        ctx.todo("unsupported multiple assignment: " + ctx.source_line())
        ctx.emit(f"! {', '.join(jstr(t) for t in targets)} = {e.code}")

    # ---- allocation
    def alloc_assign(self, ctx, lhs, rhs):
        """Translate x = zeros(n) and friends into allocate statements."""
        if not is_expr(rhs, "call"):
            return False
        fn = A(rhs)[0]
        name = call_name(rhs)
        pos, kw = split_call_args(rhs)
        where = ctx.proc.where if ctx.proc else {}
        elem, dims, source, mold = None, None, None, None
        if is_expr(fn, "curly") and qname(A(fn)[0]) in (VEC_NAMES | MAT_NAMES | ARR_NAMES):
            base = qname(A(fn)[0])
            targs = A(fn)[1:]
            elem = (self.type_of_typenode(targs[0], where) if targs else REAL) or REAL
            if pos and is_sym(pos[0], "undef"):
                dims = pos[1:]
            elif not pos:
                dims = [{"i": "0"}]
            else:
                return False
        elif name in ("zeros", "ones", "falses", "trues"):
            elem = LOG if name in ("falses", "trues") else REAL
            dims = pos
            if pos and self.is_type_node(pos[0], where):
                elem = self.type_of_typenode(pos[0], where) or REAL
                dims = pos[1:]
            source = {"zeros": "0", "ones": "1", "falses": ".false.", "trues": ".true."}[name]
        elif name == "fill" and len(pos) >= 2:
            v = self.expr(ctx, pos[0])
            elem = v.ty.elem() if v.ty.known else REAL
            dims = pos[1:]
            source = v.code
        elif name == "similar" and pos:
            arr = self.expr(ctx, pos[0])
            rest = pos[1:]
            elem = arr.ty.elem() if arr.ty.known else REAL
            if rest and self.is_type_node(rest[0], where):
                elem = self.type_of_typenode(rest[0], where) or REAL
                rest = rest[1:]
            if rest:
                dims = rest
            else:
                mold = arr
        elif name == "spzeros":
            return False     # an ordinary assignment (f_spzeros)
        else:
            return False
        if mold is None:
            dims = self.dims_list(ctx, dims)
            if dims is None:
                return False
            rank = len(dims)
        else:
            rank = mold.ty.rank
        target = self.lhs(ctx, lhs, elem.r(rank))
        if target is None:
            return False
        if is_sym(lhs):
            ctx.vars[lhs["s"]].alloc = True
        if ctx.loop_depth > 0 or (is_sym(lhs) and ctx.vars[lhs["s"]].role == "param"):
            ctx.emit(f"if (allocated({target.code})) deallocate({target.code})")
        if mold is not None:
            ctx.emit(f"allocate({target.code}, mold={mold.code})")
            return True
        shape = ", ".join(dims)
        if source is not None:
            if elem.base == "complex" and re.fullmatch(r"-?\d+", source):
                source = f"({source}.0_dp, 0.0_dp)"
            elif elem.base == "real" and re.fullmatch(r"-?\d+", source):
                source += ".0_dp"
            elif elem.base == "real" and source in self.int_like_codes():
                source = f"real({source}, dp)"
            ctx.emit(f"allocate({target.code}({shape}), source={source})")
        else:
            ctx.emit(f"allocate({target.code}({shape}))")
        return True

    def int_like_codes(self):
        return set()

    def alias_value(self, ctx, n):
        """The array variable an expression stands for, if it is one: a
        variable or field, or f!(y, ...) of a mutating function that returns
        its argument y. (call to make first or None, value node) or None."""
        if is_expr(n, "block"):
            rs = real_stmts(n)
            if len(rs) != 1:
                return None
            n = rs[0]
        if is_sym(n) or field_access(n):
            return None, n
        cn = call_name(n)
        if cn in self.procs:
            pos, _ = split_call_args(n)
            ms = self.procs[cn]
            if all(m.kind == "subroutine" and m.ret_param is not None for m in ms):
                k = ms[0].ret_param
                if k < len(pos) and (is_sym(pos[k]) or field_access(pos[k])):
                    return n, pos[k]
        return None

    def pointer_alias(self, ctx, lhs, rhs):
        """x = c ? a : f!(y, ...): in Julia x is then the array a or y itself,
        which one depending on c; translate x as a pointer to it (the arrays
        it may point to get the target attribute)."""
        a = A(rhs)
        if len(a) != 3 or ctx.proc is None or ctx.proc.body is None:
            return False
        name = lhs["s"]
        v0 = ctx.lookup(name)
        if (v0 is not None and v0.role != "local") or assignment_count(ctx.proc.body, name) != 1:
            return False
        branches = [self.alias_value(ctx, a[1]), self.alias_value(ctx, a[2])]
        if None in branches:
            return False
        es = [self.expr(ctx, val) for _, val in branches]
        if not all(e.ty.rank >= 1 and is_simple_designator(e.code) for e in es):
            return False
        v = ctx.var(name, es[0].ty)
        v.pointer = True
        c = self.cond(ctx, a[0])
        for k, (call, val) in enumerate(branches):
            ctx.emit(f"if ({c}) then" if k == 0 else "else")
            ctx.ind += 1
            if call is not None:
                self.call_stmt(ctx, call)
            ctx.emit(f"{v.fname} => {self.expr(ctx, val).code}")
            base, _ = lhs_base(val)
            tv = ctx.lookup(base) if base else None
            if tv is not None:
                tv.target = True
            ctx.ind -= 1
        ctx.emit("end if")
        return True

    def stateful_next(self, ctx, name):
        """popfirst!(it) for it = Iterators.Stateful(xs): advance the counter
        and give the element."""
        arr_node, cv = ctx.find_stateful(name)
        ctx.emit(f"{cv.fname} = {cv.fname} + 1")
        return self.index(ctx, {"h": "ref", "a": [arr_node, {"s": cv.jname}]})

    def typed_vect(self, ctx, n):
        """Julia parses T[a, b] as indexing; return it as a typed_vect node if
        the base names a type rather than a variable."""
        if not is_expr(n, "ref"):
            return n
        b = A(n)[0]
        where = ctx.proc.where if ctx.proc else {}
        if is_sym(b) and b["s"] not in ctx.vars and (
                b["s"] in self.structs or b["s"] in self.abstracts or b["s"] in where
                or b["s"] in FLOAT_NAMES or b["s"] in INT_NAMES or b["s"] in ("Bool", "String")):
            return {"h": "typed_vect", "a": A(n)}
        if is_expr(b, "curly") and type_base_name(b) in (set(self.structs) | set(self.abstracts)
                                                         | RANGE_TYPES):
            return {"h": "typed_vect", "a": A(n)}
        return n

    def box_array_assign(self, ctx, lhs, rhs):
        """x = Shape[Circle(1.0), Rect(2.0, 3.0)] (or an untyped vector whose
        elements have different types of one hierarchy): allocate an array of
        boxes and each element with its own dynamic type."""
        where = ctx.proc.where if ctx.proc else {}
        rhs = self.typed_vect(ctx, rhs)
        if is_expr(rhs, "typed_vect"):
            et = self.type_of_typenode(A(rhs)[0], where)
            items = A(rhs)[1:]
            if et is None or not (et.base == "derived" and et.poly):
                return False
            es = [self.expr(ctx, x) for x in items]
        elif is_expr(rhs, "vect") and A(rhs):
            es = [self.expr(ctx, x) for x in A(rhs)]
            et = UNK
            for e in es:
                et = unify(et, e.ty)
            if not (et.base == "derived" and et.poly and et.rank == 0):
                return False
        else:
            return False
        target = self.lhs(ctx, lhs, et.r(1))
        if target is None:
            return False
        if ctx.loop_depth > 0 or (is_sym(lhs) and ctx.vars[lhs["s"]].role == "param"):
            ctx.emit(f"if (allocated({target.code})) deallocate({target.code})")
        ctx.emit(f"allocate({target.code}({len(es)}))")
        for k, e in enumerate(es, 1):
            ctx.emit(f"allocate({target.code}({k})%x, source={e.code})")
        return True

    def is_type_node(self, n, where):
        if is_sym(n):
            s = n["s"]
            return (s in where or s in FLOAT_NAMES or s in INT_NAMES or s in ("Bool", "ComplexF64")
                    or s in self.type_aliases)
        cn = call_name(n)
        if cn in ("eltype", "typeof", "promote_type") and len(A(n)) >= 2:
            return True
        if cn in ("float", "real", "complex", "widen") and len(A(n)) == 2:
            return self.is_type_node(A(n)[1], where)
        return is_expr(n, "curly")

    def type_call(self, n, where):
        """Ty of a type computed by a call (eltype(x), typeof(x),
        promote_type(S, T), float(T), real(T)), or None."""
        cn = call_name(n)
        args = A(n)[1:]
        ctx = getattr(self, "cur_ctx", None)

        def of(x):
            if self.is_type_node(x, where):
                return self.type_of_typenode(x, where)
            if ctx is None:
                return None
            t = self.peek(ctx, x).ty
            return t if t.known else None
        if cn == "eltype" and len(args) == 1:
            t = of(args[0])
            return t.elem() if t is not None else None
        if cn == "typeof" and len(args) == 1:
            return of(args[0])
        if cn == "promote_type" and args:
            ts = [of(x) for x in args]
            if any(t is None for t in ts):
                return None
            t = ts[0]
            for u in ts[1:]:
                t = promote(t, u)
            return t
        if cn in ("float", "real", "complex", "widen") and len(args) == 1:
            t = of(args[0])
            if t is None:
                return None
            if cn == "complex":
                return CPLX.r(t.rank)
            if cn == "widen":
                return t
            if t.base == "complex" and cn == "float":
                return t
            return REAL.r(t.rank)
        return None

    def dims_list(self, ctx, dims):
        if len(dims) == 1:
            d = dims[0]
            if is_expr(d, "tuple"):
                dims = A(d)
            elif call_name(d) == "size" and len(A(d)) == 2:
                arr = self.expr(ctx, A(d)[1])
                if arr.ty.rank >= 1:
                    return [f"size({arr.code}, {k})" for k in range(1, arr.ty.rank + 1)]
                return None
        out = []
        for d in dims:
            e = self.expr(ctx, d)
            if e.ty.rank != 0:
                return None
            out.append(e.code)
        return out

    # ---- calls as statements
    def call_stmt(self, ctx, s):
        name = call_name(s)
        pos, kw = split_call_args(s)
        if name in ("println", "print"):
            self.print_stmt(ctx, pos, newline=(name == "println"))
            return
        if name in ("error", "throw") and getattr(ctx, "try_stack", None):
            label, flag, kind, msg = ctx.try_stack[-1]
            if name == "error":
                ename = "ErrorException"
                text = self.f_string(ctx, pos, []) if pos else E('""', STR)
            else:
                exc = pos[0] if pos else None
                ename = call_name(exc) or (jstr(exc) if exc is not None else "ErrorException")
                msgs = [a for a in A(exc)[1:] if is_str(a)] if is_expr(exc, "call") else []
                text = E(fstring(msgs[0] if msgs else ename), STR)
            ctx.emit(f"{flag.fname} = .true.")
            ctx.emit(f"{kind.fname} = {fstring(ename)}")
            ctx.emit(f"{msg.fname} = {text.code}")
            ctx.emit(f"exit {label}")
            return
        if name in ("error", "throw"):
            if name == "error" and len(pos) == 1 and is_str(pos[0]):
                ctx.emit(f"error stop {fstring(pos[0])}")
            elif name == "error":
                self.print_stmt(ctx, pos, newline=True)
                ctx.emit("error stop")
            else:
                # throw(DomainError(x, "message")): use the exception name and message
                exc = pos[0] if pos else None
                ename = call_name(exc) or (jstr(exc) if exc is not None else "error")
                msgs = [a for a in A(exc)[1:] if is_str(a)] if is_expr(exc, "call") else []
                text = f"{ename}: {msgs[0]}" if msgs else ename
                ctx.emit(f"error stop {fstring(text)}")
            return
        if name in ("fill!",) and len(pos) == 2:
            a, v = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            ctx.emit(f"{a.code} = {convert_to(v, a.ty.elem()).code}")
            return
        if name in ("copyto!", "copy!") and len(pos) == 2:
            a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            ctx.emit(f"{a.code} = {b.code}")
            return
        if name == "push!" and len(pos) >= 2 and self.expr(ctx, pos[0]).ty.poly:
            a = self.expr(ctx, pos[0])
            ab = next((x for x in self.abstracts.values() if x.fname == a.ty.dname), None)
            if ab is not None:
                ab.push_used = True
            for x in pos[1:]:
                ctx.emit(f"call {box_name(a.ty.dname)}_push({a.code}, {self.expr(ctx, x).code})")
            return
        if name == "delete!" and len(pos) == 2:
            d = self.expr(ctx, pos[0])
            if self.dict_kv(d.ty):
                k = self.expr(ctx, pos[1])
                self.helpers.add(f"{d.ty.dname}_delete")
                ctx.emit(f"call {d.ty.dname}_delete({d.code}, {k.code})")
                return
            if d.ty.dname == "set":
                x = self.expr(ctx, pos[1])
                ctx.emit(f"{d.code} = pack({d.code}, {d.code} /= {x.code})")
                return
        if name == "push!" and len(pos) >= 2 and self.expr(ctx, pos[0]).ty.dname == "set":
            a = self.expr(ctx, pos[0])
            for x in pos[1:]:
                xe = convert_to(self.expr(ctx, x), a.ty.elem())
                ctx.emit(f"if (.not. any({a.code} == {xe.code})) {a.code} = [{a.code}, {xe.code}]")
            return
        if name == "push!" and len(pos) >= 2:
            a = self.expr(ctx, pos[0])
            ves = [self.expr(ctx, x) for x in pos[1:]]
            if not a.ty.known and is_sym(pos[0]) and pos[0]["s"] in ctx.vars:
                # x = [] then push!: the pushed values give the element type
                v = ctx.vars[pos[0]["s"]]
                et = UNK
                for e in ves:
                    et = unify(et, e.ty)
                v.ty = et.r(1)
                a = E(a.code, v.ty)
            if is_unit_range(a.ty):
                vals = [self.expr_as(ctx, x, a.ty.elem()).code for x in pos[1:]]
            else:
                vals = [convert_to(e, a.ty.elem()).code for e in ves]
            ctx.emit(f"{a.code} = [{a.code}, {', '.join(vals)}]")
            return
        if name == "pop!" and len(pos) == 1:
            a = self.expr(ctx, pos[0])
            ctx.emit(f"{a.code} = {a.code}(1:size({a.code}) - 1)")
            return
        if name == "insert!" and len(pos) == 3:
            a, i, x = (self.expr(ctx, p) for p in pos)
            ic = paren(i, P_ADD + 0.5)
            ctx.emit(f"{a.code} = [{a.code}(1:{ic} - 1), {convert_to(x, a.ty.elem()).code}, "
                     f"{a.code}({i.code}:)]")
            return
        if name == "deleteat!" and len(pos) == 2:
            a, i = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            if i.ty.rank != 0:
                ctx.todo("deleteat! of several indices")
            ic = paren(i, P_ADD + 0.5)
            ctx.emit(f"{a.code} = [{a.code}(1:{ic} - 1), {a.code}({ic} + 1:)]")
            return
        if name == "empty!" and len(pos) == 1:
            a = self.expr(ctx, pos[0])
            ctx.emit(f"{a.code} = {a.code}(1:0)")
            return
        if name == "resize!" and len(pos) == 2:
            a, n = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            z = "0.0_dp" if a.ty.base == "real" else (".false." if a.ty.base == "logical" else "0")
            nc = paren(n, P_ADD + 0.5)
            ctx.emit(f"{a.code} = [{a.code}(1:min({n.code}, size({a.code}))), "
                     f"spread({z}, 1, max(0, {nc} - size({a.code})))]")
            return
        if name == "normalize!" and len(pos) == 1:
            v = self.expr(ctx, pos[0])
            ctx.emit(f"{v.code} = {v.code} / norm2({v.code})")
            return
        if name in ("sizehint!", "precompile", "reset_timer!", "disable_timer!", "enable_timer!"):
            return      # performance hints, precompilation and timers: nothing to do
        if name == "foreach" and len(pos) >= 2:
            # foreach(f, xs): a loop applying the function body to each element
            lam = self.as_lambda(ctx, pos[0])
            if lam is not None and len(lam[0]) == len(pos) - 1:
                tmp = f"#each{id(s)}"
                if len(pos) == 2:
                    loop = {"h": "for", "a": [{"h": "=", "a": [{"s": tmp}, pos[1]]},
                                              {"h": "block", "a": [substitute(lam[1], {lam[0][0]: {"s": tmp}})]}]}
                else:
                    names = [f"{tmp}_{k}" for k in range(len(pos) - 1)]
                    loop = {"h": "for", "a": [{"h": "=", "a": [{"h": "tuple", "a": [{"s": n} for n in names]},
                                                               {"h": "call", "a": [{"s": "zip"}] + pos[1:]}]},
                                              {"h": "block", "a": [substitute(lam[1], {p: {"s": n} for p, n
                                                                                       in zip(lam[0], names)})]}]}
                self.stmt_(ctx, loop)
                return
        if name == "filter!" and len(pos) == 2:
            a = self.expr(ctx, pos[1])
            m = self.hof(ctx, "filter", pos, kw)
            if m is not None:
                ctx.emit(f"{a.code} = {m.code}")
                return
        if name == "mul!" and len(pos) == 5:
            # mul!(y, A, x, alpha, beta): y = alpha*A*x + beta*y
            y = self.expr(ctx, pos[0])
            r = self.expr(ctx, {"h": "call", "a": [{"s": "*"}, pos[1], pos[2]]})
            al, be = self.expr(ctx, pos[3]), self.expr(ctx, pos[4])
            ctx.emit(f"{y.code} = {paren(al, P_MUL)} * {paren(r, P_MUL + 0.5)} + "
                     f"{paren(be, P_MUL)} * {y.code}")
            return
        if name == "dropzeros!" and len(pos) == 1:
            a = self.expr(ctx, pos[0])
            if a.ty.dname == "sparse_csc":
                self.helpers.add("j2f_dropzeros")
                ctx.emit(f"call j2f_dropzeros({a.code})")
                return
        if name in ("triu!", "tril!") and pos:
            a = self.expr(ctx, pos[0])
            r = self.band(ctx, pos, name == "triu!")
            if r is not None:
                ctx.emit(f"{a.code} = {r.code}")
            return
        if name == "sort!" and pos:
            a = self.expr(ctx, pos[0])
            p = self.f_sortperm(ctx, pos, kw)
            ctx.emit(f"{a.code} = {a.code}({p.code})")
            return
        if name in ("seekstart", "seek", "close", "flush", "rewind") and pos:
            e = self.iobuf_arg(ctx, pos[0])
            if e is not None:
                if name in ("seekstart", "rewind"):
                    ctx.emit(f"{e.code}%pos = 1")
                return
        if name == "write" and len(pos) >= 2 and self.iobuf_arg(ctx, pos[0]) is not None:
            self.print_stmt(ctx, pos, newline=False)
            return
        if name == "writedlm" and len(pos) >= 2 and self.iobuf_arg(ctx, pos[0]) is not None:
            io = self.iobuf_arg(ctx, pos[0])
            a = self.expr(ctx, pos[1])
            d = self.str_arg(ctx, pos[2]) if len(pos) > 2 else E("achar(9)", STR)
            h = "j2f_writedlm_i" if a.ty.base == "integer" else "j2f_writedlm_r"
            self.helpers.add(h)
            ctx.emit(f"call {h}({io.code}, {a.code}, {d.code})")
            return
        if name == "mktemp" and pos and is_expr(pos[0], "->"):
            # mktemp() do path, io ... end: an in-memory buffer stands in for the file
            ps, body = A(pos[0])
            names = [x["s"] for x in (A(ps) if is_expr(ps, "tuple") else [ps]) if is_sym(x)]
            if len(names) == 2:
                self.uses_iobuf = True
                pv = ctx.var(names[0], STR)
                iov = ctx.var(names[1], Ty("derived", 0, "j2f_iobuf"))
                ctx.emit(f'{pv.fname} = "j2f_buffer"')
                ctx.emit(f'{iov.fname} = j2f_iobuf("", 1)')
                self.block(ctx, body)
                return
        if name == "shuffle!" and pos:
            g, rest = self.rng_arg(ctx, pos)
            a = self.expr(ctx, rest[0])
            h = "j2f_shuffle_i" if a.ty.base == "integer" else "j2f_shuffle_r"
            self.helpers.add(h)
            ctx.emit(f"call {h}({g}, {a.code})")
            return
        if name in ("Random.seed!", "seed!") and pos:
            self.uses_rng = True
            self.helpers.add("j2f_rng_new")
            ctx.emit(f"j2f_default_rng = j2f_rng_new({self.expr(ctx, pos[-1]).code})")
            return
        if name == "pushfirst!" and len(pos) >= 2:
            a = self.expr(ctx, pos[0])
            vs = [convert_to(self.expr(ctx, x), a.ty.elem()).code for x in pos[1:]]
            ctx.emit(f"{a.code} = [{', '.join(vs)}, {a.code}]")
            return
        if name == "append!" and len(pos) == 2:
            a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            ctx.emit(f"{a.code} = [{a.code}, {b.code}]")
            return
        if name == "mul!" and len(pos) == 3:
            y = self.expr(ctx, pos[0])
            r = self.expr(ctx, {"h": "call", "a": [{"s": "*"}, pos[1], pos[2]]})
            ctx.emit(f"{y.code} = {r.code}")
            return
        if name == "rmul!" and len(pos) == 2:
            x, a = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            ctx.emit(f"{x.code} = {x.code} * {paren(a, P_MUL + 0.5)}")
            return
        if name == "lmul!" and len(pos) == 2:
            a, x = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            ctx.emit(f"{x.code} = {paren(a, P_MUL)} * {x.code}")
            return
        if name == "reverse!" and len(pos) == 1:
            x = self.expr(ctx, pos[0])
            ctx.emit(f"{x.code} = {x.code}(size({x.code}):1:-1)")
            return
        if name in ("show", "display") and pos:
            self.print_stmt(ctx, pos[-1:], newline=True)
            return
        if name == "popfirst!" and len(pos) == 1 and is_sym(pos[0]) \
                and ctx.find_stateful(pos[0]["s"]) is not None:
            _, cv = ctx.find_stateful(pos[0]["s"])
            ctx.emit(f"{cv.fname} = {cv.fname} + 1")
            return
        if name == "reset_timer!" and len(pos) == 1:
            t = self.expr(ctx, pos[0])
            self.helpers.add("j2f_timer_reset")
            ctx.emit(f"call j2f_timer_reset({t.code})")
            return
        if name == "flush":
            return
        v = ctx.lookup(name) if name else None
        if v is not None and v.ty.base == "function" and is_sym(A(s)[0]):
            # a call through a procedure argument, as a statement
            es = [self.expr(ctx, a) for a in pos]
            ctx.emit(wrap_call(f"call {v.fname}", [e.code for e in es]))
            return
        if is_sym(A(s)[0]) and name not in ctx.lambdas and self.find_local_function(ctx, name) is not None:
            # a local function called as a statement
            ip = self.internal_proc(ctx, name)
            pos = [a for k, a in enumerate(pos) if k not in getattr(ip, "dropped_args", ())]
            args = self.call_args(ctx, ip, pos, kw)
            if ip.kind == "subroutine":
                ctx.emit(wrap_call(f"call {ip.fname}", args))
            else:
                rt = ip.ret_ty if ip.ret_ty.known else REAL
                d = ctx.tmp(rt, "discard")
                ctx.emit(wrap_call(f"{d.fname} = {ip.fname}", args, paren_args=True))
            return
        if name in self.procs and self.use_user_method(ctx, name, pos):
            callee, args, m = self.proc_call(ctx, name, pos, kw)
            if m.kind == "subroutine":
                if m.n_out:
                    outs = []
                    for k in range(m.n_out):
                        oty = m.out_tys[k] if k < len(m.out_tys) else UNK
                        outs.append(ctx.tmp(oty, "discard").fname)
                    args = args + outs
                ctx.emit(wrap_call(f"call {callee}", args))
            else:
                rt = m.ret_ty if m.ret_ty.known else REAL
                d = ctx.tmp(rt, "discard")
                ctx.emit(wrap_call(f"{d.fname} = {callee}", args, paren_args=True))
            return
        if name in self.structs:
            return
        e = self.expr(ctx, s)
        if name in OPS or (name and name.startswith(".") and name[1:] in OPS):
            ctx.emit(f"! (no effect in Julia either) {e.code}")
            return
        ctx.todo(f"call {name} used as a statement")
        ctx.emit(f"! {e.code}")

    def call_args(self, ctx, m, pos, kw, arg_es=None):
        vk = next((k for k, q in enumerate(q for q in m.params if not q.keyword)
                   if getattr(q, "vararg", False)), None) if m is not None else None
        if vk is not None:
            # f(a, b, c) for f(xs...): the extra arguments as an array
            extra = list(pos[vk:])
            if len(extra) == 1 and is_expr(extra[0], "..."):
                packed = A(extra[0])[0]
                e = self.expr(ctx, packed)
            elif extra:
                e = self.array_lit(ctx, extra)
            else:
                vp = [q for q in m.params if not q.keyword][vk]
                t = vp.ty if vp.ty is not None and vp.ty.known else (vp.callsite or INT.r(1))
                e = E(f"[{t.elem().decl()} ::]", t.elem().r(1))
            pos = list(pos[:vk]) + [{"s": "#varargs"}]
            ctx.vars["#varargs"] = Var("#varargs", e.code, e.ty, "local")
            arg_es = [self.expr(ctx, a) for a in pos]
            del ctx.vars["#varargs"]
        if arg_es is None:
            arg_es = [self.expr(ctx, a) for a in pos]
        out = []
        prms = [p for p in m.params if not p.keyword] if m else []
        if m is not None and m.family is None and not getattr(m, "internal", False):
            # the element types this call passes to untyped arguments (to
            # specialize a generic Julia function used with several types)
            sig = tuple((k, e.ty.base, e.ty.rank) for k, (prm, e) in enumerate(zip(prms, arg_es))
                        if not prm.declared and e.ty.base in ("real", "integer", "logical"))
            if not hasattr(m, "callsigs"):
                m.callsigs = set()
            m.callsigs.add(sig)
        by_kw = False
        for k, e in enumerate(arg_es):
            if k < len(prms) and k < len(pos) and is_sym(pos[k], "nothing"):
                # nothing for an optional argument: leave it out (the ones
                # after it go by keyword)
                by_kw = True
                continue
            if k < len(prms):
                prm = prms[k]
                if e.ty.base == "function" and e.ty.dname:
                    if not hasattr(prm, "fvalues"):
                        prm.fvalues = set()
                    prm.fvalues.add(e.ty.dname)
                if getattr(m, "elemental", False) and e.ty.rank > 0:
                    e = E(e.code, e.ty)
                    cs_ty = e.ty.elem()      # an elemental call over an array: the element type
                else:
                    cs_ty = e.ty
                if prm.callsite is None or not prm.callsite.known:
                    prm.callsite = cs_ty
                elif type_base_name(prm.tynode) in WEAK_MATRIX and "sparse_csc" in (
                        prm.callsite.dname, e.ty.dname):
                    prm.callsite = Ty("derived", 0, "sparse_csc")   # AbstractMatrix: sparse wins
                else:
                    prm.callsite = unify(prm.callsite, cs_ty)
                if prm.ty is not None and prm.ty.known and prm.declared:
                    e = convert_to(e, prm.ty)
                elif prm.ty is not None and prm.ty.base == "real" and e.ty.base == "integer":
                    e = as_real(e)      # an integer for an argument used as real
                if m.intents.get(prm.jname) == "inout" and not is_simple_designator(e.code) \
                        and e.ty.known and not getattr(ctx, "no_hoist", 0):
                    # an argument the callee changes must be a variable: pass
                    # a temporary holding the value (copy(x) in Julia)
                    tv = ctx.tmp(e.ty, "arg")
                    ctx.emit(f"{tv.fname} = {e.code}")
                    e = E(tv.fname, e.ty)
                if prm.default is not None or by_kw:
                    nm = translit(prm.jname)
                    if nm.lower() in FORTRAN_AVOID:
                        nm += "_"
                    if by_kw:
                        out.append(f"{nm}={e.code}")
                        continue
            out.append(e.code)
        kwp = {p.jname: p for p in m.params if p.keyword} if m else {}
        for name, val in kw:
            e = self.expr(ctx, val)
            prm = kwp.get(name)
            if prm is not None:
                if prm.callsite is None or not prm.callsite.known:
                    prm.callsite = e.ty
                if prm.ty is not None and prm.ty.known:
                    e = convert_to(e, prm.ty)
            elif m is not None:
                ctx.todo(f"unknown keyword argument {name} for {m.jname}")
            nm = translit(name)
            if nm.lower() in FORTRAN_AVOID:
                nm += "_"
            out.append(f"{nm}={e.code}")
        return out

    def io_unit(self, ctx, n):
        """Fortran unit for a Julia I/O stream argument, or None if n is not
        one (stdout, stderr, or an argument named or declared as a stream)."""
        if is_sym(n, "stdout"):
            return "*"
        if is_sym(n, "stderr"):
            return "0"
        if is_sym(n) and ctx.lookup(n["s"]) is not None and ctx.lookup(n["s"]).ty.dname == "j2f_iobuf":
            return "iobuf:" + ctx.lookup(n["s"]).fname
        if is_sym(n) and n["s"] in ctx.vars:
            prm = next((q for q in ctx.proc.params if q.jname == n["s"]), None) if ctx.proc else None
            declared_io = prm is not None and type_base_name(prm.tynode) in ("IO", "IOStream", "IOBuffer")
            if declared_io or n["s"] in IO_NAMES:
                v = ctx.vars[n["s"]]
                v.ty = INT
                return v.fname
        return None

    def print_stmt(self, ctx, items, newline=True):
        unit = self.io_unit(ctx, items[0]) if items else None
        if unit is not None and unit.startswith("iobuf:"):
            # print(io, ...) into an IOBuffer: append the text
            parts = []
            for it in items[1:]:
                if is_str(it):
                    parts.append(fstring(it))
                elif is_expr(it, "string"):
                    parts.extend(fstring(x) if is_str(x) else self.to_str(ctx, self.expr(ctx, x)).code for x in A(it))
                else:
                    parts.append(self.to_str(ctx, self.expr(ctx, it)).code)
            if newline:
                parts.append("achar(10)")
            self.helpers.add("j2f_io_write")
            ctx.emit(f"call j2f_io_write({unit[6:]}, {' // '.join(parts) or '\"\"'})")
            return
        if unit is not None:
            items = items[1:]
        if unit == "*":
            unit = None
        parts = []
        any_array = False
        for it in items:
            if is_expr(it, "string"):
                for x in A(it):
                    parts.append(x if is_str(x) else self.expr(ctx, x))
            else:
                parts.append(it if is_str(it) else self.expr(ctx, it))
        codes = []
        for p in parts:
            if isinstance(p, str):
                codes.append(fstring(p))
            else:
                code = self.julia_text(p)
                if code is None:
                    any_array = any_array or p.ty.rank > 0
                    code = p.code
                codes.append(code)
        if not codes:
            ctx.emit('print "(a)", ""' if newline else "")
            return
        fmt = '"(*(g0,1x))"' if any_array else '"(*(g0))"'
        if newline and unit is None:
            ctx.emit(wrap_call(f"print {fmt},", codes, paren_args=False))
        elif newline:
            ctx.emit(wrap_call(f"write({unit}, {fmt})", codes, paren_args=False))
        else:
            ctx.emit(wrap_call(f'write({unit or "*"}, {fmt}, advance="no")', codes, paren_args=False))

    def julia_text(self, e):
        """Fortran code for the text Julia prints for value e (floats in
        Julia's shortest form, true/false, [1, 2] for vectors), or None to
        print it as it is."""
        t = e.ty
        if t.dname == "j2f_rational" and t.rank == 0:
            return f'{e.code}%num, "//", {e.code}%den'
        if t.dname == "date" and t.rank == 0:
            self.helpers.add("j2f_date_str")
            return f"j2f_date_str({e.code})"
        if t.dname == "day" and t.rank == 0:
            return f'{e.code}, " days"'
        if t.rank == 0 and t.base == "real":
            self.helpers.add("j2f_str_r")
            return f"j2f_str_r({e.code})"
        if t.rank == 0 and t.base == "logical":
            self.helpers.add("j2f_str_l")
            # (ieee_arithmetic's functions give logicals of the default kind of
            # their own compilation: logical() makes the kind match)
            code = f"logical({e.code})" if "ieee_" in e.code else e.code
            return f"j2f_str_l({code})"
        if t.rank == 1 and t.base in ("real", "integer", "logical") and not t.dname:
            h = {"real": "j2f_show_r", "integer": "j2f_show_i", "logical": "j2f_show_l"}[t.base]
            self.helpers.add(h)
            return f"{h}({e.code})"
        return None

    def macro_stmt(self, ctx, s):
        m = qname(A(s)[0]) or ""
        rest = [a for a in A(s)[1:] if not is_line(a)]
        if m in STRIP_MACROS:
            if rest:
                self.stmt(ctx, rest[-1])
            return
        if m == "@assert":
            c = self.cond(ctx, rest[0])
            msg = rest[1] if len(rest) > 1 and is_str(rest[1]) else "assertion failed: " + jstr(rest[0])
            ctx.emit(f"if (.not. ({c})) error stop {fstring(msg)}")
            return
        if m in ("@printf", "Printf.@printf"):
            self.printf(ctx, rest)
            return
        if m in ("@warn", "@info", "@error"):
            self.print_stmt(ctx, [r for r in rest if not is_expr(r, "=")][:1] or [m], newline=True)
            return
        if m in ("@debug", "@timeit_debug"):
            return
        if m in ("@goto", "@label") and rest and is_sym(rest[0]):
            n = self.label_number(ctx, rest[0]["s"])
            if m == "@goto":
                ctx.emit(f"go to {n}")
            else:
                # a label is written at the start of the line in free form too
                ctx.flush_todos()
                ctx.lines.append(f"{n:<5d}" + "   " * max(ctx.ind - 1, 0) + "continue  ! " + rest[0]["s"])
            return
        if m in ("@show",):
            for r in rest:
                e = self.expr(ctx, r)
                ctx.emit(f'print "(*(g0,1x))", "{jstr(r)} =", {e.code}')
            return
        ctx.todo(f"macro {m}: " + ctx.source_line())
        ctx.flush_todos()

    def printf(self, ctx, rest):
        unit = "*"
        if len(rest) >= 2 and not is_str(rest[0]) and is_str(rest[1]):
            # @printf(io, "format", args...)
            unit = self.io_unit(ctx, rest[0]) or self.expr(ctx, rest[0]).code
            rest = rest[1:]
        if not rest or not is_str(rest[0]):
            ctx.todo("@printf with a non-literal format")
            return
        f, newline = self.printf_format(ctx, rest[0])
        codes = [self.expr(ctx, r).code for r in rest[1:]]
        if newline:
            ctx.emit(wrap_call(f"write({unit}, {f})", codes, paren_args=False))
        else:
            ctx.emit(wrap_call(f'write({unit}, {f}, advance="no")', codes, paren_args=False))

    def sprintf_assign(self, ctx, lhs, rest):
        """s = @sprintf("format", args...): an internal write into s."""
        if not rest or not is_str(rest[0]):
            ctx.todo("@sprintf with a non-literal format")
            return
        f, _ = self.printf_format(ctx, rest[0])
        codes = [self.expr(ctx, r).code for r in rest[1:]]
        t = self.lhs(ctx, lhs, STR)
        ctx.emit(f"if (allocated({t.code})) deallocate({t.code})")
        ctx.emit(f"allocate(character(len=256) :: {t.code})")
        ctx.emit(wrap_call(f"write({t.code}, {f})", codes, paren_args=False))
        ctx.emit(f"{t.code} = trim({t.code})")

    def printf_format(self, ctx, fmt):
        """Fortran format string for a C-style printf format; and whether
        the format ends with a newline."""
        newline = fmt.endswith("\n")
        if newline:
            fmt = fmt[:-1]
        pieces = []
        pos = 0
        for mt in re.finditer(r"%([-+ 0#]*)(\d*)(?:\.(\d+))?([difeEgGsc%])", fmt):
            if mt.start() > pos:
                pieces.append(("lit", fmt[pos:mt.start()]))
            flags, w, prec, conv = mt.groups()
            pos = mt.end()
            if conv == "%":
                pieces.append(("lit", "%"))
                continue
            w = w or "0"
            if conv in "di":
                # %05d pads with zeros: Iw.w
                pieces.append(("fmt", f"i{w}.{w}" if "0" in flags and w != "0" else f"i{w}"))
            elif conv == "f":
                pieces.append(("fmt", f"f{w}.{prec or 6}"))
            elif conv in "eE":
                ww = w if w != "0" else str(int(prec or 6) + 8)
                pieces.append(("fmt", f"es{ww}.{prec or 6}"))
            elif conv in "gG":
                pieces.append(("fmt", f"g0" if not prec else f"g{max(int(w), int(prec) + 8)}.{prec}"))
            else:
                pieces.append(("fmt", "a" if w == "0" else f"a{w}"))
        if pos < len(fmt):
            pieces.append(("lit", fmt[pos:]))
        fparts = []
        for kind, v in pieces:
            if kind == "lit":
                if "\n" in v:
                    ctx.todo("@printf with an embedded newline")
                fparts.append("'" + v.replace("'", "''").replace('"', '""') + "'")
            else:
                fparts.append(v)
        return '"(' + ",".join(fparts) + ')"', newline

    # ---- expressions
    def expr(self, ctx, n):
        cache = getattr(ctx, "peek_cache", None)
        if cache is None or not isinstance(n, dict):
            return self._expr(ctx, n)
        hit = cache.get(id(n))
        if hit is not None and hit[0] is n:
            return hit[1]
        r = self._expr(ctx, n)
        cache[id(n)] = (n, r)
        return r

    def _expr(self, ctx, n):
        if isinstance(n, bool):
            return E(".true." if n else ".false.", LOG)
        if n is None:
            ctx.todo("nothing used as a value")
            return E("nothing", NONE)
        if is_int(n):
            s = n["i"]
            if abs(int(s)) > 2 ** 31 - 1:
                return E(s + "_int64", INT)
            return E(s, INT, P_UNARY if s.startswith("-") else P_ATOM)
        if is_float(n):
            s = n.get("f") or n.get("f32")
            fr = fmt_real(s)
            if fr is None:
                return self.special_const(ctx, s.lstrip("-"), neg=s.startswith("-"))
            return E(fr, REAL, P_UNARY if fr.startswith("-") else P_ATOM)
        if is_str(n):
            return E(fstring(n), STR)
        if isinstance(n, dict) and "c" in n:
            return E(fstring(n["c"]), STR)
        if isinstance(n, dict) and "q" in n:
            # a Julia Symbol such as :triu becomes a character constant
            return E(fstring(jstr(n["q"])), STR)
        if is_sym(n):
            return self.symbol(ctx, n["s"])
        if not is_expr(n):
            ctx.todo("unsupported value " + json.dumps(n)[:60])
            return E("j2f_todo", UNK)
        h = hd(n)
        if h == "call":
            return self.call(ctx, n)
        if h == ".":
            if field_access(n):
                return self.field(ctx, n)
            return self.broadcast_call(ctx, n)
        if h == "ref":
            tv = self.typed_vect(ctx, n)
            if tv is not n:
                return self.expr(ctx, tv)
            return self.index(ctx, n)
        if h == "vect":
            return self.array_lit(ctx, A(n))
        if h == "typed_vect":
            where = ctx.proc.where if ctx.proc else {}
            et = self.type_of_typenode(A(n)[0], where)
            if et is not None and et.base in ("real", "integer", "logical", "complex") and et.rank == 0:
                es = [convert_to(self.expr(ctx, x), et) for x in A(n)[1:]]
                if not es:
                    return E(f"[{et.decl()} ::]", et.r(1))
                return E(wrap_list([e.code for e in es]), et.r(1))
            if et is not None and et.base == "derived" and et.poly and not getattr(ctx, "no_hoist", 0):
                # Shape[a, b] passed as a value: build the array of boxes first
                tv = ctx.tmp(et.r(1), "arr")
                items = A(n)[1:]
                ctx.emit(f"allocate({tv.fname}({len(items)}))")
                for k, x in enumerate(items, 1):
                    ctx.emit(f"allocate({tv.fname}({k})%x, source={self.expr(ctx, x).code})")
                return E(tv.fname, et.r(1))
            if et is not None and et.base == "derived" and not et.poly:
                es = [self.expr(ctx, x) for x in A(n)[1:]]
                if not es:
                    return E(f"[{et.dname} ::]", et.r(1))
                return E(wrap_list([e.code for e in es]), et.r(1))
            ctx.todo(f"typed array literal {jstr(A(n)[0])}[...] outside an assignment")
            return E("j2f_todo_typed_vect", et.r(1) if et else UNK)
        if h in ("vcat", "hcat", "typed_vcat", "typed_hcat"):
            return self.matrix_lit(ctx, n)
        if h in ("comprehension", "generator", "flatten"):
            return self.comprehension(ctx, n)
        if h in ("let", "block") and not getattr(ctx, "no_hoist", 0):
            # the value of the last expression, after the statements before it
            stmts = let_statements(ctx, n) if h == "let" else A(n)
            real = [x for x in stmts if not is_line(x)]
            if real:
                self.stmt_list(ctx, stmts[:len(stmts) - stmts[::-1].index(real[-1]) - 1], None)
                return self.expr(ctx, real[-1])
        if h in ("&&", "||") and needs_short_circuit(n) and not getattr(ctx, "no_hoist", 0):
            # isa(x, T) && x.f: evaluate into a temporary with select type
            return E(self.short_circuit(ctx, n), LOG)
        if h in ("&&", "||"):
            a, b = self.expr(ctx, A(n)[0]), self.expr(ctx, A(n)[1])
            op, p = (".and.", P_AND) if h == "&&" else (".or.", P_OR)
            # parenthesize .and. inside .or. for readability
            lp = P_AND + 0.5 if h == "||" else p
            return E(f"{paren(a, lp)} {op} {paren(b, p + 0.5 if h == '&&' else lp)}", LOG, p)
        if h == "comparison":
            a = A(n)
            parts = []
            for k in range(0, len(a) - 2, 2):
                op = a[k + 1]["s"]
                if op.startswith(".") and op[1:] in OPS:
                    op = op[1:]
                parts.append(self.binop(ctx, op, a[k], a[k + 2], dotted=True))
            if len(parts) == 1:
                return parts[0]
            return E(" .and. ".join(paren(p, P_AND + 0.5) for p in parts), LOG, P_AND)
        if h == "if":
            return self.ternary(ctx, n)
        if h == "block":
            rs = real_stmts(n)
            if len(rs) == 1:
                return self.expr(ctx, rs[0])
        if h == "'":
            e = self.expr(ctx, A(n)[0])
            if e.ty.rank == 2:
                if e.ty.base == "complex":
                    return E(f"conjg(transpose({e.code}))", e.ty)
                return E(f"transpose({e.code})", e.ty)
            if e.ty.rank == 0:
                return e if e.ty.base != "complex" else E(f"conjg({e.code})", e.ty)
            return E(e.code, e.ty)   # adjoint of a vector: handled by * as a row
        if h == "::":
            return self.expr(ctx, A(n)[0])
        if h == "macrocall" and qname(A(n)[0]) in ("@raw_str", "@raw_str") and \
                [a for a in A(n)[1:] if is_str(a)]:
            return E(fstring([a for a in A(n)[1:] if is_str(a)][0]), STR)
        if h == "macrocall":
            m = qname(A(n)[0]) or ""
            rest = [a for a in A(n)[1:] if not is_line(a)]
            if m in STRIP_MACROS and rest:
                return self.expr(ctx, rest[-1])
            ctx.todo(f"macro {m} in an expression")
            return E(f"j2f_todo_macro", UNK)
        if h == "string":
            parts = []
            for x in A(n):
                if is_str(x):
                    parts.append(fstring(x))
                else:
                    parts.append(self.to_str(ctx, self.expr(ctx, x)).code)
            return E(" // ".join(parts), STR, P_CAT)
        if h == "tuple":
            es = [self.expr(ctx, x) for x in A(n)]
            if es and all(e.ty.rank == 0 and e.ty.base in ("real", "integer") for e in es):
                # (a, b, c) passed where an NTuple or vector is expected
                t = UNK
                for e in es:
                    t = unify(t, e.ty)
                return E(wrap_list([convert_to(e, t).code for e in es]), t.r(1))
            ctx.todo("tuple value " + jstr(n))
            return E("[" + ", ".join(e.code for e in es) + "]", es[0].ty.r(1) if es else UNK)
        if h == "curly":
            return E(jstr(n), Ty("type"))
        if h in ("=", "+=", "-=", "*=", "/=") and not getattr(ctx, "no_hoist", 0):
            # (a *= b) < c: make the assignment first, then use a
            self.stmt_(ctx, n)
            return self.expr(ctx, A(n)[0])
        if h == "=":
            ctx.todo("assignment used as a value")
            return self.expr(ctx, A(n)[1])
        if h == "->":
            return self.lambda_value(ctx, n)
        if h == "do":
            return self.expr(ctx, do_to_call(n))
        ctx.todo(f"unsupported expression ({h}): {jstr(n)}")
        return E(f"j2f_todo_{h}", UNK)

    def special_const(self, ctx, s, neg=False):
        sign = "-" if neg else ""
        if s in ("Inf", "Inf64", "Inf32"):
            self.uses_ieee = True
            return E(f"ieee_value(0.0_dp, ieee_{'negative' if neg else 'positive'}_inf)", REAL)
        if s in ("NaN", "NaN64", "NaN32"):
            self.uses_ieee = True
            return E("ieee_value(0.0_dp, ieee_quiet_nan)", REAL)
        return E(sign + s, REAL)

    def symbol(self, ctx, s):
        if s.startswith("#") and s in ctx.vars:
            v = ctx.vars[s]
            return E(v.fname, v.ty)
        if s in ctx.vars:
            v = ctx.vars[s]
            return E(v.fname, v.ty)
        if self.find_local_function(ctx, s) is not None:
            # a local function used as a value: pass the internal procedure
            ip = self.internal_proc(ctx, s)
            return E(ip.fname, Ty("function", 0, ip.dname))
        hv = ctx.lookup(s) if ctx.parent is not None else None
        if hv is not None:
            return E(hv.fname, hv.ty)
        if s in ELEMENTAL_MATH and ctx.lookup(s) is None and s not in self.procs \
                and s not in ("abs", "real", "imag", "conj"):
            # a math function passed as a value: a wrapper module function
            fn = f"j2f_fn_{s}"
            if fn not in self.helpers:
                j2f_helpers.HELPERS[fn] = "\n".join([
                    f"pure function {fn}(x) result(y)", f"   ! Julia {s} as a function value",
                    "   real(dp), intent(in) :: x", "   real(dp) :: y", f"   y = {ELEMENTAL_MATH[s]}(x)",
                    f"end function {fn}"])
                j2f_helpers.DEPS[fn] = []
            self.helpers.add(fn)
            return E(fn, Ty("function", 0, fn))
        if s in getattr(ctx, "views", {}):
            return self.expr(ctx, self.view_value(ctx, s))
        if s == "im" and ctx.lookup(s) is None:
            return E("(0.0_dp, 1.0_dp)", CPLX)      # the imaginary unit
        if s == "ARGS" and ctx.lookup(s) is None:
            self.uses_strings = True
            return self.helper_call("j2f_args", "j2f_args()", STRV)
        if ctx.end_stack and s == "begin":
            return E("1", INT)       # the first index (arrays start at 1)
        if ctx.end_stack and s == "end" and ctx.end_stack[-1][2] == "string":
            self.helpers.add("j2f_lastindex")
            return E(f"j2f_lastindex({ctx.end_stack[-1][0]})", INT)
        if ctx.end_stack and s == "end":
            arr, dim, rank = ctx.end_stack[-1]
            return E(f"size({arr})" if rank <= 1 else f"size({arr}, {dim})", INT)
        if s in ("Inf", "Inf64", "NaN", "NaN64", "Inf32", "NaN32"):
            return self.special_const(ctx, s)
        if s in ("pi", "π"):
            self.uses_pi = True
            return E("pi", REAL)
        if s == "ℯ":
            return E("exp(1.0_dp)", REAL)
        if s in IRRATIONALS and ctx.lookup(s) is None and s not in self.consts:
            # a constant of IrrationalConstants.jl (or Base.MathConstants)
            if "pi" in IRRATIONALS[s]:
                self.uses_pi = True
            return E(f"({IRRATIONALS[s]})", REAL)
        if s == "true":
            return E(".true.", LOG)
        if s == "false":
            return E(".false.", LOG)
        if s in ("stdout", "stderr"):
            # I/O streams as Fortran unit numbers (output_unit and error_unit)
            return E("6" if s == "stdout" else "0", INT)
        if s == "nothing":
            ctx.todo("nothing used as a value")
            return E("nothing", NONE)
        if s in getattr(ctx.proc, "globals", ()) if ctx.proc is not None else False:
            v = ctx.var(s)
            return E(v.fname, v.ty)
        if s in self.consts:
            c = self.consts[s]
            return E(c[0], getattr(self, "const_tys", {}).get(s, UNK))
        if ctx.proc is not None and s in ctx.proc.where:
            return E(s, Ty("type"))
        if s in self.procs:
            return E(self.procs[s][0].fname, Ty("function", 0, self.procs[s][0].fname))
        if s in FLOAT_NAMES or s in INT_NAMES or s in self.structs:
            return E(s, Ty("type"))
        if ctx.proc is not None and s in ctx.proc.local_tys:
            v = ctx.var(s)
            return E(v.fname, v.ty)
        # first use of a variable not yet assigned (e.g. assigned later in a loop)
        v = ctx.var(s)
        return E(v.fname, v.ty)

    def tuple_parts(self, ctx, name):
        c = ctx
        while c is not None:
            tv = getattr(c, "tuple_vars", {}).get(name)
            if tv is not None:
                return tv
            if name in c.vars:
                return None
            c = c.parent
        return None

    def tuple_var_assign(self, ctx, lhs, rhs):
        """t = (3, 4.5, "abc") or p = (x = 2.0, y = 3.0), assigned once, with
        components of different types (or names): one variable per
        component."""
        if not (is_sym(lhs) and is_expr(rhs, "tuple") and A(rhs)) or ctx.proc is None \
                or ctx.proc.body is None or assignment_count(ctx.proc.body, lhs["s"]) != 1:
            return False
        items = A(rhs)
        named = all(is_expr(x, "=") and is_sym(A(x)[0]) for x in items)
        vals = [A(x)[1] for x in items] if named else items
        es = [self.expr(ctx, v) for v in vals]
        if not named and len({(e.ty.base, e.ty.rank) for e in es}) <= 1:
            return False    # same types: an array, as before
        parts = []
        for k, (x, e) in enumerate(zip(items, es), 1):
            fname = A(x)[0]["s"] if named else None
            v = ctx.var(f"{lhs['s']}_{fname or k}", e.ty)
            ctx.emit(f"{v.fname} = {convert_to(e, v.ty).code}")
            parts.append((fname, v))
        ctx.tuple_vars = getattr(ctx, "tuple_vars", {})
        ctx.tuple_vars[lhs["s"]] = parts
        return True

    def field(self, ctx, n):
        f = A(n)[1]["q"]["s"]
        if is_sym(A(n)[0]):
            parts = self.tuple_parts(ctx, A(n)[0]["s"])
            if parts is not None:
                v = next((v for fn, v in parts if fn == f), None)
                if v is not None:
                    return E(v.fname, v.ty)
        if call_name(A(n)[0]) == "cholesky" and f in ("L", "U"):
            a = self.expr(ctx, A(A(n)[0])[1])
            self.helpers.add("j2f_cholesky")
            code = f"j2f_cholesky({a.code})"
            return E(code if f == "L" else f"transpose({code})", REAL.r(2))
        base = self.expr(ctx, A(n)[0])
        if base.ty.dname == "diagonal" and f == "diag":
            return E(base.code, REAL.r(1))          # D.diag: the stored vector
        if base.ty.base == "derived":
            if base.ty.dname in FACTORIZATIONS and f in FACTORIZATIONS[base.ty.dname][1]:
                comp, t = FACTORIZATIONS[base.ty.dname][1][f]
                if comp == "transpose":
                    return E(f"transpose({base.code}%L)", t)
                if comp == "vt":
                    return E(f"transpose({base.code}%V)", t)
                return E(f"{base.code}{comp}", t)
            if base.ty.dname == "j2f_sym_csc" and f in ("data", "uplo"):
                return E(f"{base.code}%{'a' if f == 'data' else 'uplo'}",
                         Ty("derived", 0, "sparse_csc") if f == "data" else STR)
            if base.ty.dname == "j2f_unit_range" and f in ("start", "stop"):
                return E(f"{base.code}%{'first' if f == 'start' else 'last'}", INT)
            if base.ty.dname == "sparse_csc":
                tys = {"m": INT, "n": INT, "colptr": INT.r(1), "rowval": INT.r(1), "nzval": REAL.r(1)}
                return E(f"{base.code}%{f}", tys.get(f, UNK))
            st = next((s for s in self.structs.values() if s.fname == base.ty.dname), None)
            if st is not None and f in getattr(st, "sym_alias", {}):
                # the field is Symmetric(other field) in Julia, sharing its
                # memory: build it from the other field's current value
                g = st.sym_alias[f]
                return E(f"j2f_sym_csc({base.code}%{st.fnames[g]}, {base.code}%{st.fnames[f]}%uplo)",
                         st.ftys[f])
            if st is not None:
                if f in st.ftys:
                    return E(f"{base.code}%{st.fnames[f]}", st.ftys[f])
                ctx.todo(f"{st.jname} has no field {f}")
        elif base.ty.known:
            ctx.todo(f"field {f} of a non-struct value {jstr(A(n)[0])}")
        return E(f"{base.code}%{translit(f)}", UNK)

    def dict_lookup(self, ctx, name, key):
        """D[k] for a const Dict of values: a function with a select case."""
        pairs = self.dict_consts[name]
        if all(is_sym(k) and (k["s"] in self.structs or k["s"] in self.abstracts) for k, _ in pairs):
            return None    # a Dict of types (see type_dict_ctor)
        dctx = Ctx(self, None, True)
        kes = [self.expr(dctx, k) for k, _ in pairs]
        ves = [self.expr(dctx, v) for _, v in pairs]
        kt, vt = kes[0].ty, ves[0].ty
        if dctx.todos or kt.rank or vt.rank or kt.base not in ("integer", "character") \
                or vt.base not in ("integer", "real", "logical", "character"):
            return None
        fn = "dict_" + translit(name)
        if fn not in self.helpers:
            kdecl = "integer" if kt.base == "integer" else "character(len=*)"
            vdecl = "character(len=:), allocatable" if vt.base == "character" else vt.decl()
            lines = [f"function {fn}(key) result(val)",
                     f"   ! the Julia Dict constant {name}: val = {name}[key]",
                     f"   {kdecl}, intent(in) :: key", f"   {vdecl} :: val",
                     "   select case (key)"]
            for ke, ve in zip(kes, ves):
                lines.append(f"   case ({ke.code})")
                lines.append(f"      val = {ve.code}")
            lines += ["   case default", f'      error stop "{name}: key not found"',
                      "   end select", f"end function {fn}"]
            j2f_helpers.HELPERS[fn] = "\n".join(lines)
            j2f_helpers.DEPS[fn] = []
        self.helpers.add(fn)
        k = self.expr(ctx, key)
        return E(f"{fn}({k.code})", vt)

    def peek(self, ctx, n):
        """The translation of n only to look at its type: statements it would
        emit (hoisted calls, temporaries) and TODO notes are discarded."""
        nlines, todos = len(ctx.lines), list(ctx.todos)
        ctx.no_hoist = getattr(ctx, "no_hoist", 0) + 1
        # within a peek, each node is translated once: an operator peeks its
        # operands and then translates them, which would otherwise cost
        # 2**depth for nested arithmetic
        outer = getattr(ctx, "peek_cache", None) is None
        if outer:
            store = getattr(ctx, "peek_store", None)
            ctx.peek_cache = store if store is not None else {}
        try:
            return self.expr(ctx, n)
        finally:
            ctx.no_hoist -= 1
            if outer:
                ctx.peek_cache = None
            del ctx.lines[nlines:]
            ctx.todos = todos

    def user_method_for(self, name, ty):
        """The package's own method name (getindex, setindex!, lastindex ...)
        for a first argument of struct type ty, if any."""
        if ty is None or ty.base != "derived" or ty.rank:
            return None
        for m in self.procs.get(name, []):
            st = self.first_arg_type(m)
            if st is not None and st.fname in type_ancestors(ty.dname):
                return m
        return None

    def custom_index_args(self, ctx, base_node, base_ty, idx):
        """Index arguments with end replaced by lastindex(x) (or length(x))."""
        last = "lastindex" if self.user_method_for("lastindex", base_ty) else "length"
        return [substitute(i, {"end": {"h": "call", "a": [{"s": last}, base_node]}}) for i in idx]

    def index(self, ctx, n):
        a = A(n)
        if is_sym(a[0]) and a[0]["s"] in getattr(ctx, "views", {}) and len(a) >= 2:
            node = self.view_index(ctx, a[0]["s"], [substitute(i, {"end": {"h": "call", "a": [
                {"s": "length"}, a[0]]}}) if len(a) == 2 else i for i in a[1:]])
            if node is not None:
                return self.index(ctx, node)
        if len(a) == 3 and call_name(a[0]) == "LinearIndices" and len(A(a[0])) == 2:
            # LinearIndices(x)[i, j]
            x = self.expr(ctx, A(a[0])[1])
            i, j = self.expr(ctx, a[1]), self.expr(ctx, a[2])
            return E(f"({paren(j, P_ADD)} - 1) * size({x.code}, 1) + {paren(i, P_ADD)}", INT, P_ADD)
        if len(a) >= 2 and not is_sym(a[0], "#bcarr") and "getindex" in self.procs:
            bt = self.peek(ctx, a[0]).ty
            if self.user_method_for("getindex", bt) is not None:
                # x[i] with the package's getindex for x's type
                return self.user_call(ctx, "getindex", [a[0]] + self.custom_index_args(ctx, a[0], bt, a[1:]), [])
        if len(a) == 2 and is_sym(a[1]) and self.tuple_parts(ctx, a[1]["s"]) is not None \
                and self.expr(ctx, a[0]).ty.rank == len(self.tuple_parts(ctx, a[1]["s"])):
            # x[I] for a Cartesian index I
            return self.index(ctx, {"h": "ref", "a": [a[0]] + [{"s": v.jname} for _, v in
                                                                 self.tuple_parts(ctx, a[1]["s"])]})
        if len(a) == 2 and is_sym(a[0]) and is_int(a[1]):
            parts = self.tuple_parts(ctx, a[0]["s"])
            if parts is not None and 1 <= int(a[1]["i"]) <= len(parts):
                v = parts[int(a[1]["i"]) - 1][1]
                return E(v.fname, v.ty)
        if len(a) == 2 and getattr(self, "dict_types", None) and self.dict_kv(self.peek(ctx, a[0]).ty):
            d = self.expr(ctx, a[0])
            kv = self.dict_kv(d.ty)
            if kv:
                k = self.expr(ctx, a[1])
                return self.helper_call(f"{d.ty.dname}_get", f"{d.ty.dname}_get({d.code}, {k.code})",
                                        Ty(kv[1]))
        if is_sym(a[0]) and a[0]["s"] in self.dict_consts and len(a) == 2 \
                and ctx.lookup(a[0]["s"]) is None:
            r = self.dict_lookup(ctx, a[0]["s"], a[1])
            if r is not None:
                return r
        base = self.expr(ctx, a[0])
        idx = a[1:]
        if not idx:
            return base   # x[] dereferences a Ref
        st = self.struct_of(base.ty) if base.ty.rank == 0 else None
        if st is not None and getattr(st, "iter_field", None):
            # S[i] with getindex delegating to a field (CompositeCone: S.cones[i])
            return self.index(ctx, {"h": "ref", "a": [{"h": ".", "a": [a[0], {"q": {"s": st.iter_field}}]}]
                                    + list(idx)})
        rank = base.ty.rank
        if base.ty.dname == "j2f_timer":
            return base      # timers["section"]: the one timer kept
        if base.ty.base == "derived" and base.ty.dname == "sparse_csc":
            es = [self.expr(ctx, i) for i in idx]
            if len(es) == 2 and all(e.ty.rank == 0 for e in es):
                self.helpers.add("j2f_sparse_get")
                return E(f"j2f_sparse_get({base.code}, {es[0].code}, {es[1].code})", REAL)
            ctx.todo("slicing a sparse matrix (write a helper that extracts the rows and columns)")
            # the result of slicing a sparse matrix is a sparse matrix
            return E(f"j2f_todo_sparse_slice({base.code})", base.ty)
        if base.ty.known and rank == 0 and base.ty.base != "character":
            ctx.todo(f"indexing a scalar {jstr(a[0])}")
        if call_name(a[0]) == "size" and len(A(a[0])) == 2 and len(idx) == 1 and is_int(idx[0]):
            # size(A)[k] is size(A, k)
            return self.f_size(ctx, [A(a[0])[1], idx[0]], [])
        if not is_simple_designator(base.code) and base.code.startswith("[") and len(idx) == 1:
            # an element of an array constructor: a temporary
            tv = ctx.tmp(base.ty, "arr")
            ctx.emit(f"{tv.fname} = {base.code}")
            base = E(tv.fname, base.ty)
        if not is_simple_designator(base.code):
            ctx.todo(f"indexing an expression {jstr(a[0])}")
        if rank == 2 and len(idx) == 1 and not is_sym(idx[0], ":") and call_name(idx[0]) != ":":
            ctx.end_stack.append((base.code, 0, 1))
            k = self.expr(ctx, idx[0])
            ctx.end_stack.pop()
            if k.ty.rank == 0 and k.ty.base in ("integer", "unknown"):
                # A[k]: column-major linear index
                kc = paren(k, P_ADD + 0.5)
                return E(f"{base.code}(mod({kc} - 1, size({base.code}, 1)) + 1, "
                         f"({kc} - 1) / size({base.code}, 1) + 1)", base.ty.elem())
        if rank > 1 and len(idx) == 1:
            ctx.todo(f"linear indexing into a rank-{rank} array")
        out = []
        res_rank = 0
        mask = None
        for k, ix in enumerate(idx, 1):
            ctx.end_stack.append((base.code, k, "string" if base.ty.base == "character" and base.ty.rank == 0
                                  else (rank if len(idx) > 1 else 1)))
            try:
                if is_sym(ix, ":"):
                    out.append(":")
                    res_rank += 1
                elif call_name(ix) == ":":
                    parts = [self.expr(ctx, x) for x in A(ix)[1:]]
                    if len(parts) == 2:
                        out.append(f"{parts[0].code}:{parts[1].code}")
                    else:
                        out.append(f"{parts[0].code}:{parts[2].code}:{parts[1].code}")
                    res_rank += 1
                else:
                    e = self.expr(ctx, ix)
                    if is_unit_range(e.ty) and e.ty.rank == 0:
                        # z[r] with a stored range r: a section, so a view stays an alias
                        out.append(f"{e.code}%first:{e.code}%last")
                        res_rank += 1
                        continue
                    if e.ty.base == "logical" and e.ty.rank == 1:
                        mask = e
                        out.append(":")
                        res_rank += 1
                    else:
                        if e.ty.rank >= 1:
                            res_rank += 1
                        out.append(e.code)
            finally:
                ctx.end_stack.pop()
        ty = base.ty.elem().r(res_rank) if base.ty.known else UNK.r(res_rank)
        if base.ty.dname == "j2f_string" and base.ty.rank == 1 and res_rank == 0:
            return E(f"{base.code}({out[0]})%s", STR)
        if (base.ty.dname or "").startswith("j2f_vec_") and base.ty.rank == 1 and res_rank == 0:
            eb = {"i": "integer", "r": "real", "l": "logical"}[base.ty.dname[-1]]
            return E(f"{base.code}({out[0]})%v", Ty(eb, 1))
        if base.ty.base == "character":
            ty = STR
            if len(out) == 1 and ":" not in out[0]:
                # the (UTF-8) character starting at byte i
                return self.helper_call("j2f_char_at", f"j2f_char_at({base.code}, {out[0]})", STR)
        code = f"{base.code}({', '.join(out)})"
        if base.ty.poly and base.ty.rank >= 1 and res_rank == 0:
            code += "%x"     # element of an array of boxes
        if mask is not None:
            if len(idx) > 1:
                ctx.todo("logical mask with several indices")
            return E(f"pack({base.code}, {mask.code})", ty)
        return E(code, ty)

    def array_lit(self, ctx, items):
        es = [self.expr(ctx, x) for x in items]
        if not es:
            return E("[real(dp) ::]", REAL.r(1))
        t = UNK
        for e in es:
            t = unify(t, e.ty.elem())
        if t.base == "character" and all(e.ty.rank == 0 for e in es):
            self.uses_strings = True
            return E(wrap_list([f"j2f_string({e.code})" for e in es]), STRV)
        if all(e.ty.rank == 1 and e.ty.base in ("integer", "real", "logical") for e in es):
            # [[1, 2], [3, 4, 5]]: a ragged vector of vectors
            vt = self.vec_type(t.base)
            return E(wrap_list([f"{vt.dname}({convert_to(e, t.r(1)).code})" for e in es]), vt)
        codes = [convert_to(e, t).code for e in es]
        rank = 1
        if all(e.ty.rank == 1 for e in es):
            ctx.todo("vector of vectors")
        return E(wrap_list(codes), t.r(rank))

    def concat(self, ctx, es, horizontal):
        """hcat (horizontal) or vcat of matrices: vectors count as columns and
        scalars as 1x1 matrices; joined pairwise with helper functions."""
        base = "integer" if all(e.ty.base == "integer" for e in es) else "real"
        sfx = "i" if base == "integer" else "r"
        mats = []
        for e in es:
            if base == "real":
                e = as_real(e)
            if e.ty.rank == 2:
                mats.append(e.code)
            elif e.ty.rank == 1:
                mats.append(f"reshape({e.code}, [size({e.code}), 1])")
            else:
                mats.append(f"reshape([{e.code}], [1, 1])")
        h = f"j2f_{'h' if horizontal else 'v'}cat_{sfx}"
        self.helpers.add(h)
        code = mats[0]
        for m in mats[1:]:
            code = f"{h}({code}, {m})"
        return E(code, Ty(base, 2))

    def matrix_lit(self, ctx, n):
        h, a = hd(n), A(n)
        if h.startswith("typed_"):
            a = a[1:]
        rows = []
        if h.endswith("vcat"):
            if all(is_expr(r, "row") for r in a):
                rows = [[self.expr(ctx, x) for x in A(r)] for r in a]
            else:
                es = [self.expr(ctx, x) for x in a]
                if all(e.ty.rank <= 1 for e in es):
                    t = UNK
                    for e in es:
                        t = unify(t, e.ty.elem())
                    return E("[" + ", ".join(convert_to(e, t).code for e in es) + "]", t.r(1))
                return self.concat(ctx, es, horizontal=False)
        else:
            rows = [[self.expr(ctx, x) for x in a]]
        if any(e.ty.rank > 0 for r in rows for e in r):
            # block matrix [A B; C D]: join each row horizontally, then the rows
            joined = [self.concat(ctx, r, horizontal=True) if len(r) > 1 else r[0] for r in rows]
            return joined[0] if len(joined) == 1 else self.concat(ctx, joined, horizontal=False)
        nr, nc = len(rows), len(rows[0])
        if any(len(r) != nc for r in rows):
            ctx.todo("ragged matrix literal")
        t = UNK
        for r in rows:
            for e in r:
                t = unify(t, e.ty)
        cols = [convert_to(rows[i][j], t).code for j in range(nc) for i in range(nr)]
        return E(f"reshape([{', '.join(cols)}], [{nr}, {nc}])", t.r(2))

    def comprehension(self, ctx, n):
        # the body is evaluated for each element: no hoisted temporaries
        ctx.no_hoist = getattr(ctx, "no_hoist", 0) + 1
        try:
            return self.comprehension_(ctx, n)
        finally:
            ctx.no_hoist -= 1

    def comprehension_(self, ctx, n):
        g = A(n)[0] if hd(n) == "comprehension" else n
        if is_expr(g, "flatten"):
            # (f(i, j) for i in r1 for j in r2(i)): nested implied do loops,
            # the first iterator outermost
            chain, inner = [], A(g)[0]
            while is_expr(inner, "generator"):
                sp = A(inner)[1:]
                if len(sp) != 1 or not is_expr(sp[0], "=") or not is_sym(A(sp[0])[0]):
                    chain = None
                    break
                chain.append(sp[0])
                body = A(inner)[0]
                if is_expr(body, "flatten"):
                    inner = A(body)[0]
                else:
                    inner = body
                    break
            if chain:
                parts = []
                for sp in chain:
                    rng = self.range_bounds(ctx, A(sp)[1])
                    if rng is None:
                        parts = None
                        break
                    v = ctx.var(A(sp)[0]["s"], INT, role="loop")
                    lo, hi, st = rng
                    parts.append(f"{v.fname} = {lo}, {hi}" + (f", {st}" if st not in (None, "1") else ""))
                if parts:
                    e = self.expr(ctx, inner)
                    code = e.code
                    for part in reversed(parts):
                        code = f"({code}, {part})"
                    return E(f"[{code}]", e.ty.r(1))
            ctx.todo("nested generator")
            return E("j2f_todo_generator", UNK)
        body, specs = A(g)[0], A(g)[1:]
        filt = None
        if len(specs) == 1 and is_expr(specs[0], "filter"):
            filt = A(specs[0])[0]
            specs = A(specs[0])[1:]
        if len(specs) == 2 and filt is None and all(is_expr(sp, "=") and is_sym(A(sp)[0]) for sp in specs):
            # [f(i, j) for i in r1, j in r2]: a matrix; the first index varies fastest
            parts, dims = [], []
            for sp in specs:
                rng = self.range_bounds(ctx, A(sp)[1])
                if rng is None or rng[2] not in (None, "1"):
                    break
                v = ctx.var(A(sp)[0]["s"], INT, role="loop")
                lo, hi, _ = rng
                parts.append(f"{v.fname} = {lo}, {hi}")
                dims.append(hi if lo == "1" else f"{hi} - {lo} + 1")
            else:
                e = self.expr(ctx, body)
                return E(f"reshape([(({e.code}, {parts[0]}), {parts[1]})], [{dims[0]}, {dims[1]}])",
                         e.ty.r(2))
        if len(specs) != 1:
            ctx.todo("comprehension with several iterators (a matrix in Julia)")
        sp = specs[0]
        var, it = A(sp)
        if not is_sym(var):
            ctx.todo("comprehension with a destructured variable")
            return E("j2f_todo_generator", UNK)
        rng = self.range_bounds(ctx, it)
        v = ctx.var(var["s"], INT, role="loop")
        if rng is None:
            arr = self.expr(ctx, it)
            iv = ctx.tmp(INT, "i")
            if not is_simple_designator(arr.code):
                ctx.todo("comprehension over an expression")
            # x in arr  ->  arr(i) for i = 1, size(arr): substitute after generating
            dn = arr.ty.dname or ""
            sfx, ety = "", arr.ty.elem()
            if dn.startswith("j2f_vec_"):
                sfx, ety = "%v", Ty({"i": "integer", "r": "real", "l": "logical"}[dn[-1]], 1)
            elif dn == "j2f_string":
                sfx, ety = "%s", STR
            elif arr.ty.poly:
                sfx = "%x"
            v.ty = ety
            e = self.expr(ctx, body)
            v.ty = ety
            e = self.expr(ctx, body)
            code = re.sub(rf"\b{re.escape(v.fname)}\b", f"{arr.code}({iv.fname}){sfx}", e.code)
            if filt is not None:
                fe = self.expr(ctx, filt)
                fcode = re.sub(rf"\b{re.escape(v.fname)}\b", f"{arr.code}({iv.fname})", fe.code)
                return E(f"pack([({code}, {iv.fname} = 1, size({arr.code}))], "
                         f"[({fcode}, {iv.fname} = 1, size({arr.code}))])", e.ty.r(1))
            return E(f"[({code}, {iv.fname} = 1, size({arr.code}))]", e.ty.r(1))
        lo, hi, step = rng
        e = self.expr(ctx, body)
        tail = f"{v.fname} = {lo}, {hi}" + (f", {step}" if step else "")
        if filt is not None:
            fe = self.expr(ctx, filt)
            return E(f"pack([({e.code}, {tail})], [({fe.code}, {tail})])", e.ty.r(1))
        return E(f"[({e.code}, {tail})]", e.ty.r(1))

    def ternary(self, ctx, n):
        a = A(n)
        c = self.expr(ctx, a[0] if not is_expr(a[0], "block") else real_stmts(a[0])[-1])
        x = self.expr(ctx, a[1])
        y = self.expr(ctx, a[2]) if len(a) > 2 else E("0", INT)
        t = unify(x.ty, y.ty)
        risky = any(has_call(b) or any(is_expr(z, "ref") for z in walk(b))
                    for b in a[1:3] if b is not None)
        if risky and t.rank == 0 and c.ty.rank == 0 and not getattr(ctx, "no_hoist", 0) and t.known:
            # evaluate only the branch that is taken: compute it first into a temporary
            tv = ctx.tmp(t, "sel")
            ctx.emit(f"if ({c.code}) then")
            ctx.emit(f"   {tv.fname} = {convert_to(x, t).code}")
            ctx.emit("else")
            ctx.emit(f"   {tv.fname} = {convert_to(y, t).code}")
            ctx.emit("end if")
            return E(tv.fname, t)
        if risky:
            ctx.todo("c ? a : b translated with merge(), which evaluates both branches")
        return E(f"merge({convert_to(x, t).code}, {convert_to(y, t).code}, {c.code})", t)

    # ---- calls in expressions
    def broadcast_call(self, ctx, n):
        f = A(n)[0]
        targs = A(A(n)[1]) if is_expr(A(n)[1], "tuple") else [A(n)[1]]
        name = qname(f)
        if name in OPS:
            # (*).(a, b), as @. writes it: an elementwise operator
            return self.operator(ctx, name, targs, dotted=True)
        call = {"h": "call", "a": [f] + targs}
        cc = self.callable_call(ctx, call)
        if cc is not None:
            # f.(xs) for a callable struct f
            name = call_name(cc)
            for m in self.procs.get(name, []):
                if m.kind == "function":
                    m.elemental = True
            e = self.call(ctx, cc)
            rank = max([self.expr(ctx, a).ty.rank for a in targs] + [0])
            return E(e.code, e.ty.r(max(rank, e.ty.rank)), e.prec)
        if name in self.procs and len(targs) == 1 and not getattr(ctx, "no_hoist", 0):
            x = self.expr(ctx, targs[0])
            if x.ty.base == "derived" and x.ty.rank == 1:
                if not (is_simple_designator(x.code) and self.is_var_code(ctx, x.code)):
                    tv = ctx.tmp(x.ty, "arr")
                    ctx.emit(f"{tv.fname} = {x.code}")
                    x = E(tv.fname, x.ty)
                iv = ctx.tmp(INT, "i")
                ctx.vars["#bcarr"] = Var("#bcarr", x.code, x.ty, "local")
                ctx.no_hoist = getattr(ctx, "no_hoist", 0) + 1
                try:
                    e = self.call(ctx, {"h": "call", "a": [f, {"h": "ref", "a": [{"s": "#bcarr"},
                                                                                 {"s": iv.jname}]}]})
                finally:
                    ctx.no_hoist -= 1
                    del ctx.vars["#bcarr"]
                return E(f"[({e.code}, {iv.fname} = 1, size({x.code}))]", e.ty.r(1))
        if name in ctx.vars and ctx.vars[name].ty.base == "function":
            # f.(xs) for a procedure argument f
            ctx.bcast_fn = True
            try:
                return self.call(ctx, call)
            finally:
                ctx.bcast_fn = False
        if name in self.procs:
            for m in self.procs[name]:
                if m.kind == "function" and all(p.ty is None or p.ty.rank == 0 for p in m.params):
                    m.elemental = True
        e = self.call(ctx, call)
        rank = max([self.expr(ctx, a).ty.rank for a in targs] + [0])
        return E(e.code, e.ty.r(max(rank, e.ty.rank)), e.prec)

    def callable_call(self, ctx, n):
        """f(x) where f is a value of a callable struct type: call_T(f, x)."""
        fn = A(n)[0]
        if not is_sym(fn) or not getattr(self, "callable_structs", None):
            return None
        v = ctx.lookup(fn["s"])
        if v is None or v.ty.base != "derived" or v.ty.rank:
            return None
        st = self.struct_of(v.ty)
        if st is None or st.jname not in self.callable_structs:
            return None
        return {"h": "call", "a": [{"s": f"call_{st.jname}"}, fn] + A(n)[1:]}

    def call(self, ctx, n):
        fn = A(n)[0]
        cc = self.callable_call(ctx, n)
        if cc is not None:
            return self.call(ctx, cc)
        r = self.type_dict_ctor(ctx, n)
        if r is not None:
            return self.call(ctx, r)
        if (is_sym(fn, "Dict") or (is_expr(fn, "curly") and is_sym(A(fn)[0], "Dict"))) \
                and ctx.lookup("Dict") is None:
            r = self.dict_from(ctx, n)
            if r is not None:
                return r
        if (is_sym(fn, "Set") or (is_expr(fn, "curly") and is_sym(A(fn)[0], "Set"))) and len(A(n)) == 1:
            # Set{T}(): empty
            where = ctx.proc.where if ctx.proc else {}
            t = self.type_of_typenode(A(fn)[1], where) if is_expr(fn, "curly") else INT
            t = t or INT
            return E(f"[{t.decl()} ::]", Ty(t.base, 1, "set"))
        if is_sym(fn) and len(A(n)) == 2 and not is_expr(A(n)[1], "parameters"):
            st = self.struct_of(self.expr(ctx, A(n)[1]).ty) if fn["s"] in (
                "eachindex", "IndexStyle", "firstindex", "lastindex", "keys", "axes") else None
            if st is not None and fn["s"] in getattr(st, "delegates", {}):
                # f(S) delegating to S.field
                return self.call(ctx, {"h": "call", "a": [fn, {"h": ".", "a": [
                    A(n)[1], {"q": {"s": st.delegates[fn["s"]]}}]}]})
        name = qname(fn)
        pos, kw = split_call_args(n)
        if is_expr(fn, "curly"):
            # Vector{Float64}(undef, n) etc. used as a value
            base = qname(A(fn)[0])
            if base in VEC_NAMES | MAT_NAMES | ARR_NAMES and pos and is_sym(pos[0], "undef"):
                where = ctx.proc.where if ctx.proc else {}
                el = self.type_of_typenode(A(fn)[1], where) if len(A(fn)) > 1 else REAL
                return self.filled(ctx, el or REAL, pos[1:], "0")
            if base in self.structs:
                name = base
            elif base == "new" and ctx.proc is not None and getattr(ctx.proc, "ctor_of", None):
                name = "new"
            elif base == "Ref":
                return self.expr(ctx, pos[0]) if pos else E("j2f_todo_ref", UNK)
            elif base == "SparseMatrixCSC" and pos:
                r = self.f_SparseMatrixCSC(ctx, pos, kw)
                if r is not None:
                    return r
                ctx.todo(f"parametric constructor {jstr(fn)}")
                return E("j2f_todo_ctor", UNK)
            elif base in MAT_NAMES and pos and self.is_identity(pos[0]):
                return self.f_Matrix(ctx, pos, kw)
            elif base in VEC_NAMES | MAT_NAMES and pos:
                # SVector{3,T}(x), Vector{Float64}(x): a conversion or copy
                if len(pos) == 1:
                    return self.expr(ctx, pos[0])
                return self.f_SVector(ctx, pos, kw)
            else:
                ctx.todo(f"parametric constructor {jstr(fn)}")
                return E("j2f_todo_ctor", UNK)
        if name is None and call_name(fn) == "typeof" and len(A(fn)) == 2:
            # typeof(x)(args...): a constructor of x's type
            t = self.expr(ctx, A(fn)[1]).ty
            st = next((st for st in self.structs.values() if st.fname == t.dname), None)
            if st is not None and not t.poly:
                return self.construct(ctx, st, pos, kw)
        if name is None:
            ctx.todo("call of a computed function " + jstr(fn))
            return E("j2f_todo_call", UNK)
        if re.fullmatch(r"(M|Mat|V|Vec)\d*T?", name) and len(pos) == 1 and name not in self.procs:
            # V3T(x) with V3T a vector type parameter (or a local holding one):
            # a conversion, so the value itself
            e = self.expr(ctx, pos[0])
            if e.ty.rank >= 1:
                return e
        if name in self.replace:
            # --replace: a Fortran procedure stands in for this Julia function
            proc = self.replace[name]
            if proc in j2f_helpers.HELPERS:
                self.helpers.add(proc)
            es = [self.expr(ctx, a) for a in pos]
            return E(f"{proc}({', '.join(e.code for e in es)})", REPLACE_TYPES.get(proc, UNK))
        if name in ctx.lambdas and is_sym(fn):
            return self.inline_call(ctx, name, pos)
        if is_sym(fn) and self.find_local_function(ctx, name) is not None:
            # a local function with several statements: an internal procedure
            ip = self.internal_proc(ctx, name)
            pos = [a for k, a in enumerate(pos) if k not in getattr(ip, "dropped_args", ())]
            args = self.call_args(ctx, ip, pos, kw)
            if ip.kind == "subroutine":
                ctx.todo(f"local function {name} returns no value")
            return E(f"{ip.fname}({', '.join(args)})", ip.ret_ty)
        if name in ctx.vars and ctx.vars[name].ty.base == "function" and is_sym(fn):
            # call through a procedure argument
            v = ctx.vars[name]
            target = self.proc_by_fname(v.ty.dname)
            bcast, ctx.bcast_fn = getattr(ctx, "bcast_fn", False), False
            es = [self.expr(ctx, a) for a in pos]
            # this call is a call site of every function passed for this argument
            prm = next((q for q in ctx.proc.params if q.jname == name), None) if ctx.proc else None
            for fn_name in (getattr(prm, "fvalues", None) or {v.ty.dname}):
                tp = self.proc_by_fname(fn_name)
                if tp is not None:
                    # f.(xs) calls the function on the elements
                    self.call_args(ctx, tp, pos, [], [E(e.code, e.ty.elem()) for e in es] if bcast else es)
            if target is None and not getattr(prm, "fvalues", None) and prm is not None and es \
                    and all(e.ty.base in ("real", "integer", "complex", "logical") for e in es):
                return self.call_user_function(ctx, v, prm, es)
            rt = target.ret_ty if target is not None else UNK
            if bcast and any(e.ty.rank > 0 for e in es):
                if target is None or rt.rank == 0:
                    rt = rt if rt.known else REAL
                return self.call_elementwise(ctx, v, prm, es, rt.elem())
            return E(f"{v.fname}({', '.join(e.code for e in es)})", rt)
        if name in HOF_NAMES and pos:
            r = self.hof(ctx, name, pos, kw)
            if r is not None:
                return r
        if name in OPS or (name.startswith(".") and name[1:] in OPS):
            op = name[1:] if name.startswith(".") and name[1:] in OPS else name
            return self.operator(ctx, op, pos, dotted=name.startswith("."))
        if name in self.structs:
            return self.construct(ctx, self.structs[name], pos, kw)
        if name == "new" and ctx.proc is not None and getattr(ctx.proc, "ctor_of", None):
            st = ctx.proc.ctor_of
            if len(pos) != len(st.fields):
                ctx.todo(f"new() with {len(pos)} of the {len(st.fields)} fields of {st.jname}")
            return self.structure_constructor(ctx, st, pos, [])
        if name in self.procs and self.use_user_method(ctx, name, pos):
            return self.user_call(ctx, name, pos, kw)
        h = getattr(self, "f_" + BUILTIN_ALIASES.get(name, name).replace("!", "_b"), None)
        if h is not None:
            r = h(ctx, pos, kw)
            if r is not None:
                return r
        if name in ELEMENTAL_MATH:
            es = [self.expr(ctx, a) for a in pos]
            fname = ELEMENTAL_MATH[name]
            if name in ("real",) and es and es[0].ty.base != "complex":
                return as_real(es[0])
            if name in ("sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin", "acos",
                        "sinh", "cosh", "tanh", "atan", "hypot", "erf", "erfc", "gamma"):
                es = [as_real(e) for e in es]
            t = es[0].ty if es else REAL
            for e in es[1:]:
                t = promote(t, e.ty)
            if name == "imag":
                t = REAL.r(t.rank)
            return E(f"{fname}({', '.join(e.code for e in es)})", t)
        where = ctx.proc.where if ctx.proc else {}
        if name in where or name in FLOAT_NAMES or name in INT_NAMES or name == "Bool" \
                or name in self.type_aliases:
            # conversion T(x)
            t = self.type_of_typenode({"s": name}, where) or REAL
            e = self.expr(ctx, pos[0]) if pos else E("0", INT)
            return convert_to(e, t.r(e.ty.rank), explicit=True)
        es = [self.expr(ctx, a) for a in pos]
        ctx.todo(f"unknown function {name}")
        return E(f"{translit(name)}({', '.join(e.code for e in es)})", UNK)

    def call_user_function(self, ctx, v, prm, es):
        """f(x, ...) for a procedure argument f that the package's caller
        supplies: its interface (an abstract interface j2f_fn_<types>) takes
        scalars of the argument types and returns real(dp) (complex(dp) if
        an argument is complex). f.(x) on an array becomes an implied do."""
        codes = {"real": "r", "integer": "i", "complex": "c", "logical": "l"}
        rt = Ty("complex") if any(e.ty.base == "complex" for e in es) else REAL
        name = "j2f_fn_" + "".join(codes[e.ty.base] for e in es) + "_" + codes[rt.base]
        # the types of the latest analysis round
        prm.fn_iface = name
        self.fn_ifaces[name] = ([e.ty.elem() for e in es], rt)
        return self.call_elementwise(ctx, v, prm, es, rt)

    def call_elementwise(self, ctx, v, prm, es, rt):
        """v(es...) for a procedure argument with scalar dummies: f.(x) on a
        vector x becomes [(f(x(i)), i = 1, size(x))]."""
        arrays = [e for e in es if e.ty.rank > 0]
        if not arrays:
            return E(f"{v.fname}({', '.join(e.code for e in es)})", rt)
        if len(arrays) > 1 or arrays[0].ty.rank != 1:
            ctx.todo(f"{prm.jname}.(...) on several arrays or a matrix")
            return E(f"{v.fname}({', '.join(e.code for e in es)})", rt.r(arrays[0].ty.rank))
        a = arrays[0]
        if not re.fullmatch(r"[A-Za-z]\w*(%\w+)*", a.code):
            t = ctx.tmp(a.ty, "arg")
            ctx.emit(f"{t.fname} = {a.code}")
            acode = t.fname
        else:
            acode = a.code
        iv = ctx.tmp(INT, "i").fname
        args = [f"{acode}({iv})" if e is a else e.code for e in es]
        return E(f"[({v.fname}({', '.join(args)}), {iv} = 1, size({acode}))]", rt.r(1))

    def expr_as(self, ctx, n, t):
        """Translate n as a value of type t: like convert_to(expr(n), t), and
        also builds stored ranges (a:b as a j2f_unit_range) from range
        expressions."""
        if is_unit_range(t) and t.rank == 0 and call_name(n) == ":" and len(A(n)) == 3:
            lo, hi = self.expr(ctx, A(n)[1]), self.expr(ctx, A(n)[2])
            self.uses_unit_range = True
            return E(f"j2f_unit_range({lo.code}, {hi.code})", t)
        if is_unit_range(t) and t.rank == 1 and is_expr(n, "vect"):
            es = [self.expr_as(ctx, x, t.elem()) for x in A(n)]
            return E(wrap_list([e.code for e in es]), t)
        return convert_to(self.expr(ctx, n), t)

    def find_local_function(self, ctx, name):
        """The definition of a local function visible in ctx (its own or its
        host's), or None."""
        c = ctx
        while c is not None:
            if name in c.local_funcs:
                return c.local_funcs[name]
            c = c.parent
        return None

    def define_local_function(self, ctx, sig, body):
        """Record a local function (g(x) = ..., function g(x) ... end, or
        g = x -> ...): it becomes an internal procedure of the enclosing
        procedure when it is called or used as a value."""
        if not is_expr(sig, "call") or not is_sym(A(sig)[0]):
            ctx.todo("unsupported local function: " + ctx.source_line())
            return
        name = A(sig)[0]["s"]
        if not is_expr(body, "block"):
            body = {"h": "block", "a": [{"ln": ctx.line}, body]}
        ctx.local_funcs[name] = (A(sig)[1:], body, ctx.line)

    def internal_proc(self, ctx, name):
        """The internal procedure for local function name (created once and
        kept across the analysis rounds, so its types accumulate)."""
        c = ctx
        while c is not None and name not in c.local_funcs:
            c = c.parent
        host = c.proc
        key = (id(host), name)
        ip = self.internal_registry.get(key)
        if ip is None:
            pnodes, body, line = c.local_funcs[name]
            params = []
            for pn in pnodes:
                prm = make_param(pn)
                params.append(prm if prm is not None else Param("unused", None))
            # an argument that is always the host's Iterators.Stateful variable
            # of the same name: use the host's (its counter is shared)
            calls = [x for x in walk(host.body if host else {"h": "block", "a": []})
                     if call_name(x) == name and is_sym(A(x)[0])]
            dropped = set()
            for k, prm in enumerate(params):
                if calls and c.find_stateful(prm.jname) is not None and all(
                        k < len(split_call_args(x)[0]) and is_sym(split_call_args(x)[0][k], prm.jname)
                        for x in calls):
                    dropped.add(k)
            params = [q for k, q in enumerate(params) if k not in dropped]
            ip = Proc(name, params, body, host.where if host else {}, line, ctx.file)
            ip.dropped_args = dropped
            ip.internal = True
            fn = translit(name)
            ip.fname = fn + "_" if fn.lower() in FORTRAN_AVOID else fn
            ip.dname = f"{host.fname if host else 'main'}.{ip.fname}"
            self.setup_proc(ip)
            self.internal_registry[key] = ip
            self.internal_by_dname[ip.dname] = ip
        c.internals_used[name] = ip
        return ip

    def proc_by_fname(self, fname):
        if fname in self.internal_by_dname:
            return self.internal_by_dname[fname]
        for ms in self.procs.values():
            for m in ms:
                if m.fname == fname:
                    return m
        return None

    def inline_call(self, ctx, name, pos):
        """Call of a local one-expression function: substitute the arguments
        into its body (a closure's captured variables are in scope here)."""
        ps, body = ctx.lambdas[name]
        if len(ps) != len(pos):
            ctx.todo(f"local function {name} called with {len(pos)} arguments")
        depth = getattr(ctx, "inline_depth", 0)
        if depth > 20:
            ctx.todo(f"recursive local function {name}")
            return E("j2f_todo_recursion", UNK)
        ctx.inline_depth = depth + 1
        try:
            return self.expr(ctx, {"h": "block", "a": [substitute(body, dict(zip(ps, pos)))]})
        finally:
            ctx.inline_depth = depth

    def as_lambda(self, ctx, n):
        """(parameter names, body) for an anonymous function, a local
        function, or the name of a function, else None."""
        lp = lambda_parts(n)
        if lp is not None:
            return lp
        if is_sym(n) and n["s"] in ctx.lambdas:
            return ctx.lambdas[n["s"]]
        if is_expr(n, "call") and len(A(n)) == 2 and qname(A(n)[0]) in (
                "==", "!=", "<", ">", "<=", ">=", "\u2264", "\u2265", "\u2260", "isequal", "in", "\u2208"):
            # ==(4) is x -> x == 4
            return ["#x"], {"h": "call", "a": [A(n)[0], {"s": "#x"}, A(n)[1]]}
        if is_sym(n) and n["s"] not in ctx.vars:
            s = n["s"]
            if s in self.procs or s in ELEMENTAL_MATH or hasattr(self, "f_" + s):
                return ["#x"], {"h": "call", "a": [n, {"s": "#x"}]}
        return None

    def hof(self, ctx, name, pos, kw):
        """count/sum/map/filter/findall/... with a function argument: apply the
        function's body to whole arrays with elementwise operations."""
        if name == "mapreduce" and len(pos) == 3:
            # mapreduce(f, +, xs) is sum(f, xs) (and * prod, max maximum, min minimum)
            red = {"+": "sum", "*": "prod", "max": "maximum", "min": "minimum"}.get(qname(pos[1]) or "")
            if red is None:
                return None
            if red == "sum" and qname(pos[0]) == "length":
                arr = self.iterable(ctx, pos[2])
                if arr.ty.rank == 1 and arr.ty.base in ("real", "integer", "logical"):
                    return E(f"size({arr.code})", INT)   # length of a number is 1
            name, pos = red, [pos[0], pos[2]]
        lam = self.as_lambda(ctx, pos[0])
        if lam is None or len(pos) < 2:
            return None
        ps, body = lam
        arrays = pos[1:]
        if len(arrays) != len(ps):
            return None
        kw = [(k, v) for k, v in kw if not (k == "init" and (is_int(v) or is_float(v))
                                            and float(v.get("i", v.get("f", "1"))) == 0)]
        first = self.iterable(ctx, arrays[0])
        if first.ty.base == "derived" and len(arrays) == 1 and name in HOF_REDUCE \
                and not getattr(ctx, "no_hoist", 0):
            return self.hof_loop(ctx, name, ps[0], body, first)
        mapped = dotify(substitute(body, dict(zip(ps, arrays))))
        ctx.no_hoist = getattr(ctx, "no_hoist", 0) + 1
        try:
            m = self.expr(ctx, mapped)
        finally:
            ctx.no_hoist -= 1
        arr = self.expr(ctx, arrays[0])
        if kw:
            ctx.todo(f"{name} with keyword arguments")
        if name == "map":
            return E(m.code, m.ty.r(max(1, m.ty.rank)), m.prec)
        if name in HOF_REDUCE:
            f = HOF_REDUCE[name]
            ty = INT if name == "count" else (LOG if name in ("any", "all") else m.ty.elem())
            return E(f"{f}({m.code})", ty)
        if name == "filter":
            return E(f"pack({arr.code}, {m.code})", arr.ty)
        if name == "findall":
            self.helpers.add("j2f_range")
            return E(f"pack(j2f_range(1, size({arr.code})), {m.code})", INT.r(1))
        if name in ("findfirst", "findlast"):
            # Julia gives nothing when no element matches; findloc gives 0
            back = ", back=.true." if name == "findlast" else ""
            return E(f"findloc({m.code}, .true., 1{back})", INT)
        return None

    def hof_loop(self, ctx, name, param, body, arr):
        """count/sum/any/all/maximum/minimum of f over an array of structs
        (Fortran has no elementwise calls on those): a loop into a temporary."""
        iv = ctx.tmp(INT, "i")
        # the lambda's parameter: an associate name for the loop only (a local
        # variable of the same name keeps its own declaration)
        shadowed = ctx.vars.pop(param, None)
        x = Var(param, translit(param) if shadowed is None else shadowed.fname, arr.ty.elem(), "assoc")
        ctx.vars[param] = x
        sel = f"{arr.code}({iv.fname})" + ("%x" if arr.ty.poly else "")
        saved = ctx.lines
        ctx.lines = []
        ind0 = ctx.ind
        ctx.ind = ind0 + 2
        val = self.expr(ctx, body)
        inner = ctx.lines
        ctx.lines = saved
        ctx.ind = ind0
        if name == "count":
            acc = ctx.tmp(INT, "count")
            init, update = "0", f"if ({val.code}) {acc.fname} = {acc.fname} + 1"
        elif name in ("any", "all"):
            acc = ctx.tmp(LOG, name)
            init = ".false." if name == "any" else ".true."
            op = ".or." if name == "any" else ".and."
            update = f"{acc.fname} = {acc.fname} {op} {paren(val, P_AND + 0.5)}"
        else:
            t = val.ty if val.ty.known else REAL
            acc = ctx.tmp(t, name)
            zero = "0.0_dp" if t.base == "real" else "0"
            if name in ("sum", "prod"):
                init = zero if name == "sum" else ("1.0_dp" if t.base == "real" else "1")
                op = "+" if name == "sum" else "*"
                update = f"{acc.fname} = {acc.fname} {op} {paren(val, P_MUL + 0.5)}"
            else:
                big = "huge(1.0_dp)" if t.base == "real" else ("huge(0_ik)" if INT64 else "huge(0)")
                init = f"-{big}" if name == "maximum" else big
                fn = "max" if name == "maximum" else "min"
                update = f"{acc.fname} = {fn}({acc.fname}, {val.code})"
        ctx.emit(f"{acc.fname} = {init}")
        ctx.emit(f"do {iv.fname} = 1, size({arr.code})")
        ctx.emit(f"   associate ({x.fname} => {sel})")
        ctx.lines.extend(inner)
        ctx.emit(f"      {update}")
        ctx.emit("   end associate")
        ctx.emit("end do")
        if shadowed is not None:
            ctx.vars[param] = shadowed
        else:
            del ctx.vars[param]
        return E(acc.fname, acc.ty)

    def lambda_value(self, ctx, n):
        """An anonymous function used as a value (passed to a procedure): a
        module function made from it, if it captures no local variables."""
        lp = lambda_parts(n)
        ps0, body0 = A(n)
        pnodes = A(ps0) if is_expr(ps0, "tuple") else [ps0]
        bound = {jstr(x) for x in pnodes}
        captured = [s for s in free_symbols(body0, bound) if ctx.lookup(s) is not None]
        if lp is None or captured:
            # it reads variables of the enclosing procedure (a closure), or
            # has several statements: an internal procedure
            name = self.lambda_names.get(id(n))
            if name is None:
                # named after its line, so the output is the same on every run
                name = f"lambda_{ctx.line}"
                while name in self.lambda_names.values():
                    name += "_"
                self.lambda_names[id(n)] = name
            if name not in ctx.local_funcs:
                self.define_local_function(ctx, {"h": "call", "a": [{"s": name}] + pnodes}, body0)
            ip = self.internal_proc(ctx, name)
            return E(ip.fname, Ty("function", 0, ip.dname))
        ps, body = lp
        key = id(n)
        p = self.lambda_procs.get(key)
        if p is None:
            k = len(self.lambda_procs) + 1
            jn = f"lambda_{k}"
            while jn.lower() in self.global_lower:
                k += 1
                jn = f"lambda_{k}"
            params = [Param(x, None) for x in ps]
            blk = {"h": "block", "a": [{"ln": ctx.line}, {"h": "return", "a": [body]}]}
            p = Proc(jn, params, blk, {}, ctx.line, ctx.file)
            p.fname = jn
            self.global_lower.add(jn.lower())
            self.setup_proc(p)
            self.procs[jn] = [p]
            self.items.append(("proc", p, ctx.file, ctx.line))
            self.lambda_procs[key] = p
        captured = [s for s in free_symbols(body, set(ps)) if s in ctx.vars]
        if captured:
            ctx.todo(f"anonymous function captures {', '.join(captured)}: pass them as "
                     f"arguments or make it an internal procedure")
        return E(p.fname, Ty("function", 0, p.fname))

    def construct(self, ctx, st, pos, kw):
        """Name(args): a constructor function of the struct if one fits the
        arguments, else the Fortran structure constructor."""
        ctors = [m for m in self.procs.get(st.jname, []) if m.ctor_of is st]
        npos = len(pos)
        if ctors and not st.inner_ctors and npos == len(st.fields) and not kw:
            # the default constructor applies when the arguments have the
            # fields' types (Julia dispatch): Box(n, fill(s, n)) inside an
            # outer constructor Box(n::Int, s::Float64) must not call itself
            es = [self.expr(ctx, a) for a in pos]
            if all(not st.ftys.get(fj, UNK).known or not e.ty.known or
                   (st.ftys[fj].rank == e.ty.rank and
                    (st.ftys[fj].base == "derived") == (e.ty.base == "derived"))
                   for (fj, _), e in zip(st.fields, es)):
                return self.structure_constructor(ctx, st, pos, kw)

        def fits(m):
            ps = [p for p in m.params if not p.keyword]
            return len([p for p in ps if p.default is None]) <= npos <= len(ps)
        if ctors and (any(fits(m) for m in ctors) or st.inner_ctors):
            e = self.user_call(ctx, st.jname, pos, kw)
            return E(e.code, Ty("derived", 0, st.fname), e.prec)
        return self.structure_constructor(ctx, st, pos, kw)

    def structure_constructor(self, ctx, st, pos, kw):
        """Fortran structure constructor Name_t(...). Keyword arguments name
        components (as with @kwdef); a nothing argument leaves an allocatable
        component unallocated, which needs the keyword form."""
        items = list(zip([f for f, _ in st.fields], pos)) + list(kw)
        # an optional (allocatable) component given a variable that may be
        # unallocated (nothing): set it afterwards, if allocated
        later = []
        if not getattr(ctx, "no_hoist", 0):
            for fj, val in items:
                if fj in st.optional and is_sym(val) and not is_sym(val, "nothing"):
                    v = ctx.lookup(val["s"])
                    if v is not None and getattr(v, "maybe_nothing", False):
                        later.append((fj, val))
            if later:
                items = [(fj, val) for fj, val in items if (fj, val) not in later]
        use_kw = bool(kw) or bool(later) or any(is_sym(v, "nothing") for _, v in items)
        codes = []
        for fj, val in items:
            if is_sym(val, "nothing"):
                t = st.ftys.get(fj, UNK)
                if not (t.rank > 0 or t.poly or t.base == "character"):
                    ctx.todo(f"nothing for field {fj} of {st.jname}, which cannot be unallocated")
                continue
            if fj not in st.ftys:
                ctx.todo(f"{st.jname} has no field {fj}")
            self.note_sparse_field(ctx, st, fj, val)
            if fj in st.ftys and not st.ftys[fj].known and dict(st.fields).get(fj) is None:
                vt = self.expr(ctx, val).ty
                if vt.known:
                    st.ftys[fj] = vt      # an untyped field: the type of the values given it
            e = self.expr_as(ctx, val, st.ftys.get(fj, UNK))
            codes.append(f"{st.fnames.get(fj, translit(fj))}={e.code}" if use_kw else e.code)
        given = {fj for fj, _ in items}
        missing = [fj for fj, _ in st.fields if fj not in given and fj not in st.defaults
                   and not (st.ftys.get(fj, UNK).rank > 0 or st.ftys.get(fj, UNK).poly)]
        if missing and (pos or kw):
            ctx.todo(f"constructor {st.jname} without fields {', '.join(missing)}")
        e = E(wrap_call(st.fname, codes, paren_args=True, single=True), Ty("derived", 0, st.fname))
        if later:
            tv = ctx.tmp(e.ty, "obj")
            ctx.emit(f"{tv.fname} = {e.code}")
            for fj, val in later:
                x = self.expr(ctx, val)
                ctx.emit(f"if (allocated({x.code})) {tv.fname}%{st.fnames[fj]} = {x.code}")
            return E(tv.fname, e.ty)
        return e

    def note_sparse_field(self, ctx, st, fj, val):
        """A field declared AbstractMatrix that is given a sparse matrix is
        sparse (from the next analysis round on)."""
        tn = dict(st.fields).get(fj)
        if type_base_name(tn) in WEAK_MATRIX and fj not in getattr(st, "sparse_fields", set()):
            if self.expr(ctx, val).ty.dname == "sparse_csc":
                st.sparse_fields = getattr(st, "sparse_fields", set()) | {fj}
                st.ftys[fj] = Ty("derived", 0, "sparse_csc")

    def new_assign(self, ctx, target, st, pos):
        """target = new(a, b, ...) inside a constructor: assign the fields one by
        one (a structure constructor could resolve to the constructor itself)."""
        for (fj, _), val in zip(st.fields, pos):
            self.note_sparse_field(ctx, st, fj, val)
            if is_sym(val, "nothing"):
                continue
            e = convert_to(self.expr(ctx, val), st.ftys.get(fj, UNK))
            comp = f"{target}%{st.fnames[fj]}"
            if st.ftys.get(fj, UNK).poly and st.ftys[fj].rank == 0:
                ctx.emit(f"allocate({comp}, source={e.code})")
            elif self.may_be_nothing(ctx, val, e) and fj in st.optional:
                ctx.emit(f"if (allocated({e.code})) {comp} = {e.code}")
            else:
                ctx.emit(f"{comp} = {e.code}")
        if len(pos) < len(st.fields):
            ctx.todo(f"new() sets only {len(pos)} of the {len(st.fields)} fields of {st.jname}")

    def proc_call(self, ctx, name, pos, kw, arg_es=None):
        """Callee and arguments for a call of translated procedure name:
        ('obj%binding', args without obj, method) for a type-bound call,
        else ('procedure', args, method)."""
        ms = self.procs.get(name, [])
        tps = getattr(ms[0], "type_params", None) if ms else None
        if tps:
            # f(Int, x) for f(::Type{Z}, x): bind Z, drop the type argument
            where = ctx.proc.where if ctx.proc else {}
            drop = set()
            bnd = []
            for k, z in tps:
                if k < len(pos):
                    t = self.type_of_typenode(pos[k], where)
                    if t is not None:
                        bnd.append((z, t))
                    drop.add(k)
            keep = [k for k in range(len(pos)) if k not in drop]
            pos = [pos[k] for k in keep]
            arg_es = [arg_es[k] for k in keep] if arg_es is not None else None
            key = tuple((z, t.base, t.rank, t.dname) for z, t in bnd)
            bound = [m for m in ms if getattr(m, "type_key", None) is not None]
            if bound:
                # the clone for this binding (see specialize)
                pick = [m for m in bound if m.type_key == key] or bound
                m = pick[0]
                if arg_es is None:
                    arg_es = [self.expr(ctx, a) for a in pos]
                return m.fname, self.call_args(ctx, m, pos, kw, arg_es), m
            for m in ms:
                m.type_calls = getattr(m, "type_calls", {})
                m.type_calls[key] = bnd
                for z, t in bnd:
                    m.where[z] = t
        if arg_es is None:
            arg_es = [self.expr(ctx, a) for a in pos]
        m = self.resolve(name, [e.ty for e in arg_es], len(kw))
        args = self.call_args(ctx, m, pos, kw, arg_es)
        fam = self.family_target(name, arg_es[0].ty) if arg_es else None
        if fam is not None and m is not None and m.family is not fam:
            fam = None    # a method outside the family (another number of arguments)
        if fam is not None:
            obj = arg_es[0]
            if is_simple_designator(obj.code):
                return f"{obj.code}%{fam.binding}", args[1:], m
            if not obj.ty.poly and m.self_type == obj.ty.dname:
                return m.fname, args, m     # a value of a concrete type: call its method
            ctx.todo(f"type-bound call of {name} on an expression: assign it to a variable first")
            return f"{obj.code}%{fam.binding}", args[1:], m
        return (m.generic or m.fname), args, m

    def user_call(self, ctx, name, pos, kw):
        arg_es = [self.expr(ctx, a) for a in pos]
        callee, args, m = self.proc_call(ctx, name, pos, kw, arg_es)
        if m.kind == "subroutine":
            if m.ret_param is not None and m.ret_param < len(arg_es) and not getattr(ctx, "no_hoist", 0):
                # f!(x) used as a value: call it first, then use x (an
                # expression argument goes into a temporary first)
                k = m.ret_param
                a = arg_es[k]
                if not is_simple_designator(a.code):
                    tv = ctx.tmp(a.ty, "arg")
                    ctx.emit(f"{tv.fname} = {a.code}")
                    pos = list(pos)
                    pos[k] = {"s": tv.jname}
                    ctx.vars.setdefault(tv.jname, tv)
                    arg_es = list(arg_es)
                    arg_es[k] = E(tv.fname, a.ty)
                    callee, args, m = self.proc_call(ctx, name, pos, kw, arg_es)
                    a = arg_es[k]
                ctx.emit(wrap_call(f"call {callee}", args))
                return a
            if m.ret_param is not None:
                ctx.todo(f"{name} mutates its argument; call it as a statement")
                return E(arg_es[m.ret_param].code if m.ret_param < len(arg_es) else "j2f_todo",
                         arg_es[m.ret_param].ty if m.ret_param < len(arg_es) else UNK)
            if m.n_out and not getattr(ctx, "no_hoist", 0):
                # a function returning a tuple, used as a value: call it into
                # temporaries; the value is an array of them (when they have
                # one type)
                otys = [m.out_tys[k] if k < len(m.out_tys) and m.out_tys[k] is not None else UNK
                        for k in range(m.n_out)]
                tvs = [ctx.tmp(t, "out") for t in otys]
                outs = [tv.fname for tv in tvs]
                names = getattr(m, "out_fnames", None)
                if names and len(names) == len(outs):
                    outs = [f"{nm}={o}" for nm, o in zip(names, outs)]
                ctx.emit(wrap_call(f"call {callee}", args + outs))
                if len(tvs) == 1:
                    return E(tvs[0].fname, otys[0])
                t0 = otys[0]
                if all(t.known and t.rank == 0 and t.base in ("integer", "real", "logical") for t in otys):
                    bt = t0
                    for t in otys[1:]:
                        bt = promote(bt, t)
                    return E(wrap_list([convert_to(E(tv.fname, t), bt).code for tv, t in zip(tvs, otys)]),
                             bt.r(1))
                ctx.todo(f"{name} returns values of different types: use them one by one")
                return E(tvs[0].fname, otys[0])
            ctx.todo(f"{name} is a subroutine (it returns several values or none)")
        rt = m.family.ret_ty if m.family is not None and m.family.ret_ty.known else m.ret_ty
        if m.elemental and arg_es:
            rt = rt.r(max([rt.rank] + [e.ty.rank for e in arg_es]))
        return E(wrap_call(callee, args, paren_args=True, single=True), rt)

    def filled(self, ctx, elem, dims_nodes, value):
        dims = self.dims_list(ctx, dims_nodes)
        if dims is None:
            ctx.todo("array dimensions")
            return E("j2f_todo_dims", UNK)
        v = value
        if elem.base == "real" and re.fullmatch(r"-?\d+", v):
            v += ".0_dp"
        if elem.base == "logical" and v in ("0", "1"):
            v = ".false." if v == "0" else ".true."
        if len(dims) == 1:
            return E(f"spread({v}, 1, {dims[0]})", elem.r(1))
        total = " * ".join(f"({d})" if not re.fullmatch(r"\w+", d) else d for d in dims)
        return E(f"reshape(spread({v}, 1, {total}), [{', '.join(dims)}])", elem.r(len(dims)))

    # ---- operators
    def overloaded(self, ctx, op, pos):
        """a op b with a user method of the operator for these types (an
        interface operator in Fortran), else None."""
        a, b = self.peek(ctx, pos[0]), self.peek(ctx, pos[1])
        if op in FORTRAN_OPERATORS and (a.ty.base == "derived" or b.ty.base == "derived") \
                and a.ty.rank == 0 and b.ty.rank == 0:
            fop = FORTRAN_OPERATORS[op][0]
            for m in getattr(self, "op_overloads", {}).get(fop, []):
                pt = [q.ty for q in m.params if not q.keyword]
                if len(pt) == 2 and all(q is not None and q.base == t.base and (q.dname or "") == (t.dname or "")
                                        for q, t in zip(pt, (a.ty, b.ty))):
                    rt = m.ret_ty if m.ret_ty is not None and m.ret_ty.known else UNK
                    a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
                    if INT64:
                        # an integer operand of the kind the operator function takes
                        a, b = (E(to_ik(e.code), e.ty, e.prec) if e.ty.base == "integer" and e.ty.rank == 0
                                and int_class(e.code) == "D" else e for e in (a, b))
                    prec = {"+": P_ADD, "-": P_ADD, "*": P_MUL, "/": P_MUL, "**": P_POW}.get(fop, P_CMP)
                    return E(f"{paren(a, prec)} {fop} {paren(b, prec + 0.5)}", rt, prec)
        return None

    def view_of(self, ctx, lhs, rhs):
        """b = reshape(a, m, n) / vec(a) / transpose(a) / a', with a and b
        each assigned once: in Julia b shares a's memory. Returns the view
        record (kind, root name, dims) or None."""
        if not is_sym(lhs) or ctx.proc is None or ctx.proc.body is None:
            return None
        body = ctx.proc.body
        if assignment_count(body, lhs["s"]) != 1:
            return None
        cn = call_name(rhs)
        src = A(rhs)[1] if cn in ("reshape", "vec", "transpose") and len(A(rhs)) >= 2 else (
            A(rhs)[0] if is_expr(rhs, "'") else None)
        if src is None or not is_sym(src):
            return None
        # a view of a view: of its root
        parent = getattr(ctx, "views", {}).get(src["s"])
        root = parent[1] if parent is not None else src["s"]
        rv = ctx.lookup(root)
        if rv is None or rv.ty.base not in ("integer", "real", "logical", "complex") \
                or assignment_count(body, root) > 1:
            return None
        if cn == "reshape":
            dims = A(rhs)[2:]
            if len(dims) == 1 and is_expr(dims[0], "tuple"):
                dims = A(dims[0])
            if len(dims) != 2 or rv.ty.rank != 1 or parent is not None:
                return None
            return ("reshape", root, dims)
        if cn == "vec":
            if parent is not None and parent[0] == "reshape":
                return ("vec", root, None)
            return ("vec", root, None) if rv.ty.rank == 1 else None
        if rv.ty.rank == 2 and parent is None and not (is_expr(rhs, "'") and rv.ty.base == "complex"):
            return ("transpose", root, None)
        return None

    def view_index(self, ctx, name, idx):
        """The node for view[idx...] in terms of the root array."""
        kind, root, dims = ctx.views[name]
        r = {"s": root}
        if kind == "vec":
            return {"h": "ref", "a": [r] + idx}
        if kind == "transpose" and len(idx) == 2:
            return {"h": "ref", "a": [r, idx[1], idx[0]]}
        if kind == "reshape" and len(idx) == 2:
            lin = {"h": "call", "a": [{"s": "+"}, {"h": "call", "a": [{"s": "*"}, {"h": "call", "a": [
                {"s": "-"}, idx[1], {"i": "1"}]}, dims[0]]}, idx[0]]}
            return {"h": "ref", "a": [r, lin]}
        if kind == "reshape" and len(idx) == 1:
            return {"h": "ref", "a": [r] + idx}
        return None

    def view_value(self, ctx, name):
        kind, root, dims = ctx.views[name]
        r = {"s": root}
        if kind == "vec":
            return r
        if kind == "transpose":
            return {"h": "call", "a": [{"s": "transpose"}, r]}
        return {"h": "call", "a": [{"s": "reshape"}, r] + dims}

    def static_shape(self, ctx, n):
        """The array shape of n when it is evident here (matrix literals,
        reshape with literal sizes, vector literals, variables assigned
        them, and broadcasts of those), else None. Dimensions may be None
        (unknown)."""
        if is_sym(n):
            v = ctx.lookup(n["s"])
            return getattr(v, "shape_hint", None) if v is not None else None
        h = hd(n) if is_expr(n) else None
        if h == "vect":
            return (len(A(n)),)
        if h == "vcat" and A(n) and all(is_expr(r, "row") for r in A(n)):
            return (len(A(n)), len(A(A(n)[0])))
        if h == "hcat" and all(not is_expr(x, "vect") for x in A(n)):
            return (1, len(A(n)))
        if call_name(n) == "reshape" and len(A(n)) >= 3:
            dims = A(n)[2:]
            if len(dims) == 1 and is_expr(dims[0], "tuple"):
                dims = A(dims[0])
            return tuple(int(d["i"]) if is_int(d) else None for d in dims)
        if is_expr(n, "call") and qname(A(n)[0]) and qname(A(n)[0]).startswith(".") and len(A(n)) == 3:
            return self.bcast_shape(self.static_shape(ctx, A(n)[1]), self.static_shape(ctx, A(n)[2]))
        return None

    @staticmethod
    def bcast_shape(a, b):
        if a is None or b is None:
            return None
        r = max(len(a), len(b))
        a2, b2 = a + (1,) * (r - len(a)), b + (1,) * (r - len(b))
        out = []
        for x, y in zip(a2, b2):
            out.append(y if x == 1 else x if y == 1 else (x if x is not None else y))
        return tuple(out)

    def broadcast_expand(self, ctx, op, pos):
        """a .op b where Julia expands singleton dimensions (a vector against a
        matrix, a 1xn row, reshape(x, 1, n, 1) ...): spread the operands to
        the common shape. None when no expansion is needed or known."""
        pa, pb = self.peek(ctx, pos[0]), self.peek(ctx, pos[1])
        ra, rb = pa.ty.rank, pb.ty.rank
        if ra == 0 or rb == 0 or not pa.ty.known or not pb.ty.known:
            return None
        sa, sb = self.static_shape(ctx, pos[0]), self.static_shape(ctx, pos[1])
        r = max(ra, rb)
        sa = (tuple(sa) if sa else (None,) * ra) + (1,) * (r - ra)
        sb = (tuple(sb) if sb else (None,) * rb) + (1,) * (r - rb)
        if len(sa) != r or len(sb) != r:
            return None
        if ra == rb and not any((x == 1) != (y == 1) for x, y in zip(sa, sb)):
            return None
        ea, eb = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        codes = []
        for e, sh, rk, other, osh, ork in ((ea, sa, ra, eb, sb, rb), (eb, sb, rb, ea, sa, ra)):
            code = e.code
            if not is_simple_designator(code) or not self.is_var_code(ctx, code):
                tv = ctx.tmp(e.ty, "bc")
                ctx.emit(f"{tv.fname} = {code}")
                code = tv.fname
            expand = [d for d in range(r) if sh[d] == 1 and osh[d] != 1]
            if not expand:
                codes.append(code)
                continue
            # take index 1 in the singleton dimensions (of the operand's own rank)
            subs = [("1" if d in expand else ":") for d in range(rk)]
            src = f"{code}({', '.join(subs)})" if any(x == "1" for x in subs) else code
            for d in expand:
                n = str(osh[d]) if osh[d] is not None else f"size({other.code}, {d + 1})"
                src = f"spread({src}, {d + 1}, {n})"
            codes.append(src)
        ty_a, ty_b = ea.ty.r(r), eb.ty.r(r)
        ctx.vars["#bca"] = Var("#bca", codes[0], ty_a, "local")
        ctx.vars["#bcb"] = Var("#bcb", codes[1], ty_b, "local")
        try:
            return self.binop(ctx, op, {"s": "#bca"}, {"s": "#bcb"}, dotted=True)
        finally:
            del ctx.vars["#bca"], ctx.vars["#bcb"]

    def operator(self, ctx, op, pos, dotted=False):
        if op == "//" and len(pos) == 2:
            a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            self.uses_rational = True
            return self.helper_call("j2f_rat", f"j2f_rat({a.code}, {b.code})", Ty("derived", 0, "j2f_rational"))
        if len(pos) == 2 and not dotted and op in ("+", "-", "*", "/", "==", "<") and getattr(
                self, "uses_rational", False) and "j2f_rational" in (
                self.peek(ctx, pos[0]).ty.dname, self.peek(ctx, pos[1]).ty.dname):
            ea, eb = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            if True:
                # rationals: the operators defined for j2f_rational
                if ea.ty.dname != "j2f_rational":
                    ea = E(f"j2f_rat({ea.code}, 1)", Ty("derived", 0, "j2f_rational"))
                if eb.ty.dname != "j2f_rational":
                    eb = E(f"j2f_rat({eb.code}, 1)", Ty("derived", 0, "j2f_rational"))
                self.helpers.update({"j2f_rat", "j2f_rat_ops"})
                prec = {"+": P_ADD, "-": P_ADD, "*": P_MUL, "/": P_MUL}.get(op, P_CMP)
                t = LOG if op in ("==", "<") else Ty("derived", 0, "j2f_rational")
                return E(f"{paren(ea, prec)} {op} {paren(eb, prec + 0.5)}", t, prec)
        if len(pos) == 2 and not dotted and op in ("+", "-"):
            r = self.date_op(ctx, op, pos)
            if r is not None:
                return r
        if dotted and len(pos) == 2 and op in ("+", "-", "*", "/", "^", "==", "!=", "<", ">", "<=", ">=", "&", "|") \
                and not getattr(ctx, "no_hoist", 0):
            r = self.broadcast_expand(ctx, op, pos)
            if r is not None:
                return r
        if len(pos) == 2 and not dotted and op in FORTRAN_OPERATORS and getattr(self, "op_overloads", None):
            r = self.overloaded(ctx, op, pos)
            if r is not None:
                return r
        if len(pos) == 1:
            e = self.expr(ctx, pos[0])
            if op == "-":
                return E(f"-{paren(e, P_MUL)}", e.ty, P_UNARY)
            if op == "+":
                return e
            if op == "!":
                # (.not. .not. x needs parentheses in Fortran)
                return E(f".not. {paren(e, P_NOT + 0.5)}", LOG.r(e.ty.rank), P_NOT)
            if op == "~":
                return E(f"not({e.code})", e.ty)
            if op in ("√",):
                return E(f"sqrt({as_real(e).code})", REAL.r(e.ty.rank))
            if op == "'":
                return e
        if op in ("+", "*") and len(pos) > 2:
            # n-ary + and * associate to the left
            acc = pos[0]
            for x in pos[1:]:
                acc = {"h": "call", "a": [{"s": ("." if dotted else "") + op}, acc, x]}
            return self.expr(ctx, acc)
        if len(pos) == 2:
            if op == ":":
                a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
                if "real" in (a.ty.base, b.ty.base):
                    return self.helper_call("j2f_frange", f"j2f_frange({as_real(a).code}, 1.0_dp, "
                                            f"{as_real(b).code})", REAL.r(1))
                self.helpers.add("j2f_range")
                return E(f"j2f_range({a.code}, {b.code})", INT.r(1))
            if op == "*" and not dotted:
                return self.times(ctx, pos[0], pos[1])
            return self.binop(ctx, op, pos[0], pos[1], dotted)
        if op == ":" and len(pos) == 3:
            a, s, b = (self.expr(ctx, x) for x in pos)
            if "real" in (a.ty.base, s.ty.base, b.ty.base):
                return self.helper_call("j2f_frange", f"j2f_frange({as_real(a).code}, {as_real(s).code}, "
                                        f"{as_real(b).code})", REAL.r(1))
            self.helpers.add("j2f_range")
            return E(f"j2f_range({a.code}, {b.code}, {s.code})", INT.r(1))
        ctx.todo(f"operator {op} with {len(pos)} arguments")
        return E("j2f_todo_op", UNK)

    def times(self, ctx, an, bn):
        a_adj = is_expr(an, "'")
        a = self.expr(ctx, A(an)[0] if a_adj else an)
        b = self.expr(ctx, bn)
        if a.ty.base == "character" or b.ty.base == "character":
            # Julia's * on strings concatenates
            return E(f"{paren(a, P_CAT)} // {paren(b, P_CAT + 0.5)}", STR, P_CAT)
        if b.ty.dname == "diagonal" and a.ty.rank == 2:
            # A * Diagonal(d): scale the columns
            if not is_simple_designator(b.code):
                tv = ctx.tmp(REAL.r(1), "diag")
                ctx.emit(f"{tv.fname} = {b.code}")
                b = E(tv.fname, b.ty)
            return E(f"{paren(a, P_MUL)} * spread({b.code}, 1, size({a.code}, 1))", promote(a.ty.mono(), REAL), P_MUL)
        if a.ty.dname == "diagonal" and b.ty.rank >= 1:
            # Diagonal(d) * x = d .* x
            if b.ty.rank == 1:
                return E(f"{paren(a, P_MUL)} * {paren(b, P_MUL + 0.5)}", promote(a.ty.mono(), b.ty), P_MUL)
            return E(f"spread({a.code}, 2, size({b.code}, 2)) * {paren(b, P_MUL + 0.5)}",
                     promote(REAL, b.ty), P_MUL)
        if a.ty.dname == "j2f_sym_csc" and b.ty.rank == 1:
            self.helpers.add("j2f_symv_csc")
            return E(f"j2f_symv_csc({a.code}, {b.code})", REAL.r(1))
        if a.ty.dname == "sparse_csc" and b.ty.rank == 1:
            h = "j2f_spmv_t" if a_adj else "j2f_spmv"
            self.helpers.add(h)
            return E(f"{h}({a.code}, {b.code})", REAL.r(1))
        if a.ty.dname == "sparse_csc" or b.ty.dname == "sparse_csc":
            ctx.todo("product with a sparse matrix other than sparse * vector")
        if a.ty.rank >= 1 and b.ty.rank >= 1:
            if a_adj and a.ty.rank == 1 and b.ty.rank == 1:
                return E(f"dot_product({a.code}, {b.code})", promote(a.ty, b.ty).r(0))
            if a_adj and a.ty.rank == 2:
                a = E(f"transpose({a.code})", a.ty)
            if a.ty.rank == 1 and b.ty.rank == 1:
                ctx.todo("vector * vector (outer product?)")
            rank = 1 if (a.ty.rank == 1 or b.ty.rank == 1) else 2
            return E(f"matmul({a.code}, {b.code})", promote(a.ty, b.ty).r(rank))
        if a_adj:
            a = self.expr(ctx, an)
        t = promote(a.ty, b.ty)
        return E(f"{paren(a, P_MUL)} * {paren(b, P_MUL + 0.5)}", t, P_MUL)

    def nothing_test(self, ctx, op, an, bn):
        """x === nothing / x !== nothing: present() for an optional argument
        that defaults to nothing, allocated() for a Union{Nothing, X} field or
        variable stored as allocatable; None if neither applies."""
        if op not in ("===", "==", "!==", "!=", "≠"):
            return None
        if not (is_sym(an, "nothing") or is_sym(bn, "nothing")):
            return None
        other = bn if is_sym(an, "nothing") else an
        where = ctx.proc.where if ctx.proc else {}
        if call_name(other) == "tryparse" and len(A(other)) == 3 and self.is_type_node(A(other)[1], where):
            # tryparse(T, s) === nothing: s is not a T
            t = self.type_of_typenode(A(other)[1], where)
            x = self.expr(ctx, A(other)[2])
            h = "j2f_can_parse_i" if t is not None and t.base == "integer" else "j2f_can_parse_r"
            self.helpers.add(h)
            yes = f"{h}({x.code})"
            return E(f".not. {yes}" if op in ("===", "==") else yes, LOG, P_NOT)
        neg = op in ("===", "==")
        v = ctx.vars.get(other["s"]) if is_sym(other) else None
        if v is not None and v.nothing_default:
            return E(f".not. present({v.fname})", LOG, P_NOT) if neg else E(f"present({v.fname})", LOG)
        oe = self.expr(ctx, other)
        if self.may_be_nothing(ctx, other, oe):
            if v is not None and getattr(v, "assoc_code", None):
                oe = E(v.assoc_code, oe.ty)     # an alias: test what it stands for
            return E(f".not. allocated({oe.code})", LOG, P_NOT) if neg else E(f"allocated({oe.code})", LOG)
        ctx.todo("comparison with nothing")
        return E(".false." if neg else ".true.", LOG)

    def may_be_nothing(self, ctx, n, e):
        """True if value n (translated as e) is stored as allocatable so that
        'nothing' is its unallocated state: arrays, polymorphic values and
        strings, Option{X} fields, and local variables assigned nothing."""
        v = ctx.vars.get(n["s"]) if is_sym(n) else None
        if v is not None and v.role == "param":
            # the local copy of an optional array argument is allocatable
            return v.optional and not v.nothing_default and e.ty.rank > 0
        if e.ty.rank > 0 or e.ty.poly or e.ty.base == "character":
            return True
        if v is not None and getattr(v, "maybe_nothing", False):
            return True
        if v is not None and getattr(v, "assoc_code", None):
            # an alias of a field: as that field
            src = getattr(v, "assoc_node", None)
            if src is not None:
                return self.may_be_nothing(ctx, src, e)
        if field_access(n):
            st = self.struct_of(self.expr(ctx, A(n)[0]).ty)
            return st is not None and A(n)[1]["q"]["s"] in st.optional
        return False

    def struct_of(self, t):
        return next((st for st in self.structs.values() if st.fname == t.dname), None) \
            if t is not None and t.base == "derived" else None

    def vec_type(self, base):
        """Ty of a Vector{Vector{T}}: an array of j2f_vec_<letter>."""
        dn = "j2f_vec_" + {"integer": "i", "real": "r", "logical": "l"}[base]
        self.vec_types = getattr(self, "vec_types", set()) | {(dn, base)}
        return Ty("derived", 1, dn)

    def julia_type_name(self, ctx, n):
        """The Julia type named or computed by n (Float64, eltype(x),
        typeof(x)) when the translation knows it, else None."""
        names = {"real": "Float64", "integer": "Int64", "logical": "Bool", "complex": "ComplexF64",
                 "character": "String"}
        alias = {"Int": "Int64", "Float": "Float64"}
        if is_sym(n) and n["s"] in ("Float64", "Int64", "Int", "Bool", "String", "ComplexF64", "Float32",
                                     "Int32", "Char"):
            return alias.get(n["s"], n["s"])
        if call_name(n) in ("eltype", "typeof") and len(A(n)) == 2:
            v = A(n)[1]
            if is_sym(v) and ctx.lookup(v["s"]) is not None and getattr(ctx.lookup(v["s"]), "julia_type", None) \
                    and call_name(n) == "typeof":
                return alias.get(ctx.lookup(v["s"]).julia_type, ctx.lookup(v["s"]).julia_type)
            e = self.expr(ctx, v)
            if not e.ty.known or e.ty.base not in names:
                return None
            if call_name(n) == "typeof":
                if e.ty.rank:
                    return None
                return names[e.ty.base]
            return names[e.ty.base]
        return None

    def identity(self, ctx, op, an, bn):
        """a === b for arrays and structs: the same object when one is an
        alias of the other (or the same variable), different otherwise."""
        def canon(n):
            if not is_sym(n):
                return None
            v = ctx.lookup(n["s"])
            if v is None:
                return None
            return (getattr(v, "assoc_code", None) or v.fname).lower(), v
        if is_expr(an, "ref") and is_expr(bn, "ref"):
            # elements of two different arrays of arrays: different objects
            ea, eb = self.expr(ctx, an), self.expr(ctx, bn)
            ra, rb = canon({"s": base_symbol(an)}) if base_symbol(an) else None, \
                canon({"s": base_symbol(bn)}) if base_symbol(bn) else None
            if ea.ty.rank > 0 and ra and rb and ra[0] != rb[0]:
                return E(".false." if op == "===" else ".true.", LOG)
        ca, cb = canon(an), canon(bn)
        if ca is None or cb is None:
            return None
        ta, tb = ca[1].ty, cb[1].ty
        if not (ta.rank > 0 or ta.base == "derived") or not (tb.rank > 0 or tb.base == "derived"):
            return None
        same = ca[0] == cb[0]
        return E(".true." if same == (op == "===") else ".false.", LOG)

    def binop(self, ctx, op, an, bn, dotted=False):
        if op in ("===", "!==") and not dotted:
            r = self.identity(ctx, op, an, bn)
            if r is not None:
                return r
        if op in ("==", "===", "!=", "!==") and not dotted and (
                call_name(an) in ("eltype", "typeof") or call_name(bn) in ("eltype", "typeof")):
            ta, tb = self.julia_type_name(ctx, an), self.julia_type_name(ctx, bn)
            if ta is not None and tb is not None:
                same = (ta == tb) == (op in ("==", "==="))
                return E(".true." if same else ".false.", LOG)
        r = self.nothing_test(ctx, op, an, bn)
        if r is not None:
            return r
        if op in ("+", "-") and not dotted and (uniform_scaling(an) is not None or uniform_scaling(bn) is not None):
            # A + k*I: the identity matrix of A's size
            mat, sc, mat_first = (an, uniform_scaling(bn), True) if uniform_scaling(bn) is not None \
                else (bn, uniform_scaling(an), False)
            m = self.expr(ctx, mat)
            if m.ty.rank == 2:
                self.helpers.add("j2f_eye")
                k = self.expr(ctx, sc) if sc is not True else E("1.0_dp", REAL)
                eye = f"{paren(as_real(k), P_MUL)} * j2f_eye(size({m.code}, 1))"
                code = f"{paren(m, P_ADD)} {op} {eye}" if mat_first else f"{eye} {op} {paren(m, P_ADD + 0.5)}"
                return E(code, promote(m.ty, REAL), P_ADD)
        a, b = self.expr(ctx, an), self.expr(ctx, bn)
        if op in ("+", "-"):
            t = promote(a.ty, b.ty)
            left = a.code if a.prec == P_UNARY else paren(a, P_ADD)
            return E(f"{left} {op} {paren(b, P_ADD + 0.5)}", t, P_ADD)
        if op in ("*",):
            return E(f"{paren(a, P_MUL)} * {paren(b, P_MUL + 0.5)}", promote(a.ty, b.ty), P_MUL)
        if op == "/" and re.fullmatch(r"-?0(\.0+)?(_dp)?", b.code) and re.fullmatch(
                r"-?\d+(\.\d*)?(e[-+]?\d+)?(_dp)?", a.code):
            # a constant divided by zero: NaN or Inf (gfortran rejects the expression)
            av = float(a.code.replace("_dp", ""))
            if av == 0:
                return self.special_const(ctx, "NaN")
            return self.special_const(ctx, "Inf", neg=av < 0)
        if op == "/":
            if b.ty.rank > 0 and not dotted:
                ctx.todo("division by an array (right division)")
            if a.ty.base == "integer" and b.ty.base == "integer":
                a, b = as_real(a), as_real(b)
            t = promote(a.ty, b.ty)
            return E(f"{paren(a, P_MUL)} / {paren(b, P_MUL + 0.5)}", t, P_MUL)
        if op == "\\" and a.ty.dname in FACTORIZATIONS:
            kind = a.ty.dname[4:]
            return self.helper_call(f"j2f_{kind}_solve", f"j2f_{kind}_solve({a.code}, {as_real(b).code})",
                                    REAL.r(b.ty.rank))
        if op == "\\" and a.ty.dname == "diagonal":
            return E(f"{paren(b, P_MUL)} / {paren(a, P_MUL + 0.5)}", promote(REAL, b.ty), P_MUL)
        if op == "\\":
            if a.ty.rank == 2 and b.ty.rank == 1:
                self.helpers.add("j2f_solve")
                return E(f"j2f_solve({as_real(a).code}, {as_real(b).code})", REAL.r(1))
            if a.ty.rank == 2 and b.ty.rank == 2:
                self.helpers.add("j2f_solve_m")
                return E(f"j2f_solve_m({as_real(a).code}, {as_real(b).code})", REAL.r(2))
            if a.ty.rank == 0:
                return E(f"{paren(b, P_MUL)} / {paren(a, P_MUL + 0.5)}", promote(a.ty, b.ty), P_MUL)
            ctx.todo("left division A \\ B: call a LAPACK solver")
            return E(f"j2f_todo_solve({a.code}, {b.code})", b.ty)
        if op == "^" and a.ty.base == "character":
            return E(f"repeat({a.code}, {b.code})", STR)
        if op == "^" and a.ty.rank == 2 and not dotted and b.ty.base == "integer" and b.ty.rank == 0:
            h = "j2f_matpow_i" if a.ty.base == "integer" else "j2f_matpow_r"
            return self.helper_call(h, f"{h}({a.code}, {b.code})", a.ty)
        if op == "^":
            t = promote(a.ty, b.ty)
            if a.ty.rank == 2 and not dotted:
                ctx.todo("matrix power")
            if a.ty.base == "integer" and b.ty.base == "real":
                a = as_real(a)
            return E(f"{paren(a, P_POW + 0.5)}**{paren(b, P_POW)}", t, P_POW)
        if op in ("÷",):
            return E(f"{paren(a, P_MUL)} / {paren(b, P_MUL + 0.5)}", promote(a.ty, b.ty), P_MUL)
        if op in ("%",):
            return E(f"mod({a.code}, {b.code})", promote(a.ty, b.ty))
        if op in ("==", "!=", "≠", "===", "!==") and not dotted and a.ty.rank == 1 and b.ty.rank == 1 \
                and a.ty.base in ("integer", "real") and a.ty.base == b.ty.base:
            # whole-array equality (a Bool in Julia)
            h = "j2f_equal_i" if a.ty.base == "integer" else "j2f_equal_r"
            self.helpers.add(h)
            e = E(f"{h}({a.code}, {b.code})", LOG)
            return e if op in ("==", "===") else E(f".not. {e.code}", LOG, P_NOT)
        if op in CMP_OPS:
            fop = CMP_OPS[op]
            rank = max(a.ty.rank, b.ty.rank)
            if a.ty.base == "logical" and b.ty.base == "logical":
                fop = {"==": ".eqv.", "/=": ".neqv."}.get(fop, fop)
            if (a.ty.base == "integer") != (b.ty.base == "integer") and a.ty.known and b.ty.known \
                    and "real" in (a.ty.base, b.ty.base):
                if re.fullmatch(r"-?\d+", a.code):
                    a = as_real(a)
                if re.fullmatch(r"-?\d+", b.code):
                    b = as_real(b)
            return E(f"{paren(a, P_CMP + 0.5)} {fop} {paren(b, P_CMP + 0.5)}", LOG.r(rank), P_CMP)
        if op in ("&", "|", "⊻", "xor"):
            if a.ty.base == "logical":
                fop = {"&": ".and.", "|": ".or.", "⊻": ".neqv.", "xor": ".neqv."}[op]
                p = {"&": P_AND, "|": P_OR}.get(op, P_OR)
                return E(f"{paren(a, p)} {fop} {paren(b, p + 0.5)}", LOG.r(max(a.ty.rank, b.ty.rank)), p)
            f = {"&": "iand", "|": "ior", "⊻": "ieor", "xor": "ieor"}[op]
            return E(f"{f}({a.code}, {b.code})", INT)
        if op in ("<<", ">>"):
            return E(f"shiftl({a.code}, {b.code})" if op == "<<" else f"shifta({a.code}, {b.code})", INT)
        if op in ("in", "∈", "∉"):
            r = E(f"any({a.code} == {b.code})", LOG)
            return r if op != "∉" else E(f".not. {r.code}", LOG, P_NOT)
        ctx.todo(f"operator {op}")
        return E(f"j2f_todo_op({a.code}, {b.code})", UNK)

    # ---- builtin functions: f_<name>(ctx, pos, kw) -> E or None
    def f_length(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if self.dict_kv(e.ty):
            return self.helper_call(f"{e.ty.dname}_length", f"{e.ty.dname}_length({e.code})", INT)
        if e.ty.base == "character" and e.ty.rank == 0:
            return self.helper_call("j2f_length", f"j2f_length({e.code})", INT)
        if is_unit_range(e.ty) and e.ty.rank == 0:
            return E(f"({e.code}%last - {e.code}%first + 1)", INT)
        return E(f"size({e.code})", INT)

    def f_size(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.dname == "j2f_sym_csc":
            e = E(f"{e.code}%a", Ty("derived", 0, "sparse_csc"))
        if e.ty.dname == "sparse_csc":
            if len(pos) > 1:
                d = self.expr(ctx, pos[1])
                return E({"1": f"{e.code}%m", "2": f"{e.code}%n"}.get(d.code, f"j2f_todo_size"), INT)
            return E(f"[{e.code}%m, {e.code}%n]", INT.r(1))
        if len(pos) > 1:
            d = self.expr(ctx, pos[1])
            return E(f"size({e.code}, {d.code})", INT)
        return E(f"shape({e.code})", INT.r(1))

    def f_ndims(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(str(e.ty.rank), INT) if e.ty.known else E(f"rank({e.code})", INT)

    def f_isempty(self, ctx, pos, kw):
        r = self.f_isempty_stateful(ctx, pos)
        if r is not None:
            return r
        e = self.expr(ctx, pos[0])
        return E(f"size({e.code}) == 0", LOG, P_CMP)

    def reduction(self, ctx, fname, pos, kw, abs2=False):
        if len(pos) == 2:
            f = qname(pos[0])
            e = self.expr(ctx, pos[1])
            if f == "abs":
                inner = f"abs({e.code})"
            elif f == "abs2":
                inner = f"{paren(e, P_POW + 0.5)}**2"
            elif f in ELEMENTAL_MATH:
                inner = f"{ELEMENTAL_MATH[f]}({e.code})"
            elif f in self.procs:
                for m in self.procs[f]:
                    m.elemental = True
                inner = f"{self.procs[f][0].fname}({e.code})"
            else:
                ctx.todo(f"reduction with function {jstr(pos[0])}")
                inner = e.code
            e = E(inner, e.ty)
        else:
            e = self.expr(ctx, pos[0])
        dims = dict(kw).get("dims")
        if dims is not None:
            r = self.dims_reduce(ctx, fname, e, dims)
            if r is not None:
                return r
            d = self.expr(ctx, dims)
            ctx.todo("reduction with dims keeps a singleton dimension in Julia")
            return E(f"{fname}({e.code}, dim={d.code})", e.ty.r(max(e.ty.rank - 1, 1)))
        return E(f"{fname}({e.code})", e.ty.elem())

    def f_sum(self, ctx, pos, kw):
        return self.reduction(ctx, "sum", pos, kw)

    def f_prod(self, ctx, pos, kw):
        return self.reduction(ctx, "product", pos, kw)

    def f_maximum(self, ctx, pos, kw):
        return self.reduction(ctx, "maxval", pos, kw)

    def f_minimum(self, ctx, pos, kw):
        return self.reduction(ctx, "minval", pos, kw)

    def f_any(self, ctx, pos, kw):
        return self.reduction(ctx, "any", pos, kw)

    def f_all(self, ctx, pos, kw):
        return self.reduction(ctx, "all", pos, kw)

    def f_count(self, ctx, pos, kw):
        r = self.reduction(ctx, "count", pos, kw)
        return E(r.code, INT)

    def f_argmax(self, ctx, pos, kw):
        return E(f"maxloc({self.expr(ctx, pos[0]).code}, 1)", INT)

    def f_argmin(self, ctx, pos, kw):
        return E(f"minloc({self.expr(ctx, pos[0]).code}, 1)", INT)

    def f_max(self, ctx, pos, kw):
        es = [self.expr(ctx, a) for a in pos]
        return self.minmax(ctx, "max", es)

    def f_min(self, ctx, pos, kw):
        es = [self.expr(ctx, a) for a in pos]
        return self.minmax(ctx, "min", es)

    def minmax(self, ctx, f, es):
        if len(es) == 1:
            return E(f"{f}val({es[0].code})", es[0].ty.elem())
        t = es[0].ty
        for e in es[1:]:
            t = promote(t, e.ty)
        return E(f"{f}({', '.join(convert_to(e, t.r(e.ty.rank)).code for e in es)})", t)

    def f_dot(self, ctx, pos, kw):
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        if len(pos) == 3:
            c = self.expr(ctx, pos[2])
            return E(f"dot_product({a.code}, matmul({b.code}, {c.code}))", REAL)
        return E(f"dot_product({a.code}, {b.code})", promote(a.ty, b.ty).r(0))

    def f_norm(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if len(pos) == 1:
            if e.ty.rank == 2:
                return E(f"sqrt(sum({paren(e, P_POW + 0.5)}**2))", REAL)
            if e.ty.rank == 0:
                return E(f"abs({e.code})", REAL)
            return E(f"norm2({e.code})", REAL)
        p = pos[1]
        if is_sym(p, "Inf") or (is_float(p) and p.get("f") == "Inf"):
            return E(f"maxval(abs({e.code}))", REAL)
        if is_int(p) and p["i"] == "1":
            return E(f"sum(abs({e.code}))", REAL)
        if is_int(p) and p["i"] == "2":
            return E(f"norm2({e.code})", REAL)
        pe = self.expr(ctx, p)
        return E(f"sum(abs({e.code})**{paren(pe, P_POW)})**(1.0_dp/{paren(pe, P_MUL + 0.5)})", REAL)

    def f_abs2(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.base == "complex":
            return E(f"abs({e.code})**2", REAL.r(e.ty.rank), P_POW)
        return E(f"{paren(e, P_POW + 0.5)}**2", e.ty, P_POW)

    def f_complex(self, ctx, pos, kw):
        es = [as_real(self.expr(ctx, a)) for a in pos]
        if len(es) == 2:
            return E(f"cmplx({es[0].code}, {es[1].code}, kind=dp)", CPLX.r(max(e.ty.rank for e in es)))
        if len(es) == 1:
            return E(f"cmplx({es[0].code}, 0.0_dp, kind=dp)", CPLX.r(es[0].ty.rank))
        return None

    def f_angle(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"atan2(aimag({e.code}), real({e.code}, dp))", REAL.r(e.ty.rank))

    def f_cis(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"cmplx(cos({e.code}), sin({e.code}), kind=dp)", CPLX.r(e.ty.rank))

    def f_sign(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.base == "integer":
            self.helpers.add("j2f_isign")
            return E(f"j2f_isign({e.code})", e.ty)
        self.helpers.add("j2f_sign")
        return E(f"j2f_sign({e.code})", e.ty)

    def f_copysign(self, ctx, pos, kw):
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return E(f"sign({a.code}, {b.code})", a.ty)

    def f_floor(self, ctx, pos, kw):
        return self.rounding(ctx, "floor", pos)

    def f_ceil(self, ctx, pos, kw):
        return self.rounding(ctx, "ceiling", pos)

    def f_round(self, ctx, pos, kw):
        if kw:
            ctx.todo("round with digits/sigdigits")
        return self.rounding(ctx, "nint", pos)

    def f_trunc(self, ctx, pos, kw):
        return self.rounding(ctx, "int", pos)

    def rounding(self, ctx, f, pos):
        where = ctx.proc.where if ctx.proc else {}
        if len(pos) == 2 and self.is_type_node(pos[0], where):
            t = self.type_of_typenode(pos[0], where)
            e = self.expr(ctx, pos[1])
            if t is not None and t.base == "integer":
                if f == "nint" and e.ty.base == "real":
                    # Julia rounds half to even
                    self.helpers.add("j2f_round")
                    return E(f"int(j2f_round({e.code}){ik_arg()})", INT.r(e.ty.rank))
                return E(f"{f}({e.code}{ik_arg()})", INT.r(e.ty.rank))
            pos = pos[1:]
        e = self.expr(ctx, pos[0])
        if e.ty.base == "integer":
            return e
        real_f = {"floor": "floor", "ceiling": "ceiling", "nint": "anint", "int": "aint"}[f]
        if f == "nint":
            # Julia rounds half to even
            return self.helper_call("j2f_round", f"j2f_round({as_real(e).code})", REAL.r(e.ty.rank))
        if real_f in ("anint", "aint"):
            return E(f"{real_f}({e.code})", e.ty)
        return E(f"real({real_f}({e.code}), dp)", e.ty)

    def f_div(self, ctx, pos, kw):
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        if a.ty.base == "real" or b.ty.base == "real":
            return E(f"aint({a.code} / {b.code})", REAL)
        return E(f"{paren(a, P_MUL)} / {paren(b, P_MUL + 0.5)}", INT, P_MUL)

    def f_fld(self, ctx, pos, kw):
        self.helpers.add("j2f_fld")
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return E(f"j2f_fld({a.code}, {b.code})", INT)

    def f_cld(self, ctx, pos, kw):
        self.helpers.add("j2f_cld")
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return E(f"j2f_cld({a.code}, {b.code})", INT)

    def f_rem(self, ctx, pos, kw):
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return E(f"mod({a.code}, {b.code})", promote(a.ty, b.ty))

    def f_mod(self, ctx, pos, kw):
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return E(f"modulo({a.code}, {b.code})", promote(a.ty, b.ty))

    def f_ifelse(self, ctx, pos, kw):
        c, x, y = (self.expr(ctx, a) for a in pos)
        t = unify(x.ty, y.ty)
        return E(f"merge({convert_to(x, t).code}, {convert_to(y, t).code}, {c.code})", t)

    def f_zero(self, ctx, pos, kw):
        return self.typed_const(ctx, pos, "0")

    def f_oneunit(self, ctx, pos, kw):
        return self.typed_const(ctx, pos, "1")

    def f_isinteger(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.base == "integer":
            return E(".true.", LOG)
        return E(f"({paren(e, P_CMP)} == aint({e.code}))", LOG.r(e.ty.rank))

    def f_time_ns(self, ctx, pos, kw):
        self.helpers.add("j2f_time_ns")
        return E("j2f_time_ns()", INT)

    def f_evalpoly(self, ctx, pos, kw):
        # evalpoly(x, p) with p a vector (a tuple of coefficients is rewritten
        # to Horner's rule when the AST is loaded)
        x, c = as_real(self.expr(ctx, pos[0])), self.expr(ctx, pos[1])
        if c.ty.rank != 1 or x.ty.rank != 0:
            return None
        return self.helper_call("j2f_evalpoly", f"j2f_evalpoly({x.code}, {as_real(c).code})", REAL)

    def f_one(self, ctx, pos, kw):
        return self.typed_const(ctx, pos, "1")

    def typed_const(self, ctx, pos, v):
        where = ctx.proc.where if ctx.proc else {}
        if pos and call_name(pos[0]) == "eltype" and len(A(pos[0])) == 2:
            # zero(eltype(x))
            t = self.expr(ctx, A(pos[0])[1]).ty.elem()
            if not t.known:
                t = REAL
        elif pos and self.is_type_node(pos[0], where):
            t = self.type_of_typenode(pos[0], where) or REAL
        else:
            e = self.expr(ctx, pos[0]) if pos else E("0", REAL)
            t = e.ty.elem() if e.ty.known else REAL
            if e.ty.rank > 0:
                return E(f"0 * {e.code}" if v == "0" else f"0 * {e.code} + 1", e.ty)
        if t.base == "real":
            return E(f"{v}.0_dp", REAL)
        if t.base == "logical":
            return E(".false." if v == "0" else ".true.", LOG)
        return E(v, t)

    def f_eps(self, ctx, pos, kw):
        where = ctx.proc.where if ctx.proc else {}
        if not pos or self.is_type_node(pos[0], where):
            return E("epsilon(1.0_dp)", REAL)
        return E(f"spacing({self.expr(ctx, pos[0]).code})", REAL)

    def f_floatmax(self, ctx, pos, kw):
        return E("huge(1.0_dp)", REAL)

    def f_floatmin(self, ctx, pos, kw):
        return E("tiny(1.0_dp)", REAL)

    def f_typemax(self, ctx, pos, kw):
        where = ctx.proc.where if ctx.proc else {}
        t = self.type_of_typenode(pos[0], where) if pos else INT
        if t is not None and t.base == "real":
            self.uses_ieee = True
            return E("ieee_value(0.0_dp, ieee_positive_inf)", REAL)
        return E("huge(0_ik)" if INT64 else "huge(0)", INT)

    def f_typemin(self, ctx, pos, kw):
        where = ctx.proc.where if ctx.proc else {}
        t = self.type_of_typenode(pos[0], where) if pos else INT
        if t is not None and t.base == "real":
            self.uses_ieee = True
            return E("ieee_value(0.0_dp, ieee_negative_inf)", REAL)
        return E("(-huge(0_ik) - 1)" if INT64 else "(-huge(0) - 1)", INT)

    def f_sqrt(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"sqrt({e.code})", e.ty)

    def f_cbrt(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"sign(abs({e.code})**(1.0_dp/3.0_dp), {e.code})", e.ty)

    def f_log(self, ctx, pos, kw):
        if len(pos) == 2:
            b, x = as_real(self.expr(ctx, pos[0])), as_real(self.expr(ctx, pos[1]))
            return E(f"log({x.code}) / log({b.code})", x.ty, P_MUL)
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"log({e.code})", e.ty)

    def f_log2(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"log({e.code}) / log(2.0_dp)", e.ty, P_MUL)

    def f_log1p(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return self.helper_call("j2f_log1p", f"j2f_log1p({e.code})", e.ty)

    def f_expm1(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return self.helper_call("j2f_expm1", f"j2f_expm1({e.code})", e.ty)

    def f_clamp(self, ctx, pos, kw):
        if len(pos) != 3:
            return None
        x, lo, hi = (self.expr(ctx, a) for a in pos)
        t = promote(promote(x.ty, lo.ty), hi.ty)
        x, lo, hi = (convert_to(e, t.elem()) if e.ty.rank == 0 else e for e in (x, lo, hi))
        return E(f"min(max({x.code}, {lo.code}), {hi.code})", t)

    def int_helper(self, ctx, name, pos, n):
        if len(pos) != n:
            return None
        es = [self.expr(ctx, a) for a in pos]
        return self.helper_call(f"j2f_{name}", f"j2f_{name}({', '.join(e.code for e in es)})", INT)

    def f_gcd(self, ctx, pos, kw):
        return self.int_helper(ctx, "gcd", pos, 2)

    def f_lcm(self, ctx, pos, kw):
        return self.int_helper(ctx, "lcm", pos, 2)

    def f_factorial(self, ctx, pos, kw):
        return self.int_helper(ctx, "factorial", pos, 1)

    def f_binomial(self, ctx, pos, kw):
        return self.int_helper(ctx, "binomial", pos, 2)

    def f_nextpow(self, ctx, pos, kw):
        return self.int_helper(ctx, "nextpow", pos, 2)

    def f_prevpow(self, ctx, pos, kw):
        return self.int_helper(ctx, "prevpow", pos, 2)

    def trig_scaled(self, ctx, f, pos, scale):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"{f}({scale} * {paren(e, P_MUL + 0.5)})", e.ty)

    def f_sinpi(self, ctx, pos, kw):
        return self.trig_scaled(ctx, "sin", pos, "pi")

    def f_cospi(self, ctx, pos, kw):
        self.uses_pi = True
        return self.trig_scaled(ctx, "cos", pos, "pi")

    def f_sind(self, ctx, pos, kw):
        self.uses_pi = True
        return self.trig_scaled(ctx, "sin", pos, "(pi / 180.0_dp)")

    def f_cosd(self, ctx, pos, kw):
        self.uses_pi = True
        return self.trig_scaled(ctx, "cos", pos, "(pi / 180.0_dp)")

    def f_tand(self, ctx, pos, kw):
        self.uses_pi = True
        return self.trig_scaled(ctx, "tan", pos, "(pi / 180.0_dp)")

    def f_deg2rad(self, ctx, pos, kw):
        self.uses_pi = True
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"{paren(e, P_MUL)} * (pi / 180.0_dp)", e.ty, P_MUL)

    def f_rad2deg(self, ctx, pos, kw):
        self.uses_pi = True
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"{paren(e, P_MUL)} * (180.0_dp / pi)", e.ty, P_MUL)

    def f_nextfloat(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"nearest({e.code}, 1.0_dp)", e.ty)

    def f_prevfloat(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"nearest({e.code}, -1.0_dp)", e.ty)

    def f_flipsign(self, ctx, pos, kw):
        x, y = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        if x.ty.base == "integer":
            return E(f"merge(-{paren(x, P_UNARY)}, {x.code}, {y.code} < 0)", x.ty)
        return E(f"merge(-{paren(x, P_UNARY)}, {x.code}, {as_real(y).code} < 0.0_dp)", x.ty)

    def f_mod1(self, ctx, pos, kw):
        x, y = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return E(f"modulo({x.code} - 1, {y.code}) + 1", x.ty, P_ADD)

    # ---- Statistics
    def stat_vec(self, ctx, n):
        e = as_real(self.expr(ctx, n))
        return e

    def dims_reduce(self, ctx, red, e, dims):
        """sum/prod/maximum/minimum/mean(a; dims=k) of a matrix: the result
        keeps the reduced dimension (of size 1), as in Julia."""
        d = self.expr(ctx, dims)
        if e.ty.rank != 2 or d.code not in ("1", "2"):
            return None
        if not is_simple_designator(e.code):
            tv = ctx.tmp(e.ty, "arr")
            ctx.emit(f"{tv.fname} = {e.code}")
            e = E(tv.fname, e.ty)
        if red == "mean":
            inner = f"sum({e.code}, dim={d.code}) / size({e.code}, {d.code})"
            t = REAL.r(2)
        else:
            inner = f"{red}({e.code}, dim={d.code})"
            t = e.ty
        shape = f"[1, size({e.code}, 2)]" if d.code == "1" else f"[size({e.code}, 1), 1]"
        return E(f"reshape({inner}, {shape})", t)

    def f_mean(self, ctx, pos, kw):
        kws = dict(kw)
        if len(pos) == 1 and "dims" in kws:
            return self.dims_reduce(ctx, "mean", as_real(self.expr(ctx, pos[0])), kws["dims"])
        if len(pos) == 1:
            e = self.stat_vec(ctx, pos[0])
            return E(f"sum({e.code}) / size({e.code})", REAL, P_MUL)
        if len(pos) == 2:
            # mean(f, xs)
            m = self.hof(ctx, "map", pos, [])
            if m is not None:
                return E(f"sum({m.code}) / size({m.code})", REAL, P_MUL)
        return None

    def f_median(self, ctx, pos, kw):
        if len(pos) != 1:
            return None
        e = self.stat_vec(ctx, pos[0])
        return self.helper_call("j2f_median", f"j2f_median({e.code})", REAL)

    def corrected(self, ctx, kw):
        c = dict(kw).get("corrected")
        return ".true." if c is None else self.expr(ctx, c).code

    def f_var(self, ctx, pos, kw):
        if len(pos) != 1:
            return None
        e = self.stat_vec(ctx, pos[0])
        return self.helper_call("j2f_var", f"j2f_var({e.code}, {self.corrected(ctx, kw)})", REAL)

    def f_std(self, ctx, pos, kw):
        if len(pos) != 1:
            return None
        e = self.stat_vec(ctx, pos[0])
        self.helpers.add("j2f_var")
        return E(f"sqrt(j2f_var({e.code}, {self.corrected(ctx, kw)}))", REAL)

    def f_cov(self, ctx, pos, kw):
        c = self.corrected(ctx, kw)
        if len(pos) == 2:
            x, y = self.stat_vec(ctx, pos[0]), self.stat_vec(ctx, pos[1])
            return self.helper_call("j2f_cov", f"j2f_cov({x.code}, {y.code}, {c})", REAL)
        if len(pos) == 1:
            x = self.stat_vec(ctx, pos[0])
            if x.ty.rank == 2:
                return self.helper_call("j2f_covm", f"j2f_covm({x.code}, {c})", REAL.r(2))
            return self.helper_call("j2f_var", f"j2f_var({x.code}, {c})", REAL)
        return None

    def f_cor(self, ctx, pos, kw):
        if len(pos) == 2:
            x, y = self.stat_vec(ctx, pos[0]), self.stat_vec(ctx, pos[1])
            return self.helper_call("j2f_cor", f"j2f_cor({x.code}, {y.code})", REAL)
        if len(pos) == 1:
            x = self.stat_vec(ctx, pos[0])
            if x.ty.rank == 2:
                return self.helper_call("j2f_corm", f"j2f_corm({x.code})", REAL.r(2))
        return None

    def f_quantile(self, ctx, pos, kw):
        if len(pos) != 2:
            return None
        x, q = self.stat_vec(ctx, pos[0]), as_real(self.expr(ctx, pos[1]))
        if q.ty.rank == 1:
            return self.helper_call("j2f_quantiles", f"j2f_quantiles({x.code}, {q.code})", REAL.r(1))
        return self.helper_call("j2f_quantile", f"j2f_quantile({x.code}, {q.code})", REAL)

    def f_exp2(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"2.0_dp**{paren(e, P_POW)}", e.ty, P_POW)

    def f_inv(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.dname == "diagonal":
            return E(f"1.0_dp / {paren(e, P_MUL + 0.5)}", DIAGONAL, P_MUL)
        if e.ty.rank == 2:
            self.helpers.add("j2f_inv")
            return E(f"j2f_inv({e.code})", REAL.r(2))
        return E(f"1.0_dp / {paren(e, P_MUL + 0.5)}", promote(REAL, e.ty), P_MUL)

    # ---- linear algebra and array functions with helpers
    def helper_call(self, name, code, ty):
        self.helpers.add(name)
        return E(code, ty)

    def f_det(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.dname == "j2f_lu":
            return self.helper_call("j2f_lu_det", f"j2f_lu_det({e.code})", REAL)
        return self.helper_call("j2f_det", f"j2f_det({e.code})", REAL)

    def f_tr(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return self.helper_call("j2f_diag", f"sum(j2f_diag({e.code}))", REAL)

    def f_diag(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.rank == 1:
            return self.helper_call("j2f_diagm", f"j2f_diagm({e.code})", REAL.r(2))
        return self.helper_call("j2f_diag", f"j2f_diag({e.code})", REAL.r(1))

    def f_Diagonal(self, ctx, pos, kw):
        """Diagonal(v): stored as the vector v (its diagonal); products,
        solves and inv work on the vector, Matrix/vec expand it."""
        e = self.expr(ctx, pos[0])
        if e.ty.rank == 2:
            return self.helper_call("j2f_diag", f"j2f_diag({e.code})", DIAGONAL)
        return E(as_real(e).code, DIAGONAL, as_real(e).prec)

    def f_diagm(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return self.helper_call("j2f_diagm", f"j2f_diagm({as_real(e).code})", REAL.r(2))

    def dense_of(self, e):
        """A Diagonal (stored as its diagonal) as a dense matrix."""
        if e.ty.dname == "diagonal":
            self.helpers.add("j2f_diagm")
            return E(f"j2f_diagm({e.code})", REAL.r(2))
        return e

    def f_invperm(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return self.helper_call("j2f_invperm", f"j2f_invperm({e.code})", INT.r(1))

    def f_isperm(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return self.helper_call("j2f_isperm", f"j2f_isperm({e.code})", LOG)

    def f_istriu(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.dname == "sparse_csc":
            return self.helper_call("j2f_sparse_istriu", f"j2f_sparse_istriu({e.code})", LOG)
        if e.ty.rank == 2:
            self.helpers.add("j2f_triu")
            return E(f"all({e.code} == j2f_triu({as_real(e).code}, 0))", LOG)
        return None

    def f_kron(self, ctx, pos, kw):
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])

        def as_mat(e):
            if e.ty.rank == 1:
                return f"reshape({e.code}, [size({e.code}), 1])"
            if e.ty.rank == 0:
                return f"reshape([{e.code}], [1, 1])"
            return e.code
        return self.helper_call("j2f_kron", f"j2f_kron({as_mat(a)}, {as_mat(b)})", REAL.r(2))

    def f_Matrix(self, ctx, pos, kw):
        if pos and self.is_identity(pos[0]):
            dims = [self.expr(ctx, d).code for d in pos[1:3]]
            if len(dims) == 2:
                return self.helper_call("j2f_eye", f"j2f_eye({dims[0]})", REAL.r(2))
        if len(pos) == 1:
            e = self.expr(ctx, pos[0])
            if e.ty.dname == "sparse_csc":
                return self.helper_call("j2f_sparse_dense", f"j2f_sparse_dense({e.code})", REAL.r(2))
            return self.dense_of(e)
        return None

    def is_identity(self, n):
        """I, 1.0I or 1I (LinearAlgebra.UniformScaling)."""
        if is_sym(n, "I"):
            return True
        return call_name(n) == "*" and len(A(n)) == 3 and is_sym(A(n)[2], "I") and \
            (is_int(A(n)[1]) or is_float(A(n)[1]))

    def factorize(self, ctx, kind, pos):
        e = as_real(self.expr(ctx, pos[0]))
        if e.ty.rank != 2:
            return None
        self.fact_types = getattr(self, "fact_types", set()) | {f"j2f_{kind}"}
        return self.helper_call(f"j2f_{kind}_new", f"j2f_{kind}_new({e.code})", Ty("derived", 0, f"j2f_{kind}"))

    def f_cholesky(self, ctx, pos, kw):
        return self.factorize(ctx, "chol", pos)

    def f_lu(self, ctx, pos, kw):
        return self.factorize(ctx, "lu", pos)

    def f_qr(self, ctx, pos, kw):
        return self.factorize(ctx, "qr", pos)

    def f_eigen(self, ctx, pos, kw):
        return self.factorize(ctx, "eig", pos)

    def f_svd(self, ctx, pos, kw):
        return self.factorize(ctx, "svd", pos)

    def f_eigvals(self, ctx, pos, kw):
        r = self.factorize(ctx, "eig", pos)
        return E(f"{r.code.replace('j2f_eig_new', 'j2f_eigvals')}", REAL.r(1)) if r else None

    def f_svdvals(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return self.helper_call("j2f_svdvals", f"j2f_svdvals({e.code})", REAL.r(1))

    def f_rank(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return self.helper_call("j2f_rank", f"j2f_rank({e.code})", INT)

    def f_cross(self, ctx, pos, kw):
        a, b = as_real(self.expr(ctx, pos[0])), as_real(self.expr(ctx, pos[1]))
        return self.helper_call("j2f_cross", f"j2f_cross({a.code}, {b.code})", REAL.r(1))

    def f_UpperTriangular(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return self.helper_call("j2f_triu", f"j2f_triu({e.code}, 0)", REAL.r(2))

    def f_LowerTriangular(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return self.helper_call("j2f_tril", f"j2f_tril({e.code}, 0)", REAL.r(2))

    def f_sortperm(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        rev = dict(kw).get("rev")
        r = f", rev={self.expr(ctx, rev).code}" if rev is not None else ""
        h = "j2f_sortperm_i" if e.ty.base == "integer" else "j2f_sortperm_r"
        return self.helper_call(h, f"{h}({e.code}{r})", INT.r(1))

    def f_sort(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        rev = dict(kw).get("rev")
        r = f", rev={self.expr(ctx, rev).code}" if rev is not None else ""
        h = "j2f_sort_i" if e.ty.base == "integer" else "j2f_sort_r"
        return self.helper_call(h, f"{h}({e.code}{r})", e.ty)

    def f_findall(self, ctx, pos, kw):
        if len(pos) != 1:
            return None
        m = self.expr(ctx, pos[0])
        if m.ty.base != "logical":
            return None
        self.helpers.add("j2f_range")
        return E(f"pack(j2f_range(1, size({m.code})), {m.code})", INT.r(1))

    def f_findfirst(self, ctx, pos, kw):
        if len(pos) != 1:
            return None
        m = self.expr(ctx, pos[0])
        return E(f"findloc({m.code}, .true., 1)", INT)

    def f_findlast(self, ctx, pos, kw):
        if len(pos) != 1:
            return None
        m = self.expr(ctx, pos[0])
        return E(f"findloc({m.code}, .true., 1, back=.true.)", INT)

    def f_hcat(self, ctx, pos, kw):
        es = [self.expr(ctx, a) for a in pos]
        if all(e.ty.rank == 1 for e in es) and es:
            t = UNK
            for e in es:
                t = unify(t, e.ty.elem())
            return E(f"reshape([{', '.join(convert_to(e, t).code for e in es)}], "
                     f"[size({es[0].code}), {len(es)}])", t.r(2))
        if not es:
            return None
        return self.concat(ctx, es, horizontal=True)

    def f_sparse(self, ctx, pos, kw):
        if len(pos) == 5:
            ii, jj, vv, m, n = (self.expr(ctx, a) for a in pos)
            self.uses_sparse = True
            return self.helper_call("j2f_sparse", f"j2f_sparse({ii.code}, {jj.code}, "
                                    f"{as_real(vv).code}, {m.code}, {n.code})",
                                    Ty("derived", 0, "sparse_csc"))
        if len(pos) == 3:
            ii, jj, vv = (self.expr(ctx, a) for a in pos)
            self.uses_sparse = True
            return self.helper_call("j2f_sparse", f"j2f_sparse({ii.code}, {jj.code}, "
                                    f"{as_real(vv).code}, maxval({ii.code}), maxval({jj.code}))",
                                    Ty("derived", 0, "sparse_csc"))
        if len(pos) == 1:
            e = self.expr(ctx, pos[0])
            if e.ty.dname == "sparse_csc":
                return e
            if e.ty.rank == 2:
                self.uses_sparse = True
                return self.helper_call("j2f_dense_to_sparse", f"j2f_dense_to_sparse({as_real(e).code})",
                                        Ty("derived", 0, "sparse_csc"))
        return None

    def f_TimerOutput(self, ctx, pos, kw):
        self.uses_timer = True
        return self.helper_call("j2f_timer_new", "j2f_timer_new()", TIMER)

    def f_tottime(self, ctx, pos, kw):
        # TimerOutputs.tottime: nanoseconds (here since the timer was made or reset)
        t = self.expr(ctx, pos[0])
        return self.helper_call("j2f_timer_ns", f"j2f_timer_ns({t.code})", REAL)

    def f_spzeros(self, ctx, pos, kw):
        where = ctx.proc.where if ctx.proc else {}
        dims = [self.expr(ctx, a) for a in pos if not self.is_type_node(a, where)]
        if len(dims) == 2:
            self.uses_sparse = True
            return self.helper_call("j2f_spzeros", f"j2f_spzeros({dims[0].code}, {dims[1].code})",
                                    Ty("derived", 0, "sparse_csc"))
        return None

    def band(self, ctx, pos, upper):
        e = self.expr(ctx, pos[0])
        k = self.expr(ctx, pos[1]).code if len(pos) > 1 else "0"
        if e.ty.dname == "sparse_csc":
            return self.helper_call("j2f_sparse_band",
                                    f"j2f_sparse_band({e.code}, {'.true.' if upper else '.false.'}, {k})",
                                    e.ty)
        if e.ty.rank == 2:
            h = "j2f_triu" if upper else "j2f_tril"
            return self.helper_call(h, f"{h}({as_real(e).code}, {k})", REAL.r(2))
        ctx.todo(f"{'triu' if upper else 'tril'} of a value of rank {e.ty.rank}")
        return None

    def f_triu(self, ctx, pos, kw):
        return self.band(ctx, pos, True)

    def f_tril(self, ctx, pos, kw):
        return self.band(ctx, pos, False)

    def f_fma(self, ctx, pos, kw):
        a, b, c = (self.expr(ctx, x) for x in pos)
        return E(f"{paren(a, P_MUL)} * {paren(b, P_MUL + 0.5)} + {paren(c, P_ADD + 0.5)}",
                 promote(promote(a.ty, b.ty), c.ty), P_ADD)

    f_muladd = f_fma

    def f_isnan(self, ctx, pos, kw):
        self.uses_ieee = True
        e = self.expr(ctx, pos[0])
        return E(f"ieee_is_nan({e.code})", LOG.r(e.ty.rank))

    def f_isfinite(self, ctx, pos, kw):
        self.uses_ieee = True
        e = self.expr(ctx, pos[0])
        return E(f"ieee_is_finite({e.code})", LOG.r(e.ty.rank))

    def f_isinf(self, ctx, pos, kw):
        self.uses_ieee = True
        e = self.expr(ctx, pos[0])
        return E(f"(.not. ieee_is_finite({e.code}) .and. .not. ieee_is_nan({e.code}))", LOG.r(e.ty.rank))

    def f_iszero(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        z = "0" if e.ty.base == "integer" else "0.0_dp"
        if e.ty.rank:
            return E(f"all({e.code} == {z})", LOG)
        return E(f"{paren(e, P_CMP + 0.5)} == {z}", LOG, P_CMP)

    def f_isone(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        z = "1" if e.ty.base == "integer" else "1.0_dp"
        return E(f"{paren(e, P_CMP + 0.5)} == {z}", LOG, P_CMP)

    def f_iseven(self, ctx, pos, kw):
        return E(f"mod({self.expr(ctx, pos[0]).code}, 2) == 0", LOG, P_CMP)

    def f_isodd(self, ctx, pos, kw):
        return E(f"mod({self.expr(ctx, pos[0]).code}, 2) /= 0", LOG, P_CMP)

    def f_float(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.dname == "j2f_rational":
            if not is_simple_designator(e.code) and not getattr(ctx, "no_hoist", 0):
                tv = ctx.tmp(e.ty, "rat")
                ctx.emit(f"{tv.fname} = {e.code}")
                e = E(tv.fname, e.ty)
            return E(f"real({e.code}%num, dp) / {e.code}%den", REAL, P_MUL)
        return convert_to(e, REAL.r(e.ty.rank), explicit=True)

    def f_convert(self, ctx, pos, kw):
        where = ctx.proc.where if ctx.proc else {}
        t = self.type_of_typenode(pos[0], where) or REAL
        e = self.expr(ctx, pos[1])
        return convert_to(e, t.r(max(t.rank, e.ty.rank)), explicit=True)

    def f_oftype(self, ctx, pos, kw):
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return convert_to(b, a.ty, explicit=True)

    def f_Ref(self, ctx, pos, kw):
        return self.expr(ctx, pos[0]) if pos else None

    def f_typeof(self, ctx, pos, kw):
        """typeof(x): Fortran has no type values; give the name of the static
        type as a string (enough for error messages, Clarabel's main use)."""
        e = self.expr(ctx, pos[0])
        t = e.ty
        if t.base == "derived":
            name = t.dname[:-2] if t.dname.endswith("_t") else t.dname
            # (for a polymorphic value this is its declared type, which is
            # enough for the error messages Clarabel uses typeof in)
        else:
            name = {"real": "Float64", "integer": "Int64", "logical": "Bool",
                    "character": "String", "complex": "ComplexF64"}.get(t.base, "Any")
            if t.rank:
                name = f"Array{{{name}, {t.rank}}}"
        return E(fstring(name), STR)

    def f_collect(self, ctx, pos, kw):
        if len(pos) != 1:
            return None
        if call_name(pos[0]) == ":":
            return self.expr(ctx, pos[0])        # a range: j2f_range(...)
        e = self.expr(ctx, pos[0])
        if e.ty.rank >= 1:
            return e                             # already an array: a copy
        m = self.iterate_method(e.ty)
        if m is not None and not getattr(ctx, "no_hoist", 0):
            # a package type with Base.iterate: loop, collecting the values
            vt = m.out_tys[0] if m.out_tys and m.out_tys[0] is not None else UNK
            res = ctx.tmp(vt.r(1), "collected")
            if vt.base == "derived":
                ctx.emit(f"allocate({res.fname}(0))")
            else:
                ctx.emit(f"{res.fname} = [{vt.decl()} ::]" if vt.known else f"allocate({res.fname}(0))")
            self.iterate_loop(ctx, e, m, lambda v: ctx.emit(f"{res.fname} = [{res.fname}, {v.code}]"))
            return E(res.fname, vt.r(1))
        return None

    def f_sort_b(self, ctx, pos, kw):
        ctx.todo("sort! in an expression: the argument itself is not sorted here")
        return self.f_sort(ctx, pos, kw)

    def f_Symmetric(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        upper = not (len(pos) > 1 and isinstance(pos[1], dict) and "q" in pos[1]
                     and jstr(pos[1]["q"]) == "L")
        if e.ty.rank == 2:
            return self.helper_call("j2f_symmetric",
                                    f"j2f_symmetric({as_real(e).code}, {'.true.' if upper else '.false.'})",
                                    REAL.r(2))
        if e.ty.dname == "sparse_csc":
            # Symmetric(S, uplo): S and which of its triangles to use
            if len(pos) > 1:
                u = pos[1]
                if isinstance(u, dict) and "q" in u:
                    uc = f'"{jstr(u["q"])}"'
                else:
                    uc = self.expr(ctx, u).code
            else:
                uc = '"U"'
            return E(f"j2f_sym_csc({e.code}, {uc})", Ty("derived", 0, "j2f_sym_csc"))
        return e

    f_Hermitian = f_Symmetric

    def f_SVector(self, ctx, pos, kw):
        es = [self.expr(ctx, a) for a in pos]
        if len(es) == 1 and es[0].ty.rank >= 1:
            return es[0]                         # SVector(x) of a vector: a copy
        t = UNK
        for e in es:
            t = unify(t, e.ty)
        return E(wrap_list([convert_to(e, t).code for e in es]), t.r(1))

    f_MVector = f_SVector

    def f_SArray(self, ctx, pos, kw):
        return self.expr(ctx, pos[0]) if len(pos) == 1 else None   # a static copy of an array

    def searchsorted(self, ctx, pos, which):
        v, x = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        sfx = "i" if v.ty.base == "integer" else "r"
        h = f"j2f_searchsorted{which}_{sfx}"
        x = x if sfx == "i" else as_real(x)
        return self.helper_call(h, f"{h}({v.code}, {x.code})", INT)

    def f_searchsortedfirst(self, ctx, pos, kw):
        return self.searchsorted(ctx, pos, "first")

    def f_searchsortedlast(self, ctx, pos, kw):
        return self.searchsorted(ctx, pos, "last")

    def f_checksquare(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.dname == "sparse_csc":
            return E(f"{e.code}%n", INT)
        return E(f"size({e.code}, 1)", INT)

    def pad(self, ctx, pos, left):
        s = self.to_str(ctx, self.expr(ctx, pos[0]))
        n = self.expr(ctx, pos[1])
        fill = f"repeat(\" \", max(0, {n.code} - len({s.code})))"
        return E(f"{fill} // {s.code}" if left else f"{s.code} // {fill}", STR, P_CAT)

    def f_rpad(self, ctx, pos, kw):
        return self.pad(ctx, pos, left=False)

    def f_lpad(self, ctx, pos, kw):
        return self.pad(ctx, pos, left=True)

    def f_String(self, ctx, pos, kw):
        return self.to_str(ctx, self.expr(ctx, pos[0])) if pos else None

    f_Symbol = f_String

    def f_peek(self, ctx, pos, kw):
        if pos and is_sym(pos[0]) and ctx.find_stateful(pos[0]["s"]) is not None:
            arr_node, cv = ctx.find_stateful(pos[0]["s"])
            return self.index(ctx, {"h": "ref", "a": [arr_node, {"h": "call", "a": [
                {"s": "+"}, {"s": cv.jname}, {"i": "1"}]}]})
        return None

    def f_isempty_stateful(self, ctx, pos):
        if pos and is_sym(pos[0]) and ctx.find_stateful(pos[0]["s"]) is not None:
            arr_node, cv = ctx.find_stateful(pos[0]["s"])
            arr = self.iterable(ctx, arr_node)
            return E(f"{cv.fname} >= size({arr.code})", LOG, P_CMP)
        return None

    def f_sizehint_b(self, ctx, pos, kw):
        return self.expr(ctx, pos[0])   # only a performance hint in Julia

    def f_view(self, ctx, pos, kw):
        return self.index(ctx, {"h": "ref", "a": list(pos)})

    def f_copy(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.base == "derived" and e.ty.rank > 0 and not getattr(ctx, "no_hoist", 0):
            # (gfortran copies (x) of an array of a derived type with
            # allocatable components shallowly): a temporary copy
            tv = ctx.tmp(e.ty, "copy")
            ctx.emit(f"{tv.fname} = {e.code}")
            return E(tv.fname, e.ty)
        if e.ty.rank > 0 and is_simple_designator(e.code):
            # a new array: in parentheses it is a value, not the variable x, so
            # it is never passed as an argument that the callee changes
            return E(f"({e.code})", e.ty)
        return e

    f_deepcopy = f_copy

    def f_vec(self, ctx, pos, kw):
        e = self.dense_of(self.expr(ctx, pos[0]))
        if e.ty.rank <= 1:
            return e
        return E(f"reshape({e.code}, [size({e.code})])", e.ty.r(1))

    def f_reshape(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        dims = pos[1:]
        if len(dims) == 1 and is_expr(dims[0], "tuple"):
            dims = A(dims[0])
        ds = [self.expr(ctx, d).code for d in dims]
        return E(f"reshape({e.code}, [{', '.join(ds)}])", e.ty.r(len(ds)))

    def f_transpose(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"transpose({e.code})", e.ty)

    f_adjoint = f_transpose
    f_permutedims = f_transpose

    def f_reverse(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if call_name(pos[0]) == ":":
            r = self.range_bounds(ctx, pos[0])
            self.helpers.add("j2f_range")
            return E(f"j2f_range({r[1]}, {r[0]}, -1)", INT.r(1))
        return E(f"{e.code}(size({e.code}):1:-1)", e.ty)

    def f_first(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if is_unit_range(e.ty) and e.ty.rank == 0:
            return E(f"{e.code}%first", INT)
        return E(f"{e.code}(1)", e.ty.elem())

    def f_last(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if is_unit_range(e.ty) and e.ty.rank == 0:
            return E(f"{e.code}%last", INT)
        return E(f"{e.code}(size({e.code}))", e.ty.elem())

    def f_cumsum(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        h = "j2f_cumsum_i" if e.ty.base == "integer" else "j2f_cumsum"
        self.helpers.add(h)
        return E(f"{h}({e.code})", e.ty)

    def f_cumprod(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        h = "j2f_cumprod_i" if e.ty.base == "integer" else "j2f_cumprod"
        self.helpers.add(h)
        return E(f"{h}({e.code})", e.ty)

    def f_diff(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.rank == 1 and not kw:
            if not is_simple_designator(e.code):
                tv = ctx.tmp(e.ty, "arr")
                ctx.emit(f"{tv.fname} = {e.code}")
                e = E(tv.fname, e.ty)
            return E(f"{e.code}(2:) - {e.code}(:size({e.code}) - 1)", e.ty, P_ADD)
        return None

    def reduce_loop(self, ctx, op, arr, init, reverse=False):
        """reduce/foldl/foldr(op, arr[; init]): a loop with an accumulator."""
        if is_sym(op) and op["s"] in OPS:
            ps, body = ["#a", "#b"], {"h": "call", "a": [op, {"s": "#a"}, {"s": "#b"}]}
        else:
            lam = self.as_lambda(ctx, op)
            if lam is None or len(lam[0]) != 2:
                return None
            ps, body = lam
        a = self.expr(ctx, arr)
        if a.ty.rank != 1 or getattr(ctx, "no_hoist", 0):
            return None
        if not is_simple_designator(a.code):
            tv = ctx.tmp(a.ty, "arr")
            ctx.emit(f"{tv.fname} = {a.code}")
            a = E(tv.fname, a.ty)
        et = a.ty.elem()
        acc = ctx.tmp(et, "acc")
        iv = ctx.tmp(INT, "i")
        if init is not None:
            ctx.emit(f"{acc.fname} = {convert_to(self.expr(ctx, init), et).code}")
            rng = f"size({a.code}), 1, -1" if reverse else f"1, size({a.code})"
        else:
            ctx.emit(f"{acc.fname} = {a.code}({'size(' + a.code + ')' if reverse else '1'})")
            rng = f"size({a.code}) - 1, 1, -1" if reverse else f"2, size({a.code})"
        elem = {"h": "ref", "a": [arr if is_sym(arr) else {"s": "#arr"}, {"s": iv.jname}]}
        if not is_sym(arr):
            ctx.vars["#arr"] = Var("#arr", a.code, a.ty, "local")
        # foldl: op(acc, x); foldr: op(x, acc)
        args = [elem, {"s": acc.jname}] if reverse else [{"s": acc.jname}, elem]
        val = self.expr(ctx, substitute(body, dict(zip(ps, args))))
        ctx.emit(f"do {iv.fname} = {rng}")
        ctx.emit(f"   {acc.fname} = {convert_to(val, et).code}")
        ctx.emit("end do")
        return E(acc.fname, et)

    def f_reduce(self, ctx, pos, kw):
        if len(pos) == 2:
            init = dict(kw).get("init")
            if is_sym(pos[0]) and init is None and pos[0]["s"] in ("+", "*", "max", "min"):
                red = {"+": "sum", "*": "product", "max": "maxval", "min": "minval"}[pos[0]["s"]]
                a = self.expr(ctx, pos[1])
                return E(f"{red}({a.code})", a.ty.elem())
            return self.reduce_loop(ctx, pos[0], pos[1], init)
        return None

    def f_foldl(self, ctx, pos, kw):
        if len(pos) == 2:
            return self.reduce_loop(ctx, pos[0], pos[1], dict(kw).get("init"))
        return None

    def f_foldr(self, ctx, pos, kw):
        if len(pos) == 2:
            return self.reduce_loop(ctx, pos[0], pos[1], dict(kw).get("init"), reverse=True)
        return None

    def f_vcat(self, ctx, pos, kw):
        es = [self.expr(ctx, a) for a in pos]
        if any(e.ty.rank == 2 for e in es):
            return self.concat(ctx, es, horizontal=False)
        t = UNK
        for e in es:
            t = unify(t, e.ty.elem())
        return E("[" + ", ".join(convert_to(e, t).code for e in es) + "]", t.r(1))

    def f_zeros(self, ctx, pos, kw):
        return self.fill_like(ctx, pos, "0", REAL)

    def f_ones(self, ctx, pos, kw):
        return self.fill_like(ctx, pos, "1", REAL)

    def f_falses(self, ctx, pos, kw):
        return self.filled(ctx, LOG, pos, ".false.")

    def f_trues(self, ctx, pos, kw):
        return self.filled(ctx, LOG, pos, ".true.")

    def fill_like(self, ctx, pos, v, elem):
        where = ctx.proc.where if ctx.proc else {}
        if pos and self.is_type_node(pos[0], where):
            elem = self.type_of_typenode(pos[0], where) or REAL
            pos = pos[1:]
        return self.filled(ctx, elem, pos, v)

    def f_fill(self, ctx, pos, kw):
        v = self.expr(ctx, pos[0])
        if len(pos) == 1:
            return v      # fill(x): a zero-dimensional array, held as a scalar
        return self.filled(ctx, v.ty, pos[1:], v.code)

    def f_dropdims(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        dims = dict(kw).get("dims")
        if dims is None or e.ty.rank == 0:
            return None
        ds = [int(d["i"]) for d in (A(dims) if is_expr(dims, "tuple") else [dims]) if is_int(d)]
        keep = [d for d in range(1, e.ty.rank + 1) if d not in ds]
        if not is_simple_designator(e.code):
            tv = ctx.tmp(e.ty, "arr")
            ctx.emit(f"{tv.fname} = {e.code}")
            e = E(tv.fname, e.ty)
        return E(f"reshape({e.code}, [{', '.join(f'size({e.code}, {d})' for d in keep)}])", e.ty.r(len(keep)))

    def f_similar(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if len(pos) == 1:
            return E(f"0 * {e.code}", e.ty, P_MUL)
        return self.filled(ctx, e.ty.elem(), pos[1:], "0")

    def f_nnz(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"size({e.code}%nzval)", INT)

    def f_nonzeros(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"{e.code}%nzval", REAL.r(1))

    def f_rowvals(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"{e.code}%rowval", INT.r(1))

    def f_SparseMatrixCSC(self, ctx, pos, kw):
        self.uses_sparse = True
        es = [self.expr(ctx, a) for a in pos]
        if len(es) == 5:
            es[4] = convert_to(es[4], REAL.r(1))
            return E(f"sparse_csc({', '.join(e.code for e in es)})", Ty("derived", 0, "sparse_csc"))
        ctx.todo("SparseMatrixCSC constructor")
        return None

    def f_Int(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.base == "character" and e.ty.rank == 0:
            # Int(c): the Unicode code point of a Char
            return self.helper_call("j2f_codepoint", f"j2f_codepoint({e.code})", INT)
        return convert_to(e, INT.r(e.ty.rank), explicit=True)

    def f_Char(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return self.helper_call("j2f_char_of", f"j2f_char_of({e.code})", STR)

    def str_arg(self, ctx, n):
        e = self.expr(ctx, n)
        return e if e.ty.base == "character" else self.to_str(ctx, e)

    def f_strip(self, ctx, pos, kw):
        if len(pos) == 1:
            return self.helper_call("j2f_strip", f"j2f_strip({self.str_arg(ctx, pos[0]).code})", STR)
        return None

    def f_lstrip(self, ctx, pos, kw):
        if len(pos) == 1:
            return self.helper_call("j2f_lstrip", f"j2f_lstrip({self.str_arg(ctx, pos[0]).code})", STR)
        return None

    def f_rstrip(self, ctx, pos, kw):
        if len(pos) == 1:
            return self.helper_call("j2f_rstrip", f"j2f_rstrip({self.str_arg(ctx, pos[0]).code})", STR)
        return None

    def f_chomp(self, ctx, pos, kw):
        e = self.str_arg(ctx, pos[0])
        return self.helper_call("j2f_chomp", f"j2f_chomp({e.code})", STR)

    def f_startswith(self, ctx, pos, kw):
        a, b = self.str_arg(ctx, pos[0]), self.str_arg(ctx, pos[1])
        return self.helper_call("j2f_startswith", f"j2f_startswith({a.code}, {b.code})", LOG)

    def f_endswith(self, ctx, pos, kw):
        a, b = self.str_arg(ctx, pos[0]), self.str_arg(ctx, pos[1])
        return self.helper_call("j2f_endswith", f"j2f_endswith({a.code}, {b.code})", LOG)

    def f_occursin(self, ctx, pos, kw):
        a, b = self.str_arg(ctx, pos[0]), self.str_arg(ctx, pos[1])
        return E(f"index({b.code}, {a.code}) > 0", LOG, P_CMP)

    def f_contains(self, ctx, pos, kw):
        return self.f_occursin(ctx, [pos[1], pos[0]], kw)

    def f_replace(self, ctx, pos, kw):
        if len(pos) == 2 and call_name(pos[1]) == "=>":
            s0 = self.str_arg(ctx, pos[0])
            a, b = self.str_arg(ctx, A(pos[1])[1]), self.str_arg(ctx, A(pos[1])[2])
            return self.helper_call("j2f_replace", f"j2f_replace({s0.code}, {a.code}, {b.code})", STR)
        return None

    def f_split(self, ctx, pos, kw):
        s0 = self.str_arg(ctx, pos[0])
        self.uses_strings = True
        if len(pos) == 1:
            return self.helper_call("j2f_split", f"j2f_split({s0.code})", STRV)
        d = self.str_arg(ctx, pos[1])
        return self.helper_call("j2f_split", f"j2f_split({s0.code}, {d.code})", STRV)

    def f_join(self, ctx, pos, kw):
        a = self.expr(ctx, pos[0])
        sep = self.str_arg(ctx, pos[1]) if len(pos) > 1 else E('""', STR)
        if a.ty.dname == "j2f_string":
            return self.helper_call("j2f_join", f"j2f_join({a.code}, {sep.code})", STR)
        if a.ty.rank == 1 and a.ty.base in ("integer", "real"):
            # join numbers: their strings
            h = "j2f_join_i" if a.ty.base == "integer" else "j2f_join_r"
            return self.helper_call(h, f"{h}({a.code}, {sep.code})", STR)
        return None

    def f_parse(self, ctx, pos, kw):
        where = ctx.proc.where if ctx.proc else {}
        if len(pos) != 2 or not self.is_type_node(pos[0], where):
            return None
        t = self.type_of_typenode(pos[0], where)
        x = self.expr(ctx, pos[1])
        base = dict(kw).get("base")
        if t is not None and t.base == "integer":
            if x.ty.dname == "j2f_string":
                return self.helper_call("j2f_parse_iv", f"j2f_parse_iv({x.code})", INT.r(1))
            b = self.expr(ctx, base).code if base is not None else "10"
            return self.helper_call("j2f_parse_i", f"j2f_parse_i({x.code}, {b})", INT)
        if t is not None and t.base == "real":
            if x.ty.dname == "j2f_string":
                return self.helper_call("j2f_parse_rv", f"j2f_parse_rv({x.code})", REAL.r(1))
            return self.helper_call("j2f_parse_r", f"j2f_parse_r({x.code})", REAL)
        return None

    def f_tryparse(self, ctx, pos, kw):
        return self.f_parse(ctx, pos, kw)

    def f_readline(self, ctx, pos, kw):
        if not pos:
            return self.helper_call("j2f_readline", "j2f_readline()", STR)
        e = self.iobuf_arg(ctx, pos[0])
        if e is not None and not getattr(ctx, "no_hoist", 0):
            tv = ctx.tmp(STR, "line")
            self.helpers.add("j2f_io_readline")
            ctx.emit(f"call j2f_io_readline({e.code}, {tv.fname})")
            return E(tv.fname, STR)
        return None

    def f_ncodeunits(self, ctx, pos, kw):
        return E(f"len({self.str_arg(ctx, pos[0]).code})", INT)

    def f_lastindex(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.base == "character" and e.ty.rank == 0:
            return self.helper_call("j2f_lastindex", f"j2f_lastindex({e.code})", INT)
        if len(pos) == 1:
            return E(f"size({e.code})", INT)
        return None

    def f_nextind(self, ctx, pos, kw):
        e, i = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return self.helper_call("j2f_nextind", f"j2f_nextind({e.code}, {i.code})", INT)

    def f_prevind(self, ctx, pos, kw):
        e, i = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        return self.helper_call("j2f_prevind", f"j2f_prevind({e.code}, {i.code})", INT)

    def f_string(self, ctx, pos, kw):
        es = [self.to_str(ctx, self.expr(ctx, a)) for a in pos]
        return E(" // ".join(paren(e, P_CAT) for e in es), STR, P_CAT)

    def to_str(self, ctx, e):
        """A value as character: Julia string(x) or "$x"."""
        if e.ty.base == "character":
            return e
        if e.ty.dname == "date" and e.ty.rank == 0:
            return self.helper_call("j2f_date_str", f"j2f_date_str({e.code})", STR)
        if e.ty.rank == 0:
            h = {"integer": "j2f_str_i", "real": "j2f_str_r", "logical": "j2f_str_l"}.get(e.ty.base)
            if h:
                self.helpers.add(h)
                return E(f"{h}({e.code})", STR)
        ctx.todo(f"string of a {e.ty.base} value of rank {e.ty.rank}")
        return E(e.code, STR)

    def f_repeat(self, ctx, pos, kw):
        s, n = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        if s.ty.base == "character":
            return E(f"repeat({s.code}, {n.code})", STR)
        return None

    def f_uppercase(self, ctx, pos, kw):
        e = self.str_arg(ctx, pos[0])
        return self.helper_call("j2f_upper", f"j2f_upper({e.code})", STR)

    def f_lowercase(self, ctx, pos, kw):
        e = self.str_arg(ctx, pos[0])
        return self.helper_call("j2f_lower", f"j2f_lower({e.code})", STR)

    def f_isnothing(self, ctx, pos, kw):
        v = ctx.vars.get(pos[0]["s"]) if pos and is_sym(pos[0]) else None
        if v is not None and v.nothing_default:
            return E(f".not. present({v.fname})", LOG, P_NOT)
        if pos:
            e = self.expr(ctx, pos[0])
            if self.may_be_nothing(ctx, pos[0], e):
                return E(f".not. allocated({e.code})", LOG, P_NOT)
        ctx.todo("isnothing: Fortran has no nothing; use allocated() or present()")
        return E(".false.", LOG)

    def f_UnitRange(self, ctx, pos, kw):
        if len(pos) == 2:
            lo, hi = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            self.uses_unit_range = True
            return E(f"j2f_unit_range({lo.code}, {hi.code})", Ty("derived", 0, "j2f_unit_range"))
        return None

    def f_sizeof(self, ctx, pos, kw):
        sizes = {"Int64": 8, "Int": 8, "UInt64": 8, "UInt": 8, "Float64": 8, "Int32": 4, "UInt32": 4,
                 "Float32": 4, "Int16": 2, "UInt16": 2, "Float16": 2, "Int8": 1, "UInt8": 1, "Bool": 1,
                 "ComplexF64": 16, "ComplexF32": 8}
        if len(pos) == 1:
            n = pos[0]
            jt = julia_literal_type(n) or (n["s"] if is_sym(n) and n["s"] in sizes else None)
            if jt is None and is_sym(n) and ctx.lookup(n["s"]) is not None:
                jt = getattr(ctx.lookup(n["s"]), "julia_type", None)
            if jt in sizes:
                return E(str(sizes[jt]), INT)
            e = self.expr(ctx, n)
            if e.ty.rank == 0 and e.ty.base in ("real", "integer", "complex", "logical"):
                return E({"real": "8", "integer": "8", "complex": "16", "logical": "1"}[e.ty.base], INT)
            if e.ty.rank >= 1 and e.ty.base in ("real", "integer", "complex"):
                w = {"real": 8, "integer": 8, "complex": 16}[e.ty.base]
                return E(f"{w} * size({e.code})", INT, P_MUL)
        return None

    def f_count_ones(self, ctx, pos, kw):
        return E(f"popcnt({self.expr(ctx, pos[0]).code})", INT)

    def f_leading_zeros(self, ctx, pos, kw):
        return E(f"leadz({self.expr(ctx, pos[0]).code})", INT)

    def f_trailing_zeros(self, ctx, pos, kw):
        return E(f"trailz({self.expr(ctx, pos[0]).code})", INT)

    def masked_assign(self, ctx, lhs, rhs):
        """a[mask] .= v with a logical mask: where (mask) a = v."""
        if not (is_expr(lhs, "ref") and len(A(lhs)) == 2):
            return False
        ix = A(lhs)[1]
        if call_name(ix) == ":" or is_int(ix) or any(is_sym(x, "end") or is_sym(x, "begin") for x in walk(ix)):
            return False      # an index or a range, not a mask
        pm = self.peek(ctx, ix)
        if pm.ty.base != "logical" or pm.ty.rank != 1:
            return False
        m = self.expr(ctx, ix)
        if m.ty.base != "logical" or m.ty.rank != 1:
            return False
        a = self.expr(ctx, A(lhs)[0])
        v = self.expr(ctx, rhs)
        if v.ty.rank == 0:
            ctx.emit(f"where ({m.code}) {a.code} = {convert_to(v, a.ty.elem()).code}")
        else:
            # a[mask] = values: in order, into the selected places
            ctx.emit(f"{a.code} = unpack({v.code}, {m.code}, {a.code})")
        return True

    # ---- Dict{K,V}: parallel key and value arrays (insertion order)
    DICT_LETTER = {"integer": "i", "real": "r", "character": "s", "logical": "l"}

    def dict_ty(self, kt, vt):
        """The Ty of a Dict with keys of type kt and values of type vt (both
        scalars of integer/real/character/logical), registering its type."""
        if kt.rank or vt.rank or kt.base not in self.DICT_LETTER or vt.base not in self.DICT_LETTER:
            return None
        dn = f"j2f_dict_{self.DICT_LETTER[kt.base]}{self.DICT_LETTER[vt.base]}"
        self.dict_types = getattr(self, "dict_types", {})
        self.dict_types[dn] = (kt.base, vt.base)
        if kt.base == "character" or vt.base == "character":
            self.uses_strings = True
        self.dict_helpers(dn)
        return Ty("derived", 0, dn)

    def dict_kv(self, ty):
        return getattr(self, "dict_types", {}).get(ty.dname) if ty is not None and ty.rank == 0 else None

    def dict_type_text(self, dn):
        kb, vb = self.dict_types[dn]
        kd = "type(j2f_string)" if kb == "character" else Ty(kb).decl()
        vd = "type(j2f_string)" if vb == "character" else Ty(vb).decl()
        return "\n".join([f"type :: {dn}",
                          f"   ! a Julia Dict{{{self.julia_name(kb)},{self.julia_name(vb)}}}: keys and values "
                          f"in insertion order",
                          f"   {kd}, allocatable :: keys(:)", f"   {vd}, allocatable :: vals(:)",
                          f"end type {dn}"])

    @staticmethod
    def julia_name(base):
        return {"integer": "Int", "real": "Float64", "character": "String", "logical": "Bool"}[base]

    def dict_helpers(self, dn):
        kb, vb = self.dict_types[dn]
        kdummy = "character(len=*)" if kb == "character" else Ty(kb).decl()
        vdummy = "character(len=*)" if vb == "character" else Ty(vb).decl()
        vres = "character(len=:), allocatable" if vb == "character" else Ty(vb).decl()
        kcmp = "d%keys(i)%s == key" if kb == "character" else (
            "d%keys(i) .eqv. key" if kb == "logical" else "d%keys(i) == key")
        knew = "j2f_string(key)" if kb == "character" else "key"
        vnew = "j2f_string(val)" if vb == "character" else "val"
        vget = "d%vals(i)%s" if vb == "character" else "d%vals(i)"
        deps = ["j2f_string"] if "character" in (kb, vb) else []
        code = {
            f"{dn}_find": f"""pure function {dn}_find(d, key) result(i)
   ! the position of key in d, or 0
   type({dn}), intent(in) :: d
   {kdummy}, intent(in) :: key
   integer :: i
   if (.not. allocated(d%keys)) then
      i = 0
      return
   end if
   do i = 1, size(d%keys)
      if ({kcmp}) return
   end do
   i = 0
end function {dn}_find""",
            f"{dn}_set": f"""subroutine {dn}_set(d, key, val)
   ! d[key] = val
   type({dn}), intent(inout) :: d
   {kdummy}, intent(in) :: key
   {vdummy}, intent(in) :: val
   integer :: i
   if (.not. allocated(d%keys)) then
      allocate(d%keys(0), d%vals(0))
   end if
   i = {dn}_find(d, key)
   if (i == 0) then
      d%keys = [d%keys, {knew}]
      d%vals = [d%vals, {vnew}]
   else
      d%vals(i) = {vnew}
   end if
end subroutine {dn}_set""",
            f"{dn}_get": f"""function {dn}_get(d, key) result(val)
   ! d[key] (an error if key is missing, as Julia's KeyError)
   type({dn}), intent(in) :: d
   {kdummy}, intent(in) :: key
   {vres} :: val
   integer :: i
   i = {dn}_find(d, key)
   if (i == 0) error stop "KeyError: key not found"
   val = {vget}
end function {dn}_get""",
            f"{dn}_getd": f"""function {dn}_getd(d, key, default) result(val)
   ! get(d, key, default)
   type({dn}), intent(in) :: d
   {kdummy}, intent(in) :: key
   {vdummy}, intent(in) :: default
   {vres} :: val
   integer :: i
   i = {dn}_find(d, key)
   if (i == 0) then
      val = default
   else
      val = {vget}
   end if
end function {dn}_getd""",
            f"{dn}_delete": f"""subroutine {dn}_delete(d, key)
   ! delete!(d, key)
   type({dn}), intent(inout) :: d
   {kdummy}, intent(in) :: key
   integer :: i
   i = {dn}_find(d, key)
   if (i > 0) then
      d%keys = [d%keys(:i-1), d%keys(i+1:)]
      d%vals = [d%vals(:i-1), d%vals(i+1:)]
   end if
end subroutine {dn}_delete""",
            f"{dn}_length": f"""pure function {dn}_length(d) result(n)
   ! length(d)
   type({dn}), intent(in) :: d
   integer :: n
   n = 0
   if (allocated(d%keys)) n = size(d%keys)
end function {dn}_length""",
            f"{dn}_new": f"""function {dn}_new() result(d)
   ! an empty Dict
   type({dn}) :: d
   allocate(d%keys(0), d%vals(0))
end function {dn}_new""",
        }
        for name, text in code.items():
            j2f_helpers.HELPERS[name] = text
            j2f_helpers.DEPS[name] = deps + ([f"{dn}_find"] if not name.endswith(("_find", "_length", "_new"))
                                             else [])

    def dict_from(self, ctx, call):
        """Dict(k => v, ...), Dict{K,V}(...) or Dict{K,V}(): a temporary
        filled pair by pair."""
        f = A(call)[0]
        pairs = [a for a in A(call)[1:] if call_name(a) == "=>"]
        others = [a for a in A(call)[1:] if call_name(a) != "=>" and not is_expr(a, "parameters")]
        where = ctx.proc.where if ctx.proc else {}
        kt = vt = None
        if is_expr(f, "curly") and len(A(f)) == 3:
            kt = self.type_of_typenode(A(f)[1], where)
            vt = self.type_of_typenode(A(f)[2], where)
        kes = [self.expr(ctx, A(pr)[1]) for pr in pairs]
        ves = [self.expr(ctx, A(pr)[2]) for pr in pairs]
        for e in kes:
            kt = unify(kt, e.ty) if kt is not None else e.ty
        for e in ves:
            vt = unify(vt, e.ty) if vt is not None else e.ty
        if others or kt is None or vt is None:
            return None
        ty = self.dict_ty(kt, vt)
        if ty is None or getattr(ctx, "no_hoist", 0):
            return None
        tv = ctx.tmp(ty, "dict")
        self.helpers.add(f"{ty.dname}_new")
        ctx.emit(f"{tv.fname} = {ty.dname}_new()")
        for k, v in zip(kes, ves):
            self.helpers.add(f"{ty.dname}_set")
            ctx.emit(f"call {ty.dname}_set({tv.fname}, {convert_to(k, kt).code}, {convert_to(v, vt).code})")
        return E(tv.fname, ty)

    def f_haskey(self, ctx, pos, kw):
        d = self.expr(ctx, pos[0])
        if self.dict_kv(d.ty):
            k = self.expr(ctx, pos[1])
            return self.helper_call(f"{d.ty.dname}_find", f"{d.ty.dname}_find({d.code}, {k.code}) > 0", LOG)
        return None

    def f_get(self, ctx, pos, kw):
        d = self.expr(ctx, pos[0])
        kv = self.dict_kv(d.ty)
        if kv and len(pos) == 3:
            k, dflt = self.expr(ctx, pos[1]), self.expr(ctx, pos[2])
            vt = Ty(kv[1])
            return self.helper_call(f"{d.ty.dname}_getd",
                                    f"{d.ty.dname}_getd({d.code}, {k.code}, {convert_to(dflt, vt).code})", vt)
        return None

    def f_keys(self, ctx, pos, kw):
        d = self.expr(ctx, pos[0])
        kv = self.dict_kv(d.ty)
        if kv:
            return E(f"{d.code}%keys", STRV if kv[0] == "character" else Ty(kv[0], 1))
        return None

    def f_values(self, ctx, pos, kw):
        d = self.expr(ctx, pos[0])
        kv = self.dict_kv(d.ty)
        if kv:
            return E(f"{d.code}%vals", STRV if kv[1] == "character" else Ty(kv[1], 1))
        return None

    # ---- Set{T}: a vector without repeated elements (tagged "set")
    def f_Set(self, ctx, pos, kw):
        if not pos:
            return None
        e = self.expr(ctx, pos[0])
        if e.ty.rank == 1 and e.ty.base in ("integer", "real"):
            h = "j2f_unique_i" if e.ty.base == "integer" else "j2f_unique_r"
            return self.helper_call(h, f"{h}({e.code})", Ty(e.ty.base, 1, "set"))
        return None

    def f_unique(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.rank == 1 and e.ty.base in ("integer", "real"):
            h = "j2f_unique_i" if e.ty.base == "integer" else "j2f_unique_r"
            return self.helper_call(h, f"{h}({e.code})", e.ty)
        return None

    def set_op(self, ctx, name, pos):
        es = [self.expr(ctx, a) for a in pos]
        if len(es) != 2 or not all(e.ty.rank == 1 and e.ty.base in ("integer", "real") for e in es):
            return None
        sfx = "i" if all(e.ty.base == "integer" for e in es) else "r"
        h = f"j2f_{name}_{sfx}"
        t = Ty("integer" if sfx == "i" else "real", 1, es[0].ty.dname)
        if sfx == "r":
            es = [as_real(e) for e in es]
        return self.helper_call(h, f"{h}({es[0].code}, {es[1].code})", t)

    def f_union(self, ctx, pos, kw):
        return self.set_op(ctx, "union", pos)

    def f_intersect(self, ctx, pos, kw):
        return self.set_op(ctx, "intersect", pos)

    def f_setdiff(self, ctx, pos, kw):
        return self.set_op(ctx, "setdiff", pos)

    def f_LinRange(self, ctx, pos, kw):
        if len(pos) == 3:
            a, b = as_real(self.expr(ctx, pos[0])), as_real(self.expr(ctx, pos[1]))
            n = self.expr(ctx, pos[2])
            return self.helper_call("j2f_linrange", f"j2f_linrange({a.code}, {b.code}, {n.code})", REAL.r(1))
        return None

    def f_signbit(self, ctx, pos, kw):
        e = as_real(self.expr(ctx, pos[0]))
        return E(f"sign(1.0_dp, {e.code}) < 0.0_dp", LOG, P_CMP)

    # ---- IOBuffer
    def f_IOBuffer(self, ctx, pos, kw):
        self.uses_iobuf = True
        text = self.str_arg(ctx, pos[0]).code if pos else '""'
        return E(f"j2f_iobuf({text}, 1)", Ty("derived", 0, "j2f_iobuf"))

    def iobuf_arg(self, ctx, n):
        e = self.expr(ctx, n)
        return e if e.ty.dname == "j2f_iobuf" else None

    def f_eof(self, ctx, pos, kw):
        e = self.iobuf_arg(ctx, pos[0]) if pos else None
        if e is not None:
            return E(f"{e.code}%pos > len({e.code}%s)", LOG, P_CMP)
        return None

    def f_take_b(self, ctx, pos, kw):
        e = self.iobuf_arg(ctx, pos[0]) if pos else None
        if e is not None:
            return E(f"{e.code}%s", STR)
        return None

    def f_String(self, ctx, pos, kw):
        if len(pos) == 1:
            return self.str_arg(ctx, pos[0])
        return None

    def f_readdlm(self, ctx, pos, kw):
        e = self.iobuf_arg(ctx, pos[0]) if pos else None
        if e is not None and len(pos) >= 2:
            d = self.str_arg(ctx, pos[1])
            return self.helper_call("j2f_readdlm", f"j2f_readdlm({e.code}, {d.code})", REAL.r(2))
        return None

    def f_eachline(self, ctx, pos, kw):
        e = self.iobuf_arg(ctx, pos[0]) if pos else None
        if e is not None:
            self.uses_strings = True
            return self.helper_call("j2f_io_lines", f"j2f_io_lines({e.code})", STRV)
        return None

    # ---- Dates: a Date is its day number (as Julia's Dates.value)
    def f_Date(self, ctx, pos, kw):
        es = [self.expr(ctx, a) for a in pos]
        if len(es) == 3:
            return self.helper_call("j2f_date", f"j2f_date({es[0].code}, {es[1].code}, {es[2].code})", Ty("integer", 0, "date"))
        return None

    def f_Day(self, ctx, pos, kw):
        return E(self.expr(ctx, pos[0]).code, Ty("integer", 0, "day"))

    def f_Month(self, ctx, pos, kw):
        return E(self.expr(ctx, pos[0]).code, Ty("integer", 0, "month"))

    def f_Year(self, ctx, pos, kw):
        return E(f"12 * {paren(self.expr(ctx, pos[0]), P_MUL)}", Ty("integer", 0, "month"), P_MUL)

    def f_value(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(e.code, INT, e.prec) if e.ty.dname in ("date", "day", "month") else None

    def f_isleapyear(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.dname == "date":
            e = self.helper_call("j2f_date_year", f"j2f_date_year({e.code})", INT)
        return self.helper_call("j2f_isleapyear", f"j2f_isleapyear({e.code})", LOG)

    def date_part(self, ctx, pos, part):
        e = self.expr(ctx, pos[0])
        return self.helper_call(f"j2f_date_{part}", f"j2f_date_{part}({e.code})", INT)

    def f_year(self, ctx, pos, kw):
        return self.date_part(ctx, pos, "year")

    def f_month(self, ctx, pos, kw):
        return self.date_part(ctx, pos, "month")

    def f_day(self, ctx, pos, kw):
        return self.date_part(ctx, pos, "day")

    def f_dayofweek(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"modulo({e.code} - 1, 7) + 1", INT, P_ADD)

    def date_op(self, ctx, op, pos):
        if self.peek(ctx, pos[0]).ty.dname != "date":
            return None
        a, b = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
        if b.ty.dname == "day" and op in ("+", "-"):
            return E(f"{paren(a, P_ADD)} {op} {paren(b, P_ADD + 0.5)}", Ty("integer", 0, "date"), P_ADD)
        if b.ty.dname == "month" and op in ("+", "-"):
            n = b.code if op == "+" else f"-{paren(b, P_UNARY)}"
            return self.helper_call("j2f_date_addmonths", f"j2f_date_addmonths({a.code}, {n})", Ty("integer", 0, "date"))
        if b.ty.dname == "date" and op == "-":
            return E(f"{paren(a, P_ADD)} - {paren(b, P_ADD + 0.5)}", Ty("integer", 0, "day"), P_ADD)
        return None

    def f_numerator(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"{e.code}%num", INT) if e.ty.dname == "j2f_rational" else e

    def f_denominator(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return E(f"{e.code}%den", INT) if e.ty.dname == "j2f_rational" else E("1", INT)

    def f_isequal(self, ctx, pos, kw):
        if len(pos) == 2:
            x, y = self.expr(ctx, pos[0]), self.expr(ctx, pos[1])
            if x.ty.rank == 0 and y.ty.rank == 0 and "real" in (x.ty.base, y.ty.base):
                # signed zeros differ, NaN equals NaN
                return self.helper_call("j2f_isequal_r", f"j2f_isequal_r({as_real(x).code}, {as_real(y).code})",
                                        LOG)
            return self.operator(ctx, "==", pos)
        return None

    def f_isqrt(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        return self.helper_call("j2f_isqrt", f"j2f_isqrt({e.code})", INT)

    def isa_guard(self, ctx, n):
        """(variable, Ty) if n is isa(v, T) for a polymorphic variable v and a
        package type T, else None."""
        if is_expr(n, "block"):
            rs = real_stmts(n)
            n = rs[-1] if rs else n
        if call_name(n) != "isa" or len(A(n)) != 3 or not is_sym(A(n)[1]):
            return None
        v = ctx.lookup(A(n)[1]["s"])
        jt = type_base_name(A(n)[2])
        obj = self.structs.get(jt) or self.abstracts.get(jt)
        if v is None or not v.ty.poly or v.ty.rank or obj is None:
            return None
        return v, Ty("derived", 0, obj.fname, poly=jt in self.abstracts)

    def guards_of(self, ctx, c):
        """The isa guards among the top-level && terms of condition c."""
        if is_expr(c, "block"):
            rs = real_stmts(c)
            c = rs[-1] if rs else c
        if is_expr(c, "&&"):
            return self.guards_of(ctx, A(c)[0]) + self.guards_of(ctx, A(c)[1])
        g = self.isa_guard(ctx, c)
        return [g] if g is not None else []

    def guarded_block(self, ctx, guards, blk):
        """blk where the guards hold: in select type, with each variable of
        the type it was tested for."""
        if not guards:
            self.block(ctx, blk)
            return
        v, ty = guards[0]
        saved = v.ty
        ctx.emit(f"select type ({v.fname})")
        ctx.emit(f"{'class' if ty.poly else 'type'} is ({ty.dname})")
        ctx.ind += 1
        v.ty = ty
        self.guarded_block(ctx, guards[1:], blk)
        v.ty = saved
        ctx.ind -= 1
        ctx.emit("end select")

    def f_isa(self, ctx, pos, kw):
        if pos and is_sym(pos[0]) and len(pos) == 2:
            v = ctx.lookup(pos[0]["s"])
            if v is not None and getattr(v, "exc_kind", None):
                # a caught exception: the type recorded when it was raised
                return E(f"{v.exc_kind} == {fstring(type_base_name(pos[1]) or jstr(pos[1]))}", LOG, P_CMP)
        g = self.isa_guard(ctx, {"h": "call", "a": [{"s": "isa"}] + list(pos)})
        if g is not None:
            v, ty = g
            fn = f"j2f_isa_{ty.dname}"
            if fn not in self.helpers:
                j2f_helpers.HELPERS[fn] = "\n".join([
                    f"function {fn}(x) result(r)",
                    f"   ! Julia x isa {ty.dname}",
                    "   class(*), intent(in) :: x", "   logical :: r", "   select type (x)",
                    f"   {'class' if ty.poly else 'type'} is ({ty.dname})", "      r = .true.",
                    "   class default", "      r = .false.", "   end select", f"end function {fn}"])
                j2f_helpers.DEPS[fn] = []
            self.helpers.add(fn)
            return E(f"{fn}({v.fname})", LOG)
        e = self.expr(ctx, pos[0])
        jt = type_base_name(pos[1]) if len(pos) > 1 else None
        groups = {"integer": {"Int", "Int64", "Integer", "Signed", "Real", "Number"},
                  "real": {"Float64", "AbstractFloat", "Real", "Number"},
                  "complex": {"ComplexF64", "Complex", "Number"}, "logical": {"Bool", "Integer", "Real", "Number"},
                  "character": {"String", "AbstractString", "Char"}}
        if jt and e.ty.known and e.ty.rank == 0 and e.ty.base in groups and jt in set().union(*groups.values()):
            return E(".true." if jt in groups[e.ty.base] else ".false.", LOG)
        if jt and e.ty.known and e.ty.rank >= 1 and jt in ("AbstractArray", "AbstractVector", "Vector", "Array",
                                                            "AbstractMatrix", "Matrix"):
            ok = jt in ("AbstractArray", "Array") or (e.ty.rank == 1) == (jt in ("AbstractVector", "Vector"))
            return E(".true." if ok else ".false.", LOG)
        obj = (self.structs.get(jt) or self.abstracts.get(jt)) if jt else None
        if obj is not None and e.ty.base == "derived" and not e.ty.poly:
            # the type is known here
            return E(".true." if obj.fname in type_ancestors(e.ty.dname) else ".false.", LOG)
        ctx.todo("isa: use select type with a polymorphic variable")
        return E(".false.", LOG)

    def f_ntuple(self, ctx, pos, kw):
        # ntuple(i -> c, n) with a constant c: an array of n copies
        items = self.splat_items({"h": "call", "a": [{"s": "ntuple"}] + list(pos)}, {"h": "block", "a": []})
        if items:
            es = [self.expr(ctx, x) for x in items]
            if all(e.ty.rank == 0 and e.ty.base in ("real", "integer", "logical") for e in es):
                return E(wrap_list([e.code for e in es]), es[0].ty.r(1))
        return None

    def f_dropzeros_b(self, ctx, pos, kw):
        # dropzeros!(A) used as a value: call it, then use A
        if len(pos) == 1 and not getattr(ctx, "no_hoist", 0):
            e = self.expr(ctx, pos[0])
            if e.ty.dname == "sparse_csc" and is_simple_designator(e.code):
                ctx.todo("dropzeros! in an expression is called before the rest of the "
                         "expression is evaluated")
                self.helpers.add("j2f_dropzeros")
                ctx.emit(f"call j2f_dropzeros({e.code})")
                return e
        return None

    def f_isapprox(self, ctx, pos, kw):
        if len(pos) != 2:
            return None
        a, b = as_real(self.expr(ctx, pos[0])), as_real(self.expr(ctx, pos[1]))
        kws = dict(kw)
        atol = as_real(self.expr(ctx, kws["atol"])).code if "atol" in kws else "0.0_dp"
        rtol = as_real(self.expr(ctx, kws["rtol"])).code if "rtol" in kws else \
            ("sqrt(epsilon(1.0_dp))" if "atol" not in kws else "0.0_dp")
        return self.helper_call("j2f_isapprox", f"j2f_isapprox({a.code}, {b.code}, {atol}, {rtol})", LOG)

    def f_time(self, ctx, pos, kw):
        ctx.todo("time(): use cpu_time or system_clock")
        return E("0.0_dp", REAL)

    def rng_arg(self, ctx, pos):
        """(generator code, remaining arguments): an explicit generator (a
        j2f_rng) or the module's default one."""
        if pos:
            e = self.expr(ctx, pos[0])
            if e.ty.dname == "j2f_rng":
                return e.code, pos[1:]
        self.uses_rng = True
        return "j2f_default_rng", pos

    def f_MersenneTwister(self, ctx, pos, kw):
        self.uses_rng = True
        seed = self.expr(ctx, pos[0]).code if pos else "0"
        return self.helper_call("j2f_rng_new", f"j2f_rng_new({seed})", Ty("derived", 0, "j2f_rng"))

    f_Xoshiro = f_MersenneTwister

    def f_seed_b(self, ctx, pos, kw):
        return None

    def f_rand(self, ctx, pos, kw):
        g, rest = self.rng_arg(ctx, pos)
        where = ctx.proc.where if ctx.proc else {}
        if rest and (call_name(rest[0]) == ":" or (self.expr(ctx, rest[0]).ty.rank == 1
                                                    and not self.is_type_node(rest[0], where))):
            # rand(rng, 1:6[, n]) or rand(rng, collection[, n]): random elements
            coll = self.expr(ctx, rest[0])
            if len(rest) == 2:
                n = self.expr(ctx, rest[1])
                return self.helper_call("j2f_rand_pick_n" + ("_i" if coll.ty.base == "integer" else "_r"),
                                        f"j2f_rand_pick_n{'_i' if coll.ty.base == 'integer' else '_r'}"
                                        f"({g}, {coll.code}, {n.code})", coll.ty)
            h = "j2f_rand_pick_i" if coll.ty.base == "integer" else "j2f_rand_pick_r"
            return self.helper_call(h, f"{h}({g}, {coll.code})", coll.ty.elem())
        if rest and self.is_type_node(rest[0], where):
            rest = rest[1:]
        if not rest:
            return self.helper_call("j2f_rand1", f"j2f_rand1({g})", REAL)
        n = self.expr(ctx, rest[0])
        return self.helper_call("j2f_randv", f"j2f_randv({g}, {n.code})", REAL.r(1))

    def f_randn(self, ctx, pos, kw):
        g, rest = self.rng_arg(ctx, pos)
        where = ctx.proc.where if ctx.proc else {}
        if rest and self.is_type_node(rest[0], where):
            rest = rest[1:]
        if not rest:
            return self.helper_call("j2f_randn1", f"j2f_randn1({g})", REAL)
        n = self.expr(ctx, rest[0])
        return self.helper_call("j2f_randnv", f"j2f_randnv({g}, {n.code})", REAL.r(1))

    def f_randperm(self, ctx, pos, kw):
        g, rest = self.rng_arg(ctx, pos)
        n = self.expr(ctx, rest[0])
        return self.helper_call("j2f_randperm", f"j2f_randperm({g}, {n.code})", INT.r(1))

    def f_range(self, ctx, pos, kw):
        kws = dict(kw)
        if len(pos) == 2 and "length" in kws:
            a, b = as_real(self.expr(ctx, pos[0])), as_real(self.expr(ctx, pos[1]))
            n = self.expr(ctx, kws["length"])
            return self.helper_call("j2f_linrange", f"j2f_linrange({a.code}, {b.code}, {n.code})", REAL.r(1))
        if len(pos) == 1 and "stop" in kws and "length" in kws:
            return self.f_range(ctx, [pos[0], kws["stop"]], [("length", kws["length"])])
        return None

    def f_step(self, ctx, pos, kw):
        e = self.expr(ctx, pos[0])
        if e.ty.rank == 1:
            return E(f"({e.code}(2) - {e.code}(1))", e.ty.elem())
        return None

    # ---- output
    def translate(self):
        global INT64
        INT64 = getattr(self, "int64", True)
        key, ast = self.load(self.main_file)
        self.main_file = key
        self.collect(key, ast)
        self.closures_to_structs()
        if self.infer_script is not None:
            # a driver that does `using Pkg` reports Pkg's methods too
            mods = [self.module_name] if self.module_name else []
            self.inferred = infer_types(self.julia, self.infer_script, mods)
        self.analyze()
        self.const_tys = {}
        return self.render()

    def render(self):
        out = []
        decl_lines = []
        contains = []
        main = None
        # constants
        cctx = Ctx(self, None, True)
        for jn, (fn, node, file, line) in self.consts.items():
            e = self.expr(cctx, node)
            self.const_tys[jn] = e.ty
        # final passes
        all_procs = [p for ms in self.procs.values() for p in ms]
        for p in all_procs:
            self.safe(self.gen_proc, p, False)
        generics = {}
        chunks = []     # (Julia file, lines, Proc or None): what goes after contains
        for kind, obj, file, line in self.items:
            if kind == "proc":
                obj_cmts = []
                for _, txt in self.comments.take(file, 0, line - 1 if line else 0):
                    obj_cmts.extend(fortran_comment_lines(txt))
                try:
                    text = self.gen_proc(obj, final=True)
                    ok = True
                except Exception as ex:
                    if self.debug:
                        raise
                    self.n_todo += 1
                    text = [f"! TODO(j2f): j2f could not translate {obj.jname} "
                            f"({type(ex).__name__}: {ex})"]
                    ok = False
                chunks.append((file, [""] + obj_cmts, None))
                chunks.append((file, text, obj if ok else None))
                if obj.generic:
                    generics.setdefault(obj.generic, []).append(obj.fname)
            elif kind in ("struct", "abstract"):
                pre = []
                for _, txt in self.comments.take(file, 0, line):
                    pre.extend(fortran_comment_lines(txt))
                decl_lines.append("")
                decl_lines.extend(pre)
                decl_lines.extend(self.struct_text(obj) if kind == "struct" else self.abstract_text(obj))
            elif kind == "const":
                fn, node, f2, l2 = self.consts[obj]
                for _, txt in self.comments.take(file, 0, line):
                    decl_lines.extend(fortran_comment_lines(txt))
                cctx.final = True
                e = self.expr(cctx, node)
                for t in cctx.todos:
                    decl_lines.append(f"! TODO(j2f): {t}")
                cctx.todos = []
                t = e.ty if e.ty.known else REAL
                if t.rank == 0 and t.base != "character":
                    decl_lines.append(f"{t.decl()}, parameter :: {fn} = {e.code}")
                elif t.base == "character":
                    decl_lines.append(f"character(len=*), parameter :: {fn} = {e.code}")
                else:
                    decl_lines.append(f"{t.decl()}, parameter :: {fn}({', '.join([':'] * t.rank).replace(':', '*')}) = {e.code}")
            elif kind == "doc":
                chunks.append((file, [""] + [("! " + ln).rstrip() for ln in obj.strip("\n").split("\n")],
                               None))
            elif kind == "comment":
                if chunks:
                    chunks.append((file, [f"! {obj}"], None))
                else:
                    decl_lines.append(f"! {obj}")
            elif kind == "todo":
                self.n_todo += 1
                if chunks:
                    chunks.append((file, [f"! TODO(j2f): {obj}"], None))
                else:
                    decl_lines.append(f"! TODO(j2f): {obj}")
        main = self.gen_main(final=True)
        extra = []      # module procedures that always stay in the (parent) module
        for fam in self.families.values():
            if fam.stub:
                extra.append("")
                extra.extend(self.stub_text(fam))
            if getattr(fam, "mismatch", False):
                self.n_todo += 1
                extra.append(f"! TODO(j2f): the methods of {fam.jname} differ in number of "
                             f"arguments or in being functions/subroutines; type-bound "
                             f"procedures need matching signatures")
        for ab in self.abstracts.values():
            if ab.push_used:
                extra.append("")
                extra.extend(self.push_helper(ab))
        self.helpers = j2f_helpers.closure(self.helpers)
        texts = {}
        for _, lines, obj in chunks:
            if obj is not None and obj.fname:
                texts[obj.fname.lower()] = (lines, obj)
        generic_notes = []
        for g in list(generics):
            if self.drop:
                left = [x for x in generics[g] if x.lower() not in self.drop]
                if len(left) < len(generics[g]):
                    generic_notes.append(f"! j2f: --drop left {', '.join(sorted(set(generics[g]) - set(left)))} "
                                         f"out of generic {g}")
                generics[g] = left
            generics[g] = self.distinct_specifics(g, generics[g], texts, generic_notes)
        self.pruned = set()
        if self.prune and main is not None:
            chunks = self.prune_chunks(chunks, generics, main, decl_lines, extra)
        self.mark_pure(chunks, generics)
        self.mark_recursive(chunks, generics)
        if not self.split:
            for _, lines, _ in chunks:
                contains.extend(lines)
            contains.extend(extra)
        if j2f_helpers.needs_sparse(self.helpers):
            self.uses_sparse = True
        has_module = bool(contains or decl_lines or self.helpers or self.uses_sparse or self.uses_pi
                          or self.uses_ieee)
        if main is not None and not has_module:
            has_module = True
        mod = [f"module {self.module_name}"]
        if self.uses_ieee:
            mod.append("use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf, "
                       "ieee_negative_inf, ieee_quiet_nan, ieee_is_nan, ieee_is_finite")
        mod.append("implicit none")
        mod.append("private")
        mod.append(f"integer, parameter, public :: dp = {REAL_KINDS[self.real_kind]}")
        if INT64:
            mod.append("integer, parameter, public :: ik = selected_int_kind(18)   ! Julia's Int: 64 bits")
        if self.uses_pi:
            mod.append("real(dp), parameter, public :: pi = acos(-1.0_dp)")
        public = []
        if self.uses_sparse:
            mod.append("")
            mod.extend(ikify(SPARSE_TYPE).split("\n"))
            public.extend(["sparse_csc", "j2f_sym_csc"])
        if getattr(self, "uses_timer", False):
            mod.append("")
            mod.extend(TIMER_TYPE.split("\n"))
            public.append("j2f_timer")
        for dn in sorted(getattr(self, "fact_types", set())):
            mod.append("")
            mod.extend(ikify(FACTORIZATIONS[dn][0]).split("\n"))
            public.append(dn)
        if getattr(self, "uses_rational", False):
            mod.append("")
            mod.extend(["type :: j2f_rational", "   ! a Julia Rational{Int}, in lowest terms with den > 0",
                        ikify("   integer :: num = 0, den = 1"), "end type j2f_rational"])
            public.append("j2f_rational")
            if "j2f_rat_ops" in self.helpers:
                for fop, fn in (("+", "add"), ("-", "sub"), ("*", "mul"), ("/", "div"), ("==", "eq"),
                                ("<", "lt")):
                    mod.extend([f"interface operator({fop})", f"   module procedure j2f_rat_{fn}",
                                f"end interface operator({fop})"])
                    public.append(f"operator({fop})")
        if getattr(self, "uses_iobuf", False):
            mod.append("")
            mod.extend(["type :: j2f_iobuf", "   ! a Julia IOBuffer: its text and the read position",
                        "   character(len=:), allocatable :: s", ikify("   integer :: pos = 1"),
                        "end type j2f_iobuf"])
            public.append("j2f_iobuf")
        if getattr(self, "uses_rng", False) or "j2f_rng_new" in self.helpers:
            mod.append("")
            mod.extend(["type :: j2f_rng", "   ! a random number generator (xorshift64; not Julia's stream)",
                        "   integer(selected_int_kind(18)) :: s = 88172645463325252_8", "end type j2f_rng"])
            mod.append("type(j2f_rng), public :: j2f_default_rng")
            public.append("j2f_rng")
        gdecls = []
        for g in sorted(getattr(self, "module_vars", ())):
            t = self.main_tys.get(g, UNK) if hasattr(self, "main_tys") else UNK
            if not t.known:
                t = REAL.r(t.rank)
            fn = translit(g)
            gdecls.append(decl_line(t, fn, alloc=t.rank > 0) + "   ! a Julia global variable")
            public.append(fn)
        for dn, base in sorted(getattr(self, "vec_types", set())):
            mod.append("")
            mod.extend([f"type :: {dn}", "   ! an element of a Julia vector of vectors",
                        f"   {Ty(base).decl()}, allocatable :: v(:)", f"end type {dn}"])
            public.append(dn)
        for dn in sorted(getattr(self, "dict_types", {})):
            mod.append("")
            mod.extend(self.dict_type_text(dn).split("\n"))
            public.append(dn)
        if getattr(self, "uses_strings", False) or getattr(self, "dict_types", None) or any(
                "j2f_string" in "".join(j2f_helpers.DEPS.get(h, [])) for h in self.helpers):
            mod.append("")
            mod.extend(STRING_TYPE.split("\n"))
            public.append("j2f_string")
        if self.uses_unit_range:
            mod.append("")
            mod.extend(ikify(UNIT_RANGE_TYPE).split("\n"))
            public.append("j2f_unit_range")
        for st in self.structs.values():
            public.append(st.fname)
        for ab in self.abstracts.values():
            public.extend([ab.fname, box_name(ab.fname)])
            if ab.push_used:
                public.append(box_name(ab.fname) + "_push")
        for fam in self.families.values():
            if fam.stub:
                public.append(fam.stub)
        for jn, c in self.consts.items():
            if c[0].lower() not in self.pruned:
                public.append(c[0])
        for name, methods in self.procs.items():
            for m in methods:
                if not m.generic and (m.fname or "").lower() not in self.pruned:
                    public.append(m.fname)
        public.extend(g for g, specs in generics.items() if specs)
        mod.extend(decl_lines)
        if gdecls:
            mod.append("")
            mod.extend(gdecls)
        used = {getattr(q, "fn_iface", None) for ms in self.procs.values() for m in ms for q in m.params}
        for iface, (ats, rt) in self.fn_ifaces.items():
            if iface not in used:
                continue
            dummies = [f"x{k + 1}" for k in range(len(ats))]
            mod.append("")
            mod.append("abstract interface")
            mod.append(f"   function {iface}({', '.join(dummies)}) result(y)")
            mod.append("      import")
            for d, t in zip(dummies, ats):
                mod.append(f"      {t.decl()}, intent(in) :: {d}")
            mod.append(f"      {rt.decl()} :: y")
            mod.append(f"   end function {iface}")
            mod.append("end interface")
            public.append(iface)
        for iface, ip in self.ifaces.items():
            if ip.sig is None:
                continue
            dummies, sig, result_line = ip.sig
            mod.append("")
            mod.append("abstract interface")
            mod.append(f"   {ip.kind} {iface}({', '.join(dummies)}){result_line}")
            mod.append("      import")
            mod.extend("   " + ln for ln in sig)
            mod.append(f"   end {ip.kind} {iface}")
            mod.append("end interface")
        if public:
            mod.extend(wrap_line("public :: " + ", ".join(dict.fromkeys(public))))
        for fop, ms in getattr(self, "op_overloads", {}).items():
            names = [m.fname for m in ms if m.fname and m.fname.lower() not in self.pruned]
            if names:
                mod.append(f"public :: operator({fop})")
                mod.append(f"interface operator({fop})")
                mod.extend("   " + x for x in wrap_line("module procedure " + ", ".join(names)))
                mod.append(f"end interface operator({fop})")
        mod.extend(generic_notes)
        for g, specs in generics.items():
            if not specs:
                continue
            mod.append(f"interface {g}")
            mod.extend("   " + x for x in wrap_line("module procedure " + ", ".join(specs)))
            mod.append(f"end interface {g}")
        if self.split:
            # separate module procedures: interfaces here, bodies in submodules
            ifaces = []
            for _, lines, p in chunks:
                if p is not None and p.sig is not None:
                    ifaces.extend(self.interface_text(p))
            if ifaces:
                mod.append("")
                mod.append("interface")
                mod.extend("   " + x for x in ifaces)
                mod.append("end interface")
            contains = list(extra)
        helpers = [ikify(j2f_helpers.HELPERS[h]) for h in sorted(self.helpers)]
        if contains or helpers:
            mod.append("")
            mod.append("contains")
            mod.extend(contains)
            for hcode in helpers:
                mod.append("")
                mod.extend(hcode.split("\n"))
        mod.append("")
        mod.append(f"end module {self.module_name}")
        if self.helpers:
            # helpers are used by the main program too
            idx = mod.index("private")
            # (a helper entry may hold several procedures: its public names
            # are those of its functions and subroutines)
            names = []
            for h in sorted(self.helpers):
                found = re.findall(r"^\s*(?:(?:pure|elemental|recursive)\s+)*(?:function|subroutine)\s+(\w+)",
                                   j2f_helpers.HELPERS[h], re.M)
                names.extend(found or [h])
            mod.insert(idx + 2, "public :: " + ", ".join(dict.fromkeys(names)))
        if INT64:
            # integer kinds must match in calls, some intrinsics and array
            # constructors: give default-kind integers there the kind ik
            texts = [mod] + [lines for _, lines, _ in chunks] + ([main] if main is not None else [])
            sigs = int_signatures(texts)
            mod = fix_int_kinds(mod, sigs)
            chunks = [(f, fix_int_kinds(lines, sigs), q) for f, lines, q in chunks]
            if main is not None:
                main = fix_int_kinds(main, sigs)
        if self.split:
            files = {f"{self.module_name}.f90": finish_lines(mod)}
            by_file = {}
            for file, lines, p in chunks:
                by_file.setdefault(file, []).append((lines, p))
            for file, parts in by_file.items():
                if not any(p is not None for _, p in parts):
                    continue
                sub = f"{self.module_name}_{translit(Path(file).stem)}"
                text = [f"submodule ({self.module_name}) {sub}",
                        f"! procedures translated from {Path(file).name}", "implicit none", "contains"]
                for lines, p in parts:
                    text.extend(as_separate_procedure(lines) if p is not None else lines)
                text.append("")
                text.append(f"end submodule {sub}")
                files[f"{sub}.f90"] = finish_lines(text)
            if main is not None:
                files["main.f90"] = finish_lines(main)
            return files
        out.extend(mod)
        if main is not None:
            out.append("")
            out.extend(main)
        return finish_lines(out)

    def interface_text(self, p):
        """Interface body of a separate module procedure (for --split)."""
        dummies, sig, result_line = p.sig
        prefix = "pure " if getattr(p, "pure", False) else ""
        if p.elemental and p.kind == "function" and p.family is None:
            prefix = "elemental "
        if getattr(p, "recursive", False):
            prefix = "recursive " + prefix
        head = f"{prefix}module {p.kind} {p.fname}({', '.join(dummies)}){result_line}"
        out = wrap_line(head)
        out.extend(sig)
        out.append(f"end {p.kind} {p.fname}")
        return out

    def mark_recursive(self, chunks, generics):
        """Add 'recursive' to procedures that call themselves, directly or
        through others (gfortran does not make procedures recursive by
        default)."""
        names = {}
        for k, (_, lines, p) in enumerate(chunks):
            if p is not None and lines and p.fname:
                names[p.fname.lower()] = k
        gen = {g.lower(): [x.lower() for x in specs] for g, specs in generics.items()}
        calls = {}
        for name, k in names.items():
            text = "\n".join(ln for ln in chunks[k][1][1:] if not ln.lstrip().startswith("!")).lower()
            text = re.sub(r'"(?:[^"]|"")*"|\'(?:[^\']|\'\')*\'', '""', text)
            cs = set(re.findall(r"\b([a-z]\w*)\s*\(", text)) | set(re.findall(r"\bcall\s+([a-z]\w*)", text))
            out = set()
            for c in cs:
                out.update(gen.get(c, [c]))
            calls[name] = {c for c in out if c in names}
        for name, k in names.items():
            seen, stack = set(), list(calls[name])
            while stack:
                c = stack.pop()
                if c == name:
                    lines = chunks[k][1]
                    lines[0] = "recursive " + lines[0]
                    if chunks[k][2] is not None:
                        chunks[k][2].recursive = True
                    break
                if c not in seen:
                    seen.add(c)
                    stack.extend(calls.get(c, ()))

    def mark_pure(self, chunks, generics):
        """Add 'pure' to procedures that can be pure: no I/O, no calls of
        procedures that are not pure, no type-bound or procedure-argument
        calls, and (for functions) only intent(in) arguments. A fixed point
        over the generated code."""
        cands = {}
        for k, (_, lines, p) in enumerate(chunks):
            if p is None or p.family is not None or p.elemental or not lines:
                continue
            if getattr(p, "globals", None):
                continue      # it uses module (global) variables
            if any((prm.ty is not None and prm.ty.base == "function") or getattr(prm, "is_fn", False)
                   for prm in p.params):
                continue
            if p.kind == "function" and any(v == "inout" for v in p.intents.values()):
                continue
            body = [ln for ln in lines if not ln.lstrip().startswith("!")]
            if any(re.match(r"\s*(print|write|read|open|close|stop|go\s*to)\b", ln, re.I) for ln in body):
                continue
            if any(", pointer ::" in ln or ", target ::" in ln for ln in body):
                continue
            # a polymorphic allocatable result or local (F2018 C1585, C1588)
            if any(re.match(r"\s*class\s*\(", ln, re.I) and "allocatable" in ln.lower()
                   and "intent(in)" not in ln.lower() for ln in body):
                continue
            cands[p.fname.lower()] = (k, p, body)
        impure = {h.lower() for h in self.helpers
                  if not re.match(r"\s*(pure|elemental)\b", j2f_helpers.HELPERS[h])}
        all_user = {m.fname.lower() for ms in self.procs.values() for m in ms if m.fname}
        impure |= all_user - set(cands)
        impure |= {f.stub.lower() for f in self.families.values() if f.stub}
        impure |= {box_name(ab.fname).lower() + "_push" for ab in self.abstracts.values()}
        bindings = {f.binding.lower() for f in self.families.values()}
        # names a pure procedure may use with parentheses: intrinsics, structure
        # constructors, components, pure helpers and (per procedure) its own
        # variables; anything else (an untranslated function) makes it impure
        known = {n.lower() for n in FORTRAN_AVOID | PURE_INTRINSICS}
        for st in self.structs.values():
            known.add(st.fname.lower())
            known.update(f.lower() for f in st.fnames.values())
        known.update({"sparse_csc", "j2f_unit_range", "colptr", "rowval", "nzval", "first", "last",
                      "x", "dp"})
        known.update(box_name(ab.fname).lower() for ab in self.abstracts.values())
        known.update(h.lower() for h in self.helpers if h.lower() not in impure)
        known.update(g.lower() for g in generics)
        changed = True
        while changed:
            changed = False
            for g, specs in generics.items():
                if g.lower() not in impure and any(s.lower() in impure for s in specs):
                    impure.add(g.lower())
                    changed = True
            for name, (k, p, body) in list(cands.items()):
                text = "\n".join(body[1:]).lower()
                text = re.sub(r'"(?:[^"]|"")*"|\'(?:[^\']|\'\')*\'', '""', text)
                declared = set()
                for ln in body:
                    if "::" in ln:
                        declared.update(re.findall(r"\b([a-z]\w*)\b", ln.lower().split("::", 1)[1]))
                calls = set(re.findall(r"\b([a-z]\w*)\s*\(", text)) | set(re.findall(r"\bcall\s+([a-z]\w*)", text))
                bound = set(re.findall(r"%([a-z]\w*)\s*\(", text))
                unknown = calls - known - declared - set(cands) - impure
                if (calls & impure) or (bound & bindings) or unknown:
                    impure.add(name)
                    del cands[name]
                    changed = True
        for name, (k, p, body) in cands.items():
            p.pure = True
            lines = chunks[k][1]
            lines[0] = "pure " + lines[0]

    def prune_chunks(self, chunks, generics, main, decl_lines, extra):
        """--prune: only the procedures the main program uses, directly or
        through others (plus those type definitions bind and operators
        name), so that a package's translation compiles for the functions
        a program calls even when other parts of it do not."""
        index = {}
        for k, (_, lines, obj) in enumerate(chunks):
            if obj is not None and obj.fname:
                index[obj.fname.lower()] = k
        gmap = {g.lower(): [x.lower() for x in specs] for g, specs in generics.items()}

        def names_in(lines):
            text = "\n".join(strip_comment(ln) for ln in lines)
            text = re.sub(r'"(?:[^"]|"")*"|\'(?:[^\']|\'\')*\'', '""', text)
            return {t.lower() for t in re.findall(r"[A-Za-z]\w*", text)}
        # constants: kept when kept code uses them (a table computed by
        # package functions is translated only if it is needed)
        cnames = {c[0].lower() for c in self.consts.values()}
        const_line = {}
        for k, ln in enumerate(decl_lines):
            m = re.match(r"[^!]*\bparameter\s*::\s*(\w+)", ln, re.I)
            if m and m.group(1).lower() in cnames:
                const_line[m.group(1).lower()] = k
        todo = names_in(main) | names_in([ln for k, ln in enumerate(decl_lines)
                                          if k not in const_line.values()]) | names_in(extra)
        kept_consts = set()
        # an operator overload is needed when a value of its type is
        ops = {}
        for ms in getattr(self, "op_overloads", {}).values():
            for m in ms:
                if m.fname:
                    ops[m.fname.lower()] = {(prm.ty.dname or "").lower() for prm in m.params
                                            if prm.ty is not None and prm.ty.base == "derived"}
        keep, seen = set(), set()
        # names in code that runs or in type definitions (array bounds): not
        # the type names in type definitions, for operator overloads
        used = names_in(main)
        type_text = names_in([ln for k, ln in enumerate(decl_lines) if k not in const_line.values()])
        const_used = set(type_text)
        while True:
            while todo:
                t = todo.pop()
                if t in seen:
                    continue
                seen.add(t)
                if t in gmap:
                    todo |= set(gmap[t])
                if t in index and t not in keep:
                    keep.add(t)
                    nm = names_in(chunks[index[t]][1])
                    used |= nm
                    todo |= nm
            more = {f for f, tys in ops.items() if f not in seen and (not tys or tys & used)}
            for c, k in const_line.items():
                if c not in kept_consts and (c in used or c in const_used):
                    kept_consts.add(c)
                    nm = names_in([decl_lines[k]])
                    used |= nm
                    more |= nm - seen
            if not more:
                break
            todo |= more
        for c, k in const_line.items():
            if c not in kept_consts:
                decl_lines[k] = ""
                self.pruned.add(c)
        out = []
        for k, (f, lines, obj) in enumerate(chunks):
            if obj is not None and obj.fname and obj.fname.lower() not in keep:
                self.pruned.add(obj.fname.lower())
                if out and out[-1][2] is None:
                    out[-1] = (out[-1][0], [], None)    # its comments
                continue
            out.append((f, lines, obj))
        for g in generics:
            generics[g] = [x for x in generics[g] if x.lower() not in self.pruned]
        return out

    def distinct_specifics(self, g, specs, texts, mod):
        """The specific procedures of generic g that Fortran can tell apart.
        Julia methods for Float64, Float32 and BigFloat (or Int and Int32)
        all take real(dp) (integer(ik)) here: of methods with the same
        non-optional dummy types and ranks, keep the one Julia would call
        for Float64 and Int arguments."""
        groups = {}
        for sp in specs:
            t = texts.get(sp.lower())
            key = dummy_key(t[0]) if t else None
            groups.setdefault(key if key is not None else ("#", sp), []).append(sp)
        keep = []
        for key, sps in groups.items():
            if len(sps) == 1:
                keep.append(sps[0])
                continue
            best = max(sps, key=lambda sp: (julia_match_score(texts[sp.lower()][1]), -sps.index(sp)))
            keep.append(best)
            dropped = [sp for sp in sps if sp != best]
            mod.append(f"! j2f: {', '.join(dropped)} left out of generic {g}: the same Fortran "
                       f"argument types as {best}")
        return [sp for sp in specs if sp in keep]

    def binding_lines(self, obj):
        if not obj.bindings:
            return []
        out = ["contains"]
        for b, proc in obj.bindings:
            out.append(f"   procedure :: {b} => {proc}")
        return out

    def abstract_text(self, ab):
        ext = f", extends({TYPE_PARENT[ab.fname]})" if ab.fname in TYPE_PARENT else ""
        out = [f"type, abstract{ext} :: {ab.fname}"]
        out.extend(self.binding_lines(ab))
        out.append(f"end type {ab.fname}")
        bx = box_name(ab.fname)
        out.append("")
        out.append(f"type :: {bx}")
        out.append(f"   ! one element of a Julia Vector{{{ab.jname}}}")
        out.append(f"   class({ab.fname}), allocatable :: x")
        out.append(f"end type {bx}")
        return out

    def push_helper(self, ab):
        bx = box_name(ab.fname)
        return f"""\
subroutine {bx}_push(a, x)
   ! Julia push!(a, x) for a Vector{{{ab.jname}}}
   type({bx}), allocatable, intent(inout) :: a(:)
   class({ab.fname}), intent(in) :: x
   type({bx}), allocatable :: tmp(:)
   integer :: i, n
   n = 0
   if (allocated(a)) n = size(a)
   allocate(tmp(n + 1))
   do i = 1, n
      call move_alloc(a(i)%x, tmp(i)%x)
   end do
   allocate(tmp(n + 1)%x, source=x)
   call move_alloc(tmp, a)
end subroutine {bx}_push""".split("\n")

    def stub_text(self, fam):
        rep = fam.rep
        if rep is None or rep.sig is None:
            self.n_todo += 1
            return [f"! TODO(j2f): default method {fam.stub} for {fam.jname} not generated"]
        dummies, sig, result_line = rep.sig
        sig = list(sig)
        if sig:
            sig[0] = sig[0].replace(f"class({rep.self_type})", f"class({fam.root})")
        out = [f"{rep.kind} {fam.stub}({', '.join(dummies)}){result_line}",
               f"   ! default for types with no method of Julia function {fam.jname}"]
        out.extend(sig)
        out.append(f'   error stop "{fam.jname}: no method for this type"')
        out.append(f"end {rep.kind} {fam.stub}")
        return out

    def struct_text(self, st):
        ext = f", extends({TYPE_PARENT[st.fname]})" if st.fname in TYPE_PARENT else ""
        out = [f"type{ext} :: {st.fname}"]
        for fj, tn in st.fields:
            t = st.ftys[fj]
            fn = st.fnames[fj]
            if not t.known:
                out.append(f"   ! TODO(j2f): field {fj} has type {jstr(tn) if tn else 'Any'}")
                self.n_todo += 1
                t = REAL
            line = "   " + decl_line(t, fn, alloc=t.rank > 0, component=True)
            if fj in st.optional and t.rank == 0 and "allocatable" not in line:
                line = line.replace(" :: ", ", allocatable :: ", 1)   # may be nothing
            dflt = getattr(st, "defaults", {}).get(fj)
            if dflt is not None and t.rank == 0 and not t.poly and t.base != "character":
                dctx = Ctx(self, None, True)
                e = convert_to(self.expr(dctx, dflt), t)
                if is_sym(dflt, "Inf") and t.base == "real":
                    # Inf is not a constant expression in Fortran
                    line += " = huge(1.0_dp)   ! j2f: Julia Inf"
                elif (re.fullmatch(r"[-+]?[\d.]+(e[-+]?\d+)?(_dp)?|\.true\.|\.false\.|\w+", e.code)
                        or is_constant_expr(e.code)) and not dctx.todos and not dctx.lines:
                    line += f" = {e.code}"
                else:
                    out.append(f"   ! j2f: default {jstr(dflt)} of field {fj} is not a constant")
            out.append(line)
        out.extend(self.binding_lines(st))
        out.append(f"end type {st.fname}")
        return out


# --------------------------------------------------------------------------
# Helpers used by the translator
# --------------------------------------------------------------------------

OPS = {"+", "-", "*", "/", "//", "\\", "^", "÷", "%", "==", "!=", "≠", "<", "<=", "≤", ">",
       ">=", "≥", "===", "!==", "!", "&", "|", "⊻", "xor", ":", "<<", ">>", "~", "√",
       "in", "∈", "∉"}
CMP_OPS = {"==": "==", "!=": "/=", "≠": "/=", "<": "<", "<=": "<=", "≤": "<=", ">": ">",
           ">=": ">=", "≥": ">=", "===": "==", "!==": "/="}
BUILTIN_ALIASES = {"Float64": "float", "Int64": "Int", "Int32": "Int"}


def needs_short_circuit(n):
    """True for a && b or a || b where evaluating b when it is not needed
    could fail: b indexes an array, calls a function, or a tests presence."""
    if is_expr(n, "block"):
        rs = real_stmts(n)
        n = rs[-1] if rs else n
    if not is_expr(n, "&&", "||"):
        return False
    a, b = A(n)
    if needs_short_circuit(a) or needs_short_circuit(b):
        return True
    if any(call_name(x) == "isa" for x in walk(a)):
        return True    # isa(x, T) && x.f: the right side needs select type
    risky = any(is_expr(x, "ref") or (is_expr(x, "call") and call_name(x) not in OPS
                                       and call_name(x) not in ("abs", "sqrt", "min", "max"))
                or field_access(x) for x in walk(b))
    tests_nothing = any(is_sym(x, "nothing") or call_name(x) == "isnothing" for x in walk(a))
    return risky or tests_nothing


def lambda_parts(n):
    """(parameter names, body expression) of an anonymous function whose body
    is a single expression, else None."""
    if not is_expr(n, "->"):
        return None
    ps, body = A(n)
    if is_sym(ps):
        names = [ps["s"]]
    elif is_expr(ps, "tuple") and all(is_sym(p) for p in A(ps)):
        names = [p["s"] for p in A(ps)]
    else:
        return None
    rs = real_stmts(body) if is_expr(body, "block") else [body]
    if len(rs) != 1:
        return None
    e = rs[0]
    if is_expr(e, "return"):
        e = A(e)[0] if A(e) else None
    if e is None or is_expr(e, "=", "for", "while", "local", "global"):
        return None
    return names, e


def local_function_parts(lhs, rhs):
    """g(x) = expr, or function g(x) return expr end, inside a function:
    (name, parameter names, body expression) if the body is one expression."""
    if not is_expr(lhs, "call") or not is_sym(A(lhs)[0]):
        return None
    ps = A(lhs)[1:]
    names = []
    for p in ps:
        if is_sym(p):
            names.append(p["s"])
        elif is_expr(p, "::") and is_sym(A(p)[0]):
            names.append(A(p)[0]["s"])
        else:
            return None
    lp = lambda_parts({"h": "->", "a": [{"h": "tuple", "a": [{"s": n} for n in names]}, rhs]})
    if lp is None:
        return None
    return A(lhs)[0]["s"], lp[0], lp[1]


def substitute(n, mapping):
    """Copy of tree n with symbols replaced by the nodes in mapping."""
    if is_sym(n):
        return mapping.get(n["s"], n)
    if is_expr(n):
        if hd(n) == "->":
            return n
        return {"h": hd(n), "a": [substitute(a, mapping) for a in A(n)]}
    if isinstance(n, dict) and "q" in n:
        return n
    return n


ELEMENTWISE_OPS = {"+", "-", "*", "/", "^", "<", ">", "<=", ">=", "==", "!=", "≤", "≥", "≠",
                   "!", "&", "|", "÷", "%", "===", "!=="}


def dotify(n):
    """Make an expression elementwise, as if written with Julia's dot syntax:
    used when a function body is applied to whole arrays."""
    if not is_expr(n):
        return n
    h, a = hd(n), A(n)
    if h == "call":
        f = a[0]
        args = [dotify(x) for x in a[1:]]
        name = qname(f)
        if name in ELEMENTWISE_OPS:
            op = {"===": "==", "!==": "!="}.get(name, name)
            return {"h": "call", "a": [{"s": "." + op}] + args}
        if name is not None and name.startswith(".") and name[1:] in ELEMENTWISE_OPS:
            return {"h": "call", "a": [f] + args}
        if name in OPS:
            return {"h": "call", "a": [f] + args}
        return {"h": ".", "a": [f, {"h": "tuple", "a": args}]}
    if h in ("&&", "||"):
        return {"h": "call", "a": [{"s": ".&" if h == "&&" else ".|"}] + [dotify(x) for x in a]}
    if h == "if" and len(a) == 3:
        return {"h": "call", "a": [{"s": "ifelse"}] + [dotify(x) for x in a]}
    if h == "comparison":
        out = []
        for k, x in enumerate(a):
            if k % 2 == 1 and is_sym(x) and x["s"] in ELEMENTWISE_OPS:
                out.append({"s": "." + x["s"]})
            else:
                out.append(dotify(x))
        return {"h": "comparison", "a": out}
    if h == "block":
        rs = real_stmts(n)
        if len(rs) == 1:
            return dotify(rs[0])
    if h in ("ref", "."):
        return n
    return {"h": h, "a": [dotify(x) for x in a]}


def do_to_call(n):
    """f(args) do x ... end  ->  f(x -> ..., args)"""
    c, lam = A(n)
    if not is_expr(c, "call"):
        return c
    return {"h": "call", "a": [A(c)[0], lam] + A(c)[1:]}


IO_NAMES = {"io", "stream", "ostream", "out", "fio", "logio", "outio", "iostream"}

HOF_REDUCE = {"sum": "sum", "prod": "product", "maximum": "maxval", "minimum": "minval",
              "any": "any", "all": "all", "count": "count"}
HOF_NAMES = set(HOF_REDUCE) | {"map", "filter", "findall", "findfirst", "findlast", "mapreduce"}


def value_symbols(n):
    """The variable names used in n (field names, as in K.Hs, are not variables)."""
    if is_sym(n):
        yield n["s"]
    elif is_expr(n):
        if hd(n) in ("function", "->"):
            return
        if field_access(n):
            yield from value_symbols(A(n)[0])
            return
        for a in A(n):
            yield from value_symbols(a)


def free_symbols(n, bound):
    return {x for x in value_symbols(n) if x not in bound}


def is_unit_range(t):
    return t is not None and t.base == "derived" and t.dname == "j2f_unit_range"


def is_new_call(n):
    """new(...) or new{T}(...) inside an inner constructor."""
    if not is_expr(n, "call"):
        return False
    f = A(n)[0]
    return is_sym(f, "new") or (is_expr(f, "curly") and is_sym(A(f)[0], "new"))


CONST_INTRINSICS = {"epsilon", "huge", "tiny", "sqrt", "real", "int", "dp", "abs", "min", "max"}


def is_constant_expr(code):
    """Whether Fortran code is a constant expression: numbers, operators and
    intrinsics allowed in one (epsilon(1.0_dp)**2)."""
    code = re.sub(r"\d[\d.]*(e[-+]?\d+)?(_dp)?", "0", code)
    names = set(re.findall(r"[A-Za-z_]\w*", code))
    return names <= CONST_INTRINSICS and re.fullmatch(r"[\w\s.+\-*/(),]*", code) is not None


def base_symbol(n):
    """The variable at the root of x, x[i], x.f, x.f[i] ..."""
    while is_expr(n, "ref", ".") and A(n):
        n = A(n)[0]
    return n["s"] if is_sym(n) else None


def julia_literal_type(n):
    """The Julia type of a literal or a conversion call T(x), if evident."""
    if is_int(n):
        return "Int64"
    if is_expr(n, "call") and is_sym(A(n)[0]) and A(n)[0]["s"] in (
            "Int64", "Int32", "Int16", "Int8", "UInt8", "UInt16", "UInt32", "UInt64",
            "Float64", "Float32", "Int", "UInt"):
        return A(n)[0]["s"]
    if isinstance(n, dict) and "f32" in n:
        return "Float32"
    if is_float(n):
        return "Float64"
    return None


def is_num_literal(n):
    """A number, or a signed number."""
    if is_int(n) or is_float(n):
        return True
    return is_expr(n, "call") and len(A(n)) == 2 and qname(A(n)[0]) in ("-", "+") \
        and (is_int(A(n)[1]) or is_float(A(n)[1]))


def where_param_guess(name):
    """Type for an unbounded type parameter such as T. A heuristic: a name
    like M3T or MT is a real matrix type and V3T or VT a real vector type (as
    Clarabel's cones use); anything else is a real scalar type."""
    if re.fullmatch(r"(M|Mat)\d*T?", name):
        return REAL.r(2)
    if re.fullmatch(r"(V|Vec)\d*T?", name):
        return REAL.r(1)
    if name in ("Ti", "Tind", "Int"):
        return INT    # the index type of SparseMatrixCSC{Tv,Ti}
    return REAL


def type_base_name(n):
    """Name of a type expression without its parameters: Cone{T} -> 'Cone'."""
    if is_sym(n):
        return n["s"]
    if is_expr(n, "curly"):
        return type_base_name(A(n)[0])
    if is_expr(n, "."):
        return qname(n)
    if is_expr(n, "<:") and len(A(n)) == 1:
        return type_base_name(A(n)[0])
    return None


def if_assigned_var(n):
    """x if every branch of if-chain n (with an else) ends with x = ..."""
    names = set()
    node = n
    while True:
        rs = real_stmts(A(node)[1])
        if not rs or not is_expr(rs[-1], "=") or not is_sym(A(rs[-1])[0]):
            return None
        names.add(A(rs[-1])[0]["s"])
        if len(A(node)) < 3:
            return None
        nxt = A(node)[2]
        if is_expr(nxt, "elseif"):
            node = nxt
            continue
        rs = real_stmts(nxt)
        if not rs or not is_expr(rs[-1], "=") or not is_sym(A(rs[-1])[0]):
            return None
        names.add(A(rs[-1])[0]["s"])
        return names.pop() if len(names) == 1 else None


def dict_pairs(n):
    """[(key, value)] of Dict(k1 => v1, ...) or Dict{K,V}(...), else None."""
    if not is_expr(n, "call"):
        return None
    f = A(n)[0]
    if not (is_sym(f, "Dict") or (is_expr(f, "curly") and is_sym(A(f)[0], "Dict"))):
        return None
    pairs = []
    for a in A(n)[1:]:
        if call_name(a) != "=>" or len(A(a)) != 3:
            return None
        pairs.append((A(a)[1], A(a)[2]))
    return pairs if pairs else None


def uniform_scaling(n):
    """True for I, k for k*I or I*k, else None (LinearAlgebra.I)."""
    if is_sym(n, "I"):
        return True
    if call_name(n) == "*" and len(A(n)) == 3:
        if is_sym(A(n)[2], "I"):
            return A(n)[1]
        if is_sym(A(n)[1], "I"):
            return A(n)[2]
    return None


def rewrap_signature(sig, new_call):
    """Signature sig (possibly with where and ::) with its call replaced."""
    if is_expr(sig, "where", "::") and not is_expr(A(sig)[0], "::") or (
            is_expr(sig, "where") and is_expr(A(sig)[0], "call")):
        return {"h": hd(sig), "a": [rewrap_signature(A(sig)[0], new_call)] + A(sig)[1:]}
    return new_call


def rename_callee(sig, name):
    """Signature sig (possibly with where and ::) calling name instead."""
    if is_expr(sig, "where", "::"):
        return {"h": hd(sig), "a": [rename_callee(A(sig)[0], name)] + A(sig)[1:]}
    if is_expr(sig, "call"):
        return {"h": "call", "a": [{"s": name}] + A(sig)[1:]}
    return sig


def static_path(n):
    """A path known at translation time: a string, joinpath of strings and
    @__DIR__ (the including file's directory), else None."""
    if is_str(n):
        return n
    if is_expr(n, "macrocall") and qname(A(n)[0]) == "@__DIR__":
        return "."
    if is_expr(n, "macrocall") and qname(A(n)[0]) == "@raw_str":
        strs = [x for x in A(n)[1:] if is_str(x)]
        return strs[0] if strs else None
    if call_name(n) == "joinpath":
        parts = [static_path(x) for x in A(n)[1:]]
        if None in parts:
            return None
        return "/".join(x for x in parts if x != ".") or "."
    return None


def let_statements(ctx, n):
    """The statements of 'let x = a, y ... body end' with the bound names
    renamed (a let block makes new local variables)."""
    binds = A(n)[0]
    items = A(binds) if is_expr(binds, "block") else ([binds] if binds is not None else [])
    mapping, out = {}, []
    k = getattr(ctx, "n_let", 0)
    for b in items:
        if is_line(b):
            continue
        if is_expr(b, "=") and is_sym(A(b)[0]):
            k += 1
            new = f"{A(b)[0]['s']}_let{k}"
            out.append({"h": "=", "a": [{"s": new}, substitute(A(b)[1], mapping)]})
            mapping[A(b)[0]["s"]] = {"s": new}
        elif is_sym(b):
            k += 1
            new = f"{b['s']}_let{k}"
            mapping[b["s"]] = {"s": new}
    ctx.n_let = k
    body = substitute(A(n)[1], mapping)
    return out + (A(body) if is_expr(body, "block") else [body])


def drop_kwsplat(body, name):
    """f(...; kwargs...): the translation takes no extra keyword arguments, so
    isempty(kwargs) is true and kwargs... passed on is dropped."""
    def fix(n):
        if isinstance(n, list):
            return [fix(x) for x in n]
        if not isinstance(n, dict) or "h" not in n:
            return n
        if call_name(n) == "isempty" and len(A(n)) == 2 and is_sym(A(n)[1], name):
            return True
        a = []
        for x in A(n):
            if is_expr(x, "parameters"):
                x = {"h": "parameters", "a": [y for y in A(x) if not (is_expr(y, "...") and is_sym(A(y)[0], name))]}
                if not A(x):
                    continue
            a.append(fix(x))
        return {**n, "a": a}
    return fix(body)


def make_param(a, keyword=False):
    default = None
    if is_expr(a, "kw"):
        a, default = A(a)
    if is_sym(a):
        return Param(a["s"], None, default, keyword)
    if is_expr(a, "::"):
        if len(A(a)) == 2 and is_sym(A(a)[0]):
            return Param(A(a)[0]["s"], A(a)[1], default, keyword)
        if len(A(a)) == 1:
            return Param("unused_" + jstr(A(a)[0]).replace("{", "_").replace("}", ""), A(a)[0], default, keyword)
    if is_expr(a, "...") and not keyword and is_sym(A(a)[0]):
        # f(xs...): the extra arguments as one array
        prm = Param(A(a)[0]["s"], None, default, keyword)
        prm.vararg = True
        return prm
    return None


def is_function_lhs(n):
    if is_expr(n, "where"):
        return is_function_lhs(A(n)[0])
    if is_expr(n, "::"):
        return is_function_lhs(A(n)[0])
    return is_expr(n, "call") and (is_sym(A(n)[0]) or is_expr(A(n)[0], "curly", ".")
                                   or (is_expr(A(n)[0], "::") and len(A(A(n)[0])) == 2))


def field_access(n):
    return is_expr(n, ".") and len(A(n)) == 2 and isinstance(A(n)[1], dict) and "q" in A(n)[1]


def is_simple_designator(code):
    """True for a variable designator: name, then any of %component and
    (subscripts), where subscripts may contain nested parentheses."""
    m = re.match(r"[A-Za-z]\w*", code)
    if not m:
        return False
    k = m.end()
    while k < len(code):
        if code[k] == "%":
            m = re.match(r"%[A-Za-z]\w*", code[k:])
            if not m:
                return False
            k += m.end()
        elif code[k] == "(":
            depth = 0
            in_str = None
            while k < len(code):
                c = code[k]
                if in_str:
                    if c == in_str:
                        in_str = None
                elif c in "\"'":
                    in_str = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            if depth != 0:
                return False
            k += 1
        else:
            return False
    return True


def has_call(n):
    if n is None:
        return False
    return any(is_expr(x, "call") and call_name(x) not in OPS for x in walk(n))


def convert_to(e, t, explicit=False):
    """Convert expression e to type t where Fortran needs it."""
    if t is None or not t.known or not e.ty.known:
        return e
    if t.base == "real" and e.ty.base in ("integer", "logical"):
        return as_real(e)
    if t.base == "integer" and e.ty.base == "real" and explicit:
        return E(f"int({e.code}{ik_arg()})", INT.r(e.ty.rank))
    if t.base == "complex" and e.ty.base in ("real", "integer"):
        return E(f"cmplx({e.code}, kind=dp)", CPLX.r(e.ty.rank))
    if t.base == "logical" and e.ty.base == "integer" and explicit:
        return E(f"({e.code} /= 0)", LOG)
    return e


def decl_line(ty, name, intent=None, optional=False, dummy=False, alloc=False, component=False):
    t = ty.decl(dummy=dummy)
    attrs = [t]
    if ty.base == "character" and component:
        attrs = ["character(len=:), allocatable"]
    if intent:
        attrs.append(f"intent({intent})")
    if optional:
        attrs.append("optional")
    dims = ""
    if ty.rank > 0:
        dims = "(" + ",".join([":"] * ty.rank) + ")"
        if alloc or (not dummy):
            if "allocatable" not in attrs[0]:
                attrs.append("allocatable")
    elif alloc and "allocatable" not in attrs[0]:
        attrs.append("allocatable")      # a scalar that may be unallocated (nothing)
    return f"{', '.join(attrs)} :: {name}{dims}"


def add_implicit_return(body, top=False):
    """Turn the value of the last expression of a function into a return."""
    stmts = A(body) if is_expr(body, "block") else None
    if stmts is None:
        return
    idx = [k for k, s in enumerate(stmts) if not is_line(s)]
    if not idx:
        return
    k = idx[-1]
    s = stmts[k]
    if is_expr(s, "return"):
        return
    if is_expr(s, "if", "elseif"):
        add_implicit_return_if(s)
        return
    if is_expr(s, "block", "let"):
        add_implicit_return(s if is_expr(s, "block") else A(s)[1])
        return
    if is_expr(s, "macrocall"):
        return
    if is_value_expr(s):
        stmts[k] = {"h": "return", "a": [s]}


def add_implicit_return_if(n):
    a = A(n)
    for k in range(1, len(a)):
        b = a[k]
        if is_expr(b, "elseif"):
            add_implicit_return_if(b)
        elif is_expr(b, "if"):
            # nested ternary in an else branch
            add_implicit_return_if(b)
        elif is_expr(b, "block"):
            add_implicit_return(b)
        elif is_value_expr(b):
            a[k] = {"h": "block", "a": [{"h": "return", "a": [b]}]}


def is_value_expr(s):
    if is_sym(s, "nothing") or s is None:
        return False
    if is_sym(s) or is_int(s) or is_float(s) or is_str(s) or isinstance(s, bool):
        return True
    if isinstance(s, dict) and ("q" in s or "c" in s):
        return True     # :symbol or 'c'
    if not is_expr(s):
        return False
    h = hd(s)
    if h == "call":
        name = call_name(s) or ""
        return not (name in STATEMENT_CALLS or name.endswith("!"))
    if h in ("&&", "||"):
        last = A(s)[1]
        if is_expr(last, "return", "break", "continue") or call_name(last) in ("error", "throw"):
            return False
        return True
    return h in ("tuple", "ref", ".", "vect", "comparison", "vcat", "hcat", "comprehension",
                 "'", "string", "curly")


def index_rank_hint(body, name):
    """If an untyped parameter is indexed in the body, guess its rank."""
    r = 0
    for x in walk(body):
        if is_expr(x, "ref") and is_sym(A(x)[0], name):
            r = max(r, len(A(x)) - 1)
        if call_name(x) in ("length", "eachindex", "size", "sum", "maximum", "minimum") \
                and len(A(x)) > 1 and is_sym(A(x)[1], name):
            r = max(r, 1)
    return r


def used_as_index(body, name):
    """True if variable name (or an element of it) is used as an array index
    or a loop bound: then it is an integer."""
    def mentions(e):
        # name or name[...] at the top of an integer-ish expression
        if is_sym(e, name):
            return True
        if is_expr(e, "ref") and is_sym(A(e)[0], name):
            return True
        if is_expr(e, "call") and call_name(e) in ("+", "-", ":", "min", "max"):
            return any(mentions(a) for a in A(e)[1:])
        return False
    for x in walk(body):
        if is_expr(x, "ref"):
            if any(mentions(i) for i in A(x)[1:]):
                return True
        if is_expr(x, "for"):
            spec = A(x)[0]
            specs = real_stmts(spec) if is_expr(spec, "block") else [spec]
            for sp in specs:
                if is_expr(sp, "=") and call_name(A(sp)[1]) == ":":
                    if any(mentions(a) for a in A(A(sp)[1])[1:]):
                        return True
    return False


def lhs_base(n):
    """Base symbol of an assignment target and whether it mutates (vs rebinds)."""
    if is_sym(n):
        return n["s"], False
    if is_expr(n, "ref", "."):
        b, _ = lhs_base(A(n)[0])
        return b, True
    if is_expr(n, "::"):
        return lhs_base(A(n)[0])
    return None, False


def mutation_info(body, tr):
    mutated, rebound, grown = set(), set(), set()
    for x in walk(body):
        h = hd(x)
        if h in ("=", "+=", "-=", "*=", "/=", "^=", "÷="):
            targets = A(A(x)[0]) if is_expr(A(x)[0], "tuple") else [A(x)[0]]
            for t in targets:
                b, mut = lhs_base(t)
                if b:
                    (mutated if mut else rebound).add(b)
        elif h and h.startswith(".") and h.endswith("=") and len(h) >= 2:
            b, _ = lhs_base(A(x)[0])
            if b:
                mutated.add(b)
        elif h == "call":
            name = call_name(x) or ""
            pos, _ = split_call_args(x)
            if name in tr.procs:
                for m in tr.procs[name]:
                    prms = [p for p in m.params if not p.keyword]
                    for k, a in enumerate(pos):
                        if k < len(prms) and m.intents.get(prms[k].jname) == "inout":
                            b, _ = lhs_base(a)
                            if b:
                                mutated.add(b)
                        if k < len(prms) and prms[k].jname in m.grown:
                            b, _ = lhs_base(a)
                            if b:
                                grown.add(b)
            elif name in MUTATED_ARG and len(pos) > MUTATED_ARG[name]:
                b, _ = lhs_base(pos[MUTATED_ARG[name]])
                if b:
                    mutated.add(b)
                    grown.add(b)
            elif name.endswith("!") and name not in OPS and name != ".!" and pos:
                b, _ = lhs_base(pos[0])
                if b:
                    mutated.add(b)
                    if name in GROWING_BUILTINS:
                        grown.add(b)
            if name in ("mul!",) and pos:
                b, _ = lhs_base(pos[0])
                if b:
                    mutated.add(b)
    # a loop variable bound to the elements of an array (for s in shapes) is
    # an alias: changing an element through it changes the array
    aliases = loop_aliases(body)
    changed = True
    while changed:
        changed = False
        for var, target in aliases:
            if var in mutated and target not in mutated:
                mutated.add(target)
                changed = True
    return mutated, rebound, grown


def alias_source(s):
    """The aliased value of an alias statement y = x / view(x, ...) / @view."""
    while is_expr(s, "macrocall"):
        rest = [a for a in A(s)[1:] if not is_line(a)]
        s = rest[-1] if rest else s
    if not is_expr(s, "="):
        return None
    rhs = A(s)[1]
    return rhs if (is_sym(rhs) or field_access(rhs)) else None


def compared_with_nothing(body, name):
    """True if the body tests name === nothing (or !==, ==, !=, isnothing)."""
    for x in walk(body):
        if is_expr(x, "call") and call_name(x) in ("===", "!==", "==", "!=", "≠") and len(A(x)) == 3:
            a, b = A(x)[1], A(x)[2]
            if (is_sym(a, name) and is_sym(b, "nothing")) or (is_sym(b, name) and is_sym(a, "nothing")):
                return True
        if call_name(x) == "isnothing" and len(A(x)) == 2 and is_sym(A(x)[1], name):
            return True
        if is_expr(x, "comparison"):
            items = A(x)
            if any(is_sym(t, name) for t in items) and any(is_sym(t, "nothing") for t in items):
                return True
    return False


def ternary_to_if(lhs, n):
    """x = c ? a : b  ->  if c; x = a; else; x = b; end (nested ternaries too)."""
    a = A(n)
    out = [a[0], {"h": "block", "a": [{"h": "=", "a": [lhs, a[1]], "synth": True}]}]
    if len(a) > 2:
        e = a[2]
        if is_expr(e, "if", "elseif"):
            out.append(ternary_to_if(lhs, e) if is_expr(e, "if") else e)
        else:
            out.append({"h": "block", "a": [{"h": "=", "a": [lhs, e], "synth": True}]})
    return {"h": "if", "a": out}


def expand_tuple_assignments(stmts):
    """(a, b) = (x, y) -> a = x; b = y, when no right side uses a left-side
    name (then the order does not matter)."""
    out = []
    for s in stmts:
        if is_expr(s, "=") and is_expr(A(s)[0], "tuple") and is_expr(A(s)[1], "tuple") \
                and len(A(A(s)[0])) == len(A(A(s)[1])) and all(is_sym(t) for t in A(A(s)[0])):
            names = {t["s"] for t in A(A(s)[0])}
            if not any(x in names for r in A(A(s)[1]) for x in value_symbols(r)):
                out.extend({"h": "=", "a": [t, r]} for t, r in zip(A(A(s)[0]), A(A(s)[1])))
                continue
        out.append(s)
    return out


def assignment_count(body, name):
    """Number of statements that assign to (rebind) variable name."""
    n = 0
    for x in walk(body):
        if is_expr(x, "=") and is_expr(A(x)[0], "tuple") and is_expr(A(x)[1], "tuple"):
            for t in A(A(x)[0]):
                if is_sym(t, name):
                    n += 1
            continue
        if is_expr(x, "=", "+=", "-=", "*=", "/=", "^=", "÷=", "local", "global"):
            targets = A(A(x)[0]) if is_expr(A(x)[0], "tuple") else [A(x)[0]]
            if hd(x) in ("local", "global"):
                targets = A(x)
            for t in targets:
                if is_expr(t, "::"):
                    t = A(t)[0]
                if is_sym(t, name):
                    n += 1
        elif is_expr(x, "for"):
            spec = A(x)[0]
            specs = real_stmts(spec) if is_expr(spec, "block") else [spec]
            for sp in specs:
                if is_expr(sp, "=", "in") and any(is_sym(t, name) for t in walk(A(sp)[0])):
                    n += 1
    return n


def loop_aliases(body):
    """(alias, array variable) pairs: element loop variables, and variables
    assigned a view of an array or the array itself (which share its memory)."""
    out = []
    for x in walk(body):
        if is_expr(x, "=") and is_sym(A(x)[0]):
            rhs = A(x)[1]
            if call_name(rhs) == "view" and len(A(rhs)) >= 2:
                rhs = A(rhs)[1]
            elif is_expr(rhs, "macrocall") and (qname(A(rhs)[0]) or "") == "@view":
                rest = [a for a in A(rhs)[1:] if not is_line(a)]
                rhs = rest[-1] if rest else rhs
            b, _ = lhs_base(rhs) if (is_sym(rhs) or is_expr(rhs, "ref", ".")) else (None, False)
            if b:
                out.append((A(x)[0]["s"], b))
            continue
        if is_expr(x, "macrocall") and (qname(A(x)[0]) or "") == "@views":
            rest = [a for a in A(x)[1:] if not is_line(a)]
            if rest and is_expr(rest[-1], "=") and is_sym(A(rest[-1])[0]):
                b, _ = lhs_base(A(rest[-1])[1])
                if b:
                    out.append((A(rest[-1])[0]["s"], b))
        if not is_expr(x, "for"):
            continue
        spec = A(x)[0]
        specs = real_stmts(spec) if is_expr(spec, "block") else [spec]
        for sp in specs:
            if not is_expr(sp, "=", "in"):
                continue
            var, it = A(sp)
            if is_sym(var):
                b, _ = lhs_base(it)
                if b:
                    out.append((var["s"], b))
            elif is_expr(var, "tuple") and call_name(it) in ("zip", "enumerate"):
                arrs = A(it)[1:]
                vs = A(var)[1:] if call_name(it) == "enumerate" else A(var)
                for v, arr in zip(vs, arrs):
                    b, _ = lhs_base(arr)
                    if is_sym(v) and b:
                        out.append((v["s"], b))
    return out


# --------------------------------------------------------------------------
# Integer kinds (64-bit integers): a pass over the generated code
# --------------------------------------------------------------------------

# intrinsics whose integer result has the default kind (without kind=)
DEFAULT_INT_FUNCS = {"size", "len", "len_trim", "index", "scan", "verify", "count", "iachar",
                     "ichar", "lbound", "ubound", "maxloc", "minloc", "findloc", "popcnt", "leadz",
                     "trailz", "command_argument_count", "shape", "kind", "digits", "range",
                     "precision", "rank", "bit_size", "int", "nint", "floor", "ceiling", "exponent",
                     "selected_int_kind", "selected_real_kind"}
# intrinsics whose result has the kind of their first argument
KIND_OF_FIRST = {"reshape", "transpose", "spread", "pack", "unpack", "cshift", "eoshift", "maxval",
                 "minval", "sum", "product", "abs", "matmul", "dot_product", "merge"}
# intrinsics whose integer arguments must have one kind
SAME_KIND_FUNCS = {"mod", "modulo", "max", "min", "sign", "dim", "iand", "ior", "ieor", "merge"}


def join_continuations(lines):
    """Statements on one line each (continuations joined), comments kept."""
    out, cur = [], None
    for ln in lines:
        if cur is not None:
            cur += " " + ln.strip().lstrip("&").strip()
        else:
            cur = ln
        if not ln.lstrip().startswith("!") and re.search(r"&\s*$", strip_comment(cur)):
            cur = re.sub(r"\s*&\s*$", "", strip_comment(cur))
            continue
        out.append(cur)
        cur = None
    if cur is not None:
        out.append(cur)
    return out


def strip_comment(ln):
    """ln without a trailing ! comment (not inside a string)."""
    q = None
    for i, c in enumerate(ln):
        if q:
            if c == q:
                q = None
        elif c in "\"'":
            q = c
        elif c == "!":
            return ln[:i].rstrip()
    return ln


def split_args(text):
    """Arguments of an argument list text (without the parentheses)."""
    args, depth, q, cur = [], 0, None, ""
    for c in text:
        if q:
            cur += c
            if c == q:
                q = None
            continue
        if c in "\"'":
            q = c
        elif c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == "," and depth == 0:
            args.append(cur)
            cur = ""
            continue
        cur += c
    args.append(cur)
    return args


def matching(text, i):
    """Index of the bracket closing the one at text[i]."""
    open_c = text[i]
    close_c = ")" if open_c == "(" else "]"
    depth, q = 0, None
    for k in range(i, len(text)):
        c = text[k]
        if q:
            if c == q:
                q = None
            continue
        if c in "\"'":
            q = c
        elif c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
            if depth == 0:
                return k
    return len(text) - 1


def int_class(expr):
    """'D' for an integer expression of the default kind (literals and
    default-kind intrinsics only), 'R' for a real, logical or character one,
    'K' otherwise (it involves variables or functions: integer(ik) if
    integer)."""
    t = expr.strip()
    if not t:
        return "K"
    if re.fullmatch(r"[+-]?\d+", t):
        return "D"
    if re.fullmatch(r"[+-]?\d+_\w+", t):
        return "K"
    if t[0] in "\"'" or re.search(r"\.(true|false|and|or|not|eqv|neqv)\.", t, re.I):
        return "R"
    if t.startswith("[") and matching(t, 0) == len(t) - 1:
        inner = t[1:-1]
        if "::" in inner.split("(")[0]:
            return "K"
        cls = [int_class(a) for a in split_args(inner)]
        return "D" if cls and all(c == "D" for c in cls) else ("R" if "R" in cls else "K")
    classes = []
    i = 0
    while i < len(t):
        c = t[i]
        if c.isspace() or c in "+-*/":
            i += 1
            continue
        if c in "\"'":
            return "R"
        if c == "(":
            j = matching(t, i)
            classes.append(int_class(t[i + 1:j]))
            i = j + 1
            continue
        if c == "[":
            j = matching(t, i)
            classes.append(int_class(t[i:j + 1]))
            i = j + 1
            continue
        mt = re.match(r"\d+(\.\d*)?([eEdD][+-]?\d+)?(_\w+)?|\.\d+([eEdD][+-]?\d+)?(_\w+)?", t[i:])
        if mt and mt.group(0):
            num = mt.group(0)
            classes.append("R" if re.search(r"[.eEdD]|_dp", num) else ("K" if "_" in num else "D"))
            i += len(num)
            continue
        mt = re.match(r"[A-Za-z_]\w*", t[i:])
        if mt:
            name = mt.group(0)
            j = i + len(name)
            while j < len(t) and t[j] == " ":
                j += 1
            if j < len(t) and t[j] == "(":
                k = matching(t, j)
                args = t[j + 1:k]
                if name.lower() in DEFAULT_INT_FUNCS and not re.search(r"\bkind\s*=", args):
                    classes.append("D")
                elif name.lower() in KIND_OF_FIRST and args.strip():
                    classes.append(int_class(split_args(args)[0]))
                elif name.lower() in ("real", "dble", "cmplx", "sqrt", "exp", "log", "sin", "cos", "abs"):
                    classes.append("R" if name.lower() != "abs" else "K")
                else:
                    classes.append("K")
                i = k + 1
                # component of a function result or element: %x
                while i < len(t) and t[i] == "%":
                    mt2 = re.match(r"%\w+", t[i:])
                    i += len(mt2.group(0))
                    if i < len(t) and t[i] == "(":
                        i = matching(t, i) + 1
                continue
            classes.append("K")
            i = j
            while i < len(t) and t[i] == "%":
                mt2 = re.match(r"%\w+", t[i:])
                i += len(mt2.group(0))
                if i < len(t) and t[i] == "(":
                    i = matching(t, i) + 1
            continue
        i += 1
    if "R" in classes:
        return "R"
    if "K" in classes or not classes:
        return "K"
    return "D"


def to_ik(arg):
    """A default-kind integer expression as integer(ik)."""
    lead = arg[:len(arg) - len(arg.lstrip())]
    t = arg.strip()
    if re.fullmatch(r"[+-]?\d+", t):
        return f"{lead}{t}_ik"
    if t.startswith("[") and matching(t, 0) == len(t) - 1:
        return f"{lead}[integer(ik) :: {t[1:-1].strip()}]"
    return f"{lead}int({t}, ik)"


# Julia argument types that the Fortran types stand for exactly, generally,
# or not at all (another precision): which method of a generic to keep
EXACT_TYPES = {"Float64", "Int", "Int64", "ComplexF64", "Bool", "String"}
LOSSY_TYPES = {"Float32", "Float16", "BigFloat", "BigInt", "Int32", "Int16", "Int8", "UInt", "UInt64",
               "UInt32", "UInt16", "UInt8", "Int128", "UInt128", "ComplexF32", "ComplexF16"}


def julia_match_score(proc):
    """How well a method's Julia argument types match Float64/Int arguments."""
    score = 0
    for prm in proc.params:
        if prm.keyword:
            continue
        names = {x["s"] for x in walk(prm.tynode) if is_sym(x)} if prm.tynode is not None else set()
        names |= {(q or "") for q in [qname(x) for x in walk(prm.tynode) if is_expr(x, ".")]} \
            if prm.tynode is not None else set()
        if names & LOSSY_TYPES:
            score -= 10
        elif names & EXACT_TYPES:
            score += 2
        else:
            score += 1
    return score


def dummy_key(lines):
    """(type, rank) of each non-optional dummy argument of a generated
    procedure, in order, or None if the header cannot be read."""
    lines = join_continuations([ln for ln in lines if ln.strip()])
    head = next((ln for ln in lines if re.match(
        r"\s*(?:(?:pure|elemental|recursive|impure|module)\s+)*(function|subroutine)\s+\w+\s*\(", ln, re.I)), None)
    if head is None:
        return None
    m = re.search(r"\(([^)]*)\)", head)
    dummies = [d.strip().lower() for d in m.group(1).split(",") if d.strip()]
    decl = {}
    for ln in lines:
        ln = strip_comment(ln)
        if "::" not in ln or "intent" not in ln.lower() and "procedure" not in ln.lower():
            continue
        spec, names = ln.split("::", 1)
        if "optional" in spec.lower():
            opt = True
        else:
            opt = False
        tspec = re.sub(r",\s*(intent\s*\([^)]*\)|optional|target|value|contiguous|allocatable|pointer)",
                       "", spec.strip(), flags=re.I).lower().replace(" ", "")
        for part in split_args(names):
            nm = re.match(r"\s*(\w+)\s*(\(([^)]*)\))?", part)
            if nm:
                rank = len(split_args(nm.group(3))) if nm.group(3) else 0
                decl[nm.group(1).lower()] = (tspec, rank, opt)
    key = []
    for d in dummies:
        if d not in decl:
            return None
        if not decl[d][2]:
            key.append(decl[d][:2])
    return tuple(key)


def int_signatures(texts):
    """{name: [(dummy names, set of integer dummies, passed-object?)]} for
    every procedure in the generated texts, with type-bound bindings and
    generic interfaces mapped to their specific procedures."""
    procs, bindings, generics = {}, {}, {}
    for lines in texts:
        lines = join_continuations(lines)
        k = 0
        while k < len(lines):
            ln = strip_comment(lines[k])
            mt = re.match(r"\s*(?:(?:pure|elemental|recursive|impure|module)\s+)*(function|subroutine)\s+(\w+)"
                          r"\s*\(([^)]*)\)", ln, re.I)
            if mt and not re.match(r"\s*end\b", ln, re.I):
                kind, name, dummies = mt.group(1), mt.group(2).lower(), [
                    d.strip().lower() for d in mt.group(3).split(",") if d.strip()]
                ints = set()
                j = k + 1
                while j < len(lines) and not re.match(rf"\s*end\s+{kind}\b", lines[j], re.I):
                    d = strip_comment(lines[j])
                    m2 = re.match(r"\s*integer\s*\(\s*ik\s*\)[^:]*::(.*)", d, re.I)
                    if m2:
                        for part in split_args(m2.group(1)):
                            nm = re.match(r"\s*(\w+)", part)
                            if nm:
                                ints.add(nm.group(1).lower())
                    j += 1
                procs[name] = (dummies, ints & set(dummies))
                k = j
                continue
            mt = re.match(r"\s*procedure\s*::\s*(\w+)\s*=>\s*(\w+)", ln, re.I)
            if mt:
                bindings.setdefault(mt.group(1).lower(), []).append(mt.group(2).lower())
            mt = re.match(r"\s*interface\s+(\w+)\s*$", ln, re.I)
            if mt:
                g = mt.group(1).lower()
                j = k + 1
                while j < len(lines) and not re.match(r"\s*end\s+interface", lines[j], re.I):
                    m2 = re.match(r"\s*module\s+procedure\s+(.*)", lines[j], re.I)
                    if m2:
                        generics.setdefault(g, []).extend(x.strip().lower() for x in m2.group(1).split(","))
                    j += 1
                k = j
            k += 1
    sigs = {}
    for name, sig in procs.items():
        sigs.setdefault(name, []).append((sig[0], sig[1], False))
    for g, specs in generics.items():
        for sp in specs:
            if sp in procs:
                sigs.setdefault(g, []).append((procs[sp][0], procs[sp][1], False))
    for b, specs in bindings.items():
        for sp in specs:
            if sp in procs:
                sigs.setdefault("%" + b, []).append((procs[sp][0], procs[sp][1], True))
    return sigs


def fix_args(name, args, sigs):
    """Arguments of a call of name with default-kind integers given to
    integer(ik) dummies converted."""
    specs = sigs.get(name)
    if not specs:
        return args
    out = []
    for k, a in enumerate(args):
        mt = re.match(r"(\s*)(\w+)(\s*=)(?!=)(.*)$", a, re.S)
        if mt:
            kwname = mt.group(2).lower()
            is_int = any(kwname in ints for _, ints, _ in specs)
            if is_int and int_class(mt.group(4)) == "D":
                a = mt.group(1) + mt.group(2) + mt.group(3) + to_ik(mt.group(4))
        else:
            is_int = False
            for dummies, ints, passed in specs:
                pos = k + (1 if passed else 0)
                if pos < len(dummies) and dummies[pos] in ints:
                    is_int = True
            if is_int and int_class(a) == "D":
                a = to_ik(a)
        out.append(a)
    return out


def fix_same_kind(name, args):
    """mod/max/min/...: when integer arguments mix kinds, the default-kind ones
    as integer(ik)."""
    n = len(args) if name != "merge" else 2
    cls = [int_class(a) for a in args[:n]]
    if "R" in cls or "K" not in cls or "D" not in cls:
        return args
    return [to_ik(a) if k < n and cls[k] == "D" else a for k, a in enumerate(args)]


def fix_text(t, sigs):
    """Statement text t with integer kinds made to match."""
    out, i = [], 0
    while i < len(t):
        c = t[i]
        if c in "\"'":
            j = i + 1
            while j < len(t) and t[j] != c:
                j += 1
            out.append(t[i:j + 1])
            i = j + 1
            continue
        if c == "!":
            out.append(t[i:])
            break
        if c == "[":
            j = matching(t, i)
            inner = t[i + 1:j]
            if "::" in inner.split("(")[0]:
                out.append("[" + fix_text(inner, sigs) + "]")
            else:
                elems = [fix_text(e, sigs) for e in split_args(inner)]
                cls = [int_class(e) for e in elems]
                if "R" not in cls and "D" in cls and "K" in cls:
                    elems = [to_ik(e) if cl == "D" else e for e, cl in zip(elems, cls)]
                out.append("[" + ",".join(elems) + "]")
            i = j + 1
            continue
        mt = re.match(r"[A-Za-z_]\w*", t[i:]) if (c.isalpha() or c == "_") and (
            i == 0 or not (t[i - 1].isalnum() or t[i - 1] in "_.")) else None
        if mt:
            name = mt.group(0)
            j = i + len(name)
            k = j
            while k < len(t) and t[k] == " ":
                k += 1
            if k < len(t) and t[k] == "(":
                e = matching(t, k)
                args = [fix_text(a, sigs) for a in split_args(t[k + 1:e])]
                key = name.lower()
                if i > 0 and t[i - 1] == "%":
                    args = fix_args("%" + key, args, sigs)
                elif key in sigs:
                    args = fix_args(key, args, sigs)
                elif key in SAME_KIND_FUNCS:
                    args = fix_same_kind(key, args)
                elif key == "allocate":
                    # source=0 for an integer array: of its kind
                    args = [re.sub(r"(\bsource\s*=\s*)([+-]?\d+)\s*$", r"\1\2_ik", x) for x in args]
                out.append(name + t[j:k] + "(" + ",".join(args) + ")")
                i = e + 1
                continue
            out.append(name)
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def fix_int_kinds(lines, sigs):
    """The generated lines with integer kinds made to match where Fortran
    needs it (see int_class): calls, mod/max/min/..., array constructors."""
    out = []
    for ln in join_continuations(lines):
        s = ln.lstrip()
        if s.startswith("!") or not s or re.match(r"(?i)(end|contains|implicit|use|module|program|"
                                                   r"submodule|interface|private|public|type\s*::|"
                                                   r"type\s*,)", s):
            out.append(ln)
            continue
        if "::" in strip_comment(ln) and not re.match(r"(?i)\s*(print|write|read|allocate|call)\b", ln) \
                and re.match(r"(?i)\s*(integer|real|logical|complex|character|type|class|procedure)\b", ln):
            # a declaration: only initializers can need it
            out.append(ln)
            continue
        out.append(fix_text(ln, sigs))
    return out

def finish_lines(lines, width=132):
    """Join output lines into text: split long statements with continuations
    and long comments into several comment lines (Fortran's line limit is
    132 characters)."""
    final = []
    for line in lines:
        if len(line) <= width:
            final.append(line)
        elif line.lstrip().startswith("!"):
            ind = line[:len(line) - len(line.lstrip())]
            words = line.lstrip()[1:].split(" ")
            cur = ind + "!"
            for w in words:
                if len(cur) + 1 + len(w) > width and cur.strip() != "!":
                    final.append(cur)
                    cur = ind + "!"
                cur += " " + w if cur.strip() != "!" or w else ""
            final.append(cur)
        else:
            final.extend(wrap_line(line))
    return "\n".join(final) + "\n"


def as_separate_procedure(lines):
    """A procedure's text as a separate module procedure for a submodule:
    'function f' -> 'module function f'."""
    out = list(lines)
    for k, ln in enumerate(out):
        m = re.match(r"(\s*)((?:pure |elemental )*)(function|subroutine)\b(.*)", ln)
        if m:
            out[k] = f"{m.group(1)}{m.group(2)}module {m.group(3)}{m.group(4)}"
            break
    return out


def rename_in_lines(lines, old, new):
    pat = re.compile(rf"(?<![%\w]){re.escape(old)}(?!\w)", re.IGNORECASE)
    out = []
    for ln in lines:
        if ln.lstrip().startswith("!"):
            out.append(ln)
            continue
        out.append(replace_outside_strings(ln, pat, new))
    return out


def replace_outside_strings(line, pat, new):
    parts = re.split(r'("(?:[^"]|"")*"|\'(?:[^\']|\'\')*\')', line)

    def sub(m):
        # a keyword argument name (f(name=x)) is not a variable
        before = m.string[:m.start()].rstrip()
        if before.endswith(("(", ",")) and re.match(r"\s*=(?!=)", m.string[m.end():]):
            return m.group(0)
        return new
    for k in range(0, len(parts), 2):
        parts[k] = pat.sub(sub, parts[k])
    return "".join(parts)


def wrap_call(head, args, paren_args=True, single=False):
    if paren_args:
        return f"{head}({', '.join(args)})"
    return f"{head} {', '.join(args)}"


def wrap_list(codes):
    return "[" + ", ".join(codes) + "]"


def wrap_line(line, width=100):
    """Split a long Fortran line with & continuations, outside strings."""
    if len(line) <= width:
        return [line]
    indent = len(line) - len(line.lstrip())
    pieces = []
    cur = ""
    in_str = None
    last_break = -1
    out = []
    i = 0
    s = line
    start = 0
    while len(s) - start > width:
        # find a break point (after ", ") before width, not inside a string
        in_str = None
        best = -1
        for k in range(start, min(len(s), start + width)):
            c = s[k]
            if in_str:
                if c == in_str:
                    in_str = None
            elif c in "\"'":
                in_str = c
            elif c == "," and k + 1 < len(s) and s[k + 1] == " ":
                best = k + 1
            elif c == " " and k > start + indent + 10 and s[k - 1] in "+-*/" and best < 0:
                best = k
            elif c == " " and k > start + indent + 10 and re.search(r"\.(and|or|eqv|neqv)\.$", s[start:k]):
                best = k     # after a logical operator
        if best <= start + indent:
            break
        out.append(s[start:best].rstrip() + " &")
        start = best
        s = s[:start] + " " * (indent + 3) + s[start:].lstrip()
    out.append(s[start:])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Partial Julia to Fortran translator")
    ap.add_argument("source", help="Julia source file")
    ap.add_argument("-o", "--output", help="Fortran output file (default: <source>.f90)")
    ap.add_argument("--julia", help="path to the julia executable")
    ap.add_argument("--stdout", action="store_true", help="write the Fortran code to stdout")
    ap.add_argument("--debug", action="store_true", help="stop at the first internal error")
    ap.add_argument("--only", action="append", default=[], metavar="GLOB",
                    help="translate only included files matching GLOB (relative to the "
                         "main file's folder, or a file name); may be repeated")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="skip included files matching GLOB; may be repeated")
    ap.add_argument("--infer", nargs="?", const="", metavar="SCRIPT",
                    help="run SCRIPT (default: the source file itself) in Julia and use the "
                         "concrete types Julia inferred for the methods it called; this "
                         "executes the code")
    ap.add_argument("--split", metavar="DIR",
                    help="write one Fortran file per Julia file into DIR: a module with the "
                         "types, constants and procedure interfaces, and a submodule per "
                         "Julia file with its procedures (plus main.f90 for top-level code)")
    ap.add_argument("--prune", action="store_true",
                    help="keep only the procedures the top-level code calls, directly or "
                         "through others (to use part of a package whose translation does not "
                         "all compile)")
    ap.add_argument("--drop", action="append", default=[], metavar="PROC",
                    help="leave the Fortran procedure PROC (a specific of a generic, such as a "
                         "method for complex arguments that does not compile) out of its generic "
                         "interface; with --prune it is then not translated; may be repeated")
    ap.add_argument("--int32", action="store_true",
                    help="translate Julia Int as default integer instead of a 64-bit integer(ik)")
    ap.add_argument("--real-kind", choices=sorted(REAL_KINDS), default="double",
                    help="kind of real(dp) (Julia Float64 maps to double)")
    ap.add_argument("--replace", action="append", default=[], metavar="NAME=PROC",
                    help="call the Fortran procedure PROC (e.g. a helper such as j2f_amd) "
                         "wherever the Julia function NAME is called, and do not translate "
                         "NAME; may be repeated")
    args = ap.parse_args(argv)
    julia = find_julia(args.julia)
    tr = Translator(julia, Path(args.source))
    tr.debug = args.debug
    tr.only = args.only
    tr.exclude = args.exclude
    tr.prune = args.prune
    tr.drop = {d.lower() for d in args.drop}
    tr.real_kind = args.real_kind
    tr.int64 = not args.int32
    tr.replace = dict(r.split("=", 1) for r in args.replace)
    tr.split = bool(args.split)
    if args.infer is not None:
        tr.infer_script = args.infer or args.source
    code = tr.translate()
    if args.split:
        d = Path(args.split)
        d.mkdir(parents=True, exist_ok=True)
        for name, text in code.items():
            (d / name).write_text(text, encoding="utf-8")
        print(f"wrote {len(code)} files to {d} ({tr.n_todo} TODO marks); compile in this order: "
              + " ".join(code), file=sys.stderr)
        return 0
    if args.stdout:
        sys.stdout.write(code)
    else:
        out = Path(args.output) if args.output else Path(args.source).with_suffix(".f90")
        out.write_text(code, encoding="utf-8")
        print(f"wrote {out} ({tr.n_todo} TODO marks)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
