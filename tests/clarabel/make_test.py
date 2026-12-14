#!/usr/bin/env python3
"""make_test.py -- check translated Clarabel (and QDLDL) code against Julia.

Each test is built as build/clarabel_test/<name>.jl from
  * header.jl (the few definitions Clarabel's files expect from the rest of
    the package), for the cone tests,
  * definitions copied from the Clarabel source (cone structs, math helpers),
  * include()s of the package files under test,
  * a driver (driver*.jl) that calls the code on fixed data and prints,
then run with Julia, translated with julia_to_fortran.py, compiled and run,
and all printed numbers are compared (as run_tests.py does).

Tests:
  cone_test    Clarabel's nonnegative and second-order cone operations
  cone3d_test  Clarabel's exponential and power cone operations
  kkt_test     Clarabel's assembly of the sparse KKT matrix and its index maps,
               for a nonnegative and a (sparsely expanded) second-order cone
  kktsolve_test  Clarabel's composite cone operations and its direct LDL KKT
               solver (with QDLDL): scale, assemble, factor, solve, refine
  solver_test  Clarabel's interior point solver (setup! and solve!) on a QP
               and an LP with zero, nonnegative and second-order cones
  qdldl_test   the QDLDL package (sparse LDL' factorization) that Clarabel
               uses for its KKT systems: factor, solve, update and refactor,
               dynamic regularization. Its Julia side needs AMD and QDLDL
               installed: it runs in the environment tests/env (create it
               with tests/env/setup.jl).

Usage:
  python tests/clarabel/make_test.py path/to/Clarabel.jl/src
         [--qdldl-src path/to/QDLDL.jl/src] [--infer] [--only NAME]
"""

import argparse
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import julia_to_fortran as j2f  # noqa: E402
import run_tests  # noqa: E402

def skip(*heads):
    """Edits that mark the definitions starting with heads '# j2f: skip'
    (Julia still runs them; the translator leaves them out)."""
    return [(h, "# j2f: skip\n" + h) for h in heads]


KKT_DIRECTLDL = [
    ("clarabel", "kktsolvers/kktsolver_defaults.jl", skip(
        "function kktsolver_linear_solver_info")),
    # the LDL solver is chosen from a Symbol setting by dispatch on Val
    # types: QDLDL is used directly instead
    ("clarabel", "kktsolvers/direct-ldl/directldl_defaults.jl", skip(
        "function ldlsolver_constructor", "function ldlsolver_matrix_shape",
        "function ldlsolver_is_available", "function linear_solver_info")),
    ("clarabel", "kktsolvers/direct-ldl/directldl_qdldl.jl", [
        ("import QDLDL\n", "")] + skip(
        "ldlsolver_constructor(::Val{:qdldl})", "ldlsolver_matrix_shape(::Val{:qdldl})",
        "ldlsolver_is_available(::Val{:qdldl})", "function linear_solver_info")),
    ("clarabel", "kktsolvers/kktsolver_directldl.jl", [
        ("(kktshape, ldlsolverT) = get_ldlsolver_config(settings)",
         "kktshape = :triu"),
        ("ldlsolver = ldlsolverT{T}(KKT,Dsigns,settings)",
         "ldlsolver = QDLDLDirectLDLSolver{T}(KKT,Dsigns,settings)")] + skip(
        "function get_ldlsolver_config", "function kktsolver_linear_solver_info"))]


# each test: header files, (source, file, names of top-level definitions
# to copy), (source, file[, edits]) to include (with edits, a changed copy), the driver, and translator options
CASES = {
    "cone_test": dict(
        header=["header.jl"],
        copied=[("clarabel", "cones/cone_types.jl", ["NonnegativeCone", "SecondOrderConeSparseData",
                                                     "SecondOrderCone"]),
                ("clarabel", "utils/mathutils.jl", ["logsafe", "dot_shifted", "sumsq",
                                                    "norm_shifted"])],
        included=[("clarabel", "cones/coneops_symmetric_common.jl"),
                  ("clarabel", "cones/coneops_nncone.jl"),
                  ("clarabel", "cones/coneops_socone.jl")],
        driver="driver.jl"),
    "cone3d_test": dict(
        header=["header.jl", "header3d.jl"],
        copied=[("clarabel", "cones/cone_types.jl", ["ExponentialCone", "PowerCone"]),
                ("clarabel", "utils/mathutils.jl", ["logsafe", "dot_shifted", "triangular_number",
                                                    "pack_triu", "cholesky_3x3_explicit_factor!",
                                                    "cholesky_3x3_explicit_solve!"])],
        included=[("clarabel", "cones/coneops_nonsymmetric_common.jl"),
                  ("clarabel", "cones/coneops_expcone.jl"),
                  ("clarabel", "cones/coneops_powcone.jl")],
        driver="driver3d.jl"),
    "kkt_test": dict(
        header=["header.jl", "header_kkt.jl"],
        copied=[("clarabel", "cones/cone_types.jl", ["NonnegativeCone", "SecondOrderConeSparseData",
                                                     "SecondOrderCone", "GenPowerConeData",
                                                     "GenPowerCone"]),
                ("clarabel", "utils/mathutils.jl", ["logsafe", "dot_shifted", "sumsq",
                                                    "norm_shifted", "triangular_number", "mean"]),
                # the generalized power cone's size and structure only: its
                # other operations need the nonsymmetric cone code
                ("clarabel", "cones/coneops_genpowcone.jl", ["dim1", "dim2", "dim", "degree", "numel",
                                                             "is_sparse_expandable", "is_symmetric",
                                                             "Hs_is_diagonal"])],
        included=[("clarabel", "cones/coneops_defaults.jl"),
                  ("clarabel", "cones/coneops_symmetric_common.jl"),
                  ("clarabel", "cones/coneops_nncone.jl"),
                  ("clarabel", "cones/coneops_socone.jl"),
                  ("clarabel", "utils/csc_assembly.jl"),
                  ("clarabel", "kktsolvers/direct-ldl/directldl_datamaps.jl"),
                  ("clarabel", "kktsolvers/direct-ldl/directldl_kkt_assembly.jl")],
        driver="driver_kkt.jl",
        project="tests/env"),
    "kktsolve_test": dict(
        header=["header.jl", "header_kkt.jl", "header_kktsolve.jl"],
        copied=[("clarabel", "cones/cone_types.jl", ["NonnegativeCone", "SecondOrderConeSparseData",
                                                     "SecondOrderCone", "GenPowerConeData",
                                                     "GenPowerCone"]),
                ("clarabel", "utils/mathutils.jl", ["logsafe", "dot_shifted", "sumsq",
                                                    "norm_shifted", "triangular_number", "mean"]),
                ("clarabel", "cones/coneops_genpowcone.jl", ["dim1", "dim2", "dim", "degree", "numel",
                                                             "is_sparse_expandable", "is_symmetric",
                                                             "Hs_is_diagonal"])],
        included=[("qdldl", "QDLDL.jl"),
                  ("clarabel", "cones/coneops_defaults.jl"),
                  ("clarabel", "cones/coneops_symmetric_common.jl"),
                  ("clarabel", "cones/coneops_nncone.jl"),
                  ("clarabel", "cones/coneops_socone.jl"),
                  ("clarabel", "cones/coneops_compositecone.jl"),
                  ("clarabel", "utils/csc_assembly.jl"),
                  ("clarabel", "kktsolvers/direct-ldl/directldl_datamaps.jl"),
                  ("clarabel", "kktsolvers/direct-ldl/directldl_kkt_assembly.jl")]
                 + KKT_DIRECTLDL,
        driver="driver_kktsolve.jl",
        project="tests/env",
        options={"replace": {"_get_amd_ordering": "j2f_amd"}}),
    "solver_test": dict(
        header=["header_solver.jl"],
        copied=[],
        included=[("qdldl", "QDLDL.jl"),
                  ("clarabel", "utils/mathutils.jl"),
                  ("clarabel", "utils/csc_assembly.jl"),
                  ("clarabel", "cones/cone_api.jl"),
                  ("clarabel", "cones/cone_types.jl", skip(
                      "@inline function CONE3D_M3T_TYPE", "@inline function CONE3D_V3T_TYPE")),
                  ("clarabel", "cones/cone_dispatch.jl", skip(
                      "function _make_conetype_concrete(::Type{PowerCone}",
                      "function _make_conetype_concrete(::Type{ExponentialCone}",
                      "_make_conetype_concrete(conetype,T::Type)", "function _conedispatch")),
                  # the count of cones of each type (a Dict of types) is only
                  # for printing: left out
                  ("clarabel", "cones/compositecone_type.jl", [
                      ("    #count of each cone type\n    type_counts::Dict{Type,DefaultInt}\n", ""),
                      ("        type_counts = Dict{Type,DefaultInt}()\n", ""),
                      ("            #increment type counts \n            key = ConeDict[typeof(coneT)]\n"
                       "            haskey(type_counts,key) ? type_counts[key] += 1 : type_counts[key] = 1\n", ""),
                      ("new(cones,type_counts,numel,", "new(cones,numel,"),
                      ("function get_type_count(cones::CompositeCone{T}, type::Type) where {T}\n"
                       "    if haskey(cones.type_counts,type)\n        return cones.type_counts[type]\n"
                       "    else\n        return 0\n    end\nend\n", "")]),
                  ("clarabel", "abstract_types.jl"),
                  ("clarabel", "settings.jl", skip(
                      "function Settings{T}(d::Dict)", "function settings_populate!",
                      "function Base.show")),
                  ("clarabel", "statuscodes.jl"),
                  ("clarabel", "types.jl"),
                  ("clarabel", "variables.jl"),
                  ("clarabel", "residuals.jl"),
                  ("clarabel", "problemdata.jl"),
                  ("clarabel", "info.jl"),
                  ("clarabel", "solution.jl", skip("function Base.show")),
                  ("clarabel", "kktsolvers/direct-ldl/directldl_kkt_assembly.jl"),
                  ("clarabel", "kktsolvers/direct-ldl/directldl_datamaps.jl")]
                 + KKT_DIRECTLDL + [
                  ("clarabel", "kktsystem.jl"),
                  ("clarabel", "solver.jl", skip("function Base.show", "print_timers(s::Solver{T})")),
                  ("clarabel", "cones/coneops_defaults.jl"),
                  ("clarabel", "cones/coneops_zerocone.jl"),
                  ("clarabel", "cones/coneops_nncone.jl"),
                  ("clarabel", "cones/coneops_socone.jl"),
                  ("clarabel", "cones/coneops_expcone.jl"),
                  ("clarabel", "cones/coneops_powcone.jl"),
                  ("clarabel", "cones/coneops_genpowcone.jl"),
                  ("clarabel", "cones/coneops_compositecone.jl"),
                  ("clarabel", "cones/coneops_nonsymmetric_common.jl"),
                  ("clarabel", "cones/coneops_symmetric_common.jl")],
        after=["stubs_solver.jl"],
        driver="driver_solver.jl",
        # the Fortran orders the KKT matrix with j2f_amd instead of the AMD
        # library, so the factorizations round differently: the iterates agree
        # to about the solver's tolerance, not to the last digits
        rtol=1e-7,
        project="tests/env",
        options={"replace": {"_get_amd_ordering": "j2f_amd"}}),
    "qdldl_test": dict(
        header=[],
        copied=[],
        included=[("qdldl", "QDLDL.jl")],
        driver="driver_qdldl.jl",
        project="tests/env",
        # QDLDL orders the matrix with the AMD C library: use the helper instead
        options={"replace": {"_get_amd_ordering": "j2f_amd"}}),
}


def extract(path, name):
    """The top-level struct or function definition of name in a Julia file:
    from its first line to the next line that is just 'end', or else its
    one-line definitions (name(...) = ...)."""
    lines = path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    pat = re.compile(rf"^(mutable struct|struct|function|@inline function)\s+{re.escape(name)}(?=[\s({{<])")
    for k, ln in enumerate(lines):
        if pat.match(ln):
            out = []
            for ln2 in lines[k:]:
                out.append(ln2)
                if ln2.rstrip() == "end":
                    return "\n".join(out)
    one = [ln for ln in lines if re.match(rf"^{re.escape(name)}\(.*\)\s*(where\s*\{{[^}}]*\}}\s*)?=", ln)]
    if one:
        return "\n".join(one)
    raise SystemExit(f"definition of {name} not found in {path}")


def build(srcs, out_dir, name, case):
    parts = [(HERE / h).read_text(encoding="utf-8") for h in case["header"]]
    for which, rel, names in case["copied"]:
        parts.append(f"# ---- copied from {which} {rel}")
        parts.extend(extract(srcs[which] / rel, n) for n in names)
    parts.append("# ---- the package code under test")
    out_dir.mkdir(parents=True, exist_ok=True)
    for which, rel, *edits in case["included"]:
        path = srcs[which] / rel
        if edits:
            # a copy with the listed changes (see EDITS)
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            for old, new in edits[0]:
                if text.count(old) != 1:
                    raise SystemExit(f"{rel}: expected one {old!r}")
                text = text.replace(old, new)
            path = out_dir / f"{name}_{Path(rel).name}"
            path.write_text(text, encoding="utf-8")
        parts.append(f'include("{path.as_posix()}")')
    parts.extend((HERE / h).read_text(encoding="utf-8") for h in case.get("after", []))
    parts.append((HERE / case["driver"]).read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / f"{name}.jl"
    jl.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return jl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="the src folder of Clarabel.jl")
    ap.add_argument("--qdldl-src", help="the src folder of QDLDL.jl (for qdldl_test)")
    ap.add_argument("--infer", action="store_true", help="also test with --infer")
    ap.add_argument("--only", choices=sorted(CASES), help="run one test only")
    ap.add_argument("--fc", default="gfortran")
    args = ap.parse_args()
    julia = j2f.find_julia(None)
    build_dir = ROOT / "build"
    srcs = {"clarabel": Path(args.src)}
    if args.qdldl_src:
        srcs["qdldl"] = Path(args.qdldl_src)
    ok_all = True
    for name, case in CASES.items():
        if args.only and name != args.only:
            continue
        if any(inc[0] not in srcs for inc in case["included"]):
            print(f"SKIP {name}: give --qdldl-src")
            continue
        jl = build(srcs, build_dir / "clarabel_test", name, case)
        old = os.environ.get("JULIA_PROJECT")
        if case.get("project"):
            os.environ["JULIA_PROJECT"] = str(ROOT / case["project"])
        try:
            for infer in ([False, True] if args.infer else [False]):
                ok, msg = run_tests.run_one(jl, julia, args.fc, build_dir, infer,
                                            options=case.get("options"),
                                            rtol=case.get("rtol", 1e-9))
                ok_all &= ok
                print(f"{'PASS' if ok else 'FAIL'} {name}{' (--infer)' if infer else ''}: {msg}")
        finally:
            if old is None:
                os.environ.pop("JULIA_PROJECT", None)
            else:
                os.environ["JULIA_PROJECT"] = old
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
