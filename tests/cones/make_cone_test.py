#!/usr/bin/env python3
"""make_cone_test.py -- check translated Clarabel cone operations against Julia.

Builds two tests, build/cone_test/cone_test.jl (nonnegative and second-order
cones) and cone3d_test.jl (exponential and power cones), each from
  * tests/cones/header.jl (the few definitions the cone files expect),
  * the cone structs and math helpers it needs, copied from the Clarabel source,
  * include()s of Clarabel's cone operation files for those cones,
  * a driver, tests/cones/driver.jl or driver3d.jl (calls the operations on
    fixed data and prints),
then runs it with Julia, translates it with julia_to_fortran.py, compiles and
runs the Fortran, and compares all printed numbers (as run_tests.py does).

Usage: python tests/cones/make_cone_test.py path/to/Clarabel.jl/src [--infer]
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import julia_to_fortran as j2f  # noqa: E402
import run_tests  # noqa: E402

# each test: (file under src, names of the top-level definitions to copy),
# the cone operation files to include, and the driver
CASES = {
    "cone_test": dict(
        copied=[("cones/cone_types.jl", ["NonnegativeCone", "SecondOrderConeSparseData",
                                         "SecondOrderCone"]),
                ("utils/mathutils.jl", ["logsafe", "dot_shifted", "sumsq", "norm_shifted"])],
        included=["cones/coneops_symmetric_common.jl", "cones/coneops_nncone.jl",
                  "cones/coneops_socone.jl"],
        driver="driver.jl"),
    "cone3d_test": dict(
        copied=[("cones/cone_types.jl", ["ExponentialCone", "PowerCone"]),
                ("utils/mathutils.jl", ["logsafe", "dot_shifted", "triangular_number", "pack_triu",
                                        "cholesky_3x3_explicit_factor!",
                                        "cholesky_3x3_explicit_solve!"])],
        included=["cones/coneops_nonsymmetric_common.jl", "cones/coneops_expcone.jl",
                  "cones/coneops_powcone.jl"],
        driver="driver3d.jl"),
}


def extract(path, name):
    """The top-level struct or function definition of name in a Julia file:
    from its first line to the next line that is just 'end'."""
    lines = path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    pat = re.compile(rf"^(mutable struct|struct|function|@inline function)\s+{re.escape(name)}(?=[\s({{<])")
    for k, ln in enumerate(lines):
        if pat.match(ln):
            out = []
            for ln2 in lines[k:]:
                out.append(ln2)
                if ln2.rstrip() == "end":
                    return "\n".join(out)
    raise SystemExit(f"definition of {name} not found in {path}")


def build(src, out_dir, name, case):
    parts = [(HERE / "header.jl").read_text(encoding="utf-8")]
    for rel, names in case["copied"]:
        parts.append(f"# ---- copied from Clarabel {rel}")
        parts.extend(extract(src / rel, n) for n in names)
    parts.append("# ---- Clarabel's cone operations")
    for rel in case["included"]:
        parts.append(f'include("{(src / rel).as_posix()}")')
    parts.append((HERE / case["driver"]).read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / f"{name}.jl"
    jl.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return jl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="the src folder of Clarabel.jl")
    ap.add_argument("--infer", action="store_true", help="also test with --infer")
    ap.add_argument("--only", choices=sorted(CASES), help="run one test only")
    ap.add_argument("--fc", default="gfortran")
    args = ap.parse_args()
    julia = j2f.find_julia(None)
    build_dir = ROOT / "build"
    ok_all = True
    for name, case in CASES.items():
        if args.only and name != args.only:
            continue
        jl = build(Path(args.src), build_dir / "cone_test", name, case)
        for infer in ([False, True] if args.infer else [False]):
            ok, msg = run_tests.run_one(jl, julia, args.fc, build_dir, infer)
            ok_all &= ok
            print(f"{'PASS' if ok else 'FAIL'} {name}{' (--infer)' if infer else ''}: {msg}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
