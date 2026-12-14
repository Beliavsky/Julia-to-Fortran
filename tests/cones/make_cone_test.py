#!/usr/bin/env python3
"""make_cone_test.py -- check translated Clarabel cone operations against Julia.

Builds build/cone_test/cone_test.jl from
  * tests/cones/header.jl (the few definitions the cone files expect),
  * the cone structs and math helpers it needs, copied from the Clarabel source,
  * include()s of Clarabel's cone operation files (nonnegative and second-order
    cones),
  * tests/cones/driver.jl (calls the operations on fixed data and prints),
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

# (file under src, kind and name of each top-level definition to copy)
COPIED = [
    ("cones/cone_types.jl", ["NonnegativeCone", "SecondOrderConeSparseData", "SecondOrderCone"]),
    ("utils/mathutils.jl", ["logsafe", "dot_shifted", "sumsq", "norm_shifted"]),
]
INCLUDED = ["cones/coneops_symmetric_common.jl", "cones/coneops_nncone.jl",
            "cones/coneops_socone.jl"]


def extract(path, name):
    """The top-level struct or function definition of name in a Julia file:
    from its first line to the next line that is just 'end'."""
    lines = path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    pat = re.compile(rf"^(mutable struct|struct|function|@inline function)\s+{re.escape(name)}\b")
    for k, ln in enumerate(lines):
        if pat.match(ln):
            out = []
            for ln2 in lines[k:]:
                out.append(ln2)
                if ln2.rstrip() == "end":
                    return "\n".join(out)
    raise SystemExit(f"definition of {name} not found in {path}")


def build(src, out_dir):
    parts = [(HERE / "header.jl").read_text(encoding="utf-8")]
    for rel, names in COPIED:
        parts.append(f"# ---- copied from Clarabel {rel}")
        parts.extend(extract(src / rel, n) for n in names)
    parts.append("# ---- Clarabel's cone operations")
    for rel in INCLUDED:
        parts.append(f'include("{(src / rel).as_posix()}")')
    parts.append((HERE / "driver.jl").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / "cone_test.jl"
    jl.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return jl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="the src folder of Clarabel.jl")
    ap.add_argument("--infer", action="store_true", help="also test with --infer")
    ap.add_argument("--fc", default="gfortran")
    args = ap.parse_args()
    julia = j2f.find_julia(None)
    jl = build(Path(args.src), ROOT / "build" / "cone_test")
    build_dir = ROOT / "build"
    ok_all = True
    for infer in ([False, True] if args.infer else [False]):
        ok, msg = run_tests.run_one(jl, julia, args.fc, build_dir, infer)
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} cone_test{' (--infer)' if infer else ''}: {msg}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
