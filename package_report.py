#!/usr/bin/env python3
"""package_report.py -- translate a Julia package and report how much of it
compiles: the number of procedures, those that compile with no errors, those
that also have no TODO marks, and the most frequent compile errors and TODO
marks (the constructs to work on next).

Usage:
  python package_report.py path/to/Package/src/Package.jl [--infer driver.jl]
         [--project env_dir] [--exclude GLOB ...] [--out file.f90] [--top 12]

--project sets JULIA_PROJECT for --infer (the environment the driver runs in).
The translator's helper procedures (j2f_*) are not counted.
"""

import argparse
import collections
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from proc_errors import proc_stats  # noqa: E402


def summarize(f90, fc="gfortran", top=12):
    procs, other, stderr = proc_stats(f90, fc)
    user = [p for p in procs if not p[0].lower().startswith("j2f_")]
    clean = [p for p in user if p[2] == 0]
    ok = [p for p in clean if p[3] == 0]
    text = Path(f90).read_text(encoding="utf-8")
    errs = collections.Counter(re.sub(r"'[^']*'", "'X'", m)[:72]
                               for m in re.findall(r"^(Error: [^\n]*)", stderr, re.M))
    todos = collections.Counter(re.sub(r"\s+", " ", m)[:72]
                                for m in re.findall(r"TODO\(j2f\): ([^\n]*)", text))
    return {"procedures": len(user), "compile": len(clean), "clean": len(ok),
            "errors": sum(p[2] for p in user) + max(other, 0), "todos": sum(p[3] for p in user),
            "top_errors": errs.most_common(top), "top_todos": todos.most_common(top)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entry", help="the package's main file (src/Package.jl)")
    ap.add_argument("--infer", metavar="DRIVER", help="a script that uses the package (for --infer)")
    ap.add_argument("--project", help="Julia environment for the driver (JULIA_PROJECT)")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB")
    ap.add_argument("--out", help="the Fortran file (default: build/<package>.f90)")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--fc", default="gfortran")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    name = Path(args.entry).stem
    out = Path(args.out) if args.out else HERE / "build" / f"{name}.f90"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(HERE / "julia_to_fortran.py"), args.entry, "-o", str(out)]
    for g in args.exclude:
        cmd += ["--exclude", g]
    if args.infer:
        cmd += ["--infer", args.infer]
    env = dict(os.environ)
    if args.project:
        env["JULIA_PROJECT"] = args.project
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    if r.returncode or not out.exists():
        print(f"translation failed:\n{r.stderr[-2000:]}")
        return 1
    s = summarize(str(out), args.fc, args.top)
    pct = 100 * s["compile"] / max(s["procedures"], 1)
    print(f"{name}: {s['procedures']} procedures, {s['compile']} compile ({pct:.0f}%), "
          f"{s['clean']} also without TODO marks; {s['errors']} errors, {s['todos']} TODO marks")
    print("most frequent compile errors:")
    for k, n in s["top_errors"]:
        print(f"  {n:4d}  {k}")
    print("most frequent TODO marks:")
    for k, n in s["top_todos"]:
        print(f"  {n:4d}  {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
