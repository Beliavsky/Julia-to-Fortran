#!/usr/bin/env python3
"""run_tests.py -- translate each example, compile it, and compare its output
with Julia's.

For every examples/*.jl (or the files named on the command line):
  1. run the script with Julia and capture stdout,
  2. translate it with julia_to_fortran.py into build/<name>.f90,
  3. compile with gfortran and run the executable,
  4. extract all numbers from both outputs and compare them with a relative
     tolerance (the two languages print numbers differently, so the text is
     not compared, only the numbers in order; true/false are compared as
     T/F).

Usage: python run_tests.py [--fc gfortran] [--infer] [file.jl ...]

With --infer each example is also translated using the types Julia inferred
when running it (julia_to_fortran.py --infer).
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import julia_to_fortran as j2f

HERE = Path(__file__).resolve().parent
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][-+]?\d+)?|\bInf\b|\bNaN\b|\btrue\b|\bfalse\b|\bT\b|\bF\b")


def tokens(text):
    out = []
    for t in NUM.findall(text):
        if t in ("true", "T"):
            out.append(True)
        elif t in ("false", "F"):
            out.append(False)
        elif t in ("Inf", "NaN"):
            out.append(float(t.lower()))
        else:
            out.append(float(t.replace("d", "e").replace("D", "e")))
    return out


def same(a, b, rtol=1e-9, atol=1e-12):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if a != a and b != b:
        return True
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def run_one(jl, julia, fc, build, infer=False, split=False, options=None, rtol=1e-9):
    """Run jl in Julia, translate, compile, run and compare (to relative
    tolerance rtol). options are translator attributes to set (e.g.
    {'replace': {...}})."""
    name = jl.stem + ("_inferred" if infer else "") + ("_split" if split else "")
    r = subprocess.run([julia, "--startup-file=no", "--history-file=no", str(jl)],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        return False, f"julia failed:\n{r.stderr}"
    jout = r.stdout
    tr = j2f.Translator(julia, jl)
    tr.split = split
    for k, v in (options or {}).items():
        setattr(tr, k, v)
    if infer:
        tr.infer_script = jl
    code = tr.translate()
    if split:
        d = build / name
        d.mkdir(exist_ok=True)
        for f in d.glob("*"):
            f.unlink()
        srcs = []
        for fname, text in code.items():
            (d / fname).write_text(text, encoding="utf-8")
            srcs.append(str(d / fname))
        cwd = d
    else:
        f90 = build / f"{name}.f90"
        f90.write_text(code, encoding="utf-8")
        srcs = [str(f90)]
        cwd = build
    exe = build / f"{name}.exe"
    c = subprocess.run([fc, "-std=f2018", "-Wall", "-Wno-unused-variable", "-Wno-maybe-uninitialized",
                        "-fcheck=all", "-o", str(exe)] + srcs,
                       capture_output=True, text=True, cwd=cwd)
    if c.returncode:
        return False, f"compile failed ({tr.n_todo} TODO marks):\n{c.stderr}"
    warn = c.stderr.strip()
    f = subprocess.run([str(exe)], capture_output=True, text=True)
    if f.returncode:
        return False, f"Fortran run failed:\n{f.stdout}\n{f.stderr}"
    ja, fa = tokens(jout), tokens(f.stdout)
    if len(ja) != len(fa):
        return False, (f"different number of values: julia {len(ja)}, fortran {len(fa)}\n"
                       f"--- julia\n{jout}--- fortran\n{f.stdout}")
    bad = [(k, a, b) for k, (a, b) in enumerate(zip(ja, fa)) if not same(a, b, rtol=rtol)]
    if bad:
        k, a, b = bad[0]
        return False, (f"{len(bad)} values differ, first at #{k}: julia {a}, fortran {b}\n"
                       f"--- julia\n{jout}--- fortran\n{f.stdout}")
    msg = f"{len(ja)} values match, {tr.n_todo} TODO marks"
    if warn:
        msg += f", compiler warnings:\n{warn}"
    return True, msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--fc", default="gfortran")
    ap.add_argument("--julia")
    ap.add_argument("--infer", action="store_true",
                    help="also use Julia's type inference (runs each example for it)")
    ap.add_argument("--split", action="store_true",
                    help="also translate with --split (a module plus submodules)")
    args = ap.parse_args()
    julia = j2f.find_julia(args.julia)
    build = HERE / "build"
    build.mkdir(exist_ok=True)
    files = [Path(f) for f in args.files] or sorted((HERE / "examples").glob("*.jl"))
    n_ok = n = 0
    modes = [(False, False)]
    if args.infer:
        modes.append((True, False))
    if args.split:
        modes.append((False, True))
    for jl in files:
        for infer, split in modes:
            ok, msg = run_one(jl.resolve(), julia, args.fc, build, infer, split)
            n_ok += ok
            n += 1
            tag = (" (--infer)" if infer else "") + (" (--split)" if split else "")
            print(f"{'PASS' if ok else 'FAIL'} {jl.name}{tag}: {msg}")
    print(f"{n_ok}/{n} passed")
    return 0 if n_ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
