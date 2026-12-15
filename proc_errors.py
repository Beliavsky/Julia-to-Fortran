#!/usr/bin/env python3
"""proc_errors.py -- compile a translated .f90 with gfortran -fsyntax-only and
report, for each procedure, whether it compiled cleanly, how many errors it
has and how many TODO(j2f) marks. A guide to where manual work is needed.

Usage: python proc_errors.py file.f90 [--fc gfortran]
"""

import argparse
import re
import subprocess
import sys


def proc_stats(f90, fc="gfortran"):
    """([(procedure, lines, errors, TODO marks)], errors outside procedures,
    the compiler's messages) for a translated file."""
    lines = open(f90, encoding="utf-8").read().split("\n")
    r = subprocess.run([fc, "-std=f2018", "-fsyntax-only", "-fmax-errors=0", f90],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    err_lines = [int(m.group(1)) for m in re.finditer(r":(\d+):\d+:\s*\n(?:.*\n){0,4}?Error", r.stderr)]
    procs = []   # (name, start, end)
    stack = []
    pat_start = re.compile(r"^\s*(?:(?:pure|elemental|recursive|impure|module)\s+)*(function|subroutine)\s+(\w+)",
                           re.I)
    pat_end = re.compile(r"^\s*end\s+(function|subroutine)\b", re.I)
    for k, ln in enumerate(lines, 1):
        if ln.lstrip().startswith("!"):
            continue
        if pat_end.match(ln):
            if stack:
                name, start = stack.pop()
                procs.append((name, start, k))
        elif pat_start.match(ln):
            stack.append((pat_start.match(ln).group(2), k))
    procs.sort(key=lambda p: p[1])
    out = []
    other = len(err_lines)
    for name, a, b in procs:
        ne = sum(a <= e <= b for e in err_lines)
        other -= ne
        nt = sum("TODO(j2f)" in lines[k - 1] for k in range(a, b + 1))
        out.append((name, b - a + 1, ne, nt))
    return out, other, r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("f90")
    ap.add_argument("--fc", default="gfortran")
    args = ap.parse_args()
    procs, other, _ = proc_stats(args.f90, args.fc)
    print(f"{'procedure':32s} {'lines':>5s} {'errors':>6s} {'TODOs':>5s}")
    for name, n, ne, nt in procs:
        flag = "ok" if ne == 0 and nt == 0 else ""
        print(f"{name:32s} {n:5d} {ne:6d} {nt:5d}  {flag}")
    print(f"errors outside procedures: {other}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
