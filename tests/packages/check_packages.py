#!/usr/bin/env python3
"""check_packages.py -- run functions of installed Julia packages through the
translator and compare the Fortran program's output with Julia's.

Each check is a Julia script here (sf_check.jl ...) that includes the
package source (include(PKG_ENTRY); using .Package) and prints results. The
reference output comes from Julia with the installed package (using
Package). The translation uses --prune, so only the procedures the script
needs are compiled; a procedure that does not compile and is one of several
specifics of a generic (a method for complex or BigFloat arguments, say) is
left out with --drop and the translation repeated. A call that needed it
would then fail to compile, so a dropped method never changes a result.

Usage: python tests/packages/check_packages.py [--project ENV] [--fc gfortran]
       [--only NAME]
ENV is a Julia environment with the packages (default: the active one).
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import julia_to_fortran as j2f  # noqa: E402
from proc_errors import proc_stats  # noqa: E402
from run_tests import same, tokens  # noqa: E402

# name: (package, check script, relative tolerance)
CASES = {
    "specialfunctions": ("SpecialFunctions", "sf_check.jl", 1e-12),
    "roots": ("Roots", "roots_check.jl", 1e-12),
    "quadgk": ("QuadGK", "quadgk_check.jl", 1e-10),
}


def package_entry(julia, pkg, env):
    r = subprocess.run([julia, "--startup-file=no", "-e", f"using {pkg}; print(pathof({pkg}))"],
                       capture_output=True, text=True, env=env, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"cannot load {pkg}:\n{r.stderr[-1500:]}")
    return r.stdout.strip().replace("\\", "/")


def generic_specifics(f90):
    """Procedures that are one of several specifics of a generic interface."""
    text = Path(f90).read_text(encoding="utf-8")
    out = set()
    for body in re.findall(r"^\s*interface\s+\w+\s*$(.*?)^\s*end\s+interface", text, re.M | re.S | re.I):
        names = [x.strip().lower() for m in re.findall(r"module\s+procedure\s+(.*)", body, re.I)
                 for x in m.replace("&", "").split(",") if x.strip()]
        if len(names) > 1:
            out.update(names)
    return out


def check(name, julia, fc, env, build):
    pkg, script, rtol = CASES[name]
    entry = package_entry(julia, pkg, env)
    src = (HERE / script).read_text(encoding="utf-8")
    run_jl = build / f"{name}_run.jl"
    ref_jl = build / f"{name}_ref.jl"
    run_jl.write_text(src.replace("PKG_ENTRY", f'raw"{entry}"'), encoding="utf-8")
    ref_jl.write_text(re.sub(r"^include\(PKG_ENTRY\)\s*$", "", src, flags=re.M)
                      .replace(f"using .{pkg}", f"using {pkg}"), encoding="utf-8")
    r = subprocess.run([julia, "--startup-file=no", str(ref_jl)], capture_output=True, text=True,
                       env=env, encoding="utf-8")
    if r.returncode:
        return False, f"julia failed:\n{r.stderr[-1500:]}"
    jout = r.stdout
    f90, exe = build / f"{name}.f90", build / f"{name}.exe"
    drop = set()
    for _ in range(40):
        cmd = [sys.executable, str(ROOT / "julia_to_fortran.py"), str(run_jl), "--prune", "-o", str(f90)]
        for d in sorted(drop):
            cmd += ["--drop", d]
        t = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if t.returncode:
            return False, f"translation failed:\n{t.stderr[-1500:]}"
        c = subprocess.run([fc, "-o", str(exe), str(f90)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", cwd=build)
        if c.returncode == 0:
            break
        procs, _, _ = proc_stats(str(f90), fc)
        failing = {p[0].lower() for p in procs if p[2]}
        new = (failing & generic_specifics(f90)) - drop
        if not new:
            errs = sorted(set(re.findall(r"^Error: .*", c.stderr, re.M)))
            return False, (f"does not compile ({len(drop)} methods dropped); failing procedures: "
                           f"{', '.join(sorted(failing)) or '-'}\n" + "\n".join(errs[:15]))
        drop |= new
    n_procs = len([p for p in proc_stats(str(f90), fc)[0] if not p[0].lower().startswith("j2f_")])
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
    return True, (f"{len(ja)} values match; {n_procs} procedures translated, "
                  f"{len(drop)} methods dropped")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", help="Julia environment with the packages")
    ap.add_argument("--fc", default="gfortran")
    ap.add_argument("--julia")
    ap.add_argument("--only", choices=sorted(CASES))
    args = ap.parse_args()
    julia = j2f.find_julia(args.julia)
    env = dict(os.environ)
    if args.project:
        env["JULIA_PROJECT"] = args.project
    build = ROOT / "build" / "packages"
    build.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    names = [args.only] if args.only else list(CASES)
    for name in names:
        ok, msg = check(name, julia, args.fc, env, build)
        n_ok += ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {msg}", flush=True)
    print(f"{n_ok}/{len(names)} passed")
    return 0 if n_ok == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
