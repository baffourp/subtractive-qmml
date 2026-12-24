#!/usr/bin/env python3
"""
Check that this machine can run a QM/ML job: Python and imports, the
graph_electrostatics version, the ORCA binary, and that the ML model
exposes charges and atomic dipoles. Exits 0 when ready, 1 otherwise.

Usage: python preflight.py --orca /path/to/orca
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

OK, WARN, BAD = "ok  ", "WARN", "FAIL"
problems, warnings_ = [], []


def report(level, what, detail=""):
    print(f"[{level}] {what}" + (f" - {detail}" if detail else ""))
    if level == BAD:
        problems.append(what)
    elif level == WARN:
        warnings_.append(what)


def check_python():
    v = sys.version_info
    report(OK if v >= (3, 9) else BAD, f"python {v.major}.{v.minor}.{v.micro}",
           sys.executable)
    base = getattr(sys, "base_prefix", sys.prefix)
    if "anaconda" in base.lower() or "conda" in base.lower():
        report(WARN, "interpreter is Anaconda-based",
               "the validated environment is a Homebrew/system python venv; "
               "conda builds of torch have given different numerics")


def check_imports():
    import importlib
    for mod, needed_for in [
            ("numpy", "everything"),
            ("scipy", "the smeared Coulomb kernel used by --validate-lr"),
            ("ase", "calculators, optimizers, trajectories"),
            ("torch", "MACE"),
            ("mace", "the ML potential")]:
        try:
            m = importlib.import_module(mod)
            report(OK, f"import {mod}", getattr(m, "__version__", ""))
        except Exception as exc:
            report(BAD, f"import {mod}", f"{exc} (needed for {needed_for})")


GOOD_GL_VERSION = (0, 4, 0)


def _find_precompute_geometry(pkg):
    """Locate precompute_geometry in the installed package."""
    import importlib
    import pkgutil
    if hasattr(pkg, "precompute_geometry"):
        return pkg.precompute_geometry, pkg.__name__
    for mod in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        try:
            m = importlib.import_module(mod.name)
        except Exception:
            continue
        for owner in [m, *(c for c in vars(m).values() if isinstance(c, type))]:
            fn = getattr(owner, "precompute_geometry", None)
            if callable(fn):
                return fn, mod.name
    return None, None


def check_graph_electrostatics():
    """MACE-POLAR-1 needs graph_electrostatics 0.4.0 (0.4.4 removed
    `force_pbc_evaluator` from precompute_geometry)."""
    for name in ("graph_longrange", "graph_electrostatics"):
        try:
            gl = __import__(name)
            break
        except Exception:
            gl = None
    if gl is None:
        report(BAD, "import graph_electrostatics/graph_longrange",
               "neither module is importable")
        return

    ver = getattr(gl, "__version__", None)
    parsed = None
    if ver:
        try:
            parsed = tuple(int(x) for x in str(ver).split(".")[:3])
        except ValueError:
            parsed = None

    fn, where = _find_precompute_geometry(gl)
    sig_ok = None
    if fn is not None:
        import inspect
        try:
            sig_ok = "force_pbc_evaluator" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            sig_ok = None

    detail = f"precompute_geometry in {where}" if where else \
             "precompute_geometry not located"
    if sig_ok is True:
        detail += ", accepts force_pbc_evaluator"
    elif sig_ok is False:
        detail += ", MISSING force_pbc_evaluator"

    if sig_ok is False:
        report(BAD, f"graph_electrostatics {ver or 'unknown'}",
               detail + " - pin graph_longrange@v0.4.0")
    elif parsed == GOOD_GL_VERSION:
        report(OK, f"graph_electrostatics {ver}", detail)
    elif parsed is not None and parsed > GOOD_GL_VERSION:
        level = OK if sig_ok is True else WARN
        report(level, f"graph_electrostatics {ver}",
               detail + f"; newer than the validated "
                        f"{'.'.join(map(str, GOOD_GL_VERSION))}")
    elif sig_ok is True:
        report(OK, f"graph_electrostatics {ver or 'unknown'}", detail)
    else:
        report(WARN, f"graph_electrostatics {ver or 'unknown'}",
               detail + "; could not confirm the pin - if MACE-POLAR fails "
                        "with a TypeError about force_pbc_evaluator, "
                        "install graph_longrange@v0.4.0")


def check_orca(path):
    if not path:
        report(WARN, "ORCA", "not checked (pass --orca)")
        return
    p = Path(path)
    if not p.is_absolute():
        report(BAD, "ORCA path", f"{path} is relative; ORCA requires the "
                                 f"full path for its parallel startup")
        return
    if not p.is_file():
        report(BAD, "ORCA binary", f"{path} does not exist")
        return
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "t.inp"
        inp.write_text("! HF STO-3G\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n")
        try:
            r = subprocess.run([str(p), "t.inp"], cwd=tmp, timeout=300,
                               capture_output=True, text=True)
        except Exception as exc:
            report(BAD, "ORCA run", str(exc))
            return
        if "ORCA TERMINATED NORMALLY" in r.stdout:
            report(OK, "ORCA runs", str(p))
        else:
            tail = (r.stdout or r.stderr).strip().splitlines()[-3:]
            report(BAD, "ORCA run failed", " | ".join(tail))


def check_model(polar_model, device):
    try:
        from mace.calculators import mace_polar
    except Exception as exc:
        report(BAD, "mace.calculators.mace_polar", str(exc))
        return
    try:
        calc = mace_polar(model=polar_model, device=device,
                          default_dtype="float64")
    except Exception as exc:
        report(BAD, f"load MACE-POLAR '{polar_model}'", str(exc))
        return
    report(OK, f"MACE-POLAR '{polar_model}' loaded")

    import numpy as np
    from ase.build import molecule
    a = molecule("H2O")
    a.calc = calc
    try:
        e = a.get_potential_energy()
    except Exception as exc:
        report(BAD, "MACE-POLAR evaluation", str(exc))
        return
    res = getattr(calc, "results", {})
    if "charges" not in res:
        report(BAD, "model charges", "results['charges'] missing - the "
                                     "embedding has no charge source")
    else:
        q = np.asarray(res["charges"])
        report(OK, "model charges", f"net {q.sum():+.4f} e on H2O")
        if abs(q.sum()) > 1e-3:
            report(WARN, "charge neutrality",
                   f"net {q.sum():+.4f} e on a neutral molecule")
    dc = res.get("density_coefficients")
    if dc is None:
        report(WARN, "atomic dipoles",
               "density_coefficients missing - only monopoles available, "
               "which carry ~5% of the molecular dipole; embedding will be "
               "poor")
    else:
        report(OK, "atomic dipoles", f"density_coefficients shape "
                                     f"{np.asarray(dc).shape}")
    print(f"       (E(H2O) = {e:.6f} eV)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"),
                   help="full path to the ORCA executable. Defaults to $ORCA_BIN.")
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip-model", action="store_true",
                   help="skip loading the ML model (faster, less thorough)")
    args = p.parse_args(argv)

    print("=" * 70)
    print("QM/ML embedding preflight")
    print("=" * 70)
    check_python()
    check_imports()
    check_graph_electrostatics()
    check_orca(args.orca)
    if not args.skip_model:
        check_model(args.polar_model, args.device)
    print("=" * 70)
    if problems:
        print(f"NOT READY - {len(problems)} blocking problem(s):")
        for x in problems:
            print(f"  - {x}")
        print("\nFix these before submitting. See README.md -> Installation.")
        return 1
    if warnings_:
        print(f"READY, with {len(warnings_)} warning(s):")
        for x in warnings_:
            print(f"  - {x}")
    else:
        print("READY - all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
