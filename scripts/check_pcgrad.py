#!/usr/bin/env python3
"""
Consistency of ORCA's point-charge gradient with ORCA's energy.

Finite differences of the ORCA energy against .engrad (a QM atom) and
.pcgrad (a point charge), and a check that the charge-charge interaction is
not in the energy. Deviations are fitted as w(d) = A d^2 + B.

Usage: python check_pcgrad.py --orca /full/path/to/orca
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from qmml.geometry import fit_residual
from ase import Atoms
from ase.units import Hartree

HERE = Path(__file__).resolve().parent


def report(label, w_large, w_small, d_large, d_small, scale, tol_frac=1e-3):
    a, b = fit_residual(w_large, w_small, d_large, d_small)
    print(f"\n  {label}")
    print(f"    deviation at d={d_large:g} : {w_large:.3e} eV/A")
    print(f"    deviation at d={d_small:g}: {w_small:.3e} eV/A")
    if w_large > 0:
        expo = np.log(w_small / w_large) / np.log(d_small / d_large)
        print(f"    scaling             : d^{expo:.2f} "
              f"(d^2 is clean truncation)")
    print(f"    fit                 : A = {a:.3g} eV/A^3, "
          f"B = {b:.3e} eV/A")
    frac = b / scale if scale else 0.0
    print(f"    residual B          : {frac * 100:.4f}% of "
          f"{scale:.4f} eV/A")
    verdict = "CLEAN" if frac < tol_frac else "RESIDUAL"
    print(f"    -> {verdict}")
    return b, frac, verdict


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"),
                   help="full path to the ORCA executable. Defaults to $ORCA_BIN.")
    p.add_argument("--orca-dir", default="orca_pcgrad")
    p.add_argument("--qm-method", default="wB97X-D3")
    p.add_argument("--qm-basis", default="def2-SVP")
    p.add_argument("--scf-convergence", default="VeryTightSCF")
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--charge", type=float, default=0.5,
                   help="magnitude of the test point charges, in e")
    p.add_argument("--d-large", type=float, default=1e-2)
    p.add_argument("--d-small", type=float, default=1e-3)
    p.add_argument("--far", type=float, default=20.0,
                   help="A, how far to put the molecule for test C")
    p.add_argument("--skip-c", action="store_true")
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable given. Pass --orca /full/path/to/orca, "
                "or set ORCA_BIN in your environment. ORCA needs the FULL "
                "path for its parallel startup.")

    from qmml.orca import ORCAPointCharges, build_keywords

    keywords = build_keywords(args.qm_method, args.qm_basis,
                              args.scf_convergence)
    blocks = [f"%maxcore {args.maxcore}"]
    if args.nprocs > 1:
        blocks.insert(0, f"%pal nprocs {args.nprocs} end")

    def calc(subdir):
        return ORCAPointCharges(
            command=args.orca, orcasimpleinput=keywords,
            orcablocks="\n".join(blocks), charge=0, mult=1,
            directory=str(Path(args.orca_dir) / subdir))

    # water, and two point charges a few A away on either side
    mol = Atoms("OH2", positions=[[0.0, 0.0, 0.0],
                                  [0.9572, 0.0, 0.0],
                                  [-0.2400, 0.9270, 0.0]])
    pc_pos = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, -3.2]])
    pc_q = np.array([args.charge, -args.charge])

    print("=" * 74)
    print("Is ORCA's point-charge gradient the gradient of ORCA's energy?")
    print("=" * 74)
    print(f"keywords   : ! {keywords} EnGrad")
    print(f"QM         : {mol.get_chemical_formula()} (3 atoms)")
    print(f"charges    : {pc_q} e at {pc_pos.tolist()}")
    print(f"step sizes : {args.d_large:g}, {args.d_small:g} A")

    c = calc("main")

    def energy(positions, pcp):
        a = mol.copy()
        a.positions = positions
        c.set_point_charges(pcp, pc_q)
        c.calculate(a)
        return c.results["energy"]

    def analytic(positions, pcp):
        a = mol.copy()
        a.positions = positions
        c.set_point_charges(pcp, pc_q)
        c.calculate(a)
        return (c.results["forces"].copy(),
                c.results["pc_forces"].copy())

    f_qm, f_pc = analytic(mol.positions, pc_pos)
    print(f"\nlargest QM force          : {np.abs(f_qm).max():.4f} eV/A")
    print(f"largest point-charge force: {np.abs(f_pc).max():.4f} eV/A")

    results = {}

    # ---- A: QM-atom gradient (control) -------------------------------
    print("\n" + "-" * 74)
    print("TEST A - QM-atom gradient, against .engrad (the control)")
    print("-" * 74)
    worst = {}
    for d in (args.d_large, args.d_small):
        w = 0.0
        for i in range(len(mol)):
            for k in range(3):
                pp = mol.positions.copy(); pp[i, k] += d
                pm = mol.positions.copy(); pm[i, k] -= d
                num = -(energy(pp, pc_pos) - energy(pm, pc_pos)) / (2 * d)
                w = max(w, abs(f_qm[i, k] - num))
        worst[d] = w
        print(f"  d={d:g}: max |analytic - numerical| = {w:.3e} eV/A",
              flush=True)
    results["A"] = report("TEST A (QM atoms)", worst[args.d_large],
                          worst[args.d_small], args.d_large, args.d_small,
                          float(np.abs(f_qm).max()))

    # ---- B: point-charge gradient ------------------------------------
    print("\n" + "-" * 74)
    print("TEST B - point-charge gradient, against .pcgrad (the suspect)")
    print("-" * 74)
    worst = {}
    for d in (args.d_large, args.d_small):
        w = 0.0
        for i in range(len(pc_pos)):
            for k in range(3):
                pp = pc_pos.copy(); pp[i, k] += d
                pm = pc_pos.copy(); pm[i, k] -= d
                num = -(energy(mol.positions, pp)
                        - energy(mol.positions, pm)) / (2 * d)
                w = max(w, abs(f_pc[i, k] - num))
        worst[d] = w
        print(f"  d={d:g}: max |analytic - numerical| = {w:.3e} eV/A",
              flush=True)
    results["B"] = report("TEST B (point charges)", worst[args.d_large],
                          worst[args.d_small], args.d_large, args.d_small,
                          float(np.abs(f_pc).max()))

    # ---- C: PC-PC interaction in the energy --------------------------
    if not args.skip_c:
        print("\n" + "-" * 74)
        print("TEST C - is the point-charge/point-charge interaction in the "
              "energy?")
        print("-" * 74)
        far = mol.positions + np.array([0.0, 0.0, args.far])
        KE = 14.399645              # eV*A/e^2
        rows = []
        for sep in (2.0, 3.0, 4.0):
            pcp = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, sep]])
            e = energy(far, pcp)
            rows.append((sep, e, KE * pc_q[0] * pc_q[1] / sep))
            print(f"  separation {sep:.1f} A: E = {e / Hartree:.9f} Eh   "
                  f"classical q1q2/r = {rows[-1][2]:+.6f} eV", flush=True)
        de_obs = rows[-1][1] - rows[0][1]
        de_cls = rows[-1][2] - rows[0][2]
        print(f"\n  change 2.0 -> 4.0 A: observed {de_obs:+.6f} eV, "
              f"classical {de_cls:+.6f} eV")
        if abs(de_obs - de_cls) < 0.1 * abs(de_cls):
            print("  -> ORCA INCLUDES the PC-PC interaction in the energy.")
            included = True
        elif abs(de_obs) < 0.1 * abs(de_cls):
            print("  -> ORCA EXCLUDES the PC-PC interaction from the energy.")
            included = False
        else:
            print("  -> inconclusive (the molecule may not be far enough; "
                  "raise --far)")
            included = None
        if included is not None:
            print(f"  Whichever it is, the subtracted ML term must match: "
                  f"coulomb_interaction\n  in qmml/embedding.py computes only "
                  f"QM<->environment, with no environment-environment\n  "
                  f"term, which is consistent with EXCLUDED. If ORCA "
                  f"includes PC-PC, the\n  lambda term carries a spurious "
                  f"environment self-energy - constant for a frozen\n  "
                  f"environment, but NOT constant once environment atoms "
                  f"move, which is exactly\n  a small step-size-independent "
                  f"force error.")

    # ---- verdict ------------------------------------------------------
    print("\n" + "=" * 74)
    print("VERDICT")
    a_clean = results["A"][2] == "CLEAN"
    b_clean = results["B"][2] == "CLEAN"
    if a_clean and b_clean:
        print("  ORCA's interface is self-consistent at this level. The "
              "~5e-4 eV/A residual\n  in the lambda = 1 check is therefore "
              "in THIS code: look at the multipole\n  expansion's force "
              "mapping (expand_multipoles / np.add.at on env_owner) and\n"
              "  the ML pairwise subtraction, not at ORCA.")
    elif a_clean and not b_clean:
        print(f"  ORCA's .pcgrad is NOT the exact gradient of its energy: "
              f"residual "
              f"{results['B'][0]:.2e} eV/A\n  ({results['B'][1] * 100:.3f}% "
              f"of the largest point-charge force), while the QM-atom\n  "
              f"gradient is clean. Every force on an environment atom comes "
              f"through .pcgrad,\n  so the embedding gradient inherits this "
              f"exactly. Document the limit rather\n  than hunting for a "
              f"bug in the driver - and treat lambda = 1 MD with the "
              f"caution\n  that implies.")
    else:
        print("  The QM-atom gradient itself shows a residual, so this is "
              "not specific to\n  point charges. Check the SCF convergence, "
              "the integration grid "
              "(DEFGRID3),\n  and that EnGrad is in the keyword line.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
