#!/usr/bin/env python3
"""
Embedding energy against the dipole-expansion parameter delta.

Each atomic dipole becomes charges +-|mu|/delta at +-delta/2, whose field
matches the dipole to O((delta/2r)^2) while the charge magnitude scales as
1/delta. Reports E_QM^pc - E_QM^vac, E_perm^class and the bracket for each
delta (two ORCA runs per delta).

Usage: python scan_dipole_delta.py --structure data/ethanol_4w.xyz --solute 0-8 --orca $ORCA_BIN
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np
from ase.io import read
from ase.units import Hartree

EH2KCAL = 627.5095


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True)
    p.add_argument("--deltas", type=float, nargs="+",
                   default=[0.05, 0.1, 0.2, 0.3, 0.5],
                   help="A. Pair separations to test, smallest first.")
    p.add_argument("--tolerance", type=float, default=0.5,
                   help="kcal/mol. The energy difference the study needs to "
                        "resolve; drift above it makes the answer a "
                        "function of delta.")
    p.add_argument("--out", default="dipole_delta_scan.csv")
    # forwarded to the driver
    p.add_argument("--solute", default=None)
    p.add_argument("--qm-radius", type=float, default=3.5)
    p.add_argument("--qm-exclude", default=None)
    p.add_argument("--pc-cutoff", type=float, default=12.0)
    p.add_argument("--exclude-radius", type=float, default=0.0)
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"))
    p.add_argument("--orca-dir", default="orca_delta")
    p.add_argument("--qm-method", default="wB97X-D3")
    p.add_argument("--qm-basis", default="def2-SVP")
    p.add_argument("--qm-charge", type=int, default=0)
    p.add_argument("--qm-mult", type=int, default=1)
    p.add_argument("--scf-convergence", default="TightSCF")
    p.add_argument("--grid", default=None)
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    if not args.orca:
        p.error("no ORCA executable given. Pass --orca /full/path/to/orca, "
                "or set ORCA_BIN in your environment. ORCA needs the FULL "
                "path for its parallel startup.")
    deltas = sorted(set(float(d) for d in args.deltas))
    if len(deltas) < 2:
        p.error("--deltas needs at least two values to measure a drift")
    if min(deltas) <= 0:
        p.error("--deltas must be positive: the pair separation is a length")

    atoms = read(args.structure)
    print(f"structure     : {args.structure} ({len(atoms)} atoms)")
    print(f"deltas        : {deltas} A")
    print(f"cost          : {2 * len(deltas)} ORCA runs\n")

    from qmml import embedding as qmml_ee

    rows = []
    for k, d in enumerate(deltas):
        argv_d = [
            "--structure", args.structure, "--single-point",
            "--pc-scale", "1.0", "--dipole-delta", str(d),
            "--qm-radius", str(args.qm_radius),
            "--pc-cutoff", str(args.pc_cutoff),
            "--exclude-radius", str(args.exclude_radius),
            "--orca", args.orca, "--orca-dir", args.orca_dir,
            "--qm-method", args.qm_method, "--qm-basis", args.qm_basis,
            "--qm-charge", str(args.qm_charge), "--qm-mult", str(args.qm_mult),
            "--scf-convergence", args.scf_convergence,
            "--nprocs", str(args.nprocs), "--maxcore", str(args.maxcore),
            "--polar-model", args.polar_model, "--device", args.device,
        ]
        if args.solute:
            argv_d += ["--solute", args.solute]
        if args.qm_exclude:
            argv_d += ["--qm-exclude", args.qm_exclude]
        if args.grid:
            argv_d += ["--grid", args.grid]

        print(f"--- delta {d} A ({k + 1}/{len(deltas)}) " + "-" * 36)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qmml_ee.main(argv_d)
        info = qmml_ee.LAST_CALC.info

        if not info["n_point_charges"]:
            print(buf.getvalue()[-800:])
            p.error("no embedding charges: every atom is in the QM region, "
                    "so nothing depends on delta. Lower --qm-radius.")

        e_qm = info["e_elec_qm"]                    # eV
        e_ml = info["e_elec_ml_removed"]
        rows.append({
            "delta": d,
            "e_qm": e_qm, "e_ml": e_ml, "net": e_qm - e_ml,
            "fixed": info["e_ml_full"] - info["e_ml_sub"] + info["e_qm_vac"],
            "npc": info["n_point_charges"],
            "nexp": info["n_expanded_charges"],
        })
        print(f"  QM elec {e_qm:+.6f} eV   ML removed {e_ml:+.6f} eV   "
              f"net {(e_qm - e_ml) * 23.060548:+.3f} kcal/mol")

    # --- the delta-independent part must not have moved ----------------
    fixed = np.array([r["fixed"] for r in rows]) * 23.060548
    fixed_drift = float(fixed.max() - fixed.min())

    qm = np.array([r["e_qm"] for r in rows]) * 23.060548
    ml = np.array([r["e_ml"] for r in rows]) * 23.060548
    net = qm - ml
    total = fixed + net

    with open(args.out, "w") as fh:
        fh.write("delta,e_qm_kcal,e_ml_kcal,net_kcal,total_kcal,npc,nexp\n")
        for r, q_, m_, n_, t_ in zip(rows, qm, ml, net, total):
            fh.write(f"{r['delta']},{q_:.6f},{m_:.6f},{n_:.6f},{t_:.6f},"
                     f"{r['npc']},{r['nexp']}\n")

    print("\n" + "=" * 76)
    print(f"{'delta':>7} {'QM elec':>12} {'ML removed':>12} {'net':>10} "
          f"{'d(net)':>9}      (kcal/mol)")
    for r, q_, m_, n_ in zip(rows, qm, ml, net):
        print(f"{r['delta']:7.3f} {q_:12.3f} {m_:12.3f} {n_:10.3f} "
              f"{n_ - net[0]:9.3f}")
    print("=" * 76)

    qm_drift = float(qm.max() - qm.min())
    ml_drift = float(ml.max() - ml.min())
    net_drift = float(net.max() - net.min())
    excess = qm_drift - ml_drift

    print(f"QM term drift      : {qm_drift:8.3f} kcal/mol")
    print(f"classical drift    : {ml_drift:8.3f} kcal/mol  "
          f"(expansion truncation; the same charges, no SCF)")
    print(f"unexplained        : {excess:8.3f} kcal/mol")
    print(f"net correction     : {net_drift:8.3f} kcal/mol across the scan")
    print(f"wrote {args.out}")

    print("\nVERDICT")
    if fixed_drift > 1e-4:
        print(f"  INVALID. The delta-independent terms moved "
              f"{fixed_drift:.2e} kcal/mol across the scan. E_ML and "
              f"E_QM(vacuum) cannot depend on delta, so something else "
              f"changed between runs - a stale SCF guess is the usual "
              f"cause. Fix that before reading anything above.")
        return 1

    print(f"  The ML and vacuum terms are identical across the scan, so "
          f"every difference\n  above is the embedding.")

    if net_drift < 0.1 * args.tolerance:
        print(f"  FLAT. The net correction varies by {net_drift:.3f} "
              f"kcal/mol, far below the {args.tolerance} kcal/mol this "
              f"study needs to resolve. The large expanded charges are "
              f"harmless at these distances, and delta is not a free "
              f"parameter in the result.")
    elif net_drift < args.tolerance:
        print(f"  TOLERABLE. The net correction varies by {net_drift:.3f} "
              f"kcal/mol, below the {args.tolerance} kcal/mol threshold but "
              f"not negligible. Quote delta with any number from this "
              f"system.")
    else:
        print(f"  DELTA-DEPENDENT. The net correction varies by "
              f"{net_drift:.3f} kcal/mol, more than the {args.tolerance} "
              f"kcal/mol this study needs to resolve. The embedding energy "
              f"is partly a function of an arbitrary numerical parameter.")

    if excess > max(0.1, 0.5 * ml_drift):
        print(f"  The QM term drifts {excess:.3f} kcal/mol more than the "
              f"classical sum over the same\n  charges. Truncation cannot "
              f"explain that: it is the QM density responding to bare "
              f"charges,\n  which is overpolarization. Raising "
              f"--dipole-delta or --exclude-radius will reduce it;\n  "
              f"a smeared kernel in the energy path would remove it, and "
              f"is not implemented.")
    else:
        print(f"  The QM and classical terms drift together, so what "
              f"movement there is looks like\n  expansion truncation rather "
              f"than density response. Note that the classical term "
              f"expands\n  both sides and the QM term only the "
              f"environment, so this comparison is conservative:\n  it "
              f"bounds overpolarization from above, it does not rule it "
              f"out.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
