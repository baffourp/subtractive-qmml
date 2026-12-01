#!/usr/bin/env python3
"""The MLIP alone on the frames of a benchmark CSV, against full QM and the
embedding schemes (one ML pass per frame, no QM). Absolute energies are
comparable only at the model's training level, wB97M-V/def2-TZVPD.

Usage:
    python ml_vs_fullqm.py --trajectory data/trajectories/md_sample.traj \
        --benchmark-csv results/benchmark_wmv_r35.csv
"""
import argparse
import csv
import sys
from types import SimpleNamespace

import numpy as np
from ase.io import read

from qmml.embedding import build_ml_calculator

EV2KCAL = 23.060548


def score(pred, ref):
    """Mean offset of `pred - ref`, its spread, and the centered error."""
    d = (np.asarray(pred) - np.asarray(ref)) * EV2KCAL
    c = d - d.mean()
    return d.mean(), d.max() - d.min(), np.abs(c).mean(), np.abs(c).max()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", required=True)
    p.add_argument("--benchmark-csv", required=True,
                   help="a benchmark_*.csv carrying full_qm_abs")
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    with open(args.benchmark_csv) as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in ("full_qm_abs", "mechanical_abs",
                           "electrostatic_abs") if c not in rows[0]]
    if missing:
        print(f"{args.benchmark_csv} has no {', '.join(missing)}. It "
              f"predates the absolute-energy output; rerun the benchmark.",
              file=sys.stderr)
        return 1

    idx = [int(r["geometry"].split(":")[1]) for r in rows]
    frames = read(args.trajectory, index=":")
    # the CSV's frame indices must exist in this trajectory
    if max(idx) >= len(frames):
        print(f"{args.trajectory} has {len(frames)} frames, but "
              f"{args.benchmark_csv} names frame {max(idx)}.\nThis is not "
              f"the trajectory that benchmark ran on. Use that one, or run "
              f"this\nwhere it lives.", file=sys.stderr)
        return 1
    natoms = len(frames[idx[0]])
    if any(len(frames[i]) != natoms for i in idx):
        print("the named frames do not all have the same number of atoms",
              file=sys.stderr)
        return 1

    calc = build_ml_calculator(
        SimpleNamespace(mace_model_file=None, ml_model="polar",
                        polar_model=args.polar_model,
                        mace_size="medium", device=args.device))

    print(f"model         : MACE-POLAR {args.polar_model}")
    print(f"frames        : {len(idx)} from {args.trajectory} ({natoms} atoms)")
    print(f"QM energies   : {args.benchmark_csv}\n")

    e_ml = []
    for r, i in zip(rows, idx):
        a = frames[i].copy()
        a.calc = calc
        e_ml.append(a.get_potential_energy())
        print(f"  {r['geometry']:>10}  E_ML {e_ml[-1]:18.9f} eV")

    e_ml = np.array(e_ml)
    e_qm = np.array([float(r["full_qm_abs"]) for r in rows])
    e_me = np.array([float(r["mechanical_abs"]) for r in rows])
    e_el = np.array([float(r["electrostatic_abs"]) for r in rows])

    print("\n" + "=" * 72)
    print("against full QM, kcal/mol")
    print(f"{'':<16}{'offset':>10}{'spread':>9}{'centred MAE':>13}"
          f"{'centred max':>13}")
    for name, pred in (("MLIP alone", e_ml), ("mechanical", e_me),
                       ("electrostatic", e_el)):
        m, s, mae, mx = score(pred, e_qm)
        print(f"{name:<16}{m:10.3f}{s:9.3f}{mae:13.3f}{mx:13.3f}")
    print("=" * 72)

    _, _, mae_ml, _ = score(e_ml, e_qm)
    _, _, mae_me, _ = score(e_me, e_qm)
    _, _, mae_el, _ = score(e_el, e_qm)
    best = min(mae_me, mae_el)
    print("\nNULL TEST")
    if best < 0.7 * mae_ml:
        print(f"  The QM region earns its cost: {best:.3f} against "
              f"{mae_ml:.3f} kcal/mol for the\n  MLIP alone, a factor of "
              f"{mae_ml / best:.1f}.")
    elif mae_ml < 0.7 * best:
        print(f"  The QM region makes it WORSE: {best:.3f} against "
              f"{mae_ml:.3f} kcal/mol for the\n  MLIP alone. The embedding "
              f"is adding error, not removing it.")
    else:
        print(f"  No gain. {best:.3f} against {mae_ml:.3f} kcal/mol for the "
              f"MLIP alone.\n  An SCF per step buys nothing on this system, "
              f"and the scheme cannot be\n  justified by these numbers.")
    print("\nThe offset is the reference-energy mismatch between the model's "
          "atomic\nreferences and the QM method's electronic energy. It is "
          "constant at fixed\ncomposition, so only the spread and the "
          "centred columns are error.")

    if args.out:
        with open(args.out, "w") as f:
            f.write("geometry,e_ml_abs,mechanical_abs,electrostatic_abs,"
                    "full_qm_abs\n")
            for r, m in zip(rows, e_ml):
                f.write(f"{r['geometry']},{m:.9f},{r['mechanical_abs']},"
                        f"{r['electrostatic_abs']},{r['full_qm_abs']}\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
