#!/usr/bin/env python3
"""Error against full QM as a function of lambda, from a benchmark CSV.

The energy is linear in lambda, so the relative energies at any lambda
follow from the lambda = 0 and lambda = 1 columns:

    E_rel(lambda) = (1 - lambda) E_rel(0) + lambda E_rel(1)

Each column is scored as the error about its own mean over the frames
(MAE and largest error). Also reports the lambda that minimizes the
squared error, which has a closed form.

Usage:
    python scripts/lambda_sweep.py results/benchmark_wmv_r35.csv
    python scripts/lambda_sweep.py results/benchmark_wmv_r0.csv --lambdas 0 0.25 0.5 1
"""
import argparse
import csv
import sys

import numpy as np


def centred(err):
    c = np.asarray(err, float) - np.mean(err)
    return np.abs(c).mean(), np.abs(c).max()


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--lambdas", type=float, nargs="+",
                   default=[-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--column", default="electrostatic_rel",
                   help="lambda = 1 column (default electrostatic_rel)")
    a = p.parse_args(argv)

    with open(a.csv) as f:
        rows = list(csv.DictReader(f))
    full = np.array([float(r["full_qm_rel"]) for r in rows])
    e0 = np.array([float(r["mechanical_rel"]) for r in rows]) - full
    e1 = np.array([float(r[a.column]) for r in rows]) - full

    print(f"{a.csv}: {len(rows)} frames, error about its own mean, kcal/mol")
    print(f"{'lambda':>8} {'MAE':>8} {'max':>8}")
    for lam in a.lambdas:
        mae, mx = centred((1 - lam) * e0 + lam * e1)
        print(f"{lam:8.2f} {mae:8.3f} {mx:8.3f}")

    d0, d = e0 - e0.mean(), (e1 - e1.mean()) - (e0 - e0.mean())
    lam_best = -np.dot(d0, d) / np.dot(d, d)
    mae, mx = centred((1 - lam_best) * e0 + lam_best * e1)
    print(f"least-squares lambda {lam_best:+.3f}: MAE {mae:.3f}, max {mx:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
