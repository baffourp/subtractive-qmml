#!/usr/bin/env python3
"""Rescore a benchmark's lambda = 1 column with the core's multipoles in
E_perm^class from ML(C) instead of ML(S). Only the classical term changes:

    E(lambda=1, core from C) = E(lambda=1, core from S) + E_S - E_C

with E_S, E_C the classical sums for the two choices (two ML passes per
frame, no QM). QM region and exclusions as in benchmark_vs_fullqm.py.

Usage:
    python rescore_core_multipoles.py --structure data/ethanol_water.xyz \\
        --trajectory data/trajectories/md_sample.traj --benchmark-csv results/benchmark_wmv_r35.csv \\
        --qm-radius 3.5 [--exclude-radius 2.0] --out rescored_wmv_r35.csv
"""
import argparse
import csv
import sys
from types import SimpleNamespace

import numpy as np
from ase.io import read

EV2KCAL = 23.060548


def centred(err):
    err = np.asarray(err, float)
    c = err - err.mean()
    return np.abs(c).mean(), np.abs(c).max()


def excluded_charges(frame, qm, molecules, radius):
    """The benchmark's per-frame exclusion: whole molecules within radius."""
    zero = set()
    if radius <= 0:
        return zero
    qm_pos = frame.positions[qm]
    qm_set = set(qm)
    for mol in molecules:
        outside = [i for i in mol if i not in qm_set]
        if not outside:
            continue
        d = min(np.linalg.norm(qm_pos - frame.positions[i], axis=1).min()
                for i in mol)
        if d < radius:
            zero.update(outside)
    return zero


def multipoles(calc, atoms, charge, mult=1):
    from qmml.embedding import set_ml_state
    a = atoms.copy()
    a.pbc = False
    set_ml_state(a, charge, mult)
    a.calc = calc
    a.get_potential_energy()
    q = np.asarray(calc.results["charges"], float)
    mu = np.asarray(calc.results["density_coefficients"], float)[:, [3, 1, 2]]
    return q, mu


def e_perm(frame, qm, env, q_core, mu_core, q_env, mu_env, delta,
           sigma=None):
    from qmml.embedding import expand_multipoles, coulomb_interaction
    cp, cq, _ = expand_multipoles(frame.positions[qm], q_core, mu_core, delta)
    ep, eq, _ = expand_multipoles(frame.positions[env], q_env, mu_env, delta)
    return coulomb_interaction(cp, cq, ep, eq, sigma=sigma)[0]


def run(args, calc=None):
    from qmml.cluster import find_molecules, select_qm_region, default_solute
    from qmml.embedding import (build_ml_calculator, fragment_charge,
                                environment_indices)

    with open(args.benchmark_csv) as f:
        rows = list(csv.DictReader(f))
    atoms0 = read(args.structure)
    atoms0.pbc = False
    molecules = find_molecules(atoms0)
    if args.solute:
        solute = []
        for part in args.solute.split(","):
            if "-" in part:
                a, b = part.split("-")
                solute.extend(range(int(a), int(b) + 1))
            else:
                solute.append(int(part))
    else:
        solute = default_solute(atoms0, molecules)
    qm = sorted(select_qm_region(atoms0, solute, args.qm_radius, molecules))
    q_sys = fragment_charge(atoms0)
    q_core = fragment_charge(atoms0, qm)
    idx = [int(r["geometry"].split(":")[1]) for r in rows]

    if calc is None:
        calc = build_ml_calculator(
            SimpleNamespace(mace_model_file=None, ml_model="polar",
                            polar_model=args.polar_model,
                            mace_size="medium", device=args.device))
    print(f"QM region : {len(qm)} atoms, charge {q_core:+d} "
          f"(system {q_sys:+d}); exclude radius {args.exclude_radius} A")

    out = []
    for r, k in zip(rows, idx):
        frame = read(args.trajectory, index=k)
        frame.pbc = False
        q_s, mu_s = multipoles(calc, frame, q_sys, args.system_mult)
        q_c, mu_c = multipoles(calc, frame[qm], q_core, args.qm_mult)
        zero = excluded_charges(frame, qm, molecules, args.exclude_radius)
        env = list(environment_indices(frame, qm, q_s, molecules=molecules,
                                       pc_cutoff=None,
                                       zero_charge_indices=zero))
        es = e_perm(frame, qm, env, q_s[qm], mu_s[qm], q_s[env], mu_s[env],
                    args.dipole_delta)
        ec = e_perm(frame, qm, env, q_c, mu_c, q_s[env], mu_s[env],
                    args.dipole_delta)
        row = dict(geometry=r["geometry"], e_perm_S=es * EV2KCAL,
                   e_perm_C=ec * EV2KCAL)
        if args.sigma:
            row["e_smeared_S"] = EV2KCAL * e_perm(
                frame, qm, env, q_s[qm], mu_s[qm], q_s[env], mu_s[env],
                args.dipole_delta, sigma=args.sigma)
            row["e_smeared_C"] = EV2KCAL * e_perm(
                frame, qm, env, q_c, mu_c, q_s[env], mu_s[env],
                args.dipole_delta, sigma=args.sigma)
        out.append(row)
        print(f"{r['geometry']:>10}  E_perm  core from S {row['e_perm_S']:9.3f}"
              f"   core from C {row['e_perm_C']:9.3f}  kcal/mol", flush=True)

    e_s = np.array([o["e_perm_S"] for o in out])
    e_c = np.array([o["e_perm_C"] for o in out])
    shift = (e_s - e_c) - (e_s - e_c)[0]
    full = np.array([float(r["full_qm_rel"]) for r in rows])
    mech = np.array([float(r["mechanical_rel"]) for r in rows])
    elec = np.array([float(r["electrostatic_rel"]) for r in rows])
    elec_c = elec + shift
    print(f"\nmean E_perm^class: core from S {e_s.mean():.2f}, from C "
          f"{e_c.mean():.2f} kcal/mol")
    print("error about its own mean (MAE, max), kcal/mol:")
    if "mlip_rel" in rows[0]:
        mlip = np.array([float(r["mlip_rel"]) for r in rows])
        print("  MLIP                 %.3f  %.3f" % centred(mlip - full))
    print("  lambda=0             %.3f  %.3f" % centred(mech - full))
    print("  lambda=1, core S     %.3f  %.3f" % centred(elec - full))
    print("  lambda=1, core C     %.3f  %.3f" % centred(elec_c - full))
    if args.out:
        with open(args.out, "w") as f:
            keys = list(out[0].keys()) + ["electrostatic_rel_coreC"]
            f.write(",".join(keys) + "\n")
            for o, e in zip(out, elec_c):
                f.write(",".join(str(o[k]) if k == "geometry"
                                 else f"{o[k]:.6f}" for k in keys[:-1])
                        + f",{e:.6f}\n")
        print(f"wrote {args.out}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--benchmark-csv", required=True)
    p.add_argument("--qm-radius", type=float, default=0.0)
    p.add_argument("--exclude-radius", type=float, default=0.0)
    p.add_argument("--solute", default=None)
    p.add_argument("--qm-mult", type=int, default=1)
    p.add_argument("--system-mult", type=int, default=1)
    p.add_argument("--dipole-delta", type=float, default=0.1)
    p.add_argument("--sigma", type=float, default=None,
                   help="also report the smeared-kernel sum at this width")
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
