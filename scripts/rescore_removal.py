#!/usr/bin/env python3
"""Rescore the lambda = 1 column with other choices of the removed term.

Changing the removed term from E_bare to E_x shifts each frame's energy by
E_bare - E_x (ML passes only, no QM). The removals scored:

    bare          E_bare                          what the code does
    smeared       E_smeared                       the model's own kernel
    explicit      E_model                         E_es(S) - E_es(C) - E_es(M)
    bare+model    E_bare + E_model                both subtracted
    partitioned   E_model + (E_bare - E_smeared)  model's term where it has
                                                  one, classical remainder

E_model also contains the repolarization of the isolated fragments.
Only for runs without --exclude-radius.

Usage:
    python rescore_removal.py --structure data/ethanol_water.xyz \\
        --trajectory data/trajectories/md_sample.traj --benchmark-csv results/benchmark_wmv_r35.csv \\
        --qm-radius 3.5
"""
import argparse
import csv
import sys
from types import SimpleNamespace

import numpy as np
from ase.io import read

EV2KCAL = 23.060548


def score(pred, ref):
    d = (np.asarray(pred) - np.asarray(ref)) * EV2KCAL
    c = d - d.mean()
    return d.mean(), d.max() - d.min(), np.abs(c).mean(), np.abs(c).max()


def three_removals(frame, qm, calc, q_sys, q_core, delta, sigma):
    """(E_bare, E_smeared, E_model) for one frame, in eV."""
    from qmml.embedding import (expand_multipoles, coulomb_interaction,
                                set_ml_state)
    env = [i for i in range(len(frame)) if i not in set(qm)]

    full = frame.copy()
    set_ml_state(full, q_sys)
    full.calc = calc
    full.get_potential_energy()
    q = np.asarray(calc.results["charges"], dtype=float)
    p = calc.results.get("density_coefficients")
    mu = None if p is None else np.asarray(p, dtype=float)[:, [3, 1, 2]]
    es_full = float(calc.results["electrostatic_energy"])

    qm_pos, qm_q, _ = expand_multipoles(
        frame.positions[qm], q[qm], None if mu is None else mu[qm], delta)
    env_pos, env_q, _ = expand_multipoles(
        frame.positions[env], q[env], None if mu is None else mu[env], delta)
    e_bare = coulomb_interaction(qm_pos, qm_q, env_pos, env_q)[0]
    e_smear = coulomb_interaction(qm_pos, qm_q, env_pos, env_q,
                                  sigma=sigma)[0]

    es = []
    for idx, charge in ((qm, q_core), (env, q_sys - q_core)):
        frag = frame[idx]
        frag.pbc = False
        set_ml_state(frag, charge)
        frag.calc = calc
        frag.get_potential_energy()
        es.append(float(calc.results["electrostatic_energy"]))
    return e_bare, e_smear, es_full - es[0] - es[1]


def run(args, calc=None):
    from qmml.cluster import (find_molecules, select_qm_region,
                              default_solute, molecule_formula)
    from qmml.embedding import (build_ml_calculator, fragment_charge,
                                find_smearing_width, CalculatorCharges)

    with open(args.benchmark_csv) as f:
        rows = list(csv.DictReader(f))
    need = ("full_qm_abs", "mechanical_abs", "electrostatic_abs")
    if any(c not in rows[0] for c in need):
        print(f"{args.benchmark_csv} has no absolute-energy columns; it "
              f"predates them.", file=sys.stderr)
        return 1

    atoms0 = read(args.structure)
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
    qm = select_qm_region(atoms0, solute, args.qm_radius, molecules)
    q_sys = fragment_charge(atoms0)
    q_core = fragment_charge(atoms0, qm)

    idx = [int(r["geometry"].split(":")[1]) for r in rows]
    frames = read(args.trajectory, index=":")
    if max(idx) >= len(frames):
        print(f"{args.trajectory} has {len(frames)} frames, but "
              f"{args.benchmark_csv} names frame {max(idx)}. This is not "
              f"the trajectory that benchmark ran on.", file=sys.stderr)
        return 1

    if calc is None:
        calc = build_ml_calculator(
            SimpleNamespace(mace_model_file=None, ml_model="polar",
                            polar_model=args.polar_model,
                            mace_size="medium", device=args.device))
    sigma = args.smearing_width or find_smearing_width(
        CalculatorCharges(calc))
    if not sigma:
        print("could not read the model's smearing width; pass "
              "--smearing-width", file=sys.stderr)
        return 1

    print(f"QM region     : {len(qm)} atoms -> "
          f"{molecule_formula(atoms0, qm)}")
    print(f"charge        : system {q_sys:+d}, QM region {q_core:+d}")
    print(f"smearing      : sigma = {sigma:.2f} A")
    print(f"frames        : {len(idx)} from {args.trajectory}\n")
    print(f"{'frame':>10} {'E_bare':>10} {'E_smeared':>10} {'E_model':>10}"
          f"   (kcal/mol)")

    bare, smear, model = [], [], []
    for r, i in zip(rows, idx):
        b, s, m = three_removals(frames[i], qm, calc, q_sys, q_core,
                                 args.dipole_delta, sigma)
        bare.append(b); smear.append(s); model.append(m)
        print(f"{r['geometry']:>10} {b * EV2KCAL:10.3f} "
              f"{s * EV2KCAL:10.3f} {m * EV2KCAL:10.3f}")
    bare, smear, model = map(np.array, (bare, smear, model))
    print(f"{'mean':>10} {bare.mean() * EV2KCAL:10.3f} "
          f"{smear.mean() * EV2KCAL:10.3f} {model.mean() * EV2KCAL:10.3f}")

    e_qm = np.array([float(r["full_qm_abs"]) for r in rows])
    e_me = np.array([float(r["mechanical_abs"]) for r in rows])
    e_el = np.array([float(r["electrostatic_abs"]) for r in rows])
    variants = [
        ("bare (current)", e_el),
        ("smeared", e_el + bare - smear),
        ("explicit", e_el + bare - model),
        ("bare+model", e_el - model),
        ("partitioned", e_el + smear - model),
    ]

    print("\n" + "=" * 70)
    print("against full QM, kcal/mol")
    print(f"{'':<22}{'offset':>10}{'spread':>9}{'MAE':>9}{'max':>9}")
    if "mlip_abs" in rows[0]:
        e_ml = np.array([float(r["mlip_abs"]) for r in rows])
        print(f"{'MLIP alone':<22}"
              + "".join(f"{v:{w}.3f}" for v, w in
                        zip(score(e_ml, e_qm), (10, 9, 9, 9))))
    print(f"{'mechanical':<22}"
          + "".join(f"{v:{w}.3f}" for v, w in
                    zip(score(e_me, e_qm), (10, 9, 9, 9))))
    print("electrostatic, removing:")
    for name, e in variants:
        print(f"  {name:<20}"
              + "".join(f"{v:{w}.3f}" for v, w in
                        zip(score(e, e_qm), (10, 9, 9, 9))))
    print("=" * 70)
    print("MAE and max are about each row's own mean; offset is that mean.")

    if args.out:
        with open(args.out, "w") as f:
            f.write("geometry,e_bare,e_smeared,e_model\n")
            for r, b, s, m in zip(rows, bare, smear, model):
                f.write(f"{r['geometry']},{b:.9f},{s:.9f},{m:.9f}\n")
        print(f"\nwrote {args.out} (eV)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--structure", required=True)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--benchmark-csv", required=True)
    p.add_argument("--qm-radius", type=float, required=True,
                   help="the radius the benchmark CSV was run at")
    p.add_argument("--solute", default=None)
    p.add_argument("--dipole-delta", type=float, default=0.1)
    p.add_argument("--smearing-width", type=float, default=None)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
