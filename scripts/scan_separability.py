#!/usr/bin/env python3
"""
Core-environment electrostatics as the environment is moved away.

Each environment molecule is displaced rigidly outward from the core's
center. At each displacement:

  bare        a 1/r sum over the model's own multipoles, both sides
              expanded; this is the term the subtractive scheme removes
  explicit    E_es(S) - E_es(C) - E_es(env), the model's own electrostatic
              energy, by fragment subtraction
  relaxation  the largest change in a predicted monopole between the full
              system and the isolated fragments

At large separation the bare and explicit terms agree. ML passes only.

Usage:
  python scan_separability.py --structure data/ethanol_water.xyz \
      --qm-radius 0 --out separability.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from ase.units import Hartree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qmml.cluster import find_molecules, select_qm_region, default_solute
from qmml.embedding import (CalculatorCharges, build_ml_calculator,
                            coulomb_interaction, expand_multipoles)

EV2KCAL = 23.060548


def parse_indices(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True)
    p.add_argument("--solute", default=None,
                   help="core atom indices, e.g. 0-8; default is the "
                        "largest fragment")
    p.add_argument("--qm-radius", type=float, default=0.0,
                   help="A. Whole molecules within this radius of the "
                        "solute join the core. 0 is the solute alone.")
    p.add_argument("--displacements", type=float, nargs="+",
                   default=[0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0],
                   help="A. Radial displacement of each environment "
                        "molecule away from the core.")
    p.add_argument("--out", default="separability.csv")
    p.add_argument("--dipole-delta", type=float, default=0.1)
    p.add_argument("--no-dipoles", action="store_true")
    # forwarded to build_ml_calculator
    p.add_argument("--ml-model", default="polar", choices=["polar", "off"])
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--mace-size", default="medium")
    p.add_argument("--mace-model-file", default=None)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args(argv)

    if args.ml_model != "polar":
        p.error("this diagnostic needs a model with explicit multipoles and "
                "a separable electrostatic energy; use --ml-model polar.")

    atoms = read(args.structure)
    atoms.pbc = False
    molecules = find_molecules(atoms)
    seed = (parse_indices(args.solute) if args.solute
            else default_solute(atoms, molecules))
    core = sorted(select_qm_region(atoms, seed, args.qm_radius,
                                   molecules=molecules))
    env = [i for i in range(len(atoms)) if i not in set(core)]
    if not env:
        p.error("the core covers every atom; lower --qm-radius.")

    calc = build_ml_calculator(args)
    provider = CalculatorCharges(calc, f"MACE-{args.ml_model}")

    # each environment molecule moves rigidly outward from the core's center
    core_set = set(core)
    env_mols = [[i for i in m if i not in core_set] for m in molecules]
    env_mols = [m for m in env_mols if m]
    if sum(len(m) for m in env_mols) != len(env):
        p.error("the environment is not a whole number of molecules; "
                "molecule detection and the core selection disagree.")
    c0 = atoms.positions[core].mean(axis=0)
    directions = []
    for m in env_mols:
        v = atoms.positions[m].mean(axis=0) - c0
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            p.error("an environment molecule shares the core's center of "
                    "geometry; no radial direction is defined for it.")
        directions.append(v / n)

    print(f"structure     : {args.structure}  {len(atoms)} atoms")
    print(f"core          : {len(core)} atoms, radius {args.qm_radius} A")
    print(f"environment   : {len(env)} atoms")
    print(f"geometry      : {len(env_mols)} environment molecules, each "
          f"displaced radially outward\n                from the core's "
          f"center of geometry; every molecule stays rigid\n")

    header = (f"{'disp':>6} {'min d':>7} {'bare':>12} {'explicit':>12} "
              f"{'ratio':>7} {'relax':>9}")
    print(header)
    print("-" * len(header))

    rows = []
    for d in args.displacements:
        a = atoms.copy()
        a.pbc = False
        for m, u in zip(env_mols, directions):
            a.positions[m] += d * u

        # bare sum over the whole-system multipoles
        q_s = provider.charges(a)
        mu_s = None if args.no_dipoles else provider.dipoles(a)
        cp, cq, _ = expand_multipoles(
            a.positions[core], q_s[core],
            None if mu_s is None else mu_s[core], args.dipole_delta)
        ep, eq, _ = expand_multipoles(
            a.positions[env], q_s[env],
            None if mu_s is None else mu_s[env], args.dipole_delta)
        e_bare = coulomb_interaction(cp, cq, ep, eq)[0]

        # the model's own term, by fragment subtraction
        sub_c, sub_e = a[core], a[env]
        sub_c.pbc = sub_e.pbc = False
        e_explicit = (provider.electrostatic_energy(a)
                      - provider.electrostatic_energy(sub_c)
                      - provider.electrostatic_energy(sub_e))

        # largest monopole change on isolating the fragments
        q_c = provider.charges(sub_c)
        q_e = provider.charges(sub_e)
        relax = max(float(np.abs(q_s[core] - q_c).max()),
                    float(np.abs(q_s[env] - q_e).max()))

        dmin = float(np.linalg.norm(
            a.positions[core][:, None, :] - a.positions[env][None, :, :],
            axis=2).min())
        ratio = e_explicit / e_bare if abs(e_bare) > 1e-12 else float("nan")

        print(f"{d:6.1f} {dmin:7.3f} {e_bare * EV2KCAL:12.4f} "
              f"{e_explicit * EV2KCAL:12.4f} {ratio:7.3f} {relax:9.2e}")
        rows.append({"displacement_A": d, "min_contact_A": dmin,
                     "bare_kcal": e_bare * EV2KCAL,
                     "explicit_kcal": e_explicit * EV2KCAL,
                     "ratio": ratio, "max_charge_relaxation_e": relax})

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote         : {args.out}")

    # smallest contact distance where the explicit term is most of the bare sum
    converged = [r for r in rows if abs(r["ratio"] - 1.0) < 0.1]
    if converged:
        r = min(converged, key=lambda r: r["min_contact_A"])
        print(f"separability  : the explicit term is within 10% of the bare "
              f"sum down to a closest\n                contact of "
              f"{r['min_contact_A']:.2f} A; below that it omits a growing "
              f"share of the\n                interaction.")
    else:
        print("separability  : the explicit term never comes within 10% of "
              "the bare sum over this\n                range. Extend "
              "--displacements before concluding anything: the two must\n"
              "                agree once the fragments are far apart.")
    trust = [r for r in rows if r["max_charge_relaxation_e"] > 1e-3]
    if trust:
        worst = max(trust, key=lambda r: r["max_charge_relaxation_e"])
        print(f"caution       : charge relaxation reaches "
              f"{worst['max_charge_relaxation_e']:.2e} e at "
              f"{worst['min_contact_A']:.2f} A contact, so the explicit\n"
              f"                column there contains fragment relaxation "
              f"as well as interaction.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
