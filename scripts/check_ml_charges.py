#!/usr/bin/env python3
"""
Inspect the ML model's charges (one forward pass, no QM).

Reports each fragment's net charge, its dipole (exactly zero for a
centrosymmetric fragment), and the size of the charges |mu|/delta the
dipole expansion creates.

Usage: python check_ml_charges.py --structure data/decane.xyz
"""

import argparse
import sys

import numpy as np
from ase.io import read

# gas-phase experimental dipoles (D), for reference
REFERENCE_DIPOLE = {"H2O": 1.85, "CH4O": 1.70, "C2H6O": 1.69}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True)
    p.add_argument("--dipole-delta", type=float, default=0.1,
                   help="separation (A) of the +-q pair that represents an "
                        "atomic dipole, as used by the embedding")
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--ml-model", default="polar", choices=["polar", "off"])
    p.add_argument("--mace-size", default="medium")
    p.add_argument("--mace-model-file", default=None)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--solute", default=None,
                   help="solute atom indices, ZERO-BASED. Given one, the "
                        "check also reports the net charge of the "
                        "point-charge shell the embedding would build.")
    p.add_argument("--qm-radius", type=float, default=3.5)
    p.add_argument("--qm-exclude", default=None)
    p.add_argument("--pc-cutoff", type=float, default=12.0)
    p.add_argument("--neutral-tol", type=float, default=1e-3,
                   help="largest total system charge (e) treated as zero")
    p.add_argument("--leak-tol", type=float, default=0.02,
                   help="fragment net charge (e) above which the model's "
                        "inter-molecular charge transfer is called out")
    p.add_argument("--shell-tol", type=float, default=0.05,
                   help="net charge (e) of the point-charge shell above "
                        "which the embedding is called unsound")
    p.add_argument("--dipole-tol", type=float, default=0.05,
                   help="largest dipole (D) treated as zero for a "
                        "centrosymmetric fragment")
    args = p.parse_args(argv)

    from qmml.cluster import (find_molecules, parse_exclude,
                              select_qm_region)
    from qmml.embedding import (CalculatorCharges, build_ml_calculator,
                                environment_indices, summarise_charges)

    atoms = read(args.structure)
    atoms.pbc = False
    molecules = find_molecules(atoms)

    calc = build_ml_calculator(args)
    source = CalculatorCharges(calc)
    q = source.charges(atoms)
    mu = source.dipoles(atoms)

    model = (args.mace_model_file or
             (args.polar_model if args.ml_model == "polar" else args.mace_size))
    plural = "molecule" if len(molecules) == 1 else "molecules"
    print(f"structure     : {args.structure} ({len(atoms)} atoms, "
          f"{len(molecules)} {plural})")
    print(f"model         : {args.ml_model} {model} on {args.device}")
    if mu is None:
        print("atomic dipoles: NONE - this model has monopoles only, so the "
              "embedding would carry a small fraction of the real "
              "electrostatics")

    s = summarise_charges(atoms, molecules, q, mu, delta=args.dipole_delta)

    print("\nmonopoles by element (e)")
    head = f"  {'el':<4}{'n':>5}{'mean':>10}{'sd':>10}{'min':>10}{'max':>10}"
    if mu is not None:
        head += f"{'max |mu|':>11}"
    print(head)
    for sym, d in s["by_element"].items():
        row = (f"  {sym:<4}{d['n']:>5}{d['mean']:>10.4f}{d['sd']:>10.4f}"
               f"{d['min']:>10.4f}{d['max']:>10.4f}")
        if mu is not None:
            row += f"{d['dipole_max']:>11.4f}"
        print(row)

    print("\nfragments")
    print(f"  {'#':<4}{'formula':<10}{'net (e)':>12}{'mono (D)':>11}"
          f"{'total (D)':>11}  note")
    for k, f in enumerate(s["fragments"], 1):
        note = ""
        if f["centrosymmetric"]:
            note = ("centrosymmetric: dipole must be 0"
                    if len(s["fragments"]) == 1
                    else "centrosymmetric: dipole is induced")
        ref = REFERENCE_DIPOLE.get(f["formula"])
        if not note and ref and len(s["fragments"]) == 1:
            note = f"gas-phase experiment {ref:.2f} D"
        print(f"  {k:<4}{f['formula']:<10}{f['net']:>12.6f}"
              f"{f['dipole_monopole']:>11.3f}{f['dipole_total']:>11.3f}  {note}")

    e = s["expansion"]
    print(f"\npoint-charge expansion (delta = {e['delta']} A)")
    print(f"  largest monopole              : {e['max_abs_monopole']:.4f} e")
    if mu is not None:
        print(f"  extra charges from dipoles    : {e['n_extra']}")
        print(f"  largest expanded |q|          : {e['max_abs_q']:.4f} e")

    share = [f for f in s["fragments"] if f["dipole_total"] > 1e-6]
    if share:
        frac = np.mean([f["dipole_monopole"] / f["dipole_total"]
                        for f in share])
        print(f"  monopole share of the dipole  : {100 * frac:.1f} % "
              f"(the rest comes from the atomic dipoles)")

    print("\nverdicts")
    ok = True

    tot = s["total_charge"]
    if abs(tot) < args.neutral_tol:
        print(f"  [ok]    system is neutral ({tot:+.2e} e)")
    else:
        ok = False
        print(f"  [FAIL]  system carries {tot:+.4f} e. The embedding assumes "
              f"a neutral environment.")

    worst = max(s["fragments"], key=lambda f: abs(f["net"]))
    leak = abs(worst["net"])
    if leak < args.leak_tol:
        print(f"  [ok]    little charge moves between molecules (largest "
              f"fragment |net| {leak:.4f} e)")
    else:
        print(f"  [warn]  {worst['formula']} carries {worst['net']:+.4f} e. "
              f"The model moves charge between molecules, so a fragment is "
              f"not neutral on its own. What matters is the shell below, "
              f"not this number.")

    if args.solute is None:
        print("  [--]    no --solute, so the net charge of the point-charge "
              "shell was not checked. That is the number ORCA would see.")
    else:
        solute = []
        for part in args.solute.split(","):
            if "-" in part:
                a, b = part.split("-")
                solute.extend(range(int(a), int(b) + 1))
            else:
                solute.append(int(part))
        exclude = parse_exclude(atoms, molecules, args.qm_exclude)
        qm = select_qm_region(atoms, solute, args.qm_radius, molecules,
                              exclude)
        env = environment_indices(atoms, qm, q, molecules=molecules,
                                  pc_cutoff=args.pc_cutoff)
        shell = float(q[env].sum()) if len(env) else 0.0
        print(f"  [--]    QM region {len(qm)} atoms, shell {len(env)} atoms "
              f"at --qm-radius {args.qm_radius} / --pc-cutoff "
              f"{args.pc_cutoff}")
        if not len(env):
            print("  [--]    the shell is empty, so there is nothing to "
                  "check. Lower --qm-radius.")
        elif abs(shell) < args.shell_tol:
            print(f"  [ok]    the point-charge shell is neutral to "
                  f"{shell:+.4f} e")
        else:
            ok = False
            print(f"  [FAIL]  the point-charge shell carries {shell:+.4f} e. "
                  f"Whole-molecule selection cannot fix this: the molecules "
                  f"themselves are charged. A neutral QM region feels it "
                  f"through polarization rather than a monopole shift, but "
                  f"the size of the term depends on the region and the "
                  f"cutoff, which are choices.")

    sym_frags = [f for f in s["fragments"] if f["centrosymmetric"]]
    if not sym_frags:
        print("  [--]    no centrosymmetric fragment, so there is no "
              "exact reference dipole in this structure")
    elif len(s["fragments"]) > 1:
        worst_d = max(f["dipole_total"] for f in sym_frags)
        print(f"  [--]    {sym_frags[0]['formula']} is centrosymmetric but "
              f"not isolated, so its {worst_d:.3f} D is induced by the "
              f"environment, not error. Run the molecule alone for the "
              f"exact test.")
    else:
        worst_d = max(f["dipole_total"] for f in sym_frags)
        name = sym_frags[0]["formula"]
        if worst_d < args.dipole_tol:
            print(f"  [ok]    {name} is isolated and centrosymmetric, and "
                  f"the model gives {worst_d:.3f} D against an exact 0")
        elif worst_d < 10 * args.dipole_tol:
            print(f"  [warn]  {name} is isolated and centrosymmetric but the "
                  f"model gives {worst_d:.3f} D against an exact 0. Small, "
                  f"but it is pure error: compare it with the dipoles "
                  f"driving the embedding above.")
        else:
            ok = False
            print(f"  [FAIL]  {name} is isolated and centrosymmetric, so its "
                  f"dipole must be zero; the model gives {worst_d:.3f} D. "
                  f"The charge model is out of domain for this chemistry.")

    if mu is not None and e["max_abs_q"] > 1.0:
        print(f"  [warn]  the dipole expansion creates charges of "
              f"{e['max_abs_q']:.2f} e, far above any monopole here. "
              f"Electronic embedding fails by overpolarization before it "
              f"fails by anything else; raise --dipole-delta or check "
              f"--exclude-radius before a production run.")
    elif mu is not None:
        print(f"  [ok]    expanded charges stay below 1 e "
              f"({e['max_abs_q']:.2f} e)")

    print("\nThis checks the charge model, not the energy. A model can place "
          "charge correctly\nand still describe the interaction badly.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
