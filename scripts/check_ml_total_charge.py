#!/usr/bin/env python3
"""Check that the MLIP reads the total charge: evaluate one structure at
two charges; identical energies mean atoms.info['charge'] is ignored.

Usage: python check_ml_total_charge.py --structure data/ean_cl.xyz
"""
import argparse
import sys
from types import SimpleNamespace

from ase.io import read

from qmml.embedding import build_ml_calculator, fragment_charge, set_ml_state

EV2KCAL = 23.060548


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--structure", required=True)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    atoms = read(args.structure)
    q = fragment_charge(atoms)
    calc = build_ml_calculator(
        SimpleNamespace(mace_model_file=None, ml_model="polar",
                        polar_model=args.polar_model,
                        mace_size="medium", device=args.device))

    print(f"structure     : {args.structure} ({len(atoms)} atoms)")
    print(f"formal charge : {q:+d}\n")

    energies = {}
    for test in (0, q) if q != 0 else (0, -1):
        a = atoms.copy()
        set_ml_state(a, test)
        a.calc = calc
        energies[test] = a.get_potential_energy()
        print(f"  charge {test:+d}  E = {energies[test]:18.9f} eV")

    a, b = sorted(energies)
    d = abs(energies[a] - energies[b]) * EV2KCAL
    print(f"\ndifference    : {d:.6f} kcal/mol")
    if d < 1e-6:
        print("\nFAIL. The two charges give the same energy, so the model is "
              "not reading\natoms.info['charge']. Check the MACE version and "
              "the key name before\ntrusting any ionic result.")
        return 1
    print("\nOK. The model responds to the charge it is given.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
