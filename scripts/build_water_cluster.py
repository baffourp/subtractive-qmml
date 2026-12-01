#!/usr/bin/env python3
"""Build a neutral solute in a water cluster, solute atoms first.

Waters are added one at a time at the free position closest to the
solute, with random orientations; relax and equilibrate with prepare_md.py.
A charged solute needs --allow-charged (its formal charge is written on its
first atom). --donors first places that many waters hydrogen-bonded to one
solute atom.

Usage:
    python build_water_cluster.py --solute "Nc1ccc(cc1)[N+](=O)[O-]" \
        --waters 32 --out data/pna_water.xyz
    python build_water_cluster.py --solute "[O-]c1ccccc1" --allow-charged \
        --donors 3 --donor-site 0 --waters 8 --out data/phenolate_water.xyz
    python build_water_cluster.py --solute-xyz data/fe_aqua.xyz \
        --allow-charged --waters 55 --shell 7.0 --out data/fe_aqua_water.xyz
"""
import argparse

import numpy as np
from ase import Atoms
from ase.io import write
from rdkit import Chem
from rdkit.Chem import AllChem

O_HEAVY = 2.75      # A, water O to any heavy atom already placed
ANY_CONTACT = 1.80  # A, every other atom pair between molecules
SHELL = 6.0         # A, default for --shell


def from_smiles(smiles, seed=0xf00d):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    c = m.GetConformer()
    a = Atoms([x.GetSymbol() for x in m.GetAtoms()],
              positions=[list(c.GetAtomPosition(i))
                         for i in range(m.GetNumAtoms())])
    q = Chem.GetFormalCharge(m)
    return a, q


def water(rng):
    """A rigid water, 0.957 A and 104.5 deg, randomly rotated about O."""
    t = np.deg2rad(104.5) / 2
    xyz = np.array([[0, 0, 0],
                    [0.957 * np.sin(t), 0.957 * np.cos(t), 0],
                    [-0.957 * np.sin(t), 0.957 * np.cos(t), 0]])
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return xyz @ R.T


def donor_water(acceptor, away, k, n, r_oo=2.75):
    """A water donating a hydrogen bond to `acceptor`, placed on a 60-deg
    cone around `away`, spread by 360/n deg in azimuth."""
    u = away / np.linalg.norm(away)
    t = np.cross(u, [1.0, 0, 0])
    if np.linalg.norm(t) < 0.1:
        t = np.cross(u, [0, 1.0, 0])
    t /= np.linalg.norm(t)
    w = np.cross(u, t)
    phi = 2 * np.pi * k / n
    th = np.deg2rad(60)
    d = np.cos(th) * u + np.sin(th) * (np.cos(phi) * t + np.sin(phi) * w)
    o = acceptor + r_oo * d
    h1 = o - 0.97 * d                       # pointing at the acceptor
    ang = np.deg2rad(104.5)
    side = np.cross(d, w if abs(np.dot(d, w)) < 0.9 else t)
    side /= np.linalg.norm(side)
    h2 = o + 0.96 * (np.cos(np.pi - ang) * d + np.sin(np.pi - ang) * side)
    return np.array([o, h1, h2])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--solute", help="SMILES")
    src.add_argument("--solute-xyz",
                     help="a structure file used as the solute as it is, "
                          "e.g. a metal ion with its first shell; formal "
                          "charges are read from its initial_charges")
    p.add_argument("--waters", type=int, default=32)
    p.add_argument("--candidates", type=int, default=20000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--shell", type=float, default=SHELL,
                   help="A, candidate water positions are drawn within this "
                        "of a solute heavy atom; about 3.7 per shell")
    p.add_argument("--allow-charged", action="store_true",
                   help="accept an ionic solute; its formal charge goes on "
                        "its first atom")
    p.add_argument("--donors", type=int, default=0,
                   help="waters hydrogen-bonded to --donor-site, placed "
                        "first (counted in --waters)")
    p.add_argument("--donor-site", type=int, default=0,
                   help="solute atom index the --donors waters bond to")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.solute_xyz:
        from ase.io import read
        sol = read(args.solute_xyz)
        q = int(round(sol.get_initial_charges().sum()))
    else:
        sol, q = from_smiles(args.solute)
    if q != 0 and not args.allow_charged:
        raise SystemExit(f"solute carries {q:+d}; pass --allow-charged to "
                         f"build an ionic solute")
    sol.positions -= sol.positions.mean(axis=0)
    heavy = [i for i, s in enumerate(sol.get_chemical_symbols()) if s != "H"]

    # candidate O positions within SHELL of the solute
    lo = sol.positions.min(axis=0) - args.shell
    hi = sol.positions.max(axis=0) + args.shell
    cand = rng.uniform(lo, hi, size=(args.candidates, 3))
    d = np.linalg.norm(cand[:, None] - sol.positions[heavy][None], axis=2).min(axis=1)
    keep = (d > O_HEAVY) & (d < args.shell)
    cand, d = cand[keep], d[keep]
    order = np.argsort(d)            # nearest the solute surface first

    pos = sol.positions.copy()
    sym = list(sol.get_chemical_symbols())
    added = 0
    if args.donors:
        site = args.donor_site
        d = np.linalg.norm(sol.positions - sol.positions[site], axis=1)
        d[site] = np.inf
        heavy_nb = min((i for i in range(len(sol)) if sym[i] != "H"),
                       key=lambda i: d[i])
        away = sol.positions[site] - sol.positions[heavy_nb]
        for k in range(args.donors):
            w = donor_water(sol.positions[site], away, k, args.donors)
            if np.linalg.norm(pos[:, None] - w[None], axis=2).min() < ANY_CONTACT - 0.1:
                raise SystemExit(f"donor water {k} clashes with the solute")
            pos = np.vstack([pos, w])
            sym += ["O", "H", "H"]
            added += 1
    for k in order:
        if added == args.waters:
            break
        o = cand[k]
        hv = np.array([s != "H" for s in sym])
        if np.linalg.norm(pos[hv] - o, axis=1).min() < O_HEAVY:
            continue
        for _ in range(30):            # a few orientations before giving up
            w = water(rng) + o
            if np.linalg.norm(pos[:, None] - w[None], axis=2).min() >= ANY_CONTACT:
                pos = np.vstack([pos, w])
                sym += ["O", "H", "H"]
                added += 1
                break
    if added < args.waters:
        raise SystemExit(f"placed only {added} of {args.waters} waters; "
                         f"raise --candidates or --shell")

    atoms = Atoms(sym, positions=pos)
    charges = np.zeros(len(atoms))
    charges[0] = q
    atoms.set_initial_charges(charges)
    write(args.out, atoms)
    n = len(sol)
    dmin = np.linalg.norm(pos[:n, None] - pos[None, n:], axis=2).min()
    print(f"wrote {args.out}: {len(atoms)} atoms, solute {sol.get_chemical_formula()} "
          f"(atoms 0-{n - 1}) + {added} waters; closest solute-water contact "
          f"{dmin:.2f} A")


if __name__ == "__main__":
    main()
