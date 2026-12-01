#!/usr/bin/env python3
"""Build a solute solvated by ethylammonium nitrate ion pairs.

Each ion is attached to an existing donor or acceptor by one hydrogen
bond, choosing the most compact placement that clears the contact floor.
Formal charges are written as `initial_charges`. Equilibrate before use
(prepare_md.py).

Usage:
    python build_il_cluster.py --solute "CC(=O)[O-]" --solute-charge -1
    python build_il_cluster.py --solute Cl --solute-charge -1 --pairs 4
"""
import argparse

import numpy as np
from ase import Atoms
from ase.io import write
from ase.neighborlist import natural_cutoffs, NeighborList
from rdkit import Chem
from rdkit.Chem import AllChem

HB = 1.95           # A, the H...O separation of the bond being built
MIN_CONTACT = 1.70  # A, everything else stays clear of this


# --- fragments -----------------------------------------------------------
def from_smiles(smiles, seed=0xf00d):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    c = m.GetConformer()
    return Atoms([a.GetSymbol() for a in m.GetAtoms()],
                 positions=[list(c.GetAtomPosition(i))
                            for i in range(m.GetNumAtoms())])


def nitrate():
    """Planar D3h NO3-, N-O 1.25 A."""
    r, a = 1.25, np.deg2rad([90, 210, 330])
    return Atoms("NOOO", positions=[[0, 0, 0]] +
                 [[r * np.cos(t), r * np.sin(t), 0] for t in a])


def charged(atoms, q):
    """Put a fragment's formal charge on its first atom."""
    c = np.zeros(len(atoms))
    c[0] = q
    atoms.set_initial_charges(c)
    return atoms


# --- hydrogen-bond sites -------------------------------------------------
def sites(atoms):
    """(donor H indices, acceptor O indices): H bonded to N or O, and any O."""
    nl = NeighborList(natural_cutoffs(atoms, mult=1.2), skin=0.0,
                      self_interaction=False, bothways=True)
    nl.update(atoms)
    sym = atoms.get_chemical_symbols()
    donors = [i for i, s in enumerate(sym)
              if s == "H" and any(sym[int(j)] in ("N", "O")
                                  for j in nl.get_neighbors(i)[0])]
    return donors, [i for i, s in enumerate(sym) if s == "O"]


def _align(a, b):
    """Rotation taking vector a onto the direction of b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:
        p = np.array([0.0, 1.0, 0.0]) if abs(a[0]) > 0.9 \
            else np.array([1.0, 0.0, 0.0])
        return _spin(np.cross(a, p), np.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _spin(axis, theta):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def place(cluster, ion, rng, used, trials=6000):
    """Attach `ion` to a site of the cluster by one hydrogen bond (length
    HB), keeping the placement that clears MIN_CONTACT with its centroid
    closest to the cluster's."""
    c_don, c_acc = sites(cluster)
    i_don, i_acc = sites(ion)
    options = ([(s, t) for s in i_don for t in c_acc]
               + [(s, t) for s in i_acc for t in c_don])
    if not options:
        return None

    pos = cluster.get_positions()
    centroid = pos.mean(axis=0)
    p0 = ion.get_positions()
    p0 = p0 - p0.mean(axis=0)

    best, best_score, best_t = None, np.inf, None
    for _ in range(trials):
        s_idx, t_idx = options[rng.integers(len(options))]
        # spread the bonds over sites instead of crowding one oxygen
        if used.get(t_idx, 0) and rng.random() < 0.8:
            continue
        w = rng.normal(size=3)
        w /= np.linalg.norm(w)
        q = p0 @ (_spin(w, rng.uniform(0, 2 * np.pi))
                  @ _align(p0[s_idx], -w)).T
        q += (pos[t_idx] + HB * w) - q[s_idx]
        score = np.linalg.norm(q.mean(axis=0) - centroid)
        if score >= best_score:
            continue
        d = np.linalg.norm(q[:, None, :] - pos[None, :, :], axis=-1)
        if d.min() >= MIN_CONTACT:
            best, best_score, best_t = q.copy(), score, t_idx
    if best is None:
        return None
    used[best_t] = used.get(best_t, 0) + 1
    out = ion.copy()
    out.set_positions(best)
    return out


def hbonds(atoms, cutoff=2.45):
    """Count H...O contacts between different fragments."""
    nl = NeighborList(natural_cutoffs(atoms, mult=1.2), skin=0.0,
                      self_interaction=False, bothways=True)
    nl.update(atoms)
    un, frag = set(range(len(atoms))), {}
    n = 0
    while un:
        s = un.pop()
        grp, st = {s}, [s]
        while st:
            i = st.pop()
            for j in nl.get_neighbors(i)[0]:
                j = int(j)
                if j not in grp:
                    grp.add(j)
                    un.discard(j)
                    st.append(j)
        for i in grp:
            frag[i] = n
        n += 1
    don, acc = sites(atoms)
    d = atoms.get_all_distances()
    return sum(1 for h in don for o in acc
               if frag[h] != frag[o] and d[h, o] < cutoff), n


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--solute", default="CC(=O)[O-]",
                   help="SMILES, or an element symbol for a monatomic ion")
    p.add_argument("--solute-charge", type=int, default=-1)
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="il_cluster.xyz")
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    monatomic = (len(args.solute) <= 2 and args.solute.isalpha()
                 and args.solute[0].isupper())
    solute = (Atoms(args.solute, positions=[[0.0, 0.0, 0.0]]) if monatomic
              else from_smiles(args.solute))
    cluster = charged(solute, args.solute_charge)
    n_solute = len(cluster)

    ions = {"+": charged(from_smiles("CC[NH3+]"), +1),
            "-": charged(nitrate(), -1)}
    # cation first, next to the anionic solute
    order = ["+", "-"] * args.pairs
    used, loose = {}, 0
    for kind in order:
        got = place(cluster, ions[kind], rng, used)
        if got is None:
            raise RuntimeError(
                "no free donor or acceptor left to hang an ion from. "
                "Lower --pairs, or raise MIN_CONTACT's trial count.")
        cluster += got

    q = int(round(cluster.get_initial_charges().sum()))
    pos = cluster.get_positions()
    span = np.linalg.norm(pos - pos.mean(axis=0), axis=1).max()
    nhb, nfrag = hbonds(cluster)
    print(f"solute        : {args.solute}  ({n_solute} atoms, "
          f"{args.solute_charge:+d})")
    print(f"solvent       : {args.pairs} ethylammonium nitrate pairs")
    print(f"atoms         : {len(cluster)}  "
          f"({cluster.get_chemical_formula()})")
    print(f"fragments     : {nfrag}")
    print(f"total charge  : {q:+d}")
    print(f"radius        : {span:.2f} A from the centroid")
    print(f"H bonds       : {nhb} inter-ion H...O contacts under 2.45 A")

    write(args.out, cluster, format="extxyz")
    print(f"wrote {args.out}")
    return cluster


if __name__ == "__main__":
    main()
