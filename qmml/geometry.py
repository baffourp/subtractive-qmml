"""Geometry generation and structural measures for embedding tests."""

import numpy as np
from ase.io import read

# minimum intermolecular contact, as a fraction of the input structure's
CONTACT_TOL_DEFAULT = 0.85


def _random_rotation(rng, max_angle_deg):
    """Small random rotation matrix (axis-angle)."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    th = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def _mol_id(natoms, molecules):
    """Map atom index -> molecule index (-1 if in no molecule)."""
    out = -np.ones(natoms, dtype=int)
    for k, mol in enumerate(molecules or []):
        out[list(mol)] = k
    return out


def min_intermolecular(positions, mol_of):
    """Shortest distance (A) between atoms of different molecules."""
    d = np.linalg.norm(positions[:, None, :] - positions[None], axis=-1)
    same = mol_of[:, None] == mol_of[None]
    d[same] = np.inf
    return float(d.min())


def make_geometries(atoms, nframes, amplitude, seed, traj=None, skip=0.25,
                    mode="rigid", molecules=None, solute=None,
                    max_angle=10.0, freeze_solute=False,
                    min_contact=None, contact_tol=CONTACT_TOL_DEFAULT, max_tries=60):
    """Generate displaced frames, returning (frames, labels).

    mode="rigid" moves each molecule as a rigid body, "rattle" displaces
    every atom, "traj" reads frames from `traj`. A frame whose closest
    intermolecular contact falls below `min_contact` (default contact_tol x
    the input's) is regenerated with a damped displacement. Amplitudes in
    Angstrom, `max_angle` in degrees.
    """
    if traj:
        frames = read(traj, index=":")
        lo = int(len(frames) * skip)
        idx = sorted(set(np.linspace(lo, len(frames) - 1, nframes).astype(int)))
        return [frames[i] for i in idx], [f"traj:{i}" for i in idx]

    rng = np.random.default_rng(seed)
    out, labels = [atoms.copy()], ["input"]

    mol_of = _mol_id(len(atoms), molecules)
    guarded = (molecules is not None) and (mol_of >= 0).any()
    if guarded:
        base_contact = min_intermolecular(atoms.positions, mol_of)
        floor = (min_contact if min_contact is not None
                 else contact_tol * base_contact)
        print(f"contact guard  : input closest intermolecular contact "
              f"{base_contact:.3f} A, frames kept above {floor:.3f} A")
    else:
        base_contact, floor = None, None
        print("contact guard  : no molecule list given - frames are NOT "
              "checked for overlap")

    if mode == "rattle":
        for k in range(nframes - 1):
            for t in range(max_tries):
                damp = 0.8 ** t
                a = atoms.copy()
                a.positions += rng.normal(scale=amplitude * damp,
                                          size=a.positions.shape)
                if not guarded:
                    break
                c = min_intermolecular(a.positions, mol_of)
                if c >= floor:
                    break
            else:
                raise RuntimeError(
                    f"rattle frame {k + 1}: could not keep the closest "
                    f"intermolecular contact above {floor:.3f} A in "
                    f"{max_tries} tries. Lower --amplitude.")
            if guarded and damp < 1.0:
                print(f"  rattle{k + 1}: amplitude damped x{damp:.2f} "
                      f"-> contact {c:.3f} A")
            out.append(a)
            labels.append(f"rattle{k + 1}")
        return out, labels

    solute_set = set(solute or [])
    if freeze_solute:
        movable = [m for m in (molecules or []) if not (set(m) & solute_set)]
    else:
        movable = list(molecules or [])
    if not movable:
        raise ValueError("rigid mode needs molecules to move; "
                         "use --mode rattle")
    for k in range(nframes - 1):
        for t in range(max_tries):
            damp = 0.8 ** t
            a = atoms.copy()
            for mol in movable:
                idx = list(mol)
                pos = a.positions[idx]
                com = pos.mean(axis=0)
                R = _random_rotation(rng, max_angle * damp)
                shift = rng.normal(scale=amplitude * damp, size=3)
                a.positions[idx] = (pos - com) @ R.T + com + shift
            if not guarded:
                break
            c = min_intermolecular(a.positions, mol_of)
            if c >= floor:
                break
        else:
            raise RuntimeError(
                f"rigid frame {k + 1}: could not keep the closest "
                f"intermolecular contact above {floor:.3f} A in "
                f"{max_tries} tries. Lower --amplitude / --max-angle.")
        if guarded:
            note = (f"  rigid{k + 1}: contact {c:.3f} A" +
                    (f", displacement damped x{damp:.2f} "
                     f"({amplitude * damp:.3f} A / "
                     f"{max_angle * damp:.1f} deg)" if damp < 1.0 else ""))
            print(note)
        out.append(a)
        labels.append(f"rigid{k + 1}")
    return out, labels


def hbond_cuts(atoms, qm, cutoff=2.5):
    """Count H...O pairs closer than `cutoff` (A) that straddle the QM
    boundary."""
    qm = set(int(i) for i in qm)
    out = [i for i in range(len(atoms)) if i not in qm]
    if not qm or not out:
        return 0
    sym = atoms.get_chemical_symbols()
    pos = atoms.positions
    n = 0
    for i in qm:
        for j in out:
            if {sym[i], sym[j]} == {"H", "O"} and \
                    np.linalg.norm(pos[i] - pos[j]) < cutoff:
                n += 1
    return n


def fit_residual(w_large, w_small, d_large, d_small):
    """Fit w(d) = A d^2 + B from two step sizes, returning (A, B)."""
    denom = d_large ** 2 - d_small ** 2
    a = (w_large - w_small) / denom if denom else 0.0
    return a, max(0.0, w_small - a * d_small ** 2)


