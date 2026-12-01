"""
Relative energies from the ML model alone (the n_QM = 0 row of the
radius scan), on the same frames, with the shortest intermolecular contact
of each frame and a fit of dE against the number of QM atoms.

Usage: python ml_only.py --trajectory data/md_start.xyz --nframes 4 --radius-csv radius_scan.csv
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ase.io import read

EV2KCAL = 23.060548


def closest_contact(atoms, molecules):
    """Shortest distance between different molecules, and the pair involved."""
    mol_of = _mol_id(len(atoms), molecules)
    best = min_intermolecular(atoms.positions, mol_of)
    pair = (None, None)
    for a in range(len(molecules)):
        for b in range(a + 1, len(molecules)):
            d = np.linalg.norm(
                atoms.positions[molecules[a]][:, None, :]
                - atoms.positions[molecules[b]][None], axis=-1).min()
            if abs(d - best) < 1e-12:
                return best, (a, b)
    return best, pair


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--nframes", type=int, default=4)
    p.add_argument("--rigid-frames", action="store_true", default=True,
                   help="rebuild the rigid-body frames (the default, and "
                        "what you want if the radius scan used them)")
    p.add_argument("--own-frames", dest="rigid_frames", action="store_false",
                   help="use the trajectory's own frames instead")
    p.add_argument("--skip", type=float, default=0.25)
    p.add_argument("--rigid-amplitude", type=float, default=0.25,
                   help="MUST match the radius scan, or the frames differ "
                        "and the comparison is meaningless")
    p.add_argument("--rigid-angle", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--radius-csv", default="radius_scan.csv",
                   help="output of scan_radius.py, to merge into one table")
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--ml-model", default="polar", choices=["polar", "off"])
    p.add_argument("--mace-size", default="medium")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    from qmml.embedding import build_ml_calculator
    from qmml.cluster import find_molecules

    frames_all = read(args.trajectory, index=":")
    if args.rigid_frames:
        base = frames_all[0]
        base.pbc = False
        mols0 = find_molecules(base)
        frames, _ = make_geometries(
            base, args.nframes, args.rigid_amplitude, args.seed,
            mode="rigid", molecules=mols0, solute=[],
            max_angle=args.rigid_angle)
        idx = list(range(len(frames)))
    else:
        lo = int(len(frames_all) * args.skip)
        idx = sorted(set(np.linspace(lo, len(frames_all) - 1,
                                     args.nframes).astype(int)))
        frames = [frames_all[i] for i in idx]
    for f in frames:
        f.pbc = False
    natoms = len(frames[0])
    molecules = find_molecules(frames[0])

    print(f"trajectory : {args.trajectory}")
    print(f"frames     : {len(frames)} "
          f"({'rigid-body' if args.rigid_frames else 'own'}), "
          f"{natoms} atoms, {len(molecules)} molecules")
    print(f"model      : {args.ml_model} ({args.polar_model})\n")

    ml_args = SimpleNamespace(mace_model_file=None, ml_model=args.ml_model,
                              polar_model=args.polar_model,
                              mace_size=args.mace_size, device=args.device)
    calc = build_ml_calculator(ml_args)

    energies, contacts = [], []
    for k, f in enumerate(frames):
        a = f.copy()
        a.calc = calc
        e = a.get_potential_energy()
        d, pair = closest_contact(a, molecules)
        energies.append(e)
        contacts.append(d)
        print(f"  frame {idx[k]}: E_ML = {e:14.6f} eV   "
              f"closest intermolecular contact {d:5.3f} A "
              f"(molecules {pair[0]},{pair[1]})", flush=True)

    e = np.array(energies) * EV2KCAL
    dE_ml = e[1:] - e[0]

    print("\n" + "=" * 78)
    head = "  ".join(f"dE(0->{i})".rjust(12) for i in idx[1:])
    print(f"{'QM atoms':>9}   {head}      (kcal/mol)")
    print(f"{0:9d}   " + "  ".join(f"{v:12.3f}" for v in dE_ml) + "   <- ML only")

    rows = [(0, dE_ml)]
    csv = Path(args.radius_csv)
    if csv.exists():
        lines = [l.strip() for l in csv.read_text().splitlines() if l.strip()]
        for line in lines[1:]:
            parts = line.split(",")
            n_qm = int(parts[1])
            vals = np.array([float(v) for v in parts[2:]])
            if len(vals) != len(dE_ml):
                print(f"  (skipping {csv}: it has {len(vals)} relative "
                      f"energies, these frames give {len(dE_ml)} - was it "
                      f"written with the same --nframes?)")
                rows = [(0, dE_ml)]
                break
            rows.append((n_qm, vals))
            print(f"{n_qm:9d}   " + "  ".join(f"{v:12.3f}" for v in vals))
    else:
        print(f"  ({csv} not found - run scan_radius.py to fill in the "
              f"QM rows)")
    print("=" * 78)

    # --- contacts --------------------------------------------------------
    c = np.array(contacts)
    # same floor as make_geometries
    guard_floor = CONTACT_TOL_DEFAULT * c[0]
    print(f"\nclosest intermolecular contact: frame {idx[0]} {c[0]:.3f} A, "
          f"others {c[1:].min():.3f}-{c[1:].max():.3f} A "
          f"(guard floor {guard_floor:.3f} A)")
    if c[1:].min() < guard_floor:
        print("  BELOW the contact guard's floor - these frames were not "
              "generated with the\n  guard active, or it was overridden. "
              "Molecules may be overlapping; the ML model\n  is extrapolating "
              "into the repulsive wall and every number below is suspect.\n"
              "  Regenerate the frames before using them.")
    elif c[1:].min() < c[0] - 0.05:
        print("  Contacts are shortened relative to the starting structure "
              "but stay above the\n  guard floor, so the frames are "
              "physical. They do sample tighter contacts than\n  the input, "
              "which is the point of the test; for an ensemble closer to "
              "thermal,\n  reduce --rigid-amplitude and --rigid-angle.")
    else:
        print("  Contacts are comparable to the starting structure, so the "
              "frames are not\n  unphysically compressed.")

    # in rigid mode a single rigid molecule in QM reproduces the ML-only row
    if len(rows) > 1:
        n1, v1 = rows[1]
        if np.abs(v1 - dE_ml).max() < 0.05 and args.rigid_frames:
            print(f"\nNOTE: the {n1}-atom QM row matches the ML-only row to "
                  f"{np.abs(v1 - dE_ml).max():.3f} kcal/mol.\n  In rigid mode "
                  f"this is an identity, not a coincidence: if the QM region "
                  f"is exactly\n  one rigid molecule, both E_QM(core) and "
                  f"E_ML(core) are invariant under its rigid\n  motion, so "
                  f"they are the same in every frame and cancel completely "
                  f"from any\n  relative energy. That row carries no "
                  f"information here - it is a useful check that\n  the "
                  f"subtraction is implemented correctly, and nothing more. "
                  f"The residual is\n  SCF and integration-grid noise.")

    # --- the fit --------------------------------------------------------
    if len(rows) < 3:
        print("\nNeed at least 3 rows (ML only + two radii) to say anything "
              "about the trend.")
        return 0

    n = np.array([r[0] for r in rows], dtype=float)
    order = np.argsort(n)
    n = n[order]
    mat = np.array([rows[i][1] for i in order])

    print("\nfit of dE against the number of QM atoms:")
    print(f"{'property':>12} {'slope/atom':>12} {'r':>8} "
          f"{'n=' + str(natoms):>12} {'largest r':>12} {'remaining':>11}")
    remaining = []
    for j in range(mat.shape[1]):
        slope, c0 = np.polyfit(n, mat[:, j], 1)
        rr = np.corrcoef(n, mat[:, j])[0, 1]
        allqm = slope * natoms + c0
        gap = allqm - mat[-1, j]
        remaining.append(gap)
        print(f"{'dE(0->' + str(idx[j + 1]) + ')':>12} {slope:+12.4f} "
              f"{rr:8.4f} {allqm:12.2f} {mat[-1, j]:12.2f} {gap:+11.2f}")

    slopes = [np.polyfit(n, mat[:, j], 1)[0] for j in range(mat.shape[1])]
    rs = [abs(np.corrcoef(n, mat[:, j])[0, 1]) for j in range(mat.shape[1])]
    print("\nVERDICT")
    if min(rs) > 0.9:
        s = np.abs(slopes).mean()
        print(f"  dE is LINEAR in the number of QM atoms (r > "
              f"{min(rs):.2f} on every property).")
        print(f"  That is not a boundary effect - a converging boundary "
              f"flattens out. Each atom\n  promoted from ML to QM shifts the "
              f"relative energy by ~{s:.3f} kcal/mol, all the\n  way to the "
              f"edge of the cluster, so NO radius converges: the error is "
              f"spread\n  over the whole system, not concentrated at the "
              f"boundary.")
        print(f"\n  Pure ML therefore carries roughly "
              f"{s * natoms:.1f} kcal/mol of error on these\n  relative "
              f"energies ({s:.3f} x {natoms} atoms), and at your largest "
              f"radius about\n  {np.abs(remaining).max():.1f} kcal/mol of it "
              f"is still there.")
        print("\n  What to do instead of enlarging the QM region:")
        print("    - choose the radius from the CHEMISTRY (what must be "
              "described quantum\n      mechanically: the bonds that break, "
              "the charge transfer, the spectroscopy),\n      since "
              "convergence will not choose it for you;")
        print("    - quote relative energies with this residual as the error "
              "bar;")
        print("    - if that is too big, fix the ML side - fine-tune or "
              "delta-learn the model on\n      QM data for THIS system - "
              "rather than paying for more QM atoms.")
    else:
        print(f"  dE is not cleanly linear in n_QM (r as low as "
              f"{min(rs):.2f}), so the trend is\n  mixed: part boundary "
              f"effect, part distributed ML error. Add an intermediate\n  "
              f"radius and rerun before drawing a conclusion.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
