#!/usr/bin/env python3
"""Move a proton along a donor--acceptor axis, writing a trajectory.

Only the proton moves. --structure (or --trajectory with --frame) scans
one geometry along the axis; --trajectory alone displaces the proton in
each sampled frame to the same asymmetry d(D-H) - d(H-A). Donor, proton
and acceptor are fixed atom indices. Put both the donor and the acceptor
in the QM region.

Usage:
    python make_proton_scan.py --structure data/ethanol_water.xyz \
        --donor 2 --proton 3 --acceptor 9 --points 13

    python make_proton_scan.py --trajectory data/trajectories/md_sample.traj --nframes 25 \
        --donor 2 --proton 3 --acceptor 9 --asymmetry 0.0
"""
import argparse
import sys

import numpy as np
from ase.io import read
from ase.io.trajectory import Trajectory


def place(atoms, d, h, a, r):
    """Put the proton `r` from the donor, on the donor--acceptor line."""
    out = atoms.copy()
    pos = out.get_positions()
    axis = pos[a] - pos[d]
    axis = axis / np.linalg.norm(axis)
    pos[h] = pos[d] + r * axis
    out.set_positions(pos)
    return out


def scan_one(atoms, d, h, a, points, start, stop):
    pos = atoms.get_positions()
    daa = float(np.linalg.norm(pos[a] - pos[d]))
    r0 = float(np.linalg.norm(pos[h] - pos[d]))
    start = r0 if start is None else start
    stop = daa - r0 if stop is None else stop
    if stop <= start:
        raise ValueError(
            f"the scan would run backwards: {start:.3f} to {stop:.3f} A, "
            f"with the donor and acceptor {daa:.3f} A apart")
    print(f"donor-acceptor: {daa:.3f} A, proton starts {r0:.3f} A out")
    print(f"{'frame':>5} {'d(D-H)':>8} {'d(H-A)':>8} {'asymmetry':>10}")
    out = []
    for k, r in enumerate(np.linspace(start, stop, points)):
        out.append(place(atoms, d, h, a, r))
        print(f"{k:5d} {r:8.3f} {daa - r:8.3f} {2 * r - daa:10.3f}")
    return out


def scan_frames(frames, labels, d, h, a, asym):
    """One displacement per frame at each asymmetry d(D-H) - d(H-A)."""
    print(f"{'frame':>12} {'d(D-A)':>8} {'asym':>7} {'d(D-H)':>8} "
          f"{'d(H-A)':>8}")
    out, names = [], []
    for atoms, label in zip(frames, labels):
        pos = atoms.get_positions()
        daa = float(np.linalg.norm(pos[a] - pos[d]))
        for s in asym:
            r = 0.5 * (daa + s)
            if not 0.6 < r < daa - 0.6:
                print(f"{label:>12} {daa:8.3f} {s:7.2f}   skipped: the "
                      f"proton would sit {r:.2f} A from the donor")
                continue
            out.append(place(atoms, d, h, a, r))
            names.append(f"{label}@{s:+.2f}")
            print(f"{label:>12} {daa:8.3f} {s:7.2f} {r:8.3f} "
                  f"{daa - r:8.3f}")
    return out, names


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--structure", help="one geometry, scanned")
    p.add_argument("--trajectory", help="frames, each displaced")
    p.add_argument("--frame", type=int, default=None,
                   help="scan ONE frame of --trajectory instead of "
                        "displacing many. This is the scan to run: the "
                        "input structure is built and relaxed, not "
                        "thermally sampled, and its solvent arrangement "
                        "is not one the production numbers ever used.")
    p.add_argument("--nframes", type=int, default=25)
    p.add_argument("--skip", type=float, default=0.25,
                   help="fraction of the trajectory dropped from the "
                        "front, to match the benchmark's own sampling")
    p.add_argument("--donor", type=int, required=True)
    p.add_argument("--proton", type=int, required=True)
    p.add_argument("--acceptor", type=int, default=None,
                   help="omit it to list the nearest candidates in the "
                        "frame you chose and stop. The acceptor in the "
                        "input structure need not be the acceptor 30 ps "
                        "later.")
    p.add_argument("--points", type=int, default=13,
                   help="--structure mode: points along the axis")
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--stop", type=float, default=None)
    p.add_argument("--asymmetry", default="0.0",
                   help="--trajectory mode: comma-separated values of "
                        "d(D-H) - d(H-A) in A. 0 is the shared proton. "
                        "Write it as --asymmetry=-0.4,0.0,0.4 with an "
                        "equals sign: a leading minus is read as an "
                        "option otherwise.")
    p.add_argument("--out", default="proton_scan.traj")
    args = p.parse_args(argv)

    if bool(args.structure) == bool(args.trajectory):
        p.error("give exactly one of --structure or --trajectory")
    if args.frame is not None and not args.trajectory:
        p.error("--frame needs --trajectory")

    d, h, a = args.donor, args.proton, args.acceptor

    if a is None:
        src = args.structure or args.trajectory
        frames = read(src, index=":")
        atoms = frames[args.frame if args.frame is not None else 0]
        pos = atoms.get_positions()
        sym = atoms.get_chemical_symbols()
        cand = sorted((float(np.linalg.norm(pos[i] - pos[h])), i)
                      for i in range(len(atoms))
                      if sym[i] == "O" and i != d)
        where = (f"frame {args.frame}" if args.frame is not None
                 else "the first frame")
        print(f"nearest oxygens to {sym[h]}{h} in {where} of {src}:\n")
        print(f"{'atom':>6} {'d(H...O)':>9} {'d(D...O)':>9}")
        for dist, i in cand[:5]:
            print(f"{sym[i]}{i:<5} {dist:9.3f} "
                  f"{np.linalg.norm(pos[i] - pos[d]):9.3f}")
        print("\nPick one with --acceptor. A donor-acceptor distance much "
              "past 3.2 A is\nnot a hydrogen bond and the scan would move "
              "the proton into empty space.")
        return 0

    if args.structure or args.frame is not None:
        if args.structure:
            atoms = read(args.structure)
        else:
            atoms = read(args.trajectory, index=":")[args.frame]
            print(f"trajectory    : {args.trajectory}, frame {args.frame}")
        atoms.pbc = False
        sym = atoms.get_chemical_symbols()
        if args.structure:
            print(f"structure     : {args.structure} "
                  f"({len(atoms)} atoms)")
        print(f"donor         : {sym[d]}{d}")
        print(f"proton        : {sym[h]}{h}")
        print(f"acceptor      : {sym[a]}{a}\n")
        try:
            out = scan_one(atoms, d, h, a, args.points, args.start,
                           args.stop)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
    else:
        frames = read(args.trajectory, index=":")
        lo = int(len(frames) * args.skip)
        idx = sorted(set(np.linspace(lo, len(frames) - 1,
                                     args.nframes).astype(int)))
        picked = [frames[i] for i in idx]
        labels = [f"traj:{i}" for i in idx]
        sym = picked[0].get_chemical_symbols()
        asym = [float(x) for x in args.asymmetry.split(",")]
        print(f"trajectory    : {args.trajectory} "
              f"({len(frames)} frames, {len(idx)} taken)")
        print(f"donor         : {sym[d]}{d}")
        print(f"proton        : {sym[h]}{h}")
        print(f"acceptor      : {sym[a]}{a}")
        print(f"asymmetry     : {', '.join(f'{x:+.2f}' for x in asym)} A\n")
        out, _ = scan_frames(picked, labels, d, h, a, asym)
        if not out:
            print("\nevery frame was skipped: the donor and acceptor are "
                  "never close\nenough. Check the indices against a frame, "
                  "not against the input\nstructure.", file=sys.stderr)
            return 1

    with Trajectory(args.out, "w") as traj:
        for f in out:
            traj.write(f)
    print(f"\nwrote {args.out} ({len(out)} frames)")
    print("Run the benchmark on it with --skip 0, which keeps every frame.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
