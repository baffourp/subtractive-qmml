"""
Relative energies between frames as a function of QM radius. A radius
covering the whole cluster gives the full-QM reference, against which the
smaller radii are scored.

Usage: python scan_radius.py --trajectory data/md_start.xyz --rigid-frames --nframes 4 --radii 0 3.0 3.5 5.0
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from qmml.geometry import hbond_cuts
from ase.io import read
from ase.units import Hartree

EV2KCAL = 23.060548


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectory", required=True,
                   help="frames to compare (a .traj or multi-frame .xyz), or "
                        "a single structure with --rigid-frames")
    p.add_argument("--rigid-frames", action="store_true",
                   help="instead of using the trajectory's own frames, build "
                        "them by moving whole molecules as RIGID BODIES from "
                        "the first frame. Internal geometries are then "
                        "identical in every structure, so the ML model's "
                        "error on bond distortion cancels and what remains "
                        "is the convergence of the INTERACTION. Use this to "
                        "tell the two apart: if the radius converges quickly "
                        "here but slowly on real MD frames, the residual is "
                        "the ML potential's intramolecular error, not the "
                        "QM region size.")
    p.add_argument("--rigid-amplitude", type=float, default=0.25,
                   help="A, rigid-body displacement")
    p.add_argument("--rigid-angle", type=float, default=10.0,
                   help="deg, rigid-body rotation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nframes", type=int, default=4,
                   help="structures to compare; >=2. Relative energies "
                        "between them are the property being converged.")
    p.add_argument("--skip", type=float, default=0.25)
    p.add_argument("--radii", type=float, nargs="+",
                   default=[0.0, 3.0, 3.5, 5.0])
    p.add_argument("--tolerance", type=float, default=0.5,
                   help="kcal/mol; the radius is converged when relative "
                        "energies move less than this")
    p.add_argument("--pc-scale", type=float, default=0.0,
                   help="0 = mechanical embedding (default: the benchmark "
                        "found no accuracy gain from 1.0 and it costs twice "
                        "as much)")
    p.add_argument("--solute", default=None)
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"),
                   help="full path to the ORCA executable. ORCA needs "
                        "the FULL path for its parallel startup. "
                        "Defaults to $ORCA_BIN.")
    p.add_argument("--orca-dir", default="orca_radius")
    p.add_argument("--qm-method", default="wB97X-D3")
    p.add_argument("--qm-basis", default="def2-SVP")
    p.add_argument("--qm-charge", type=int, default=0)
    p.add_argument("--qm-mult", type=int, default=1)
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--pc-cutoff", type=float, default=12.0)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="radius_scan.csv")
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable given. Pass --orca /full/path/to/orca, "
                "or set ORCA_BIN in your environment. ORCA needs the FULL "
                "path for its parallel startup.")

    from qmml.embedding import (ElectrostaticQMML, CalculatorCharges,
                         build_ml_calculator)
    from qmml.cluster import find_molecules, select_qm_region
    from qmml.orca import ORCAPointCharges, build_keywords

    frames_all = read(args.trajectory, index=":")
    if args.rigid_frames:
        from qmml.geometry import make_geometries
        base = frames_all[0]
        base.pbc = False
        mols0 = find_molecules(base)
        frames, labels = make_geometries(
            base, args.nframes, args.rigid_amplitude, args.seed,
            mode="rigid", molecules=mols0, solute=[],
            max_angle=args.rigid_angle)
        idx = list(range(len(frames)))
    else:
        lo = int(len(frames_all) * args.skip)
        idx = sorted(set(np.linspace(lo, len(frames_all) - 1,
                                     args.nframes).astype(int)))
        frames = [frames_all[i] for i in idx]
    if len(frames) < 2:
        p.error("need at least 2 frames to form a relative energy")
    for f in frames:
        f.pbc = False

    molecules = find_molecules(frames[0])
    if args.solute:
        solute = []
        for part in args.solute.split(","):
            if "-" in part:
                a, b = part.split("-")
                solute.extend(range(int(a), int(b) + 1))
            else:
                solute.append(int(part))
    else:
        solute = max(molecules, key=len)

    print(f"trajectory    : {args.trajectory} ({len(frames_all)} frames)")
    print(f"structures    : {idx}")
    print(f"radii         : {args.radii} A")
    print(f"embedding     : pc_scale={args.pc_scale}")
    print(f"property      : energies relative to structure {idx[0]}\n")

    ml_args = SimpleNamespace(mace_model_file=None, ml_model="polar",
                              polar_model=args.polar_model,
                              mace_size="medium", device=args.device)
    keywords = build_keywords(args.qm_method, args.qm_basis)
    blocks = [f"%maxcore {args.maxcore}"]
    if args.nprocs > 1:
        blocks.insert(0, f"%pal nprocs {args.nprocs} end")

    results, sizes, qm_sets = {}, {}, {}
    for r in args.radii:
        qm = select_qm_region(frames[0], solute, r, molecules)
        sizes[r] = len(qm)
        qm_sets[r] = list(qm)
        print(f"--- radius {r} A: QM = {len(qm)} atoms "
              f"({frames[0][qm].get_chemical_formula()}) " + "-" * 20,
              flush=True)
        energies = []
        for k, f in enumerate(frames):
            a = f.copy()
            orca = ORCAPointCharges(
                command=args.orca, orcasimpleinput=keywords,
                orcablocks="\n".join(blocks), charge=args.qm_charge,
                mult=args.qm_mult,
                directory=str(Path(args.orca_dir) / f"r{r}"))
            ml_full = build_ml_calculator(ml_args)
            calc = ElectrostaticQMML(
                qm, orca, ml_full, build_ml_calculator(ml_args),
                charge_provider=CalculatorCharges(ml_full, "MACE-polar"),
                pc_scale=args.pc_scale, pc_cutoff=args.pc_cutoff,
                molecules=molecules, charge_mode="static", verbose=False)
            a.calc = calc
            e = a.get_potential_energy()
            energies.append(e)
            print(f"    frame {idx[k]}: {e / Hartree:16.8f} Eh", flush=True)
        results[r] = np.array(energies) * EV2KCAL

    # --- relative energies ----------------------------------------------
    natoms = len(frames[0])
    cuts = {r: hbond_cuts(frames[0], qm_sets[r]) for r in args.radii}

    print("\n" + "=" * 92)
    head = "  ".join(f"dE({idx[0]}->{i})".rjust(12) for i in idx[1:])
    print(f"{'radius':>8} {'QM atoms':>9} {'cut HB':>7}   {head}"
          f"      (kcal/mol)")
    rel = {}
    for r in args.radii:
        rel[r] = results[r][1:] - results[r][0]
        row = "  ".join(f"{v:12.3f}" for v in rel[r])
        tag = "  <- FULL QM (reference)" if sizes[r] == natoms else ""
        print(f"{r:8.1f} {sizes[r]:9d} {cuts[r]:7d}   {row}{tag}")
    print("=" * 92)

    # an all-QM radius is the reference
    ref_radii = [r for r in args.radii if sizes[r] == natoms]
    if ref_radii:
        ref_r = min(ref_radii)
        ref = rel[ref_r]
        print(f"\nERROR against full QM (radius {ref_r:.1f} A, all "
              f"{natoms} atoms):")
        print(f"{'radius':>8} {'QM atoms':>9} {'cut HB':>7}   {head}"
              f"      {'MAE':>7} {'max':>7}")
        scores = {}
        for r in args.radii:
            if r == ref_r:
                continue
            e = rel[r] - ref
            scores[r] = (np.abs(e).mean(), np.abs(e).max())
            row = "  ".join(f"{v:+12.3f}" for v in e)
            print(f"{r:8.1f} {sizes[r]:9d} {cuts[r]:7d}   {row}"
                  f"   {scores[r][0]:7.3f} {scores[r][1]:7.3f}")
        print("\n  Read this against the cut-HB column, and against the "
              "ML-only MAE from\n  ml_only.py. If the error tracks the "
              "amount of system left to the ML model\n  rather than the "
              "radius, enlarging a solute-centred sphere is the wrong "
              "lever.")

    print("\nchange from the previous (smaller) radius, per property:")
    steps = list(zip(args.radii[:-1], args.radii[1:]))
    shifts = {}
    for a, b in steps:
        d = rel[b] - rel[a]
        shifts[(a, b)] = d
        m = np.abs(d).max()
        flag = "ok" if m < args.tolerance else "MOVING"
        print(f"  {a:.1f} -> {b:.1f} A ({sizes[a]:2d} -> {sizes[b]:2d} "
              f"atoms): " + "  ".join(f"{v:+8.3f}" for v in d) +
              f"   max {m:7.3f}  mean {np.abs(d).mean():7.3f}  {flag}")

    # converged: every later step below tolerance
    converged_at = None
    for i, (a, b) in enumerate(steps):
        if all(np.abs(shifts[st]).max() < args.tolerance
               for st in steps[i:]):
            converged_at = a
            break

    worst = max(steps, key=lambda st: np.abs(shifts[st]).max())
    if (converged_at is None and worst == steps[-1] and len(steps) > 1
            and not ref_radii):
        print(f"\n  NOTE: the LARGEST shift is the last one "
              f"({worst[0]:.1f} -> {worst[1]:.1f} A, "
              f"{np.abs(shifts[worst]).max():.3f} kcal/mol). A converging "
              f"series does not do\n  that. Either a specific molecule "
              f"entering at {worst[1]:.1f} A dominates - add intermediate\n"
              f"  radii to find it - or the relative energies are wandering "
              f"rather than settling,\n  in which case run ml_only.py to "
              f"see where the pure-ML answer sits.")

    with open(args.out, "w") as f:
        f.write("radius,qm_atoms," +
                ",".join(f"dE_{i}" for i in idx[1:]) + "\n")
        for r in args.radii:
            f.write(f"{r},{sizes[r]}," +
                    ",".join(f"{v:.4f}" for v in rel[r]) + "\n")
    print(f"\nwrote {args.out}")

    print("\nVERDICT")
    if ref_radii and scores:
        best = min(scores, key=lambda r: scores[r][0])
        print(f"  A full-QM reference was computed, so these are real "
              f"errors, not shifts.\n  Best non-reference radius: "
              f"{best:.1f} A ({sizes[best]} of {natoms} atoms QM, "
              f"{cuts[best]} cut H-bonds),\n  MAE {scores[best][0]:.3f} "
              f"kcal/mol.")
        ordered = sorted(scores)
        chain = " -> ".join(f"{scores[r][0]:.2f}" for r in ordered)
        print(f"  MAE by increasing radius: {chain} kcal/mol.")
        if scores[ordered[0]][0] - scores[ordered[-1]][0] < 0.5 * \
                scores[ordered[0]][0]:
            print("\n  Enlarging the QM region is buying little: the error "
                  "has not halved across the\n  whole range tested. The "
                  "residual is the ML description of whatever is left "
                  "outside,\n  and a solute-centred sphere reduces that "
                  "only in proportion to the fraction of the\n  system it "
                  "swallows. Consider (a) a property more local to the "
                  "solute, for which\n  the error IS concentrated near the "
                  "core, or (b) region selection by H-bond\n  "
                  "connectivity rather than distance, so the boundary stops "
                  "cutting the network.")
        else:
            print("\n  The QM region is doing real work - error falls "
                  "substantially with radius.\n  Pick the radius where the "
                  "error drops below your target and stop there.")
    elif converged_at is not None:
        print(f"  Relative energies stop moving (< {args.tolerance} "
              f"kcal/mol) beyond {converged_at:.1f} A.\n  Use "
              f"--qm-radius {converged_at:.1f} for production: larger "
              f"regions cost more and change\n  nothing you can measure.")
    else:
        print(f"  Relative energies are STILL moving at the largest radius "
              f"tested.\n  The QM region is not yet converged - extend the "
              f"list, and treat results from\n  these radii as provisional. "
              f"If the shifts are not shrinking, suspect the\n  "
              f"ML description of the boundary rather than the region size.")
    print("\n  Note: ABSOLUTE totals are not comparable between radii (the "
          "ML and QM atomic\n  energy zeros differ, ~18 kcal/mol per atom "
          "moved). Only these relative\n  energies converge meaningfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
