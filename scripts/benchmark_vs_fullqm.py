"""
Mechanical and electrostatic embedding against full QM.

Each frame is computed as full QM, QM/ML at pc_scale 0, QM/ML at pc_scale 1,
and the MLIP alone. Relative energies (each frame minus the first) and
absolute energies are written to the CSV.

Usage: python benchmark_vs_fullqm.py --structure data/ethanol_4w.xyz --nframes 6
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from qmml.geometry import make_geometries
from ase.io import read, write
from ase.units import Hartree

EV2KCAL = 23.060548


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True,
                   help="small cluster; every atom must be affordable as QM")
    p.add_argument("--trajectory", default=None,
                   help="sample geometries from here instead of rattling")
    p.add_argument("--nframes", type=int, default=6)
    p.add_argument("--mode", default="rigid", choices=["rigid", "rattle"],
                   help="rigid: displace whole solvent molecules (isolates "
                        "the interaction energy the embedding affects). "
                        "rattle: displace every atom (dominated by bond "
                        "stretching; insensitive to embedding).")
    p.add_argument("--amplitude", type=float, default=0.25,
                   help="A, displacement size (rigid-body shift, or rattle)")
    p.add_argument("--max-angle", type=float, default=10.0,
                   help="deg, maximum rigid-body rotation per molecule")
    p.add_argument("--min-contact", type=float, default=None,
                   help="A, absolute floor on the closest intermolecular "
                        "contact in a generated frame. Default: 0.85 x the "
                        "closest contact in the input structure. Frames "
                        "that violate it are regenerated with a damped "
                        "displacement - see make_geometries.")
    p.add_argument("--contact-tol", type=float, default=0.85,
                   help="fraction of the input structure's closest contact "
                        "to use as the floor when --min-contact is unset")
    p.add_argument("--freeze-solute", action="store_true",
                   help="hold the solute fixed and move only the solvent. "
                        "A purer probe of the environment coupling, but "
                        "less representative; by default both move.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-radius", type=float, default=0.0,
                   help="A. Drop embedding charges on whole molecules that "
                        "come closer than this to any QM atom. Bare point "
                        "charges exert no Pauli repulsion, so a charge at "
                        "H-bond contact can overpolarize the QM region. "
                        "Recomputed per frame, since the geometries move. "
                        "Affects the electrostatic column only; mechanical "
                        "embedding carries no charges and must come out "
                        "unchanged.")
    p.add_argument("--qm-radius", type=float, default=0.0,
                   help="QM region for the QM/ML runs. 0 = solute only, so "
                        "the solvent is described by ML and the embedding "
                        "actually matters.")
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"),
                   help="full path to the ORCA executable. ORCA needs "
                        "the FULL path for its parallel startup. "
                        "Defaults to $ORCA_BIN.")
    p.add_argument("--orca-dir", default="orca_bench")
    p.add_argument("--qm-method", default="wB97X-D3")
    p.add_argument("--qm-basis", default="def2-SVP")
    p.add_argument("--skip", type=float, default=0.25,
                   help="fraction of a trajectory to discard from the "
                        "front before sampling, so an MD run is not "
                        "scored on its equilibration. Set 0 for a scan, "
                        "where every frame is wanted and the order means "
                        "something.")
    p.add_argument("--solute", default=None,
                   help="solute atom indices, ZERO-BASED, e.g. '0-6' or "
                        "'0,1,2'. The default is the largest fragment, and "
                        "it refuses to guess when more than one fragment "
                        "shares that formula.")
    p.add_argument("--qm-charge", type=int, default=None,
                   help="formal charge of the QM region. The default reads "
                        "it from the structure's per-atom formal charges, "
                        "which is the only way to get it right when the "
                        "region is chosen by radius in an ionic solvent.")
    p.add_argument("--qm-mult", type=int, default=1)
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="benchmark.csv")
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable given. Pass --orca /full/path/to/orca, "
                "or set ORCA_BIN in your environment. ORCA needs the FULL "
                "path for its parallel startup.")

    from qmml import embedding as qmml_ee
    from qmml.embedding import (ElectrostaticQMML, CalculatorCharges,
                         build_ml_calculator, fragment_charge)
    from qmml.cluster import (find_molecules, select_qm_region,
                              default_solute, molecule_formula)
    from qmml.orca import ORCAPointCharges, build_keywords

    atoms0 = read(args.structure)
    atoms0.pbc = False
    molecules = find_molecules(atoms0)
    if args.solute:
        solute = []
        for part in args.solute.split(","):
            if "-" in part:
                a, b = part.split("-")
                solute.extend(range(int(a), int(b) + 1))
            else:
                solute.append(int(part))
        bad = [i for i in solute if not 0 <= i < len(atoms0)]
        if bad:
            p.error(f"--solute: index out of range {bad[:5]}")
    else:
        # the first fragment in the file
        solute = default_solute(atoms0, molecules)
    qm = select_qm_region(atoms0, solute, args.qm_radius, molecules)

    print(f"structure     : {args.structure} ({len(atoms0)} atoms, "
          f"{len(molecules)} molecules)")
    print(f"QM region     : {len(qm)} atoms -> {atoms0[qm].get_chemical_formula()}")
    print(f"ML environment: {len(atoms0) - len(qm)} atoms")
    print(f"full QM       : all {len(atoms0)} atoms  <- reference")
    if len(qm) == len(atoms0):
        p.error("the QM region covers the whole system, so there is nothing "
                "to benchmark. Use a smaller --qm-radius.")

    def orca_calc(subdir, charge, mult):
        keywords = build_keywords(args.qm_method, args.qm_basis)
        blocks = [f"%maxcore {args.maxcore}"]
        if args.nprocs > 1:
            blocks.insert(0, f"%pal nprocs {args.nprocs} end")
        return ORCAPointCharges(
            command=args.orca, orcasimpleinput=keywords,
            orcablocks="\n".join(blocks), charge=charge, mult=mult,
            directory=str(Path(args.orca_dir) / subdir))

    ml_args = SimpleNamespace(mace_model_file=None, ml_model="polar",
                              polar_model=args.polar_model,
                              mace_size="medium", device=args.device)

    if args.freeze_solute and args.trajectory:
        print("warning       : --freeze-solute does nothing with "
              "--trajectory. Frames are\n                taken from the "
              "trajectory as they are, solute included.")
    frames, labels = make_geometries(
        atoms0, args.nframes, args.amplitude, args.seed, args.trajectory,
        skip=args.skip,
        mode=args.mode, molecules=molecules, solute=qm,
        max_angle=args.max_angle, freeze_solute=args.freeze_solute,
        min_contact=args.min_contact, contact_tol=args.contact_tol)
    source = (f"from {args.trajectory}" if args.trajectory
              else (f"rigid-body moves of "
                    f"{'solvent only' if args.freeze_solute else 'all molecules'}"
                    f", {args.amplitude} A / {args.max_angle} deg"
                    if args.mode == "rigid"
                    else f"rattled, {args.amplitude} A"))
    # the full system and the QM region can carry different charges
    q_sys = fragment_charge(atoms0)
    q_core = args.qm_charge if args.qm_charge is not None \
        else fragment_charge(atoms0, qm)
    print(f"charge        : system {q_sys:+d}, QM region {q_core:+d}"
          + ("  (region charge given on the command line)"
             if args.qm_charge is not None else ""))
    print(f"solute        : {len(solute)} atoms -> "
          f"{molecule_formula(atoms0, solute)}")
    print(f"geometries    : {len(frames)} ({source})")
    print(f"cost          : {3 * len(frames)} ORCA runs\n")

    rows = []
    for k, (a, label) in enumerate(zip(frames, labels)):
        print(f"--- {label} ({k + 1}/{len(frames)}) " + "-" * 40, flush=True)

        # 1. full QM on everything
        full = orca_calc("full", q_sys, args.qm_mult)
        full.set_point_charges(np.zeros((0, 3)), np.zeros(0))
        e_full = full.get_potential_energy(a)

        # 2 & 3. QM/ML, mechanical and electrostatic; the excluded
        # molecules are chosen per frame
        zero = set()
        if args.exclude_radius > 0:
            qm_pos = a.positions[qm]
            qm_set = set(qm)
            for mol in molecules:
                outside = [i for i in mol if i not in qm_set]
                if not outside:
                    continue
                d = min(np.linalg.norm(qm_pos - a.positions[i],
                                       axis=1).min() for i in mol)
                if d < args.exclude_radius:
                    zero.update(outside)

        e_emb = {}
        for scale in (0.0, 1.0):
            b = a.copy()
            ml_full, ml_core = build_ml_calculator(ml_args), build_ml_calculator(ml_args)
            calc = ElectrostaticQMML(
                qm, orca_calc(f"qmml{int(scale)}", q_core, args.qm_mult),
                ml_full, ml_core,
                charge_provider=CalculatorCharges(ml_full, "MACE-polar"),
                pc_scale=scale, pc_cutoff=None, molecules=molecules,
                zero_charge_indices=zero,
                charge_mode="static", verbose=False)
            b.calc = calc
            e_emb[scale] = b.get_potential_energy()
        # 4. the MLIP alone on the whole cluster
        m = a.copy()
        m.calc = build_ml_calculator(ml_args)
        e_mlip = m.get_potential_energy()
        rows.append((label, e_full, e_emb[0.0], e_emb[1.0], e_mlip))
        if args.exclude_radius > 0:
            print(f"  excluded {len(zero)} embedding charges within "
                  f"{args.exclude_radius} A of the QM region")
        print(f"  full QM {e_full / Hartree:16.8f} Eh   "
              f"mech {e_emb[0.0] / Hartree:16.8f}   "
              f"elec {e_emb[1.0] / Hartree:16.8f}   "
              f"mlip {e_mlip / Hartree:16.8f}")

    # --- relative energies ---------------------------------------------
    ref = np.array([r[1] for r in rows]) * EV2KCAL
    mech = np.array([r[2] for r in rows]) * EV2KCAL
    elec = np.array([r[3] for r in rows]) * EV2KCAL
    mlip = np.array([r[4] for r in rows]) * EV2KCAL
    ref -= ref[0]; mech -= mech[0]; elec -= elec[0]; mlip -= mlip[0]

    print("\n" + "=" * 74)
    print(f"{'geometry':>12} {'full QM':>12} {'mechanical':>12} "
          f"{'electrostatic':>14}      (kcal/mol, relative to frame 0)")
    for (label, *_), r, m, e in zip(rows, ref, mech, elec):
        print(f"{label:>12} {r:12.3f} {m:12.3f} {e:14.3f}")
    print("=" * 74)

    dm, de = mech - ref, elec - ref
    if len(rows) < 2:
        print("\nOnly the reference frame was computed, and every energy "
              "here is relative to\nit, so there is nothing to score. Use "
              "--nframes 2 or more for a result;\n--nframes 1 is a timing "
              "run only.")
        return 0
    mae_m, mae_e = np.abs(dm[1:]).mean(), np.abs(de[1:]).mean()
    max_m, max_e = np.abs(dm[1:]).max(), np.abs(de[1:]).max()
    spread = np.abs(ref[1:]).max()
    sep = np.abs(mech - elec)[1:].mean()
    print(f"error vs full QM (relative energies, excluding the reference "
          f"frame):")
    print(f"  mechanical     MAE {mae_m:6.3f}   max {max_m:6.3f} kcal/mol")
    print(f"  electrostatic  MAE {mae_e:6.3f}   max {max_e:6.3f} kcal/mol")
    dl = mlip - ref
    mae_l = np.abs(dl[1:]).mean()
    print(f"  MLIP alone     MAE {mae_l:6.3f}   max "
          f"{np.abs(dl[1:]).max():6.3f} kcal/mol  <- null test")
    print(f"  energy range probed        {spread:7.2f} kcal/mol")
    print(f"  mechanical vs electrostatic{sep:7.3f} kcal/mol apart on average")
    if sep < 0.25 * min(mae_m, mae_e):
        print(f"  NOTE: the two embeddings differ by far less than their "
              f"shared error, so this\n        test cannot separate them - "
              f"the error is the ML potential's, not the\n        "
              f"embedding's. Perturb the interaction more (larger "
              f"--amplitude) or accept\n        that embedding is not the "
              f"limiting approximation here.")

    # absolute energies, alongside the relative ones
    with open(args.out, "w") as f:
        f.write("geometry,full_qm_rel,mechanical_rel,electrostatic_rel,"
                "mlip_rel,full_qm_abs,mechanical_abs,electrostatic_abs,"
                "mlip_abs\n")
        for (label, a_ref, a_mech, a_elec, a_mlip), r, m, e, l in zip(
                rows, ref, mech, elec, mlip):
            f.write(f"{label},{r:.6f},{m:.6f},{e:.6f},{l:.6f},"
                    f"{a_ref:.9f},{a_mech:.9f},{a_elec:.9f},{a_mlip:.9f}\n")
    print(f"\nwrote {args.out}")

    print("\nVERDICT")
    if mae_e < 0.7 * mae_m:
        print(f"  Electrostatic embedding is clearly better "
              f"({mae_e:.3f} vs {mae_m:.3f} kcal/mol).\n  The bare-multipole "
              f"removal is doing real work: use --pc-scale 1 for production.")
    elif mae_m < 0.7 * mae_e:
        print(f"  Mechanical embedding is BETTER ({mae_m:.3f} vs "
              f"{mae_e:.3f} kcal/mol).\n  The electrostatic term is "
              f"over-correcting - most likely the bare-multipole removal\n"
              f"  takes out more than the ML model actually contains. Use "
              f"--pc-scale 0, and treat\n  electrostatic embedding as "
              f"unproven for this system.")
    else:
        print(f"  The two are equivalent within the noise ({mae_m:.3f} vs "
              f"{mae_e:.3f} kcal/mol).\n  Use mechanical embedding: same "
              f"accuracy at half the cost.")
    print("\n  Caveat: this tests ONE cluster size and one sampling of "
          "geometries. Rerun with\n  --trajectory from a real MD run before "
          "treating it as settled.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
