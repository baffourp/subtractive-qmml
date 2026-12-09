"""
QM/ML for a vertical ΔSCF energy on the frames of screen_delta_scf.py.

Geometries are read from the screen's ORCA inputs and its full-QM and MLIP
results are reused. For each frame, configuration and state:

    E(state) = E_ML(S) - E_ML(C) + E_QM(C)                 lambda = 0
             = E_ML(S) - E_ML(C) + E_QM^pc(C) - E_perm      lambda = 1

and ΔE = E(final) - E(initial), with each state's charge and multiplicity
given to the QM region and both ML passes.

Usage:
    python scripts/qmml_delta_scf.py --case phenolate_vde --orca $ORCA_BIN
"""

import argparse
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ase import Atoms

EV2KCAL = 23.060548

# same cases as screen_delta_scf.py
CASES = {
    "fe_ip":         ((2, 5), (3, 6)),
    "fe_gap":        ((2, 5), (2, 1)),
    "phenolate_vde": ((-1, 1), (0, 2)),
    "fe_gap_water":  ((2, 5), (2, 1)),
    "fe_gap3":       ((2, 5), (2, 3)),
    "fe_gap3_water": ((2, 5), (2, 3)),
    "co_gap3_water": ((3, 1), (3, 3)),
    "co_gap5_water": ((3, 1), (3, 5)),
    "co_vea2_water": ((3, 1), (2, 2)),
    "co_vea4_water": ((3, 1), (2, 4)),
}


def read_orca_xyz(path):
    """Atoms from the '* xyz q m' block of an ORCA input."""
    text = Path(path).read_text()
    m = re.search(r"^\*\s*xyz\s+(-?\d+)\s+(\d+)\s*$(.*?)^\*\s*$", text,
                  re.M | re.S)
    if not m:
        raise RuntimeError(f"no '* xyz' block in {path}")
    sym, pos = [], []
    for line in m.group(3).strip().splitlines():
        t = line.split()
        sym.append(t[0])
        pos.append([float(v) for v in t[1:4]])
    return Atoms(sym, positions=pos), int(m.group(1)), int(m.group(2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True, choices=list(CASES))
    p.add_argument("--screen-dir", default="orca_screen",
                   help="the screen's --orca-dir")
    p.add_argument("--screen-csv", default="screen_delta_scf.csv")
    p.add_argument("--configs", default="r0:0:0,r22:2.2:0",
                   help="comma list of tag:qm_radius:exclude_radius. r0 is "
                        "the solute alone; r22 adds the hydrogen-bonded "
                        "waters. The solute is the first fragment.")
    p.add_argument("--method", default="wB97M-V")
    p.add_argument("--basis", default="def2-TZVPD")
    p.add_argument("--extra", default="",
                   help="added to the ! line, e.g. 'SlowConv' for an open-shell "
                        "metal that will not converge in the charges")
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"))
    p.add_argument("--orca-dir", default="orca_qmml_dscf")
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable: pass --orca or set ORCA_BIN")
    out = Path(args.out or f"qmml_dscf_{args.case}.csv")

    from qmml.embedding import (ElectrostaticQMML, CalculatorCharges,
                                build_ml_calculator)
    from qmml.cluster import find_molecules, select_qm_region
    from qmml.orca import ORCAPointCharges, build_keywords

    (q0, m0), (q1, m1) = CASES[args.case]

    # frame -> (MLIP ΔE, full-QM ΔE) from the screen
    ref = {}
    for line in Path(args.screen_csv).read_text().splitlines()[1:]:
        t = line.split(",")
        if t[0] == args.case:
            ref[int(t[1])] = (float(t[2]), float(t[3]))
    if not ref:
        p.error(f"{args.screen_csv} has no rows for {args.case}")

    configs = []
    for c in args.configs.split(","):
        tag, r, x = c.split(":")
        configs.append((tag, float(r), float(x)))

    keywords = build_keywords(args.method, args.basis,
                              extra=tuple(args.extra.split()), verbose=False)
    blocks = [f"%maxcore {args.maxcore}", "%scf maxiter 500 end"]
    if args.nprocs > 1:
        blocks.insert(0, f"%pal nprocs {args.nprocs} end")
    ml_args = SimpleNamespace(mace_model_file=None, ml_model="polar",
                              polar_model=args.polar_model,
                              mace_size="medium", device=args.device)

    print(f"case   : {args.case}  ({q0:+d}, {m0}) -> ({q1:+d}, {m1})")
    print(f"level  : {keywords}")
    print(f"frames : {sorted(ref)} from {args.screen_dir}/{args.case}/f*/initial.inp")
    print(f"configs: " + ", ".join(f"{t} (r={r}, excl={x})"
                                   for t, r, x in configs), flush=True)

    if not out.exists():
        out.write_text("case,frame,config,n_qm,ml_de_ev,full_de_ev,"
                       "mech_de_ev,elec_de_ev\n")
    done = {tuple(l.split(",")[1:3]) for l in out.read_text().splitlines()[1:]}

    for k in sorted(ref):
        inp = Path(args.screen_dir) / args.case / f"f{k}" / "initial.inp"
        a0, qa, ma = read_orca_xyz(inp)
        if (qa, ma) != (q0, m0):
            raise RuntimeError(f"{inp} is ({qa}, {ma}), expected ({q0}, {m0})")
        molecules = find_molecules(a0)
        solute = next(g for g in molecules if 0 in g)
        d_ml, d_full = ref[k]
        print(f"--- frame {k}: {len(a0)} atoms, solute "
              f"{a0[solute].get_chemical_formula()}   "
              f"MLIP {d_ml:.4f}  full QM {d_full:.4f} eV", flush=True)

        for tag, radius, excl in configs:
            if (str(k), tag) in done:
                print(f"  {tag}: already in {out}")
                continue
            qm = select_qm_region(a0, solute, radius, molecules)
            zero = set()
            if excl > 0:
                qm_set = set(qm)
                for mol in molecules:
                    outside = [i for i in mol if i not in qm_set]
                    if outside and np.linalg.norm(
                            a0.positions[qm][:, None]
                            - a0.positions[mol][None], axis=2).min() < excl:
                        zero.update(outside)

            e = {}
            for lam in (0.0, 1.0):
                for state, (q, m) in (("i", (q0, m0)), ("f", (q1, m1))):
                    a = a0.copy()
                    # formal charge on the solute's first atom
                    c = np.zeros(len(a))
                    c[0] = q
                    a.set_initial_charges(c)
                    ml_full = build_ml_calculator(ml_args)
                    orca = ORCAPointCharges(
                        command=args.orca, orcasimpleinput=keywords,
                        orcablocks="\n".join(blocks), charge=q, mult=m,
                        directory=str(Path(args.orca_dir) / args.case
                                      / f"f{k}" / f"{tag}_l{int(lam)}_{state}"))
                    a.calc = ElectrostaticQMML(
                        qm, orca, ml_full, build_ml_calculator(ml_args),
                        charge_provider=CalculatorCharges(ml_full, "MACE-POLAR"),
                        pc_scale=lam, pc_cutoff=None, molecules=molecules,
                        zero_charge_indices=zero, charge_mode="static",
                        system_mult=m, verbose=False)
                    e[(lam, state)] = a.get_potential_energy()
            d_mech = e[(0.0, "f")] - e[(0.0, "i")]
            d_elec = e[(1.0, "f")] - e[(1.0, "i")]
            print(f"  {tag:5s} QM {len(qm):3d} atoms   mech {d_mech:.4f}   "
                  f"elec {d_elec:.4f} eV   errors (kcal/mol): MLIP "
                  f"{(d_ml - d_full) * EV2KCAL:+.2f}  mech "
                  f"{(d_mech - d_full) * EV2KCAL:+.2f}  elec "
                  f"{(d_elec - d_full) * EV2KCAL:+.2f}", flush=True)
            with open(out, "a") as f:
                f.write(f"{args.case},{k},{tag},{len(qm)},{d_ml:.6f},"
                        f"{d_full:.6f},{d_mech:.6f},{d_elec:.6f}\n")

    # --- summary ------------------------------------------------------
    rows = [l.split(",") for l in out.read_text().splitlines()[1:]
            if l.startswith(args.case + ",")]
    print("\n" + "=" * 66)
    print(f"{'config':8s} {'n':>3s} {'MLIP':>14s} {'mechanical':>14s} "
          f"{'electrostatic':>14s}   mean error / MAE, kcal/mol")
    for tag, _, _ in configs:
        r = [x for x in rows if x[2] == tag]
        if not r:
            continue
        full = np.array([float(x[5]) for x in r])
        cols = []
        for j in (4, 6, 7):
            err = (np.array([float(x[j]) for x in r]) - full) * EV2KCAL
            cols.append(f"{err.mean():+6.2f} / {np.abs(err).mean():5.2f}")
        print(f"{tag:8s} {len(r):3d} " + " ".join(f"{c:>14s}" for c in cols))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
