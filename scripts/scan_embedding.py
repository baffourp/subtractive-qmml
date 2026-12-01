"""
Embedding decomposition per trajectory frame, with the mean, standard
deviation and range of the bracket.

Usage: python scan_embedding.py --trajectory data/trajectories/md_sample.traj --nframes 25 --qm-radius 3.5
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.units import Hartree

EV2KCAL = 23.060548


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectory", required=True,
                   help=".traj or multi-frame .xyz to sample from")
    p.add_argument("--nframes", type=int, default=6,
                   help="snapshots, taken evenly across the trajectory")
    p.add_argument("--skip", type=float, default=0.25,
                   help="fraction of the start to discard as equilibration")
    p.add_argument("--out", default="embedding_scan.csv")
    # forwarded to the QM/ML driver
    p.add_argument("--qm-radius", type=float, default=3.5)
    p.add_argument("--solute", default=None)
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"),
                   help="full path to the ORCA executable. ORCA needs "
                        "the FULL path for its parallel startup. "
                        "Defaults to $ORCA_BIN.")
    p.add_argument("--orca-dir", default="orca_scan")
    p.add_argument("--qm-method", default="wB97X-D3")
    p.add_argument("--qm-basis", default="def2-SVP")
    p.add_argument("--qm-charge", type=int, default=0)
    p.add_argument("--qm-mult", type=int, default=1)
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--pc-cutoff", type=float, default=12.0)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-dipoles", action="store_true",
                   help="also answers 'how much did the atomic dipoles "
                        "matter?' when compared with a normal run")
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable given. Pass --orca /full/path/to/orca, "
                "or set ORCA_BIN in your environment. ORCA needs the FULL "
                "path for its parallel startup.")

    frames = read(args.trajectory, index=":")
    lo = int(len(frames) * args.skip)
    idx = np.linspace(lo, len(frames) - 1, args.nframes).astype(int)
    idx = sorted(set(int(i) for i in idx))
    print(f"trajectory    : {args.trajectory} ({len(frames)} frames)")
    print(f"sampling      : frames {idx} (first {lo} discarded)")
    print(f"cost          : {2 * len(idx)} ORCA runs\n")

    from qmml import embedding as qmml_ee

    rows = []
    tmp = Path("_scan_frame.xyz")
    for k, i in enumerate(idx):
        write(tmp, frames[i])
        argv_i = [
            "--structure", str(tmp), "--single-point", "--pc-scale", "1.0",
            "--qm-radius", str(args.qm_radius), "--orca", args.orca,
            "--orca-dir", args.orca_dir, "--qm-method", args.qm_method,
            "--qm-basis", args.qm_basis, "--qm-charge", str(args.qm_charge),
            "--qm-mult", str(args.qm_mult), "--nprocs", str(args.nprocs),
            "--maxcore", str(args.maxcore), "--pc-cutoff", str(args.pc_cutoff),
            "--polar-model", args.polar_model, "--device", args.device,
        ]
        if args.solute:
            argv_i += ["--solute", args.solute]
        if args.no_dipoles:
            argv_i += ["--no-dipoles"]

        print(f"--- frame {i} ({k + 1}/{len(idx)}) " + "-" * 40)
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qmml_ee.main(argv_i)
        info = qmml_ee.LAST_CALC.info          # eV
        e_qm = info["e_elec_qm"] / Hartree
        e_ml = info["e_elec_ml_removed"] / Hartree
        net = e_qm - e_ml
        total = (info["e_ml_full"] - info["e_ml_sub"]
                 + info["e_qm_vac"]) / Hartree + net
        npc = info["n_point_charges"]
        rows.append((i, e_qm, e_ml, net, total, npc))
        print(f"  QM elec {e_qm:+.6f} Eh   ML removed {e_ml:+.6f} Eh   "
              f"net {net:+.6f} Eh ({net * 627.5095:+.2f} kcal/mol)   "
              f"npc {npc}")
    tmp.unlink(missing_ok=True)

    # --- summary -------------------------------------------------------
    net = np.array([r[3] for r in rows]) * 627.5095        # Eh -> kcal/mol
    qm = np.array([r[1] for r in rows]) * 627.5095
    ml = np.array([r[2] for r in rows]) * 627.5095

    print("\n" + "=" * 72)
    print(f"{'frame':>7} {'QM elec':>12} {'ML removed':>12} "
          f"{'net':>10} {'npc':>5}      (kcal/mol)")
    for (i, _, _, _, _, npc), q, m, nt in zip(rows, qm, ml, net):
        print(f"{i:7d} {q:12.2f} {m:12.2f} {nt:10.3f} {npc:5d}")
    print("=" * 72)
    print(f"net embedding correction: mean {net.mean():+.3f}  "
          f"sd {net.std():.3f}  range {net.max() - net.min():.3f} kcal/mol")
    print(f"the net is {100 * np.abs(net / qm).mean():.1f}% of the QM "
          f"electrostatics on average - i.e. the QM and ML\ndescriptions of "
          f"the same interaction cancel to that level")

    with open(args.out, "w") as f:
        f.write("frame,qm_elec_kcal,ml_removed_kcal,net_kcal,n_embedded\n")
        for (i, _, _, _, _, npc), q, m, nt in zip(rows, qm, ml, net):
            f.write(f"{i},{q:.4f},{m:.4f},{nt:.4f},{npc}\n")
    print(f"\nwrote {args.out}")

    sd = net.std()
    print("\nVERDICT")
    if sd < 0.5:
        print(f"  The correction varies by only {sd:.2f} kcal/mol across "
              f"these structures, so it\n  behaves as a near-constant offset "
              f"and cancels in relative energies.\n  Mechanical embedding "
              f"(--pc-scale 0) is adequate, and costs half as much.")
    elif sd < 2.0:
        print(f"  The correction varies by {sd:.2f} kcal/mol. That matters "
              f"for chemical accuracy\n  (1 kcal/mol) but not for coarse "
              f"comparisons. Use electrostatic embedding\n  for final "
              f"numbers, mechanical for exploration.")
    else:
        print(f"  The correction varies by {sd:.2f} kcal/mol - too much to "
              f"ignore. The electrostatics\n  are doing real, "
              f"geometry-dependent work: use --pc-scale 1 throughout, and "
              f"treat\n  any mechanical-embedding result as provisional.")
    print("\n  (Based on the SPREAD, not the mean: a constant offset cancels "
          "in every\n   relative energy you would actually report.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
