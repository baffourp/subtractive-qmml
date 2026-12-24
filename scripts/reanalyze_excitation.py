"""
Score the charge-transfer band of the excitation benchmark by its
intensity-weighted center, from the ORCA outputs (no new calculations):

    E_band = sum_i w_i E_i / sum_i w_i,    w_i = f_i cos^2(theta_i)

over the roots inside --window, with theta the angle between the
transition dipole and the axis. The two strongest roots are also written.
Reads <orca-dir>/traj_<n>/{full,<tag>_vac,<tag>_pc}.out and .inp.

Usage (in the directory the benchmark ran in):
    python scripts/reanalyze_excitation.py \
        --orca-dir orca_exc_pna_water_wb97xd3def2tzvp --axis 0,7
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

EV_PER_CM = 1.0 / 8065.54429


def parse_states(text):
    """(n, 5): energy (eV), fosc, DX, DY, DZ from the last electric-dipole
    absorption table (ORCA 6 or ORCA 5 layout)."""
    head = "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
    starts = [m.end() for m in re.finditer(re.escape(head), text)]
    if not starts:
        raise RuntimeError("no absorption table")
    rows, dashes = [], 0
    for line in text[starts[-1]:].splitlines():
        if line.strip().startswith("---"):
            dashes += 1
            if dashes == 3:
                break
            continue
        if dashes < 2:
            continue
        t = line.split()
        if not t:
            continue
        try:
            if "->" in t:
                k = t.index("->") + 2
                rows.append((float(t[k]), float(t[k + 3]), float(t[k + 5]),
                             float(t[k + 6]), float(t[k + 7])))
            else:
                rows.append((float(t[1]) * EV_PER_CM, float(t[3]),
                             float(t[5]), float(t[6]), float(t[7])))
        except (ValueError, IndexError):
            continue
    if not rows:
        raise RuntimeError("absorption table has no rows")
    return np.array(rows)


def read_xyz_block(inp):
    text = Path(inp).read_text()
    m = re.search(r"^\*\s*xyz\s+-?\d+\s+\d+\s*$(.*?)^\*\s*$", text, re.M | re.S)
    if not m:
        raise RuntimeError(f"no '* xyz' block in {inp}")
    return np.array([[float(v) for v in l.split()[1:4]]
                     for l in m.group(1).strip().splitlines()])


def band(states, axis, lo, hi):
    """Intensity-weighted band center and the two strongest roots."""
    e, f, d = states[:, 0], states[:, 1], states[:, 2:5]
    norm = np.linalg.norm(d, axis=1)
    cos2 = np.where(norm > 0, (d @ axis) ** 2 / np.maximum(norm, 1e-30) ** 2, 0.0)
    w = f * cos2
    inside = (e >= lo) & (e <= hi)
    wi = np.where(inside, w, 0.0)
    total = wi.sum()
    centre = float((wi * e).sum() / total) if total > 0 else float("nan")
    top = np.argsort(wi)[::-1][:2]
    tops = [(float(e[i]), float(f[i])) if wi[i] > 0 else (float("nan"), 0.0)
            for i in top]
    while len(tops) < 2:
        tops.append((float("nan"), 0.0))
    return centre, float(total), int(inside.sum()), tops, float(e.max())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orca-dir", required=True)
    p.add_argument("--axis", default="0,7",
                   help="zero-based atom indices of the axis, as in the run")
    p.add_argument("--window", default="3.0,6.0",
                   help="eV, the roots counted as the CT band")
    p.add_argument("--min-weight", type=float, default=0.05,
                   help="projected oscillator strength below which a run "
                        "is reported as having no band in the window")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    ai, aj = (int(x) for x in args.axis.split(","))
    lo, hi = (float(x) for x in args.window.split(","))
    root = Path(args.orca_dir)
    out = Path(args.out or f"excitation_band_{root.name.replace('orca_exc_', '')}.csv")

    if not root.is_dir():
        p.error(f"{root} does not exist here ({Path.cwd()}). Run in the "
                f"directory the benchmark ran in, or copy the ORCA outputs "
                f"over first.")
    frames = sorted(root.glob("traj_*"), key=lambda d: int(d.name.split("_")[1]))
    if not frames:
        found = sorted(x.name for x in root.iterdir())[:8]
        p.error(f"{root} exists but holds no traj_* directories; it has: "
                f"{found}")

    rows, skipped = [], []
    for fd in frames:
        if not (fd / "full.out").exists():
            skipped.append(f"{fd.name}: no full.out")
            continue
        pos = read_xyz_block(fd / "full.inp")
        axis = pos[aj] - pos[ai]
        axis /= np.linalg.norm(axis)
        runs = [("full", "full")]
        for vac in sorted(fd.glob("*_vac.out")):
            tag = vac.name[:-len("_vac.out")]
            runs += [(tag, "vac"), (tag, "pc")]
        for tag, kind in runs:
            name = "full" if kind == "full" else f"{tag}_{kind}"
            path = fd / f"{name}.out"
            try:
                st = parse_states(path.read_text(errors="ignore"))
            except (FileNotFoundError, RuntimeError) as exc:
                skipped.append(f"{fd.name}/{name}: {exc}")
                continue
            c, wsum, n_in, tops, emax = band(st, axis, lo, hi)
            rows.append((fd.name.replace("traj_", "traj:"), tag, kind, c, wsum,
                         n_in, tops[0][0], tops[0][1], tops[1][0], tops[1][1],
                         emax))

    with open(out, "w") as f:
        f.write("frame,config,run,e_band,weight,n_in_window,e1,f1,e2,f2,"
                "e_highest_root\n")
        for r in rows:
            f.write(",".join(f"{v:.5f}" if isinstance(v, float) else str(v)
                             for v in r) + "\n")

    # --- summary --------------------------------------------------------
    full = {r[0]: r for r in rows if r[2] == "full"}
    weak = [k for k, r in full.items() if r[4] < args.min_weight]
    trunc = [k for k, r in full.items() if r[10] < hi]
    print(f"frames : {len(full)} with a full-cluster run; window {lo}-{hi} eV")
    if trunc:
        print(f"note   : in {len(trunc)} full-cluster runs the highest root is "
              f"below {hi} eV, so the window is cut by nroots there: "
              f"{', '.join(sorted(trunc)[:6])}{' ...' if len(trunc) > 6 else ''}")
    if weak:
        print(f"note   : no band in the window (weight < {args.min_weight}) in "
              f"the full cluster for {', '.join(sorted(weak))}; those frames "
              f"are left out")
    if skipped:
        print("skipped: " + "; ".join(skipped[:6]) + (" ..." if len(skipped) > 6 else ""))
    ok = [k for k in full if k not in weak]
    if not ok:
        print(f"no full-cluster reference to score against; wrote {out}")
        return 1
    ef = np.array([full[k][3] for k in ok])
    tags = sorted({r[1] for r in rows if r[2] != "full"})
    vac0 = {r[0]: r[3] for r in rows if r[1] == tags[0] and r[2] == "vac"} if tags else {}
    shift = [full[k][3] - vac0[k] for k in ok if k in vac0]
    print(f"full QM: band center {ef.mean():.3f} eV (range {ef.min():.3f}-"
          f"{ef.max():.3f})" + (f"; solvent shift against {tags[0]} in vacuum "
          f"{np.mean(shift):+.3f} eV" if shift else ""))
    print(f"\n{'config':10s} {'n':>3s}  {'mechanical (vac)':>22s}  "
          f"{'electrostatic (pc)':>22s}   mean / MAE / max, eV")
    for tag in tags:
        res = {}
        for kind in ("vac", "pc"):
            d = {r[0]: r for r in rows if r[1] == tag and r[2] == kind}
            err = np.array([d[k][3] - full[k][3] for k in ok
                            if k in d and d[k][4] >= args.min_weight])
            res[kind] = err
        n = min(len(res["vac"]), len(res["pc"]))
        cols = [f"{e.mean():+.3f} / {np.abs(e).mean():.3f} / {np.abs(e).max():.3f}"
                if len(e) else "-" for e in (res["vac"], res["pc"])]
        print(f"{tag:10s} {n:3d}  {cols[0]:>22s}  {cols[1]:>22s}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
