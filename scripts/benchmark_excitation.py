"""
Vertical excitation energies with mechanical and electrostatic embedding,
against full-cluster TDDFT.

The ML terms and E_perm^class cancel from a vertical excitation, so

    mechanical     dE = E*_QM^vac(C) - E_QM^vac(C)
    electrostatic  dE = E*_QM^pc(C)  - E_QM^pc(C)

Three TDDFT runs per frame: the QM region in vacuum, the QM region in the
MLIP's expanded multipoles, and the whole cluster. The root followed is the
one with the largest oscillator strength along the donor-acceptor axis
(--axis); the second-best root is also written out.
reanalyze_excitation.py scores the band by its intensity-weighted center.

Usage:
    python benchmark_excitation.py --structure data/pna_water.xyz \
        --trajectory md_pna_water.traj --nframes 20 --axis 0,7
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ase.io import read

EV_PER_CM = 1.0 / 8065.54429


# ---------------------------------------------------------------------------
# ORCA
# ---------------------------------------------------------------------------
def run_orca(orca, directory, label, atoms, charge, mult, keywords, blocks,
             pc_pos=None, pc_q=None):
    """Single-point TDDFT (no gradient); returns the .out text."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for suffix in (".out", ".gbw", ".ges", ".cis"):
        (d / f"{label}{suffix}").unlink(missing_ok=True)
    lines = [f"! {keywords} NoAutoStart", blocks]
    if pc_q is not None and len(pc_q):
        with open(d / f"{label}.pc", "w") as f:
            f.write(f"{len(pc_q)}\n")
            for q, (x, y, z) in zip(pc_q, pc_pos):
                f.write(f"{q:14.8f} {x:16.10f} {y:16.10f} {z:16.10f}\n")
        lines.append(f'%pointcharges "{label}.pc"')
    lines.append(f"* xyz {charge} {mult}")
    for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions):
        lines.append(f"{s:2s} {x:16.10f} {y:16.10f} {z:16.10f}")
    lines += ["*", ""]
    (d / f"{label}.inp").write_text("\n".join(lines))
    with open(d / f"{label}.out", "w") as out:
        subprocess.run([orca, f"{label}.inp"], cwd=d, stdout=out,
                       stderr=subprocess.STDOUT, check=True)
    text = (d / f"{label}.out").read_text(errors="ignore")
    if "SCF NOT CONVERGED" in text.upper():
        raise RuntimeError(f"SCF did not converge: {d / label}.out")
    if "ORCA TERMINATED NORMALLY" not in text:
        raise RuntimeError(f"ORCA did not terminate normally: {d / label}.out")
    return text


def parse_states(text):
    """Roots from the last electric-dipole absorption table (ORCA 5 or 6).

    Returns an (n, 5) array: energy (eV), fosc, DX, DY, DZ (au).
    """
    head = "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
    starts = [m.end() for m in re.finditer(re.escape(head), text)]
    if not starts:
        raise RuntimeError("no absorption table in the ORCA output - did "
                           "the %tddft block run?")
    block = text[starts[-1]:].splitlines()
    rows, dashes = [], 0
    for line in block:
        if line.strip().startswith("---"):
            dashes += 1
            if dashes == 3:          # header rule, column rule, end rule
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
                e, f, dx, dy, dz = (float(t[k]), float(t[k + 3]),
                                    float(t[k + 5]), float(t[k + 6]),
                                    float(t[k + 7]))
            else:
                e = float(t[1]) * EV_PER_CM
                f, dx, dy, dz = (float(t[3]), float(t[5]), float(t[6]),
                                 float(t[7]))
        except (ValueError, IndexError):
            continue
        rows.append((e, f, dx, dy, dz))
    if not rows:
        raise RuntimeError("absorption table found but no rows parsed")
    return np.array(rows)


def pick_band(states, axis):
    """Root with the largest oscillator strength along `axis`.

    Returns (index, energy, fosc, cos^2, second-best score / best score).
    """
    d = states[:, 2:5]
    norm = np.linalg.norm(d, axis=1)
    cos2 = np.where(norm > 0, (d @ axis) ** 2 / np.maximum(norm, 1e-30) ** 2, 0)
    score = states[:, 1] * cos2
    order = np.argsort(score)[::-1]
    i = int(order[0])
    ratio = float(score[order[1]] / score[i]) if len(order) > 1 and score[i] > 0 else 0.0
    return i, states[i, 0], states[i, 1], float(cos2[i]), ratio


# ---------------------------------------------------------------------------
def parse_indices(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--nframes", type=int, default=20)
    p.add_argument("--skip", type=float, default=0.25)
    p.add_argument("--solute", default=None,
                   help="zero-based indices; default is the first fragment")
    p.add_argument("--axis", required=True,
                   help="two zero-based atom indices 'i,j' defining the "
                        "transition-dipole axis, e.g. amine N to nitro N")
    p.add_argument("--configs", default="r0:0:0,r0_ex20:0:2.0,r22:2.2:0",
                   help="comma list of tag:qm_radius:exclude_radius. Each "
                        "runs the QM region in vacuum and in charges; the "
                        "full-cluster reference is computed once per frame. "
                        "r0 is the solute alone; r0_ex20 drops the charges "
                        "of molecules within 2 A of it; r22 puts the "
                        "hydrogen-bonded waters in the QM region")
    p.add_argument("--method", default="wB97X-D3")
    p.add_argument("--basis", default="def2-TZVP")
    p.add_argument("--extra", default="RIJCOSX def2/J TightSCF",
                   help="appended to the ! line of every run")
    p.add_argument("--nroots-core", type=int, default=10)
    p.add_argument("--nroots-full", type=int, default=20)
    p.add_argument("--part", type=int, default=0,
                   help="this worker's share of the frames, frames[part::nparts]")
    p.add_argument("--nparts", type=int, default=1)
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"))
    p.add_argument("--orca-dir", default="orca_exc")
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="excitation.csv")
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable: pass --orca or set ORCA_BIN")

    from qmml.embedding import (CalculatorCharges, build_ml_calculator,
                                environment_indices, expand_multipoles,
                                fragment_charge, set_ml_state)
    from qmml.cluster import (find_molecules, select_qm_region,
                              default_solute, molecule_formula)
    from qmml.geometry import make_geometries

    atoms0 = read(args.structure)
    atoms0.pbc = False
    molecules = find_molecules(atoms0)
    solute = parse_indices(args.solute) if args.solute \
        else default_solute(atoms0, molecules)
    ai, aj = parse_indices(args.axis)
    if ai not in solute or aj not in solute:
        p.error("--axis atoms must belong to the solute")
    q_sys = fragment_charge(atoms0)

    configs = []
    for c in args.configs.split(","):
        tag, r, x = c.split(":")
        configs.append((tag, float(r), float(x)))

    frames, labels = make_geometries(atoms0, args.nframes, 0.0, 0,
                                     args.trajectory, skip=args.skip)
    mine = list(range(len(frames)))[args.part::args.nparts]

    keywords = f"{args.method} {args.basis} {args.extra}".strip()
    pal = f"%pal nprocs {args.nprocs} end\n" if args.nprocs > 1 else ""

    def blocks(nroots):
        return f"{pal}%maxcore {args.maxcore}\n%tddft\n  nroots {nroots}\nend"

    print(f"structure : {args.structure} ({len(atoms0)} atoms, "
          f"{len(molecules)} molecules, charge {q_sys:+d})")
    print(f"solute    : {molecule_formula(atoms0, solute)}, atoms "
          f"{min(solute)}-{max(solute)}; axis {ai}->{aj} "
          f"({atoms0[ai].symbol}->{atoms0[aj].symbol})")
    print(f"level     : {keywords}, TDA, roots {args.nroots_core} core / "
          f"{args.nroots_full} full")
    print(f"configs   : " + ", ".join(f"{t} (r={r}, excl={x})"
                                      for t, r, x in configs))
    print(f"frames    : {len(mine)} of {len(frames)} (part {args.part} of "
          f"{args.nparts})", flush=True)

    ml_args = SimpleNamespace(mace_model_file=None, ml_model="polar",
                              polar_model=args.polar_model,
                              mace_size="medium", device=args.device)
    ml = build_ml_calculator(ml_args)
    provider = CalculatorCharges(ml, "MACE-POLAR")

    cols = ["frame", "config", "n_qm", "n_pc", "q_pc_sum",
            "e_full", "f_full", "cos2_full", "split_full", "root_full",
            "e_vac", "f_vac", "e_pc", "f_pc"]
    out = Path(args.out)
    if not out.exists():
        out.write_text(",".join(cols) + "\n")
    done = {line.split(",")[0] for line in out.read_text().splitlines()[1:]}

    for k in mine:
        a, label = frames[k], labels[k]
        if label in done:
            print(f"--- {label}: already in {out}, skipped")
            continue
        a.pbc = False
        axis = a.positions[aj] - a.positions[ai]
        axis /= np.linalg.norm(axis)
        print(f"--- {label} ---", flush=True)

        # embedding multipoles from one MLIP pass on the whole cluster
        full = a.copy()
        set_ml_state(full, q_sys)
        full.calc = ml
        full.get_potential_energy()
        q_all = provider.charges(full)
        mu_all = provider.dipoles(full)

        tag_dir = Path(args.orca_dir) / label.replace(":", "_")

        # QM-region runs first, full cluster last
        core_results = []
        for tag, radius, excl in configs:
            qm = select_qm_region(a, solute, radius, molecules)
            if len(qm) == len(a):
                print(f"  {tag}: QM region is the whole cluster, skipped")
                continue
            q_core = fragment_charge(a, qm)
            core = a[qm]
            zero = set()
            if excl > 0:
                qm_set = set(qm)
                for mol in molecules:
                    outside = [i for i in mol if i not in qm_set]
                    if outside and np.linalg.norm(
                            a.positions[qm][:, None] - a.positions[mol][None],
                            axis=2).min() < excl:
                        zero.update(outside)
            env = environment_indices(a, qm, q_all, molecules=molecules,
                                      zero_charge_indices=zero)
            pc_pos, pc_q, _ = expand_multipoles(
                a.positions[env], q_all[env],
                None if mu_all is None else mu_all[env])

            sv = parse_states(run_orca(args.orca, tag_dir, f"{tag}_vac", core,
                                       q_core, 1, keywords,
                                       blocks(args.nroots_core)))
            sp = parse_states(run_orca(args.orca, tag_dir, f"{tag}_pc", core,
                                       q_core, 1, keywords,
                                       blocks(args.nroots_core),
                                       pc_pos, pc_q))
            _, e_v, f_v, _, _ = pick_band(sv, axis)
            _, e_p, f_p, _, _ = pick_band(sp, axis)
            print(f"  {tag:8s} QM {len(qm):3d} atoms, {len(pc_q):4d} charges "
                  f"(sum {q_all[env].sum():+.3f})   vac {e_v:7.4f}   "
                  f"pc {e_p:7.4f} eV", flush=True)
            core_results.append((tag, len(qm), len(pc_q), q_all[env].sum(),
                                 e_v, f_v, e_p, f_p))

        st = parse_states(run_orca(args.orca, tag_dir, "full", a, q_sys, 1,
                                   keywords, blocks(args.nroots_full)))
        i_f, e_f, f_f, c_f, s_f = pick_band(st, axis)
        print(f"  full     root {i_f + 1:2d}  {e_f:7.4f} eV  f {f_f:.4f}  "
              f"cos2 {c_f:.2f}  next/best {s_f:.2f}", flush=True)

        rows = [[label, tag, nqm, npc, f"{qs:.4f}", f"{e_f:.5f}",
                 f"{f_f:.5f}", f"{c_f:.3f}", f"{s_f:.3f}", i_f + 1,
                 f"{e_v:.5f}", f"{f_v:.5f}", f"{e_p:.5f}", f"{f_p:.5f}"]
                for tag, nqm, npc, qs, e_v, f_v, e_p, f_p in core_results]
        # write a frame's rows together
        with open(out, "a") as f:
            for r in rows:
                f.write(",".join(str(v) for v in r) + "\n")

    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
