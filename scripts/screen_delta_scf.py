"""
Vertical ΔSCF energies, MLIP against full QM.

Each case is an energy difference between two ground states of different
charge or multiplicity at one geometry. Frames are the MLIP minimum of the
initial state and rattled copies of it.

Cases (initial -> final, charge/multiplicity):
    fe_ip          [Fe(H2O)6]2+  quintet -> [Fe(H2O)6]3+ sextet
    fe_gap         [Fe(H2O)6]2+  quintet -> singlet, same charge
    phenolate_vde  C6H5O-(H2O)55 singlet -> C6H5O.(H2O)55 doublet,
                   two water shells, 177 atoms
    fe_gap_water   [Fe(H2O)6]2+(H2O)55 quintet -> singlet, two water
                   shells around the aqua ion, 184 atoms
    fe_gap3        [Fe(H2O)6]2+  quintet -> triplet (t2g5 eg1)
    fe_gap3_water  the same in the 184-atom cluster
    co_gap3        [Co(NH3)6]3+  singlet -> triplet
    co_gap5        [Co(NH3)6]3+  singlet -> quintet
    co_vea2        [Co(NH3)6]3+  singlet + e -> [Co(NH3)6]2+ doublet
    co_vea4        [Co(NH3)6]3+  singlet + e -> [Co(NH3)6]2+ quartet
    co_*_water     the same in 55 waters, 190 atoms

With --frames-dir (default data/frames), a case whose frames all exist as
<case>/f<k>/initial.inp is read from them instead of relaxed and rattled
here. The Co frames are distributed that way; they were made with the same
procedure.

Usage:
    python scripts/screen_delta_scf.py --orca $ORCA_BIN --nprocs 16
    python scripts/screen_delta_scf.py --cases phenolate_vde --nframes 3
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
from ase.optimize import LBFGS
from ase.units import Hartree

EV2KCAL = 23.060548

CASES = {
    "fe_ip":         ("data/fe_aqua.xyz",   (2, 5), (3, 6)),
    "fe_gap":        ("data/fe_aqua.xyz",   (2, 5), (2, 1)),
    "phenolate_vde": ("data/phenolate_water.xyz", (-1, 1), (0, 2)),
    "fe_gap_water":  ("data/fe_aqua_water.xyz", (2, 5), (2, 1)),
    "fe_gap3":       ("data/fe_aqua.xyz",       (2, 5), (2, 3)),
    "fe_gap3_water": ("data/fe_aqua_water.xyz", (2, 5), (2, 3)),
    "co_gap3":       ("data/co_ammine.xyz",       (3, 1), (3, 3)),
    "co_gap5":       ("data/co_ammine.xyz",       (3, 1), (3, 5)),
    "co_vea2":       ("data/co_ammine.xyz",       (3, 1), (2, 2)),
    "co_vea4":       ("data/co_ammine.xyz",       (3, 1), (2, 4)),
    "co_gap3_water": ("data/co_ammine_water.xyz", (3, 1), (3, 3)),
    "co_gap5_water": ("data/co_ammine_water.xyz", (3, 1), (3, 5)),
    "co_vea2_water": ("data/co_ammine_water.xyz", (3, 1), (2, 2)),
    "co_vea4_water": ("data/co_ammine_water.xyz", (3, 1), (2, 4)),
}


def read_frame(path):
    """Symbols, positions, charge and multiplicity of a '* xyz q m' block."""
    text = Path(path).read_text()
    m = re.search(r"^\*\s*xyz\s+(-?\d+)\s+(\d+)\s*$(.*?)^\*\s*$", text, re.M | re.S)
    if not m:
        raise RuntimeError(f"no '* xyz' block in {path}")
    rows = [l.split() for l in m.group(3).strip().splitlines()]
    return ([r[0] for r in rows],
            np.array([[float(v) for v in r[1:4]] for r in rows]),
            int(m.group(1)), int(m.group(2)))


def run_orca(orca, directory, label, atoms, charge, mult, keywords, blocks):
    """One single point; returns (energy in eV, <S^2> or None)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for suffix in (".out", ".gbw", ".ges"):
        (d / f"{label}{suffix}").unlink(missing_ok=True)
    lines = [f"! {keywords} NoAutoStart", blocks, f"* xyz {charge} {mult}"]
    lines += [f"{s:2s} {x:16.10f} {y:16.10f} {z:16.10f}"
              for s, (x, y, z) in zip(atoms.get_chemical_symbols(),
                                      atoms.positions)]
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
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    if not e:
        raise RuntimeError(f"no final energy in {d / label}.out")
    s2 = re.findall(r"Expectation value of <S\*\*2>\s*:\s*(-?\d+\.\d+)", text)
    return float(e[-1]) * Hartree, (float(s2[-1]) if s2 else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", default=",".join(CASES),
                   help="comma list of " + ", ".join(CASES))
    p.add_argument("--nframes", type=int, default=5,
                   help="the MLIP minimum plus nframes - 1 rattled copies")
    p.add_argument("--rattle", type=float, default=0.04,
                   help="A, standard deviation of the per-atom displacement")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--relax-steps", type=int, default=2000,
                   help="LBFGS steps for the MLIP relaxation of the "
                        "initial state; a packed cluster needs more than "
                        "a bare ion")
    p.add_argument("--frames-dir", default="data/frames",
                   help="read a case's frames from <dir>/<case>/f<k>/initial.inp")
    p.add_argument("--method", default="wB97M-V")
    p.add_argument("--basis", default="def2-TZVPD")
    p.add_argument("--extra", default="TightSCF",
                   help="appended to the ! line, e.g. 'TightSCF SlowConv'")
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"))
    p.add_argument("--orca-dir", default="orca_screen")
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    p.add_argument("--polar-model", default="polar-1-m")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="screen_delta_scf.csv")
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable: pass --orca or set ORCA_BIN")
    cases = [c.strip() for c in args.cases.split(",")]
    bad = [c for c in cases if c not in CASES]
    if bad:
        p.error(f"unknown case(s) {bad}; choose from {list(CASES)}")

    from qmml.embedding import build_ml_calculator, set_ml_state

    ml = build_ml_calculator(SimpleNamespace(
        mace_model_file=None, ml_model="polar", polar_model=args.polar_model,
        mace_size="medium", device=args.device))
    keywords = f"{args.method} {args.basis} {args.extra}".strip()
    pal = f"%pal nprocs {args.nprocs} end\n" if args.nprocs > 1 else ""
    blocks = f"{pal}%maxcore {args.maxcore}\n%scf maxiter 500 end"
    print(f"level  : {keywords}")
    print(f"frames : {args.nframes} per case (MLIP minimum + rattled, "
          f"{args.rattle} A)\n", flush=True)

    out = Path(args.out)
    if not out.exists():
        out.write_text("case,frame,ml_de_ev,qm_de_ev,error_kcal,"
                       "s2_initial,s2_final\n")
    summary = {}
    for case in cases:
        path, (q0, m0), (q1, m1) = CASES[case]
        atoms0 = read(path)
        atoms0.pbc = False
        print(f"=== {case}: {atoms0.get_chemical_formula()}  "
              f"({q0:+d}, {m0}) -> ({q1:+d}, {m1})", flush=True)

        given = [Path(args.frames_dir) / case / f"f{k}" / "initial.inp"
                 for k in range(args.nframes)]
        if all(g.exists() for g in given):
            frames = []
            for g in given:
                sym, pos, qa, ma = read_frame(g)
                if sym != atoms0.get_chemical_symbols() or (qa, ma) != (q0, m0):
                    raise RuntimeError(f"{g} does not match {path} in state "
                                       f"({q0}, {m0})")
                f = atoms0.copy()
                f.positions = pos
                frames.append(f)
            print(f"  frames read from {args.frames_dir}/{case}", flush=True)
        else:
            # frame 0: the MLIP minimum of the initial state
            relax = atoms0.copy()
            set_ml_state(relax, q0, m0)
            ml.reset()
            relax.calc = ml
            opt = LBFGS(relax, logfile=None)
            converged = opt.run(fmax=0.02, steps=args.relax_steps)
            fmax = float(np.abs(relax.get_forces()).max())
            print(f"  MLIP relaxation: {opt.nsteps} steps, max force "
                  f"{fmax:.3f} eV/A" + ("" if converged else
                  "  (NOT converged; the frames are still on the MLIP surface)"),
                  flush=True)
            rng = np.random.default_rng(args.seed)
            frames = [relax.copy()]
            for _ in range(args.nframes - 1):
                f = relax.copy()
                f.positions += rng.normal(scale=args.rattle, size=f.positions.shape)
                frames.append(f)

        # the two states must give different MLIP energies
        errs = []
        for k, a in enumerate(frames):
            e_ml = []
            for q, m in ((q0, m0), (q1, m1)):
                b = a.copy()
                set_ml_state(b, q, m)
                # reset: ASE's cache ignores atoms.info
                ml.reset()
                b.calc = ml
                e_ml.append(b.get_potential_energy())
            if abs(e_ml[1] - e_ml[0]) < 1e-8:
                raise RuntimeError(
                    f"{case}: the MLIP gives the same energy for both "
                    f"states, so it is not reading atoms.info charge/spin")
            d_ml = e_ml[1] - e_ml[0]

            tag = Path(args.orca_dir) / case / f"f{k}"
            e0, s20 = run_orca(args.orca, tag, "initial", a, q0, m0,
                               keywords, blocks)
            e1, s21 = run_orca(args.orca, tag, "final", a, q1, m1,
                               keywords, blocks)
            d_qm = e1 - e0
            err = (d_ml - d_qm) * EV2KCAL
            errs.append(err)
            s2txt = (f"   <S2> {s20 if s20 is not None else '-'} -> "
                     f"{s21 if s21 is not None else '-'}")
            print(f"  frame {k}: MLIP {d_ml:8.4f} eV   QM {d_qm:8.4f} eV   "
                  f"error {err:+7.2f} kcal/mol{s2txt}", flush=True)
            with open(out, "a") as f:
                f.write(f"{case},{k},{d_ml:.6f},{d_qm:.6f},{err:.4f},"
                        f"{'' if s20 is None else s20},"
                        f"{'' if s21 is None else s21}\n")
        e = np.array(errs)
        summary[case] = (e.mean(), np.abs(e).mean(), e.max() - e.min())
        print(f"  mean error {e.mean():+.2f}, MAE {np.abs(e).mean():.2f}, "
              f"spread {e.max() - e.min():.2f} kcal/mol\n", flush=True)

    print("=" * 66)
    print(f"{'case':16s} {'mean error':>11s} {'MAE':>8s} {'spread':>8s}   "
          f"(kcal/mol, MLIP - QM)")
    for c, (m, a, s) in summary.items():
        print(f"{c:16s} {m:+11.2f} {a:8.2f} {s:8.2f}")
    print("\nA case is worth a solvated benchmark when the MLIP error is "
          "well above the\n~0.1 kcal/mol the closed-shell benchmarks "
          "showed. The vertical energy is\ncompared directly, so the mean "
          "error is the MLIP's error on the property;\nthe spread says how "
          "much of it changes with geometry.")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
