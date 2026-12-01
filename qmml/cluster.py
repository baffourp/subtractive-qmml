"""Molecule detection, QM-region selection and mechanical QM/ML.

  E = E_ML(full cluster) + E_QM(QM region) - E_ML(QM region)

QM regions are whole molecules, so no link atoms are needed.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.constraints import FixAtoms
from ase.optimize import BFGS, LBFGS, FIRE
from ase.neighborlist import NeighborList, natural_cutoffs
from ase.units import Hartree
from ase.calculators.calculator import Calculator, all_changes
from ase import Atoms


# ---------------------------------------------------------------------------
# Molecule detection and QM region selection
# ---------------------------------------------------------------------------
def find_molecules(atoms, scale=1.2):
    """Group atoms into molecules using covalent-radius connectivity.

    Returns a list of lists of atom indices, one per connected fragment.
    """
    cutoffs = natural_cutoffs(atoms, mult=scale)
    # skin=0.0: the default skin would join hydrogen-bonded molecules
    nl = NeighborList(cutoffs, skin=0.0, self_interaction=False,
                      bothways=True)
    nl.update(atoms)

    unassigned = set(range(len(atoms)))
    molecules = []
    while unassigned:
        seed = unassigned.pop()
        group, stack = {seed}, [seed]
        while stack:
            i = stack.pop()
            for j in nl.get_neighbors(i)[0]:
                j = int(j)
                if j not in group:
                    group.add(j)
                    unassigned.discard(j)
                    stack.append(j)
        molecules.append(sorted(group))
    return sorted(molecules, key=lambda g: g[0])


def molecule_formula(atoms, group):
    """Hill formula of one fragment: 'C10H22' for decane, 'H2O' for water."""
    return atoms[group].get_chemical_formula()


def default_solute(atoms, molecules):
    """The fragment that comes first in the file (the solute by convention).

    Raises if the first fragment's formula occurs more than once, i.e. the
    first fragment is a solvent molecule.
    """
    pick = next(g for g in molecules if 0 in g)
    formula = molecule_formula(atoms, pick)
    counts = {}
    for group in molecules:
        f = molecule_formula(atoms, group)
        counts[f] = counts.get(f, 0) + 1
    if counts[formula] > 1:
        listing = ", ".join(f"{n} x {f}" for f, n in sorted(counts.items()))
        raise ValueError(
            f"the first fragment is {formula} and the box holds "
            f"{counts[formula]} of them, so it is not a solute. Either "
            f"this structure has none yet - an interface or a neat "
            f"liquid - or its solute is not written first. Add one, "
            f"reorder, or name it with --solute. Composition: {listing}")
    return pick


def parse_exclude(atoms, molecules, spec):
    """Chemical formulas to keep out of the QM region; each must occur in
    the box."""
    if not spec:
        return set()
    wanted = {s.strip() for s in spec.split(",") if s.strip()}
    present = {molecule_formula(atoms, g) for g in molecules}
    missing = sorted(wanted - present)
    if missing:
        raise ValueError(
            f"--qm-exclude: no molecule in the structure has formula "
            f"{', '.join(missing)}. These are Hill formulas as ASE writes "
            f"them (decane is C10H22, water is H2O). The structure holds: "
            f"{', '.join(sorted(present))}")
    return wanted


def composition(atoms, molecules, subset):
    """Fragment counts by formula within `subset`, split whole vs partial."""
    sel = set(subset)
    whole, partial = {}, {}
    for group in molecules:
        f = molecule_formula(atoms, group)
        inside = sum(1 for i in group if i in sel)
        if inside == len(group):
            whole[f] = whole.get(f, 0) + 1
        elif inside:
            partial[f] = partial.get(f, 0) + 1
    return whole, partial


def format_composition(counts):
    """Render a formula -> count mapping for the run header."""
    if not counts:
        return "none"
    return ", ".join(f"{n} x {f}" for f, n in sorted(counts.items()))


def select_qm_region(atoms, seed_indices, radius, molecules=None,
                     exclude=None):
    """Whole molecules with any atom within `radius` (A) of a seed atom.

    Formulas in `exclude` are never selected, except a molecule containing
    a seed atom.
    """
    if molecules is None:
        molecules = find_molecules(atoms)
    exclude = set(exclude or ())

    seed_pos = atoms.positions[list(seed_indices)]
    seed_set = set(seed_indices)
    selected = []
    for group in molecules:
        if seed_set.intersection(group):
            selected.extend(group)
            continue
        if exclude and molecule_formula(atoms, group) in exclude:
            continue
        d = np.linalg.norm(
            atoms.positions[group][:, None, :] - seed_pos[None, :, :], axis=2
        ).min()
        if d <= radius:
            selected.extend(group)
    return sorted(selected)


# ---------------------------------------------------------------------------
# Subtractive QM/ML calculator
# ---------------------------------------------------------------------------
class QMMLCluster(Calculator):
    """E = E_ML(full) + E_QM(qm) - E_ML(qm)."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, qm_indices, qm_calc, ml_calc, ml_calc_qm, verbose=True,
                 **kwargs):
        Calculator.__init__(self, **kwargs)
        self.qm_indices = list(qm_indices)
        self.qm_calc = qm_calc
        self.ml_calc = ml_calc
        self.ml_calc_qm = ml_calc_qm
        self.verbose = verbose
        self.ncalls = 0

    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)

        sub = atoms[self.qm_indices]
        sub.pbc = False

        e_ml_full = self.ml_calc.get_potential_energy(atoms)
        f_ml_full = self.ml_calc.get_forces(atoms)
        e_qm = self.qm_calc.get_potential_energy(sub)
        f_qm = self.qm_calc.get_forces(sub)
        e_ml_sub = self.ml_calc_qm.get_potential_energy(sub)
        f_ml_sub = self.ml_calc_qm.get_forces(sub)

        forces = f_ml_full.copy()
        forces[self.qm_indices] += f_qm - f_ml_sub

        self.results["energy"] = e_ml_full + e_qm - e_ml_sub
        self.results["forces"] = forces
        self.results["e_ml_full"] = e_ml_full
        self.results["e_qm"] = e_qm
        self.results["e_ml_sub"] = e_ml_sub
        self.results["correction"] = e_qm - e_ml_sub

        self.ncalls += 1
        if self.verbose:
            print(f"  [QM/ML] call {self.ncalls:4d}   "
                  f"E = {self.results['energy'] / Hartree:.8f} Eh   "
                  f"|F|max = {np.abs(forces).max():.4f} eV/A",
                  flush=True)


# ---------------------------------------------------------------------------
# Calculator construction
# ---------------------------------------------------------------------------
def make_orca(args):
    from ase.calculators.orca import ORCA, OrcaProfile

    # AutoStart on: each SCF starts from the previous step's orbitals
    blocks = [f"%pal nprocs {args.nprocs} end",
              f"%maxcore {args.maxcore}"]

    return ORCA(
        profile=OrcaProfile(command=args.orca),
        directory=args.orca_dir,
        charge=args.qm_charge,
        mult=args.qm_mult,
        orcasimpleinput=f"{args.qm_method} {args.qm_basis} EnGrad TightSCF",
        orcablocks="\n".join(blocks),
    )


def resume_from_trajectory(atoms, traj_path, restart_path):
    """Copy the last trajectory frame (positions and momenta) into `atoms`.

    Returns the frame count, or 0 if the trajectory is missing, empty,
    unreadable or of the wrong size.
    """
    traj = Path(traj_path)
    if not traj.is_file() or traj.stat().st_size == 0:
        return 0
    try:
        from ase.io import read as _read
        frames = _read(str(traj), index=":")
    except Exception as exc:                       # corrupt/partial file
        print(f"note          : could not read {traj} ({exc}); "
              f"starting from the input geometry")
        return 0
    if not frames:
        return 0
    last = frames[-1]
    if len(last) != len(atoms):
        print(f"note          : {traj} holds {len(last)} atoms but the "
              f"structure has {len(atoms)}; ignoring it")
        return 0
    atoms.positions = last.positions
    try:
        momenta = last.get_momenta()
        if momenta is not None and np.abs(momenta).max() > 0:
            atoms.set_momenta(momenta)
    except Exception:
        pass
    return len(frames)


def clean_orca_orbitals(directory):
    """Remove stale .gbw and .ges SCF-guess files; returns the names removed."""
    removed = []
    d = Path(directory)
    if d.is_dir():
        for f in sorted(list(d.glob("*.gbw")) + list(d.glob("*.ges"))):
            f.unlink()
            removed.append(f.name)
    return removed


def make_mace(args):
    if args.mace_model_file:
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=args.mace_model_file,
                              device=args.device, default_dtype="float64")
    from mace.calculators import mace_off
    return mace_off(model=args.mace_size, device=args.device,
                    default_dtype="float64")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True, help="cluster geometry (xyz, pdb, ...)")
    p.add_argument("--solute", default=None,
                   help="solute atom indices, e.g. '0-11' or '0,1,2'. "
                        "Default: the largest molecule in the cluster.")
    p.add_argument("--qm-radius", type=float, default=0.0,
                   help="include whole solvent molecules within this "
                        "distance (A) of the solute in the QM region")
    p.add_argument("--qm-exclude", default=None,
                   help="comma-separated chemical formulas that never enter "
                        "the QM region however close they come, e.g. "
                        "'C10H22' to leave decane at the ML level. Whole "
                        "molecules only. A molecule containing a solute atom "
                        "is unaffected.")
    p.add_argument("--freeze-beyond", type=float, default=None,
                   help="freeze atoms further than this (A) from the solute; "
                        "stabilises cluster optimizations")
    # QM
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"),
                   help="full path to the ORCA executable. ORCA needs "
                        "the FULL path for its parallel startup. "
                        "Defaults to $ORCA_BIN.")
    p.add_argument("--orca-dir", default="orca_tmp")
    p.add_argument("--qm-method", default="wB97X-D3")
    p.add_argument("--qm-basis", default="def2-TZVP")
    p.add_argument("--qm-charge", type=int, default=0)
    p.add_argument("--qm-mult", type=int, default=1)
    p.add_argument("--nprocs", type=int, default=8)
    p.add_argument("--maxcore", type=int, default=3000, help="MB per core")
    # ML
    p.add_argument("--mace-size", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--mace-model-file", default=None, help="path to your own MACE model")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    # Optimization
    p.add_argument("--fmax", type=float, default=0.02, help="eV/A")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--optimizer", default="BFGS", choices=["BFGS", "LBFGS", "FIRE"])
    p.add_argument("--traj", default="qmml_opt.traj")
    p.add_argument("--restart", default="qmml_opt.pckl",
                   help="optimizer restart file; delete it to start fresh")
    # Modes
    p.add_argument("--inspect", action="store_true",
                   help="report molecules and the QM region, then exit")
    p.add_argument("--check-forces", action="store_true",
                   help="compare analytic and numerical forces, then exit")
    args = p.parse_args(argv)
    if not args.orca:
        p.error("no ORCA executable given. Pass --orca /full/path/to/orca, "
                "or set ORCA_BIN in your environment. ORCA needs the FULL "
                "path for its parallel startup.")

    atoms = read(args.structure)
    atoms.pbc = False
    molecules = find_molecules(atoms)

    # --- solute -------------------------------------------------------
    if args.solute:
        solute = []
        for part in args.solute.split(","):
            if "-" in part:
                a, b = part.split("-")
                solute.extend(range(int(a), int(b) + 1))
            else:
                solute.append(int(part))
    else:
        try:
            solute = default_solute(atoms, molecules)
        except ValueError as exc:
            p.error(str(exc))

    try:
        exclude = parse_exclude(atoms, molecules, args.qm_exclude)
    except ValueError as exc:
        p.error(str(exc))
    qm = select_qm_region(atoms, solute, args.qm_radius, molecules, exclude)

    # --- report -------------------------------------------------------
    print(f"structure     : {args.structure}  ({len(atoms)} atoms)")
    print(f"molecules     : {len(molecules)}  "
          f"(sizes: {sorted({len(m) for m in molecules})})")
    print(f"solute        : {len(solute)} atoms -> "
          f"{atoms[solute].get_chemical_formula()}")
    print(f"QM region     : {len(qm)} atoms -> "
          f"{atoms[qm].get_chemical_formula()}  (radius {args.qm_radius} A)")
    n_solv = sum(1 for m in molecules if set(m) <= set(qm)) - 1
    print(f"              : solute + {max(n_solv, 0)} whole solvent molecules")
    qm_whole, _ = composition(atoms, molecules, qm)
    env_whole, _ = composition(
        atoms, molecules, [i for i in range(len(atoms)) if i not in set(qm)])
    print(f"QM molecules  : {format_composition(qm_whole)}")
    print(f"environment   : {format_composition(env_whole)}")
    if exclude:
        print(f"held out of QM: {', '.join(sorted(exclude))}")
    print(f"ML region     : {len(atoms)} atoms (whole cluster)")

    if args.inspect:
        write("qm_region.xyz", atoms[qm])
        write("full_system.xyz", atoms)
        print("\nwrote qm_region.xyz and full_system.xyz - view them with:")
        print("  ase gui qm_region.xyz      (or: vmd qm_region.xyz)")
        print("\nCheck that the QM region contains only WHOLE molecules and "
              "that its charge/multiplicity match --qm-charge/--qm-mult.")
        return 0

    # --- constraints --------------------------------------------------
    if args.freeze_beyond is not None:
        seed_pos = atoms.positions[solute]
        d = np.linalg.norm(atoms.positions[:, None, :] - seed_pos[None, :, :],
                           axis=2).min(axis=1)
        frozen = [i for i in range(len(atoms))
                  if d[i] > args.freeze_beyond and i not in qm]
        atoms.set_constraint(FixAtoms(indices=frozen))
        print(f"frozen        : {len(frozen)} outer atoms "
              f"(> {args.freeze_beyond} A from solute)")

    # --- calculators --------------------------------------------------
    stale = clean_orca_orbitals(args.orca_dir)
    if stale:
        print(f"cleared       : stale SCF guess {stale} in {args.orca_dir}")

    orca = make_orca(args)
    calc = QMMLCluster(qm, orca, make_mace(args), make_mace(args))
    atoms.calc = calc

    # --- force check --------------------------------------------------
    if args.check_forces:
        print("\nnumerical force check (each step runs ORCA - be patient)")
        f = atoms.get_forces()
        test = [solute[0], qm[-1]]
        d, worst = 1e-3, 0.0
        for i in test:
            for c in range(3):
                p = atoms.positions.copy()
                atoms.positions[i, c] = p[i, c] + d
                calc.reset(); ep = atoms.get_potential_energy()
                atoms.positions[i, c] = p[i, c] - d
                calc.reset(); em = atoms.get_potential_energy()
                atoms.positions = p; calc.reset()
                num = -(ep - em) / (2 * d)
                worst = max(worst, abs(f[i, c] - num))
                print(f"  atom {i:3d} dir {c}: analytic {f[i, c]:12.6f}  "
                      f"numerical {num:12.6f}")
        print(f"\nmax deviation: {worst:.2e} eV/A")
        print("Should be << fmax. If not, check TightSCF and the ORCA setup.")
        return 0

    # --- optimize -----------------------------------------------------
    nframes = resume_from_trajectory(atoms, args.traj, args.restart)
    if nframes:
        print(f"resuming      : {args.traj} has {nframes} frames; continuing "
              f"from the last one")

    Opt = {"BFGS": BFGS, "LBFGS": LBFGS, "FIRE": FIRE}[args.optimizer]
    # append when resuming
    from ase.io.trajectory import Trajectory
    traj = Trajectory(args.traj, "a" if nframes else "w", atoms)
    try:
        opt = Opt(atoms, trajectory=traj, restart=args.restart,
                  logfile="-")
    except Exception as exc:
        # a restart file from another optimizer is discarded
        print(f"note          : could not read restart file "
              f"{args.restart} ({exc}); starting fresh")
        Path(args.restart).unlink(missing_ok=True)
        opt = Opt(atoms, trajectory=traj, restart=args.restart,
                  logfile="-")

    def log():
        r = calc.results
        print(f"    E_ML(full) = {r['e_ml_full'] / Hartree:14.8f} Eh   "
              f"QM correction = {r['correction'] / Hartree:12.8f} Eh",
              flush=True)

    opt.attach(log, interval=1)
    converged = opt.run(fmax=args.fmax, steps=args.steps)

    write("qmml_optimized.xyz", atoms)
    e = atoms.get_potential_energy()
    print(f"\nfinal energy  : {e / Hartree:.8f} Eh   ({e:.6f} eV)")
    print(f"ORCA runs     : {calc.ncalls}")
    print("wrote qmml_optimized.xyz and", args.traj)
    if not converged:
        fmax_now = np.sqrt((atoms.get_forces() ** 2).sum(axis=1).max())
        print(f"\nNOT CONVERGED: fmax = {fmax_now:.4f} eV/A > {args.fmax} "
              f"after {args.steps} steps.\nRerun the same command to "
              f"continue from the last trajectory frame.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
