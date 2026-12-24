"""
Equilibrate a structure with the ML potential alone: relax, ramp from
10 K to the target temperature (Langevin), equilibrate, report H-bonds,
size and detached fragments, and write positions and velocities.

Usage: python prepare_md.py --structure data/ethanol_water.xyz
"""

import argparse
import sys

import numpy as np
from ase import units
from ase.io import read, write
from ase.optimize import LBFGS
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import (MaxwellBoltzmannDistribution,
                                         Stationary, ZeroRotation)

from qmml.embedding import fragment_charge, set_ml_state


def build_ml(args):
    if args.mace_model_file:
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=args.mace_model_file,
                              device=args.device, default_dtype="float64")
    if args.ml_model == "polar":
        from mace.calculators import mace_polar
        return mace_polar(model=args.polar_model, device=args.device,
                          default_dtype="float64")
    from mace.calculators import mace_off
    return mace_off(model=args.mace_size, device=args.device,
                    default_dtype="float64")


def cluster_report(atoms, label):
    """H-bond count, size, and any molecule that has drifted away."""
    from qmml.cluster import find_molecules
    mols = find_molecules(atoms)
    pos = atoms.positions
    sym = np.array(atoms.get_chemical_symbols())
    o = np.where(sym == "O")[0]
    doo = (np.linalg.norm(pos[o][:, None, :] - pos[o][None, :, :], axis=2)
           + np.eye(len(o)) * 99)
    hb = int((doo < 3.4).sum() // 2)
    com = pos.mean(axis=0)
    rg = np.sqrt(((pos - com) ** 2).sum(axis=1).mean())
    # a fragment is "evaporated" if every atom is far from all others
    far = 0
    for m in mols:
        others = [i for i in range(len(atoms)) if i not in m]
        d = np.linalg.norm(pos[m][:, None, :] - pos[others][None, :, :],
                           axis=2).min()
        if d > 4.0:
            far += 1
    print(f"  {label:12s} molecules {len(mols):3d}   O-O contacts <3.4 A "
          f"{hb:3d}   Rg {rg:5.2f} A   detached fragments {far}")
    return len(mols), hb, rg, far


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True)
    p.add_argument("--output", default="md_start.xyz")
    p.add_argument("--temperature", type=float, default=300.0, help="K")
    p.add_argument("--timestep", type=float, default=0.5, help="fs")
    p.add_argument("--relax-fmax", type=float, default=0.05, help="eV/A")
    p.add_argument("--relax-steps", type=int, default=500)
    p.add_argument("--heat-steps", type=int, default=2000,
                   help="steps ramping 10 K -> target")
    p.add_argument("--equil-steps", type=int, default=10000)
    p.add_argument("--friction", type=float, default=0.02, help="1/fs")
    p.add_argument("--traj", default="prepare.traj")
    p.add_argument("--ml-model", default="polar", choices=["polar", "off"])
    p.add_argument("--polar-model", default="polar-1-m",
                   choices=["polar-1-s", "polar-1-m", "polar-1-l"])
    p.add_argument("--mace-size", default="medium",
                   choices=["small", "medium", "large"])
    p.add_argument("--mace-model-file", default=None)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--charge", type=int, default=None,
                   help="total charge. The default reads it from the "
                        "structure's formal charges.")
    p.add_argument("--spin", type=int, default=1,
                   help="spin multiplicity, 1 for closed shell")
    args = p.parse_args(argv)

    atoms = read(args.structure)
    atoms.pbc = False
    # total charge for the MLIP
    q = args.charge if args.charge is not None else fragment_charge(atoms)
    set_ml_state(atoms, q, args.spin)
    atoms.calc = build_ml(args)
    print(f"structure     : {args.structure} ({len(atoms)} atoms)")
    print(f"charge, spin  : {q:+d}, {args.spin}")
    print(f"ML potential  : {args.ml_model}")
    print("\nstate")
    cluster_report(atoms, "initial")

    # --- 1. relax ------------------------------------------------------
    print(f"\nrelaxing to fmax = {args.relax_fmax} eV/A")
    opt = LBFGS(atoms, trajectory=args.traj, logfile="-")
    opt.run(fmax=args.relax_fmax, steps=args.relax_steps)
    cluster_report(atoms, "relaxed")

    # --- 2. heat -------------------------------------------------------
    dt = args.timestep * units.fs
    MaxwellBoltzmannDistribution(atoms, temperature_K=10.0)
    Stationary(atoms)
    ZeroRotation(atoms)
    dyn = Langevin(atoms, dt, temperature_K=10.0,
                   friction=args.friction / units.fs)
    dyn.attach(__import__("ase.io.trajectory", fromlist=["Trajectory"])
               .Trajectory(args.traj, "a", atoms).write, interval=50)

    print(f"\nheating 10 K -> {args.temperature} K over "
          f"{args.heat_steps} steps")
    nramp = max(args.heat_steps // 20, 1)
    for k in range(20):
        t = 10.0 + (args.temperature - 10.0) * (k + 1) / 20
        dyn.set_temperature(temperature_K=t)
        dyn.run(nramp)
        if k % 5 == 4:
            ekin = atoms.get_kinetic_energy()
            print(f"  target {t:6.1f} K   actual "
                  f"{ekin / (1.5 * units.kB * len(atoms)):6.1f} K")

    # --- 3. equilibrate ------------------------------------------------
    print(f"\nequilibrating {args.equil_steps} steps at {args.temperature} K "
          f"({args.equil_steps * args.timestep / 1000:.1f} ps)")
    dyn.set_temperature(temperature_K=args.temperature)
    temps = []

    def sample():
        temps.append(atoms.get_kinetic_energy()
                     / (1.5 * units.kB * len(atoms)))
    dyn.attach(sample, interval=10)
    dyn.run(args.equil_steps)

    half = len(temps) // 2
    print(f"  mean T (2nd half) {np.mean(temps[half:]):6.1f} K  "
          f"(sd {np.std(temps[half:]):5.1f})")
    print("\nstate")
    nmol, hb, rg, far = cluster_report(atoms, "equilibrated")

    write(args.output, atoms)
    print(f"\nwrote {args.output} (positions and velocities)")
    if far:
        print(f"WARNING: {far} fragment(s) have drifted >4 A from the rest. "
              f"A free cluster\n         evaporates at 300 K given time; "
              f"shorten the equilibration, lower the\n         temperature, "
              f"or add more solvent.")
    print("\nStart QM/ML dynamics from it with:")
    print(f"  python scripts/qmml_ee.py --structure {args.output} --md "
          f"--thermostat nve --md-steps 200 --pc-scale 0   # drift test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
