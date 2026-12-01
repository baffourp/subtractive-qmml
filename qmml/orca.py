"""ORCA interface with external point charges.

ORCAPointCharges runs ORCA with a %pointcharges block and reads .engrad and
.pcgrad; PointChargeQMML is a simple subtractive QM/ML calculator on top.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Bohr, Hartree


# ---------------------------------------------------------------------------
# Keyword assembly
# ---------------------------------------------------------------------------
SCF_CONVERGENCE_KEYWORDS = (
    "sloppyscf", "loosescf", "normalscf", "strongscf", "tightscf",
    "verytightscf", "extremescf",
)


# convergence keywords at or beyond VeryTightSCF (TolE 1e-9 Eh)
SCF_ALREADY_TIGHT = ("verytightscf", "extremescf")


def scf_is_tight(keywords):
    """True if the "!" line is at VeryTightSCF or tighter (SCFConv >= 9)."""
    for t in str(keywords).lower().split():
        if t in SCF_ALREADY_TIGHT:
            return True
        if t.startswith("scfconv"):
            digits = t[len("scfconv"):].strip()
            if digits.isdigit() and int(digits) >= 9:
                return True
    return False


def build_keywords(method, basis, scf="TightSCF", extra=(), verbose=True):
    """Assemble the ORCA "!" line with exactly one SCF convergence keyword.

    A keyword already in `method`, `basis` or `extra` takes precedence over
    `scf`; two conflicting keywords raise.
    """
    parts = [p for p in (method, basis) if p]
    parts += [e for e in extra if e]
    tokens = " ".join(parts).lower().split()
    present = [t for t in tokens
               if t in SCF_CONVERGENCE_KEYWORDS or t.startswith("scfconv")]
    if len(set(present)) > 1:
        raise ValueError(
            f"conflicting SCF convergence keywords in the method string: "
            f"{sorted(set(present))}. ORCA takes the last one, which is "
            f"almost never what you meant - pass exactly one.")
    if present:
        if scf and scf.lower() != present[0]:
            if verbose:
                print(f"note          : SCF convergence '{present[0]}' "
                      f"already given, not adding '{scf}'")
    elif scf:
        parts.append(scf)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# ORCA with point charges
# ---------------------------------------------------------------------------
class ORCAPointCharges(Calculator):
    """Run ORCA with optional external point charges.

    Parameters
    ----------
    command : str
        Path to the ORCA executable; the full path is required by ORCA's
        parallel startup.
    orcasimpleinput : str
        The "!" line, e.g. "wB97X-D3 def2-TZVP TightSCF".  EnGrad is added
        automatically.
    orcablocks : str
        Extra input blocks, e.g. "%pal nprocs 8 end".
    charge, mult : int
        Charge and spin multiplicity of the QM region.
    directory : str
        Scratch directory for the ORCA files.
    label : str
        Base name for the ORCA files.

    After a calculation, `results["pc_forces"]` holds the forces on the
    point charges (eV/A), in the order they were given.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, command, orcasimpleinput, orcablocks="",
                 charge=0, mult=1, directory="orca_pc", label="orca",
                 autostart=False, **kwargs):
        Calculator.__init__(self, **kwargs)
        self.command = command
        self.orcasimpleinput = orcasimpleinput
        self.orcablocks = orcablocks
        self.charge = charge
        self.mult = mult
        self.dir = Path(directory)
        self.label = label
        # off by default, so E_pc - E_vac does not depend on run order
        self.autostart = autostart
        self.pc_positions = None     # (M, 3) in Angstrom
        self.pc_charges = None       # (M,) in e

    # -- point charges ------------------------------------------------
    def set_point_charges(self, positions, charges):
        positions = np.asarray(positions, dtype=float)
        charges = np.asarray(charges, dtype=float)
        if len(positions) != len(charges):
            raise ValueError("positions and charges have different lengths")
        self.pc_positions = positions
        self.pc_charges = charges
        # new charges invalidate ASE's cached results
        self.reset()

    def _write_pc_file(self, path):
        with open(path, "w") as f:
            f.write(f"{len(self.pc_charges)}\n")
            for q, (x, y, z) in zip(self.pc_charges, self.pc_positions):
                f.write(f"{q:14.8f} {x:16.10f} {y:16.10f} {z:16.10f}\n")

    # -- output sanity ------------------------------------------------
    @staticmethod
    def _check_termination(path):
        """Raise on a non-converged SCF or an abnormal ORCA exit."""
        try:
            text = Path(path).read_text(errors="ignore")
        except FileNotFoundError:
            raise RuntimeError(f"{path} was not written - ORCA did not run")
        if "SCF NOT CONVERGED" in text.upper():
            raise RuntimeError(
                f"SCF did not converge (see {path}). The gradient from an "
                f"unconverged SCF is not the gradient of the energy.")
        if "ORCA TERMINATED NORMALLY" not in text:
            tail = "\n".join(text.strip().splitlines()[-15:])
            raise RuntimeError(
                f"ORCA did not terminate normally (see {path}). Last lines:\n"
                f"{tail}")

    # -- input --------------------------------------------------------
    def _write_input(self, atoms, label=None):
        label = label or self.label
        self.dir.mkdir(parents=True, exist_ok=True)
        keywords = self.orcasimpleinput
        if "engrad" not in keywords.lower():
            keywords += " EnGrad"
        if not self.autostart and "autostart" not in keywords.lower():
            keywords += " NoAutoStart"

        lines = [f"! {keywords}"]
        if self.orcablocks:
            lines.append(self.orcablocks)
        if self.pc_charges is not None and len(self.pc_charges):
            pcfile = f"{label}.pc"
            self._write_pc_file(self.dir / pcfile)
            lines.append(f'%pointcharges "{pcfile}"')
        lines.append(f"* xyz {self.charge} {self.mult}")
        for sym, (x, y, z) in zip(atoms.get_chemical_symbols(),
                                  atoms.positions):
            lines.append(f"{sym:2s} {x:16.10f} {y:16.10f} {z:16.10f}")
        lines.append("*")
        lines.append("")

        (self.dir / f"{label}.inp").write_text("\n".join(lines))

    # -- output parsing ----------------------------------------------
    @staticmethod
    def _read_engrad(path, natoms):
        """Return (energy in eV, forces in eV/A) from an ORCA .engrad file."""
        values = []
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values.extend(float(v) for v in line.split())
        n = int(values[0])
        if n != natoms:
            raise ValueError(f"{path}: expected {natoms} atoms, found {n}")
        energy = values[1] * Hartree
        grad = np.array(values[2:2 + 3 * n]).reshape(n, 3)
        forces = -grad * Hartree / Bohr          # F = -dE/dR
        return energy, forces

    @staticmethod
    def _read_pcgrad(path, ncharges):
        """Return forces on the point charges (eV/A) from a .pcgrad file."""
        values = []
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values.extend(float(v) for v in line.split())
        m = int(values[0])
        if m != ncharges:
            raise ValueError(f"{path}: expected {ncharges} charges, found {m}")
        grad = np.array(values[1:1 + 3 * m]).reshape(m, 3)
        return -grad * Hartree / Bohr

    # -- run ----------------------------------------------------------
    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)

        # separate labels for the embedded and vacuum runs
        embedded = self.pc_charges is not None and len(self.pc_charges) > 0
        label = f"{self.label}_pc" if embedded else f"{self.label}_vac"
        self._active_label = label

        self.dir.mkdir(parents=True, exist_ok=True)
        # remove previous outputs so a failed run cannot be read
        stale = [".engrad", ".pcgrad", ".out", ".densities",
                 ".densitiesinfo", ".vpot.out"]
        if not self.autostart:
            stale += [".gbw", ".ges"]
        for suffix in stale:
            (self.dir / f"{label}{suffix}").unlink(missing_ok=True)

        self._write_input(atoms, label=label)
        with open(self.dir / f"{label}.out", "w") as out:
            subprocess.run([self.command, f"{label}.inp"],
                           cwd=self.dir, stdout=out,
                           stderr=subprocess.STDOUT, check=True)

        self._check_termination(self.dir / f"{label}.out")

        energy, forces = self._read_engrad(
            self.dir / f"{label}.engrad", len(atoms))
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        self.results["forces"] = forces

        if embedded:
            self._pc_atoms = atoms.copy()
            pcgrad = self.dir / f"{label}.pcgrad"
            if pcgrad.exists():
                self.results["pc_forces"] = self._read_pcgrad(
                    pcgrad, len(self.pc_charges))
            else:
                raise FileNotFoundError(
                    f"{pcgrad} not written - check that this ORCA version "
                    "writes point-charge gradients with EnGrad.")


    # -- electrostatic potential --------------------------------------
    # non-variational methods: dE/dQ would need the relaxed density
    NON_VARIATIONAL = ("MP2", "2PLYP", "B2GP", "DSD-", "PWPB95", "PBE0-2",
                       "PBE-QIDH", "WB97X-2", "WB97M(2)", "CCSD", "CISD",
                       "QCISD", "DLPNO", "MP3", "SCS-", "SOS-")

    def _vpot_binary(self):
        exe = Path(self.command).with_name("orca_vpot")
        if exe.exists():
            return str(exe)
        found = shutil.which("orca_vpot")
        if found:
            return found
        raise FileNotFoundError(
            f"orca_vpot not found next to {self.command} or on PATH; it "
            f"ships with ORCA and is needed for --charge-response")

    def _run_vpot(self, label, points_bohr):
        """orca_vpot at `points_bohr`; returns the raw values, in its units."""
        xyz = self.dir / f"{label}.vpot.xyz"
        out = self.dir / f"{label}.vpot.out"
        log = self.dir / f"{label}.vpot.log"
        out.unlink(missing_ok=True)
        with open(xyz, "w") as f:
            f.write(f"{len(points_bohr)}\n")
            for x, y, z in points_bohr:
                f.write(f"{x:20.12f} {y:20.12f} {z:20.12f}\n")
        with open(log, "w") as fh:
            run = subprocess.run(
                [self._vpot_binary(), f"{label}.gbw", f"{label}.scfp",
                 xyz.name, out.name],
                cwd=self.dir, stdout=fh, stderr=subprocess.STDOUT)
        if run.returncode != 0 or not out.exists():
            raise RuntimeError(
                f"orca_vpot failed (see {log}). It reads the density "
                f"{label}.scfp from {label}.densities; if that file is "
                f"missing, add KeepDens to the ORCA keywords.")
        values = []
        for line in out.read_text().splitlines()[1:]:
            values.extend(float(v) for v in line.split())
        n = len(points_bohr)
        if len(values) == 4 * n:
            return np.array(values).reshape(n, 4)[:, 3]
        if len(values) == n:
            return np.array(values)
        raise RuntimeError(f"{out}: {len(values)} numbers for {n} points")

    def potential_at(self, points, n_probe=3, h=0.02):
        """Electrostatic potential (eV/e) of the QM region's nuclei and
        converged density at `points` (Angstrom), from the last embedded run;
        equal to dE_pc/dQ for a point charge Q (Hellmann-Feynman).

        Each call checks orca_vpot's conventions: two far points (2000 and
        3000 bohr) show whether the nuclei are included, and the field at the
        `n_probe` charges with the largest forces must reproduce .pcgrad.
        """
        atoms = getattr(self, "_pc_atoms", None)
        label = getattr(self, "_active_label", "")
        if atoms is None or not label.endswith("_pc"):
            raise RuntimeError("potential_at needs a completed embedded run")
        kw = self.orcasimpleinput.upper()
        bad = [m for m in self.NON_VARIATIONAL if m in kw]
        if bad:
            raise RuntimeError(
                f"{bad[0]} is not variational in the SCF density, so the "
                f"potential of .scfp is not dE/dQ. The charge-response term "
                f"supports HF and (meta-)GGA/hybrid DFT only.")

        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        # field probes on the run's own point charges
        f_pc = self.results.get("pc_forces")
        probes = np.zeros(0, dtype=int)
        if f_pc is not None and n_probe > 0:
            order = np.argsort(-np.linalg.norm(f_pc, axis=1))
            probes = order[:n_probe]
        steps = np.vstack([np.eye(3), -np.eye(3)]) * h * Bohr   # Angstrom
        probe_pts = (self.pc_positions[probes][:, None, :]
                     + steps[None]).reshape(-1, 3)
        centre = atoms.positions.mean(axis=0)
        far = centre + np.array([[2000.0, 0.0, 0.0],
                                 [0.0, 0.0, -3000.0]]) * Bohr
        near = np.vstack([pts, probe_pts])
        v = self._run_vpot(label, np.vstack([near, far]) / Bohr)
        if not np.all(np.isfinite(v)):
            raise RuntimeError("orca_vpot returned a non-finite potential")

        r_far = np.linalg.norm(far - centre, axis=1) / Bohr
        vr = v[-2:] * r_far
        z_tot = float(atoms.numbers.sum())
        v = v[:-2]
        if np.allclose(vr, self.charge, atol=0.05):
            self.vpot_nuclei = "included"
        elif np.allclose(vr, self.charge - z_tot, atol=0.05):
            self.vpot_nuclei = "added"
            d = np.linalg.norm(near[:, None, :] - atoms.positions[None],
                               axis=2) / Bohr
            v = v + (atoms.numbers[None, :] / d).sum(axis=1)
        else:
            raise RuntimeError(
                f"cannot identify orca_vpot's convention: V*r at two far "
                f"points is {vr}, expected {self.charge} (nuclei included) "
                f"or {self.charge - z_tot:.0f} (electrons only). An ECP "
                f"changes the electron count; check the density file.")
        if np.abs(v).max() > 1e3:
            raise RuntimeError(
                "orca_vpot returned a potential above 1e3 au at a point "
                "charge, so it includes the point charges themselves")

        v_pts, v_probe = v[:len(pts)], v[len(pts):]
        if len(probes):
            vp = v_probe.reshape(len(probes), 6)
            field = -(vp[:, :3] - vp[:, 3:]) / (2 * h)       # au, E = -grad V
            f_pred = (self.pc_charges[probes][:, None] * field
                      * Hartree / Bohr)                     # eV/A
            f_orca = f_pc[probes]
            err = np.abs(f_pred - f_orca).max()
            scale = np.abs(f_orca).max()
            self.vpot_field_check = err / scale if scale else 0.0
            if err > 1e-2 * scale + 1e-4:
                raise RuntimeError(
                    f"orca_vpot's field disagrees with ORCA's point-charge "
                    f"gradient: max |Q E - F_pc| = {err:.3e} eV/A against "
                    f"|F_pc| = {scale:.3e}. Its units, sign or nuclear term "
                    f"are not the ones assumed, and the response forces "
                    f"would be wrong.")
        return v_pts * Hartree


# ---------------------------------------------------------------------------
# Subtractive QM/ML with point charges
# ---------------------------------------------------------------------------
class PointChargeQMML(Calculator):
    """Subtractive QM/ML with point-charge embedding of the QM region.

    Parameters
    ----------
    qm_indices : list of int
        QM atoms, indexed in the full system.
    qm_calc : ORCAPointCharges
        QM calculator that accepts point charges.
    ml_calc, ml_calc_qm : Calculator
        ML calculators for the full system and for the capped QM region
        (use two separate instances).
    charges : array or callable
        Point charges (e) for all atoms of the full system.  A callable is
        called as charges(atoms) each step, allowing geometry-dependent
        charges.  Charges on QM atoms are never used.
    links : sequence of (qm_atom, boundary_atom)
        Covalent bonds cut by the boundary.
    g : float
        Link-atom scale factor (0.723 for C-C capped by C-H).
    zero_charge_indices : sequence of int
        Environment atoms whose charge is set to zero.
    pc_cutoff : float or None
        Only include environment charges within this distance (A) of any
        QM atom.  None includes all of them.
    pc_mode : "polarization" or "full"
        "polarization" runs the QM region twice per geometry and scales the
        difference by pc_scale; "full" uses the embedded QM energy
        directly, one run per step.  At pc_scale 1 the two are the same
        energy, and "polarization" also runs once.
    pc_scale : float
        Scale of the embedding contribution in "polarization" mode:
        1.0 full, 0.0 mechanical embedding.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, qm_indices, qm_calc, ml_calc, ml_calc_qm=None,
                 charges=None, links=(), g=0.723, zero_charge_indices=(),
                 pc_cutoff=None, pc_mode="polarization", pc_scale=1.0,
                 **kwargs):
        Calculator.__init__(self, **kwargs)
        self.qm_indices = list(qm_indices)
        self.qm_calc = qm_calc
        self.ml_calc = ml_calc
        self.ml_calc_qm = ml_calc_qm if ml_calc_qm is not None else ml_calc
        self.charges = charges
        self.links = list(links)
        self.g = g
        self.zero_charge_indices = set(zero_charge_indices)
        self.pc_cutoff = pc_cutoff
        if pc_mode not in ("polarization", "full"):
            raise ValueError("pc_mode must be 'polarization' or 'full'")
        self.pc_mode = pc_mode
        self.pc_scale = pc_scale

    # -- helpers ------------------------------------------------------
    def _build_qm(self, atoms):
        sub = atoms[self.qm_indices]
        sub.pbc = False
        for q, m in self.links:
            rq, rm = atoms.positions[q], atoms.positions[m]
            sub += Atoms("H", positions=[rq + self.g * (rm - rq)])
        return sub

    def _environment(self, atoms):
        """Indices, positions and charges of the embedding point charges."""
        if self.charges is None:
            return np.array([], dtype=int), np.zeros((0, 3)), np.zeros(0)

        q_all = (self.charges(atoms) if callable(self.charges)
                 else np.asarray(self.charges, dtype=float))
        qm = set(self.qm_indices)
        env = [i for i in range(len(atoms))
               if i not in qm and i not in self.zero_charge_indices
               and abs(q_all[i]) > 0.0]

        if self.pc_cutoff is not None and env:
            qm_pos = atoms.positions[self.qm_indices]
            keep = []
            for i in env:
                d = np.linalg.norm(qm_pos - atoms.positions[i], axis=1).min()
                if d <= self.pc_cutoff:
                    keep.append(i)
            env = keep

        env = np.array(env, dtype=int)
        if len(env) == 0:
            return env, np.zeros((0, 3)), np.zeros(0)
        return env, atoms.positions[env], q_all[env]

    def _distribute(self, forces, df, n):
        """Add QM-correction forces, redistributing link-atom forces."""
        forces[self.qm_indices] += df[:n]
        for k, (q, m) in enumerate(self.links):
            f_link = df[n + k]
            forces[q] += (1.0 - self.g) * f_link
            forces[m] += self.g * f_link

    # -- main ---------------------------------------------------------
    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)

        sub = self._build_qm(atoms)
        n = len(self.qm_indices)

        # ML on the full system and on the capped core
        e_ml_full = self.ml_calc.get_potential_energy(atoms)
        f_ml_full = self.ml_calc.get_forces(atoms)
        e_ml_sub = self.ml_calc_qm.get_potential_energy(sub)
        f_ml_sub = self.ml_calc_qm.get_forces(sub)

        # QM with embedding charges
        env_idx, env_pos, env_q = self._environment(atoms)
        self.qm_calc.set_point_charges(env_pos, env_q)
        e_qm_emb = self.qm_calc.get_potential_energy(sub)
        f_qm_emb = self.qm_calc.get_forces(sub)
        f_pc = self.qm_calc.results.get("pc_forces",
                                        np.zeros((len(env_idx), 3)))

        forces = f_ml_full.copy()

        # at pc_scale 1 the isolated reference cancels
        if self.pc_mode == "full" or self.pc_scale == 1.0:
            energy = e_ml_full + e_qm_emb - e_ml_sub
            self._distribute(forces, f_qm_emb - f_ml_sub, n)
            if len(env_idx):
                forces[env_idx] += f_pc
        else:
            # second QM run without charges -> isolated reference
            self.qm_calc.set_point_charges(np.zeros((0, 3)), np.zeros(0))
            e_qm_iso = self.qm_calc.get_potential_energy(sub)
            f_qm_iso = self.qm_calc.get_forces(sub)

            e_pol = self.pc_scale * (e_qm_emb - e_qm_iso)
            f_pol = self.pc_scale * (f_qm_emb - f_qm_iso)

            energy = e_ml_full + e_qm_iso + e_pol - e_ml_sub
            self._distribute(forces, (f_qm_iso + f_pol) - f_ml_sub, n)
            if len(env_idx):
                forces[env_idx] += self.pc_scale * f_pc

        self.results["energy"] = energy
        self.results["forces"] = forces
        self.results["qm_energy_embedded"] = e_qm_emb
        self.results["n_point_charges"] = len(env_idx)
