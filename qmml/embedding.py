"""
Subtractive QM/ML with electrostatic embedding.

    E = E_ML(S) - E_ML(C) + E_QM^vac(C)
        + lambda * [ (E_QM^pc(C) - E_QM^vac(C)) - E_perm^class ]

  S    all atoms
  C    the QM core
  env  atoms outside C that carry an embedding charge

E_perm^class is the bare Coulomb interaction between the environment's
multipoles (from ML(S)) and the core's (from ML(C) by default).
lambda (--pc-scale) is 1 for electrostatic and 0 for mechanical
embedding. Embedding charges are MACE-POLAR-1's atomic monopoles and
dipoles. See README.md for the theory.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.constraints import FixAtoms
from ase.optimize import BFGS, LBFGS, FIRE
from ase.units import Bohr, Hartree
from ase.calculators.calculator import Calculator, all_changes

# Coulomb constant in ASE units: e^2 / (4 pi eps0) = 14.399645 eV A
KE = Hartree * Bohr

from qmml.cluster import (find_molecules, select_qm_region,  # noqa: E402
                          default_solute, parse_exclude, composition,
                          format_composition)


# ---------------------------------------------------------------------------
# Charge providers
# ---------------------------------------------------------------------------
class CalculatorCharges:
    """Charges and dipoles from the ML calculator's last evaluation."""

    def __init__(self, calc, label="ML calculator"):
        self.calc = calc
        self.label = label

    def charges(self, atoms):
        q = self.calc.results.get("charges")
        if q is None or len(q) != len(atoms):
            # missing or stale: evaluate this structure
            a = atoms.copy()
            a.calc = self.calc
            a.get_potential_energy()
            q = self.calc.results.get("charges")
        if q is None:
            raise RuntimeError(
                f"{self.label} produced no 'charges'. Electrostatic "
                f"embedding needs a model with explicit charges: use "
                f"--ml-model polar (MACE-POLAR), or supply --charge-file.")
        q = np.asarray(q, dtype=float)
        if len(q) != len(atoms):
            raise RuntimeError(
                f"charge array has {len(q)} entries for {len(atoms)} atoms - "
                f"the calculator's results are stale")
        return q

    def dipoles(self, atoms):
        """Atomic dipoles (e*A), or None if the model has none.

        MACE-POLAR stores density coefficients as [monopole, y, z, x].
        """
        p = self.calc.results.get("density_coefficients")
        if p is None:
            self.charges(atoms)                     # force an evaluation
            p = self.calc.results.get("density_coefficients")
        if p is None:
            return None
        p = np.asarray(p, dtype=float)
        if p.ndim != 2 or p.shape[1] < 4 or len(p) != len(atoms):
            return None
        return p[:, [3, 1, 2]]

    def response_forces(self, atoms, weights):
        """Charge-response forces, one array per weight pair (G, H).

        Returns -d/dR [sum_a G_a q_a + sum_a H_a . mu_a] in eV/A with G
        (eV/e) and H (eV/(e A)) fixed, i.e. dE/dq * dq/dR. One forward pass,
        one backward pass per weight pair. `atoms` must carry the charge and
        spin of the evaluation that produced the embedding charges.
        """
        import torch
        calc = self.calc
        models = getattr(calc, "models", None)
        if not models or not hasattr(calc, "_atoms_to_batch"):
            raise RuntimeError(f"{self.label} is not a MACE calculator, so "
                               f"its charges cannot be differentiated")
        n = len(atoms)
        q_ref = self.charges(atoms)
        result = [np.zeros((n, 3)) for _ in weights]
        for model in models:
            batch = calc._atoms_to_batch(atoms)
            dtype = next(model.parameters()).dtype
            keys = batch.keys() if callable(batch.keys) else batch.keys
            for key in keys:
                value = batch[key]
                if torch.is_tensor(value) and torch.is_floating_point(value):
                    batch[key] = value.to(dtype=dtype)
            data = batch.to_dict()
            pos = data["positions"]
            pos.requires_grad_(True)
            out = model(data, compute_force=False, compute_stress=False,
                        training=False)
            dc = out["density_coefficients"][:n]
            if len(models) == 1:
                q_new = dc[:, 0].detach().cpu().numpy()
                if np.abs(q_new - q_ref).max() > 1e-8:
                    raise RuntimeError(
                        "the charge model's forward pass does not reproduce "
                        "the embedding charges; the response would belong "
                        "to a different charge distribution")
            mu = dc[:, [3, 1, 2]] if dc.shape[1] >= 4 else None
            for k, (g, h) in enumerate(weights):
                obj = (torch.as_tensor(g, dtype=dc.dtype,
                                       device=dc.device) * dc[:, 0]).sum()
                if h is not None and mu is not None:
                    obj = obj + (torch.as_tensor(h, dtype=dc.dtype,
                                                 device=dc.device) * mu).sum()
                grad = torch.autograd.grad(
                    obj, pos, retain_graph=k < len(weights) - 1,
                    allow_unused=True)[0]
                if grad is not None:
                    result[k] -= (grad[:n].detach().cpu().numpy()
                                  / getattr(calc, "length_units_to_A", 1.0))
        return [r / len(models) for r in result]

    def electrostatic_energy(self, atoms):
        a = atoms.copy()
        a.calc = self.calc
        a.get_potential_energy()
        e = self.calc.results.get("electrostatic_energy")
        if e is None:
            raise RuntimeError(f"{self.label} has no separable "
                               f"'electrostatic_energy'")
        return float(e)


class FileCharges:
    """Fixed charges read from a text file, one value per atom (in e)."""

    def __init__(self, path):
        self.q = np.loadtxt(path, dtype=float)

    def charges(self, atoms):
        if len(self.q) != len(atoms):
            raise ValueError(f"charge file has {len(self.q)} values, "
                             f"system has {len(atoms)} atoms")
        return self.q.copy()

    def dipoles(self, atoms):
        return None                      # a charge file has monopoles only


LAST_CALC = None       # set by main(); exposes calc.info to scripts
LAST_ATOMS = None


def _ml_import_error(exc):
    """Raise a message that names the install, not just the missing module."""
    raise SystemExit(
        f"{exc}. The machine-learning stack is an optional extra: install "
        f"it with\n    pip install -e \".[ml]\"\n"
        f"(torch, mace-torch and graph_longrange pinned to v0.4.0).")


# ---------------------------------------------------------------------------
# Charge-model inspection
# ---------------------------------------------------------------------------

EANG_TO_DEBYE = 4.803204

def is_centrosymmetric(positions, numbers, tol=1e-3):
    """True when inversion through the centroid maps the fragment onto
    itself, element for element (its exact dipole is then zero)."""
    pos = np.asarray(positions, dtype=float)
    num = np.asarray(numbers)
    centre = pos.mean(axis=0)
    for r, z in zip(pos, num):
        d = np.linalg.norm(pos - (2 * centre - r), axis=1)
        d = np.where(num == z, d, np.inf)
        if d.min() > tol:
            return False
    return True


def fragment_dipole(positions, q, dipoles=None):
    """Dipole of one fragment about its centroid, in e*A (origin-independent
    only for a neutral fragment)."""
    pos = np.asarray(positions, dtype=float)
    d = ((np.asarray(q, dtype=float)[:, None]) * (pos - pos.mean(axis=0))).sum(axis=0)
    if dipoles is not None:
        d = d + np.asarray(dipoles, dtype=float).sum(axis=0)
    return d


def summarise_charges(atoms, molecules, q, dipoles=None, delta=0.1):
    """Summarize a charge model's prediction for a structure.

    Monopoles per element, net charge and dipole per fragment, symmetry-zero
    dipoles, and the magnitude of the charges `expand_multipoles` creates.
    """
    q = np.asarray(q, dtype=float)
    mu = None if dipoles is None else np.asarray(dipoles, dtype=float)
    symbols = atoms.get_chemical_symbols()

    by_element = {}
    for sym in sorted(set(symbols)):
        sel = [i for i, s in enumerate(symbols) if s == sym]
        v = q[sel]
        by_element[sym] = {"n": len(sel), "mean": float(v.mean()),
                           "sd": float(v.std()), "min": float(v.min()),
                           "max": float(v.max())}
        if mu is not None:
            by_element[sym]["dipole_max"] = float(
                np.linalg.norm(mu[sel], axis=1).max())

    frags = []
    for group in molecules:
        pos = atoms.positions[group]
        d_mono = fragment_dipole(pos, q[group])
        d_full = fragment_dipole(pos, q[group],
                                 None if mu is None else mu[group])
        frags.append({
            "formula": atoms[group].get_chemical_formula(),
            "n": len(group),
            "net": float(q[group].sum()),
            "dipole_monopole": float(np.linalg.norm(d_mono)) * EANG_TO_DEBYE,
            "dipole_total": float(np.linalg.norm(d_full)) * EANG_TO_DEBYE,
            "centrosymmetric": is_centrosymmetric(pos,
                                                  atoms.numbers[group]),
        })

    expansion = {"delta": delta, "n_extra": 0, "max_abs_q": 0.0}
    if mu is not None:
        norms = np.linalg.norm(mu, axis=1)
        live = norms > 1e-10
        expansion["n_extra"] = int(2 * live.sum())
        if live.any():
            expansion["max_abs_q"] = float((norms[live] / delta).max())
    expansion["max_abs_monopole"] = float(np.abs(q).max())

    return {"n_atoms": len(atoms), "total_charge": float(q.sum()),
            "by_element": by_element, "fragments": frags,
            "expansion": expansion}


def environment_indices(atoms, qm_indices, q_all, molecules=None,
                        pc_cutoff=None, zero_charge_indices=()):
    """Atoms that carry an embedding charge for this QM region."""
    qm_set = set(int(i) for i in qm_indices)
    skip = set(zero_charge_indices)
    env = [i for i in range(len(atoms))
           if i not in qm_set and i not in skip and abs(q_all[i]) > 1e-12]
    if pc_cutoff is not None and env:
        qm_pos = atoms.positions[list(qm_indices)]
        if molecules is None:
            env = [i for i in env
                   if np.linalg.norm(qm_pos - atoms.positions[i],
                                     axis=1).min() <= pc_cutoff]
        else:
            # whole molecules only, so the shell keeps integer charge
            keep = set()
            env_set = set(env)
            for mol in molecules:
                members = [i for i in mol if i in env_set]
                if not members:
                    continue
                d = min(np.linalg.norm(qm_pos - atoms.positions[i],
                                       axis=1).min() for i in mol)
                if d <= pc_cutoff:
                    keep.update(members)
            env = sorted(keep)
    return np.array(env, dtype=int)


def build_ml_calculator(args):
    """Build one ML calculator instance for the whole cluster."""
    try:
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
    except ImportError as exc:
        _ml_import_error(exc)


# ---------------------------------------------------------------------------
# Multipole -> point-charge expansion
# ---------------------------------------------------------------------------
def expand_multipoles(positions, monopoles, dipoles, delta=0.1):
    """Represent atomic monopoles and dipoles as point charges.

    Each dipole mu becomes q = +-|mu|/delta at R +- (delta/2) mu_hat; the
    field error is O((delta/2r)^2). Returns (pos, q, owner), with owner the
    atom index of each expanded charge.
    """
    pos, q, owner = [], [], []
    for i, (r, qi) in enumerate(zip(positions, monopoles)):
        pos.append(r); q.append(qi); owner.append(i)
        if dipoles is None:
            continue
        mu = dipoles[i]
        norm = float(np.linalg.norm(mu))
        if norm < 1e-10:
            continue
        u = mu / norm
        qd = norm / delta
        pos.append(r + 0.5 * delta * u); q.append(+qd); owner.append(i)
        pos.append(r - 0.5 * delta * u); q.append(-qd); owner.append(i)
    return (np.array(pos, dtype=float).reshape(-1, 3),
            np.array(q, dtype=float), np.array(owner, dtype=int))

def multipole_expansion_vjp(monopoles, dipoles, delta, phi_x, g_x):
    """Chain derivatives on the expanded charges back to the multipoles.

    `phi_x[k]` = dE/dQ_k and `g_x[k]` = dE/dr_k, in expand_multipoles order.
    Returns (dE/dq_a, dE/dmu_a) per atom at fixed atom positions:

        dE/dmu = (phi+ - phi-) mu_hat / delta
                 + (delta / 2|mu|) (1 - mu_hat mu_hat) (g+ - g-)

    dE/dmu is zero for |mu| < 1e-10, where no pair is created.
    """
    n = len(monopoles)
    d_q = np.zeros(n)
    d_mu = np.zeros((n, 3))
    k = 0
    for a in range(n):
        d_q[a] = phi_x[k]
        k += 1
        if dipoles is None:
            continue
        mu = np.asarray(dipoles[a], dtype=float)
        norm = float(np.linalg.norm(mu))
        if norm < 1e-10:
            continue
        u = mu / norm
        proj = np.eye(3) - np.outer(u, u)
        d_mu[a] = ((phi_x[k] - phi_x[k + 1]) * u / delta
                   + 0.5 * delta / norm * proj @ (g_x[k] - g_x[k + 1]))
        k += 2
    if k != len(phi_x):
        raise ValueError(f"{len(phi_x)} expanded charges for {k} expected")
    return d_q, d_mu


def coulomb_potential(src_pos, src_q, at_pos):
    """Bare Coulomb potential of point charges at `at_pos`, in eV/e."""
    if len(src_pos) == 0:
        return np.zeros(len(at_pos))
    r = np.linalg.norm(at_pos[:, None, :] - src_pos[None, :, :], axis=2)
    return KE * (src_q[None, :] / r).sum(axis=1)


# ---------------------------------------------------------------------------
# Pairwise Coulomb between two atom groups
# ---------------------------------------------------------------------------
def coulomb_interaction(pos_a, q_a, pos_b, q_b, sigma=None):
    """Coulomb interaction A <-> B: (energy in eV, forces_a, forces_b in eV/A).

    With `sigma` the kernel is erf(r / 2 sigma) / r (diagnostic; forces are
    the leading term only).
    """
    if len(pos_a) == 0 or len(pos_b) == 0:
        return 0.0, np.zeros_like(pos_a), np.zeros_like(pos_b)

    d = pos_a[:, None, :] - pos_b[None, :, :]          # (na, nb, 3)
    r = np.linalg.norm(d, axis=2)                      # (na, nb)
    if np.any(r < 1e-8):
        raise ValueError("coincident atoms in the Coulomb interaction "
                         "(r ~ 0): the QM and environment groups overlap, "
                         "or the structure has duplicate atoms")
    qq = np.outer(q_a, q_b)                            # (na, nb)

    if sigma:
        # Gaussian charges of equal width, as in the model
        from scipy.special import erf
        damp = erf(r / (2.0 * sigma))
        energy = KE * np.sum(qq * damp / r)
        pref = KE * qq * damp / r**3          # leading term only
        f_a = np.einsum("ab,abc->ac", pref, d)
        f_b = -np.einsum("ab,abc->bc", pref, d)
        return energy, f_a, f_b

    energy = KE * np.sum(qq / r)
    # F_a = KE qq d / r^3
    pref = KE * qq / r**3
    f_a = np.einsum("ab,abc->ac", pref, d)
    f_b = -np.einsum("ab,abc->bc", pref, d)
    return energy, f_a, f_b


# ---------------------------------------------------------------------------
# The calculator
# ---------------------------------------------------------------------------
def fragment_charge(atoms, indices=None):
    """Total formal charge of a fragment, in e, from the structure's
    per-atom `initial_charges` (zero when absent)."""
    q = atoms.get_initial_charges()
    if indices is not None:
        q = q[list(indices)]
    total = float(q.sum())
    rounded = int(round(total))
    if abs(total - rounded) > 1e-3:
        raise ValueError(
            f"the formal charges of this fragment sum to {total:.3f}, "
            f"which is not an integer. They are read from the structure's "
            f"initial_charges; set one per ion.")
    return rounded


def set_ml_state(atoms, charge, spin=1):
    """Set atoms.info['charge'] and ['spin'] for MACE-POLAR (which
    otherwise defaults to 0 and 1)."""
    atoms.info["charge"] = int(charge)
    atoms.info["spin"] = int(spin)
    return atoms


class ElectrostaticQMML(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, qm_indices, qm_calc, ml_calc, ml_calc_qm,
                 charge_provider=None, charges=None, pc_scale=1.0,
                 pc_cutoff=None, zero_charge_indices=(),
                 charge_mode="static", lr_subtraction="pairwise",
                 molecules=None, use_dipoles=True, dipole_delta=0.1,
                 system_mult=1, skip_vacuum=True, charge_response=False,
                 core_multipoles=None, core_charge_provider=None,
                 verbose=True, **kwargs):
        Calculator.__init__(self, **kwargs)
        self.qm_indices = list(qm_indices)
        self.qm_set = set(self.qm_indices)
        self.qm_calc = qm_calc
        self.ml_calc = ml_calc
        self.ml_calc_qm = ml_calc_qm
        self.charge_provider = charge_provider
        self.q_fixed = None if charges is None else np.asarray(charges, float)
        # Core multipoles in E_perm^class: "core" from ML(C), "system" from
        # ML(S). Environment multipoles always come from ML(S).
        if core_charge_provider is None and isinstance(charge_provider,
                                                       CalculatorCharges):
            core_charge_provider = CalculatorCharges(ml_calc_qm, "ML(C)")
        if core_multipoles is None:
            core_multipoles = ("core" if core_charge_provider is not None
                               else "system")
        if core_multipoles not in ("core", "system"):
            raise ValueError(f"core_multipoles must be 'core' or 'system', "
                             f"not {core_multipoles!r}")
        if core_multipoles == "core" and core_charge_provider is None:
            raise ValueError("core_multipoles='core' needs the core's "
                             "multipoles from the ML(C) pass; file charges "
                             "have none. Use core_multipoles='system'.")
        self.core_multipoles = core_multipoles
        self.core_charge_provider = core_charge_provider
        self.qc_fixed = None
        self.muc_fixed = None
        self.pc_scale = pc_scale
        self.pc_cutoff = pc_cutoff
        self.zero_charge_indices = set(zero_charge_indices)
        self.charge_mode = charge_mode
        self.lr_subtraction = lr_subtraction
        self.molecules = molecules     # whole-molecule cutoff when given
        # multiplicity of the whole system, for E_ML(S)
        self.system_mult = system_mult
        # At pc_scale = 1 E_vac cancels and only the embedded SCF is needed;
        # diagnostics that need E_vac pass skip_vacuum=False.
        self.skip_vacuum = skip_vacuum
        self.use_dipoles = use_dipoles
        self.dipole_delta = dipole_delta
        self.verbose = verbose
        self.ncalls = 0
        self.env_fixed = None
        self.mu_fixed = None
        # diagnostics (not in self.results, which ASE validates)
        self.info = {}

        if len(set(self.qm_indices)) != len(self.qm_indices):
            raise ValueError("qm_indices contains duplicates; forces would "
                             "be silently dropped by fancy indexing")

        # dE/dq * dq/dR; zero for frozen charges
        self.charge_response = charge_response
        if charge_response:
            if charge_mode != "live":
                raise ValueError("charge_response needs charge_mode='live'; "
                                 "frozen charges have no response")
            if lr_subtraction != "pairwise":
                raise ValueError("charge_response needs lr_subtraction="
                                 "'pairwise'; the model term has no forces")
            if not hasattr(charge_provider, "response_forces"):
                raise ValueError("charge_response needs a charge provider "
                                 "that can differentiate its charges "
                                 "(MACE-POLAR through CalculatorCharges)")
            if not hasattr(qm_calc, "potential_at"):
                raise ValueError("charge_response needs the QM calculator's "
                                 "potential at the point charges")
            if (core_multipoles == "core"
                    and not hasattr(core_charge_provider, "response_forces")):
                raise ValueError("charge_response with core_multipoles="
                                 "'core' needs a core charge provider that "
                                 "can differentiate its charges")

    # -- charges ------------------------------------------------------
    def embedding_charges(self, atoms):
        """Embedding charges (frozen in static mode). Not get_charges(),
        which is ASE's accessor."""
        if self.charge_mode == "static":
            if self.q_fixed is None:
                self.q_fixed = self.charge_provider.charges(atoms)
            return self.q_fixed.copy()
        return self.charge_provider.charges(atoms)

    def embedding_dipoles(self, atoms):
        """Atomic dipoles, frozen together with the charges in static mode."""
        if not self.use_dipoles:
            return None
        if self.charge_mode == "static":
            if self.mu_fixed is None:
                self.mu_fixed = self.charge_provider.dipoles(atoms)
            return None if self.mu_fixed is None else self.mu_fixed.copy()
        return self.charge_provider.dipoles(atoms)

    def core_multipoles_for(self, sub, q_all, mu_all):
        """The core's monopoles and dipoles in E_perm^class: from the ML(C)
        pass on `sub` ('core') or the core's ML(S) entries ('system')."""
        if self.core_multipoles == "system":
            return (q_all[self.qm_indices],
                    None if mu_all is None else mu_all[self.qm_indices])
        if self.charge_mode == "static" and self.qc_fixed is not None:
            return (self.qc_fixed.copy(),
                    None if self.muc_fixed is None else self.muc_fixed.copy())
        q = self.core_charge_provider.charges(sub)
        mu = (self.core_charge_provider.dipoles(sub)
              if mu_all is not None else None)
        if self.charge_mode == "static":
            self.qc_fixed, self.muc_fixed = q.copy(), (
                None if mu is None else mu.copy())
        return q, mu

    def save_embedding_state(self, path):
        """Write the frozen environment list (and, in static mode, the
        frozen multipoles) to `path`, so a restart stays on the same
        surface. Returns False when nothing is frozen yet."""
        if self.env_fixed is None:
            return False
        if self.charge_mode == "static":
            if self.q_fixed is None:
                return False
            q = self.q_fixed
            mu = (self.mu_fixed if self.mu_fixed is not None
                  else np.zeros((0, 3)))
            qc = self.qc_fixed if self.qc_fixed is not None else np.zeros(0)
            muc = (self.muc_fixed if self.muc_fixed is not None
                   else np.zeros((0, 3)))
        else:
            # live charges are re-predicted; only membership is stored
            q, mu = np.zeros(0), np.zeros((0, 3))
            qc, muc = np.zeros(0), np.zeros((0, 3))
        np.savez(path, charges=q, env=self.env_fixed, dipoles=mu,
                 core_charges=qc, core_dipoles=muc, qm=self.qm_indices)
        return True

    def load_embedding_state(self, path, natoms):
        """Restore a saved embedding state; True if it matched `natoms`."""
        path = Path(path)
        if not path.is_file():
            return False
        data = np.load(path)
        if "qm" in data.files and not np.array_equal(data["qm"],
                                                     self.qm_indices):
            print(f"note          : {path} was saved with another QM region; "
                  f"ignoring it")
            return False
        q, env = data["charges"], data["env"]
        if len(env) and int(np.max(env)) >= natoms:
            print(f"note          : {path} lists atoms beyond {natoms}; "
                  f"ignoring it")
            return False
        if self.charge_mode == "live" or len(q) == 0:
            # live mode: charges are predicted at the restart geometry
            if self.charge_mode == "static":
                print(f"note          : {path} holds no frozen charges; "
                      f"they are predicted at the restart geometry")
            self.env_fixed = env
            return True
        if len(q) != natoms:
            print(f"note          : {path} holds {len(q)} charges for "
                  f"{natoms} atoms; ignoring it")
            return False
        self.q_fixed, self.env_fixed = q, env
        mu = data.get("dipoles")
        self.mu_fixed = mu if mu is not None and len(mu) == natoms else None
        # isolated-core multipoles, if stored
        n_qm = len(self.qm_indices)
        qc, muc = data.get("core_charges"), data.get("core_dipoles")
        self.qc_fixed = qc if qc is not None and len(qc) == n_qm else None
        self.muc_fixed = (muc if self.qc_fixed is not None and muc is not None
                          and len(muc) == n_qm else None)
        if self.core_multipoles == "core" and self.qc_fixed is None:
            print(f"note          : {path} holds no core multipoles; they "
                  f"are predicted at the restart geometry")
        return True

    def refresh_embedding_state(self):
        """Discard the frozen charges and environment so they are
        re-predicted (an energy discontinuity; use only with a thermostat)."""
        self.q_fixed = None
        self.env_fixed = None
        self.mu_fixed = None
        self.qc_fixed = None
        self.muc_fixed = None

    def environment(self, atoms, q_all):
        """Indices of atoms carrying an embedding charge. Membership is
        fixed at the first evaluation, so crossing pc_cutoff cannot make the
        energy discontinuous; the charges still move with their atoms."""
        if self.env_fixed is not None:
            return self.env_fixed
        env = environment_indices(atoms, self.qm_indices, q_all,
                                  molecules=self.molecules,
                                  pc_cutoff=self.pc_cutoff,
                                  zero_charge_indices=self.zero_charge_indices)
        self.env_fixed = env      # frozen in both charge modes
        return env

    # -- main ---------------------------------------------------------
    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        n = len(self.qm_indices)
        sub = atoms[self.qm_indices]
        sub.pbc = False

        # charge and spin for each ML pass (slicing drops atoms.info)
        q_sys = fragment_charge(atoms)
        q_core = fragment_charge(atoms, self.qm_indices)
        full = atoms.copy()
        set_ml_state(full, q_sys, self.system_mult)
        set_ml_state(sub, q_core, self.qm_calc.mult)
        if q_core != getattr(self.qm_calc, "charge", q_core):
            raise ValueError(
                f"the QM region's formal charge is {q_core:+d} but the QM "
                f"calculator was built for {self.qm_calc.charge:+d}. The "
                f"region is chosen by radius, so its charge depends on "
                f"which ions fall inside it; pass the right one or let the "
                f"caller compute it.")
        self.info["q_system"] = q_sys
        self.info["q_core"] = q_core

        # --- 1. ML on the full system and on the core -----------------
        e_ml_full = self.ml_calc.get_potential_energy(full)
        f_ml_full = self.ml_calc.get_forces(full)
        e_ml_sub = self.ml_calc_qm.get_potential_energy(sub)
        f_ml_sub = self.ml_calc_qm.get_forces(sub)

        forces = f_ml_full.copy()
        energy = e_ml_full - e_ml_sub
        forces[self.qm_indices] -= f_ml_sub

        # per-term forces, for the per-term force check
        n_qm_only = len(self.qm_indices)
        self.info["f_terms"] = {}
        self.info["f_terms"]["ml_full"] = f_ml_full.copy()
        t = np.zeros_like(forces)
        t[self.qm_indices] -= f_ml_sub[:n_qm_only]
        self.info["f_terms"]["ml_core"] = t

        # --- 2. QM in vacuum ------------------------------------------
        # skipped at pc_scale = 1, where it cancels exactly
        response_pending = False
        vacuum_skipped = False
        if self.skip_vacuum and self.pc_scale == 1.0:
            q_all = self.embedding_charges(atoms)
            vacuum_skipped = len(self.environment(atoms, q_all)) > 0
        if vacuum_skipped:
            e_qm_vac = 0.0
            f_qm_vac = np.zeros((n, 3))
        else:
            self.qm_calc.set_point_charges(np.zeros((0, 3)), np.zeros(0))
            e_qm_vac = self.qm_calc.get_potential_energy(sub)
            f_qm_vac = self.qm_calc.get_forces(sub)
        self.info["vacuum_skipped"] = vacuum_skipped
        energy += e_qm_vac
        forces[self.qm_indices] += f_qm_vac
        t = np.zeros_like(forces)
        t[self.qm_indices] += f_qm_vac[:n_qm_only]
        self.info["f_terms"]["qm_vac"] = t

        self.info["e_ml_full"] = e_ml_full
        self.info["e_ml_sub"] = e_ml_sub
        self.info["e_qm_vac"] = e_qm_vac
        self.info["q_env_sum"] = 0.0
        self.info["n_expanded_charges"] = 0
        self.info["e_elec_qm"] = 0.0
        self.info["e_elec_ml_removed"] = 0.0
        self.info["n_point_charges"] = 0

        # --- 3. the embedding term ------------------------------------
        if self.pc_scale != 0.0:
            q_all = self.embedding_charges(atoms)
            env = self.environment(atoms, q_all)
            self.info["n_point_charges"] = len(env)
            self.info["q_env_sum"] = float(q_all[env].sum()) if len(env) else 0.0
            # in an ionic solvent a whole-molecule shell can carry net charge
            if abs(self.info["q_env_sum"]) > 0.1 and self.ncalls <= 1:
                print(f"warning       : the embedding shell carries "
                      f"{self.info['q_env_sum']:+.3f} e. Whole-molecule "
                      f"selection does not\n                neutralize an "
                      f"ionic solvent; select whole ion pairs or the core "
                      f"sees a\n                field that is not there.")

            if len(env):
                # the same expanded charges serve ORCA and E_perm^class
                mu_all = self.embedding_dipoles(atoms)
                env_pos, env_q, env_owner = expand_multipoles(
                    atoms.positions[env], q_all[env],
                    None if mu_all is None else mu_all[env], self.dipole_delta)
                self.info["n_expanded_charges"] = len(env_q)

                # 3a. QM in the environment charges
                self.qm_calc.set_point_charges(env_pos, env_q)
                e_qm_pc = self.qm_calc.get_potential_energy(sub)
                f_qm_pc = self.qm_calc.get_forces(sub)
                if "pc_forces" not in self.qm_calc.results:
                    # reaction forces on the environment charges
                    raise RuntimeError(
                        "the QM calculator returned no 'pc_forces'; point-"
                        "charge gradients are required for embedding")
                f_pc_x = self.qm_calc.results["pc_forces"]
                f_pc = np.zeros((len(env), 3))
                np.add.at(f_pc, env_owner, f_pc_x)

                e_elec_qm = e_qm_pc - e_qm_vac
                f_elec_qm_sub = f_qm_pc - f_qm_vac
                # 3b. E_perm^class, removed
                if self.lr_subtraction == "pairwise":
                    q_core_m, mu_core_m = self.core_multipoles_for(
                        sub, q_all, mu_all)
                    qm_pos_x, qm_q_x, qm_owner = expand_multipoles(
                        atoms.positions[self.qm_indices], q_core_m,
                        mu_core_m, self.dipole_delta)
                    e_ml_lr, f_lr_qm_x, f_lr_env_x = coulomb_interaction(
                        qm_pos_x, qm_q_x, env_pos, env_q)
                    # expanded-charge forces back onto their atoms
                    f_lr_qm = np.zeros((n, 3))
                    np.add.at(f_lr_qm, qm_owner, f_lr_qm_x)
                    f_lr_env = np.zeros((len(env), 3))
                    np.add.at(f_lr_env, env_owner, f_lr_env_x)
                else:                                     # "model"
                    # E_es(S) - E_es(C) - E_es(env); exact only when C and
                    # env cover every atom
                    if len(env) + n != len(atoms):
                        raise ValueError(
                            f"--lr-subtraction model requires the QM region "
                            f"and the charged environment to cover all atoms "
                            f"({n} + {len(env)} != {len(atoms)}). Atoms are "
                            f"excluded by --pc-cutoff or by zero charges; "
                            f"use --lr-subtraction pairwise, or remove the "
                            f"cutoff.")
                    # energy only: no per-atom forces available
                    e_ml_lr = (
                        self.charge_provider.electrostatic_energy(atoms)
                        - self.charge_provider.electrostatic_energy(sub)
                        - self.charge_provider.electrostatic_energy(atoms[env]))
                    f_lr_qm = np.zeros((n, 3))
                    f_lr_env = np.zeros((len(env), 3))

                energy += self.pc_scale * (e_elec_qm - e_ml_lr)
                # the two lambda pieces are kept separate for the force check
                f_lam_qm_elec = np.zeros_like(forces)
                f_lam_qm_elec[self.qm_indices] += self.pc_scale * f_elec_qm_sub[:n]
                f_lam_qm_elec[env] += self.pc_scale * f_pc
                f_lam_ml_lr = np.zeros_like(forces)
                f_lam_ml_lr[self.qm_indices] -= self.pc_scale * f_lr_qm
                f_lam_ml_lr[env] -= self.pc_scale * f_lr_env
                self.info["f_terms"]["lambda_qm_elec"] = f_lam_qm_elec
                self.info["f_terms"]["lambda_ml_lr"] = f_lam_ml_lr

                forces[self.qm_indices] += self.pc_scale * (f_elec_qm_sub[:n] - f_lr_qm)
                forces[env] += self.pc_scale * (f_pc - f_lr_env)

                if self.charge_response and "forces" in properties:
                    f_resp_qm, f_resp_lr = self._charge_response(
                        full, sub, q_all, mu_all, q_core_m, mu_core_m, env,
                        env_pos, env_q, f_pc_x, qm_pos_x, qm_q_x, f_lr_qm_x,
                        f_lr_env_x)
                    forces += f_resp_qm + f_resp_lr
                    f_lam_qm_elec += f_resp_qm
                    f_lam_ml_lr += f_resp_lr
                    self.info["f_response_max"] = float(
                        np.abs(f_resp_qm + f_resp_lr).max())
                    self.info["vpot_field_check"] = getattr(
                        self.qm_calc, "vpot_field_check", None)
                elif self.charge_response:
                    # energy-only call: response skipped, forces not stored
                    response_pending = True

                self.info["e_elec_qm"] = e_elec_qm
                self.info["e_elec_ml_removed"] = e_ml_lr
                self.info["core_multipoles"] = (
                    self.core_multipoles if self.lr_subtraction == "pairwise"
                    else "model")
                self.info["pc_scale_applied"] = self.pc_scale
                self.info["e_qm_pc"] = e_qm_pc
                if vacuum_skipped:
                    # without the vacuum run the QM split is unknown
                    self.info["e_qm_vac"] = float("nan")
                    self.info["e_elec_qm"] = float("nan")

        # the per-term forces must sum to the total
        terms = self.info.get("f_terms", {})
        if terms:
            total = sum(terms.values())
            drift = float(np.abs(total - forces).max())
            self.info["f_terms_drift"] = drift
            if drift > 1e-9:
                raise AssertionError(
                    f"per-term forces do not sum to the total force "
                    f"(max difference {drift:.2e} eV/A). A term was added "
                    f"to `forces` without being recorded in "
                    f"info['f_terms'], so --check-forces would attribute "
                    f"the residual to the wrong place.")

        self.results["energy"] = energy
        self.results["free_energy"] = energy
        if response_pending:
            # force a full recomputation on a later get_forces()
            self.results.pop("forces", None)
            self.info["f_terms_complete"] = False
        else:
            self.results["forces"] = forces
            self.info["f_terms_complete"] = True
        self.ncalls += 1
        self.n_orca_runs = getattr(self, "n_orca_runs", 0) + (
            2 if self.info["n_point_charges"] and not vacuum_skipped else 1)
        if self.verbose:
            qm_elec = ("n/a (one SCF)" if self.info.get("vacuum_skipped")
                       else f"{self.info['e_elec_qm'] / Hartree:+.6f} Eh")
            print(f"  [QM/ML-EE] call {self.ncalls:4d}  "
                  f"E = {energy / Hartree:.8f} Eh   "
                  f"QM elec = {qm_elec}   "
                  f"ML elec removed = "
                  f"{self.info['e_elec_ml_removed'] / Hartree:+.6f} Eh   "
                  f"npc = {self.info['n_point_charges']}", flush=True)


    def _charge_response(self, full, sub, q_all, mu_all, q_core_m,
                         mu_core_m, env, env_pos, env_q, f_pc_x, qm_pos_x,
                         qm_q_x, f_lr_qm_x, f_lr_env_x):
        """Charge-response forces, split by lambda piece.

        Per expanded charge k, dE/dQ_k and dE/dr_k are

          QM side       lambda * V_QM(r_k)        -lambda * F_pc,k
          classical     -lambda * V_class(r_k)    +lambda * F_class,k

        multipole_expansion_vjp maps them to dE/dq and dE/dmu per atom; the
        backward pass runs through ML(S) for the environment and through the
        pass the core's multipoles came from.
        """
        lam = self.pc_scale
        delta = self.dipole_delta
        qm = self.qm_indices
        n_all = len(full)
        mu_env = None if mu_all is None else mu_all[env]
        g_qm, h_qm = np.zeros(n_all), np.zeros((n_all, 3))
        g_lr, h_lr = np.zeros(n_all), np.zeros((n_all, 3))

        v_qm = self.qm_calc.potential_at(env_pos)
        a, b = multipole_expansion_vjp(q_all[env], mu_env, delta,
                                       lam * v_qm, -lam * f_pc_x)
        g_qm[env] += a
        h_qm[env] += b

        v_core = coulomb_potential(qm_pos_x, qm_q_x, env_pos)
        a, b = multipole_expansion_vjp(q_all[env], mu_env, delta,
                                       -lam * v_core, lam * f_lr_env_x)
        g_lr[env] += a
        h_lr[env] += b
        v_env = coulomb_potential(env_pos, env_q, qm_pos_x)
        g_core, h_core = multipole_expansion_vjp(
            q_core_m, mu_core_m, delta, -lam * v_env, lam * f_lr_qm_x)

        use_h = mu_all is not None
        if self.core_multipoles == "system":
            g_lr[qm] += g_core
            h_lr[qm] += h_core
        f_qm, f_lr = self.charge_provider.response_forces(
            full, [(g_qm, h_qm if use_h else None),
                   (g_lr, h_lr if use_h else None)])
        if self.core_multipoles == "core":
            (f_core,) = self.core_charge_provider.response_forces(
                sub, [(g_core, h_core if use_h else None)])
            f_lr = f_lr.copy()
            f_lr[qm] += f_core
        return f_qm, f_lr


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def numerical_force_check(atoms, calc, indices, d=1e-4):
    """Compare analytic forces with central differences at step size d."""
    f = atoms.get_forces()
    worst = 0.0
    rows = []
    for i in indices:
        for c in range(3):
            p = atoms.positions.copy()
            atoms.positions[i, c] = p[i, c] + d
            calc.reset(); ep = atoms.get_potential_energy()
            atoms.positions[i, c] = p[i, c] - d
            calc.reset(); em = atoms.get_potential_energy()
            atoms.positions = p; calc.reset()
            num = -(ep - em) / (2 * d)
            rows.append((i, c, f[i, c], num))
            worst = max(worst, abs(f[i, c] - num))
    return worst, rows


def measure_energy_noise(atoms, calc, eps=1e-9, n_probe=4):
    """Standard deviation of the energy (eV) over n_probe evaluations at
    geometries differing by k * eps (a lower bound on the finite-difference
    noise floor). Returns 0.0 if n_probe < 2.
    """
    if n_probe < 2:
        return 0.0
    energies = []
    for k in range(n_probe):
        a = atoms.copy()
        a.positions[0, 0] += k * eps
        a.calc = calc
        calc.reset()
        energies.append(a.get_potential_energy())
    calc.reset()
    return float(np.std(energies, ddof=1))


def find_smearing_width(provider):
    """Read the model's Gaussian smearing width (A), or None."""
    calc = getattr(provider, "calc", None)
    models = getattr(calc, "models", None) if calc is not None else None
    if not models:
        return None
    for mod in models[0].modules():
        for name in ("density_smearing_width", "smearing_width", "sigma"):
            v = getattr(mod, name, None)
            if v is None:
                continue
            try:
                return float(v)
            except Exception:
                try:
                    return float(v.item())
                except Exception:
                    pass
    return None


def validate_lr_reconstruction(atoms, qm_indices, provider, verbose=True,
                               use_dipoles=True, delta=0.1, sigma=None,
                               core_multipoles=None):
    """Core-environment electrostatics three ways: bare Coulomb sum, smeared
    kernel, and the model's E_es(S) - E_es(C) - E_es(env) (which also
    contains fragment repolarization). `core_multipoles` replaces the core's
    ML(S) multipoles. Returns (e_bare, e_smeared, e_model) in eV.
    """
    qm = list(qm_indices)
    env = [i for i in range(len(atoms)) if i not in set(qm)]

    q_all = provider.charges(atoms)
    mu_all = provider.dipoles(atoms) if use_dipoles else None
    if core_multipoles is None:
        q_core = q_all[qm]
        mu_core = None if mu_all is None else mu_all[qm]
    else:
        q_core, mu_core = core_multipoles
        if not use_dipoles:
            mu_core = None
    qm_pos, qm_q, _ = expand_multipoles(
        atoms.positions[qm], q_core, mu_core, delta)
    env_pos, env_q, _ = expand_multipoles(
        atoms.positions[env], q_all[env],
        None if mu_all is None else mu_all[env], delta)

    e_bare, _, _ = coulomb_interaction(qm_pos, qm_q, env_pos, env_q)

    if sigma is None:
        sigma = find_smearing_width(provider)
    e_smear = (coulomb_interaction(qm_pos, qm_q, env_pos, env_q, sigma=sigma)[0]
               if sigma else None)

    try:
        e_model = (provider.electrostatic_energy(atoms)
                   - provider.electrostatic_energy(atoms[qm])
                   - provider.electrostatic_energy(atoms[env]))
    except Exception:
        e_model = None

    EV2KCAL = 23.060548
    if verbose:
        print("\nLR reconstruction check (QM <-> environment, no cutoff)")
        print(f"  bare 1/r kernel (used)      {e_bare / Hartree:+14.8f} Eh"
              f"   ({e_bare * EV2KCAL:+9.2f} kcal/mol)")
        if e_smear is not None:
            diff = e_bare - e_smear
            print(f"  smeared kernel, sigma={sigma:.2f} A  "
                  f"{e_smear / Hartree:+14.8f} Eh"
                  f"   ({e_smear * EV2KCAL:+9.2f} kcal/mol)")
            print(f"  reconstruction error        {diff / Hartree:+14.8f} Eh"
                  f"   ({diff * EV2KCAL:+9.2f} kcal/mol, "
                  f"{100 * abs(diff / e_bare):.1f}%)")
            if abs(diff) * EV2KCAL < 1.0:
                print("  -> small: the bare kernel is a faithful stand-in "
                      "for the model's smeared one.")
            else:
                print("  -> the bare kernel over-removes at close contact. "
                      "Largely systematic, so\n     relative energies are "
                      "less affected than absolute ones.")
        else:
            print("  (could not read the model's smearing width; pass "
                  "--smearing-width to compare kernels)")
        if e_model is not None:
            print(f"\n  [info] E_es(S)-E_es(C)-E_es(env) = "
                  f"{e_model * EV2KCAL:+.2f} kcal/mol. NOT the reconstruction"
                  f"\n  error: the model re-predicts charges on each isolated "
                  f"fragment, so this also\n  contains the repolarization "
                  f"energy of C and env. Compare kernels, not this.")
    return e_bare, e_smear, e_model


def noise_floor_factor(n_probe, confidence=0.05):
    """Factor turning a sample sd from n_probe values into a 95% upper
    bound (chi-square; tabulated without scipy)."""
    if n_probe < 2:
        return 1.0
    try:
        from scipy.stats import chi2
        return float(np.sqrt((n_probe - 1) / chi2.ppf(confidence,
                                                      n_probe - 1)))
    except Exception:
        return {2: 15.9, 3: 4.4, 4: 2.9, 5: 2.4, 6: 2.1,
                8: 1.8}.get(n_probe, 2.0)


def per_term_force_check(atoms, calc, indices, d=1e-3):
    """Finite-difference each energy term against its own analytic force.

    Returns a list of (atom, direction, term, analytic, numerical, deviation).
    """
    ENERGY_OF = {"ml_full": lambda i: i["e_ml_full"],
                 "ml_core": lambda i: -i["e_ml_sub"],
                 "qm_vac": lambda i: i["e_qm_vac"],
                 "lambda_qm_elec": lambda i: i.get("pc_scale_applied", 1.0)
                 * i.get("e_elec_qm", 0.0),
                 "lambda_ml_lr": lambda i: -i.get("pc_scale_applied", 1.0)
                 * i.get("e_elec_ml_removed", 0.0)}

    calc.reset()
    atoms.get_potential_energy()
    if not calc.info.get("f_terms_complete", True):
        atoms.get_forces()      # full evaluation, including the response
    analytic = {k: v.copy() for k, v in calc.info["f_terms"].items()}

    rows = []
    base = atoms.positions.copy()
    for i in indices:
        for c in range(3):
            vals = {}
            for sign in (+1, -1):
                atoms.positions[i, c] = base[i, c] + sign * d
                calc.reset()
                atoms.get_potential_energy()
                vals[sign] = {k: f(calc.info) for k, f in ENERGY_OF.items()}
            atoms.positions = base.copy()
            calc.reset()
            for term in analytic:
                num = -(vals[+1][term] - vals[-1][term]) / (2 * d)
                ana = analytic[term][i, c]
                rows.append((i, c, term, ana, num, abs(ana - num)))
    return rows


def diagnose_forces(atoms, calc, indices, d_large=1e-2, d_small=1e-3,
                    n_probe=4, scf_tight=False):
    """Compare analytic forces with central differences at two step sizes.

    The deviation is fitted as w(d) = A d^2 + B (A truncation, B a
    step-independent inconsistency) and B is judged against the measured
    noise floor. `scf_tight` only changes the advice printed.

    Returns (worst_large, worst_small, verdict, rows_at_d_large, info).
    """
    sigma = measure_energy_noise(atoms, calc, n_probe=n_probe)
    k = noise_floor_factor(n_probe)
    eps = sigma * k                 # upper bound on the energy noise
    floor_large = 1.414 * eps / (2 * d_large)
    floor_small = 1.414 * eps / (2 * d_small)

    w_large, rows = numerical_force_check(atoms, calc, indices, d=d_large)
    w_small, _ = numerical_force_check(atoms, calc, indices, d=d_small)

    ratio = w_small / w_large if w_large > 0 else 0.0
    fmax = float(np.abs(atoms.get_forces()).max())

    # w(d) = A d^2 + B from the two step sizes
    denom = d_large ** 2 - d_small ** 2
    trunc_coeff = (w_large - w_small) / denom if denom else 0.0
    residual = max(0.0, w_small - trunc_coeff * d_small ** 2)
    info = {"energy_noise_eV": sigma, "noise_upper_eV": eps,
            "floor_large": floor_large, "floor_small": floor_small,
            "max_force": fmax, "ratio": ratio, "n_probe": n_probe,
            "upper_bound_factor": k, "truncation_coeff": trunc_coeff,
            "residual": residual,
            "residual_frac_fmax": residual / fmax if fmax else 0.0,
            "scf_tight": bool(scf_tight)}

    margin = 2.5
    # residuals below this fraction of fmax are harmless
    tol_frac = 1e-3

    if residual <= margin * floor_small:
        verdict = (f"CONSISTENT - the d-independent residual "
                   f"({residual:.1e} eV/A) is at the measured\n  noise "
                   f"floor ({floor_small:.1e} eV/A). The analytic gradient "
                   f"is the gradient of the\n  energy to the precision "
                   f"this setup can resolve.")
    elif fmax and residual / fmax < tol_frac:
        verdict = (f"CONSISTENT, with a small residual - the deviation "
                   f"falls as d^"
                   f"{np.log(w_small / w_large) / np.log(d_small / d_large):.2f}"
                   f", not d^2,\n  leaving {residual:.2e} eV/A that no step "
                   f"size removes. That is "
                   f"{residual / fmax * 100:.3f}% of the\n  largest force "
                   f"and {0.02 / residual:.0f}x below a --fmax 0.02 "
                   f"threshold, so it is harmless for\n  optimization and "
                   f"MD - but it is NOT machine-exact, so do not quote this "
                   f"as a\n  clean gradient test.\n  " + (
                       f"The SCF is already at VeryTightSCF or beyond, so "
                       f"convergence error is\n  ruled out and something in "
                       f"the analytic gradient is approximate. The usual\n  "
                       f"cause is the DFT integration grid, whose motion "
                       f"with the atoms the\n  gradient neglects: re-run "
                       f"with --grid DEFGRID3, and with --per-term to see\n  "
                       f"which term carries it."
                       if scf_tight else
                       f"Most likely the SCF's convergence error, whose "
                       f"geometry dependence this check's\n  noise probe "
                       f"cannot see. To settle it, tighten the SCF "
                       f"(VeryTightSCF) and\n  re-run: if the residual "
                       f"shrinks it was convergence, if it does not, "
                       f"something\n  in the analytic gradient is "
                       f"approximate."))
    elif not fmax:
        verdict = ("INDETERMINATE - every probed force is zero, so there is "
                   "no scale\n  against which to judge the residual. Probe "
                   "a geometry that is not stationary.")
    else:
        verdict = (f"MISSING TERM - a d-independent residual of "
                   f"{residual:.2e} eV/A survives at every\n  step size. "
                   f"That is {residual / fmax * 100:.2f}% of the largest "
                   f"force ({fmax:.3f} eV/A) and\n  {residual / floor_small:.0f}x "
                   f"the measured noise floor, so it is real.\n  With "
                   f"--charge-mode live this is the charge-response term "
                   f"dE/dq * dq/dR: add\n  --charge-response, or use "
                   f"--charge-mode static.\n  With --lr-subtraction model the "
                   f"removed ML term contributes no forces: use "
                   f"pairwise.")
    return w_large, w_small, verdict, rows, info


def run_md(args, atoms, calc):
    """Langevin or NVE dynamics with the QM/ML calculator; NVE runs report
    the total-energy drift and fluctuation. Requires --lr-subtraction
    pairwise."""
    from ase import units
    from ase.io.trajectory import Trajectory
    from ase.md.velocitydistribution import (MaxwellBoltzmannDistribution,
                                             Stationary, ZeroRotation)
    from ase.md.verlet import VelocityVerlet
    from ase.md.langevin import Langevin
    from qmml.cluster import resume_from_trajectory

    traj_path = args.traj if args.traj.endswith(".traj") else args.traj + ".traj"
    nframes = resume_from_trajectory(atoms, traj_path, args.restart)
    state_file = Path(traj_path).with_suffix(".embedding.npz")

    if nframes:
        print(f"resuming      : {traj_path} has {nframes} frames; continuing "
              f"from the last one")
        if calc.load_embedding_state(
                state_file, len(atoms)):
            print(f"              : reusing the embedding state in {state_file}")
    if not nframes or not atoms.get_momenta().any():
        MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature)
        Stationary(atoms)        # no net translation
        ZeroRotation(atoms)      # no net rotation of the cluster
        print(f"velocities    : Maxwell-Boltzmann at {args.temperature} K, "
              f"COM motion and rotation removed")

    dt = args.timestep * units.fs
    if args.thermostat == "langevin":
        dyn = Langevin(atoms, dt, temperature_K=args.temperature,
                       friction=args.friction / units.fs)
        print(f"dynamics      : Langevin, {args.timestep} fs, "
              f"{args.temperature} K, friction {args.friction} /fs")
    else:
        dyn = VelocityVerlet(atoms, dt)
        print(f"dynamics      : NVE (VelocityVerlet), {args.timestep} fs "
              f"- drift test, not production")

    dyn.attach(Trajectory(traj_path, "a" if nframes else "w", atoms).write,
               interval=1)

    history = []

    def log():
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        temp = ekin / (1.5 * units.kB * len(atoms))
        t_fs = len(history) * args.timestep
        history.append((t_fs, epot, ekin, epot + ekin, temp))
        print(f"  MD {t_fs:9.1f} fs   Epot {epot / Hartree:14.8f}   "
              f"Ekin {ekin / Hartree:10.8f}   Etot {(epot + ekin) / Hartree:14.8f} Eh"
              f"   T {temp:7.1f} K", flush=True)

    dyn.attach(log, interval=1)
    # saved at every step, so a killed run resumes on the same surface
    dyn.attach(calc.save_embedding_state, 1, state_file)

    if args.charge_refresh > 0:
        def refresh():
            calc.refresh_embedding_state()
            calc.reset()
            print(f"  [charges refreshed at step {dyn.nsteps}]", flush=True)
        dyn.attach(refresh, interval=args.charge_refresh)
        print(f"charges       : refreshed every {args.charge_refresh} steps")

    dyn.run(args.md_steps)

    if calc.save_embedding_state(state_file):
        print(f"saved         : embedding state -> {state_file}")
    write(Path(traj_path).with_suffix(".final.xyz"), atoms)

    # --- drift diagnostic ---------------------------------------------
    if len(history) > 2:
        t = np.array([h[0] for h in history])
        ekin = np.array([h[2] for h in history])
        etot = np.array([h[3] for h in history])
        temps = np.array([h[4] for h in history])
        span_ps = (t[-1] - t[0]) / 1000.0
        # least-squares slope of Etot against time
        A = np.vstack([t, np.ones_like(t)]).T
        slope = np.linalg.lstsq(A, etot, rcond=None)[0][0]      # eV/fs
        drift = slope * 1000.0                                   # eV/ps
        endpoint = (etot[-1] - etot[0]) / max(span_ps, 1e-12)
        print(f"\nMD summary ({len(history)} frames, {t[-1]:.1f} fs)")
        print(f"  mean T              {temps.mean():7.1f} K "
              f"(sd {temps.std():.1f})")
        print(f"  Etot drift (fit)    {drift / Hartree:+.6f} Eh/ps "
              f"({drift * 23.060548:+.2f} kcal/mol/ps)")
        print(f"  Etot drift (ends)   {endpoint / Hartree:+.6f} Eh/ps "
              f"  <- noisy on short runs, use the fit")
        print(f"  Etot fluctuation    {etot.std() * 1000:.2f} meV")
        print(f"  Ekin fluctuation    {ekin.std() * 1000:.2f} meV")
        ratio = etot.std() / max(ekin.std(), 1e-12)
        print(f"  Etot/Ekin sd ratio  {ratio * 100:.2f} %   "
              f"<- the real measure of force quality")
        if args.thermostat == "nve":
            per_atom = abs(drift) / len(atoms) * 1000  # meV/atom/ps
            print(f"  drift per atom      {per_atom:.3f} meV/atom/ps (from the fit)")
            total_change = abs(etot[-1] - etot[0]) * 1000
            unresolved = total_change < 3 * etot.std() * 1000
            if unresolved:
                print(f"  NOTE: the total change over the run "
                      f"({total_change:.2f} meV) is within three times the "
                      f"fluctuation ({etot.std() * 1000:.2f} meV),\n        "
                      f"so no drift is resolvable yet - run longer for a "
                      f"firm number.")
            if ratio > 0.05:
                print(f"  -> the Etot/Ekin ratio above 5% means the forces "
                      f"are noisy; tighten the SCF.")
            elif unresolved:
                pass
            elif per_atom > 1.0:
                print("  -> LARGE. The forces are too noisy for stable NVE: "
                      "tighten the SCF\n     (VeryTightSCF), check the force "
                      "check passes, and only then use a\n     thermostat for "
                      "production.")
            else:
                print("  -> acceptable; these settings can carry production "
                      "dynamics.")
        else:
            print("  (under a thermostat the drift is absorbed by the bath - "
                  "run --thermostat nve\n   briefly to see the true quality "
                  "of the forces)")
    print(f"wrote         : {traj_path} and "
          f"{Path(traj_path).with_suffix('.final.xyz')}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", required=True)
    p.add_argument("--solute", default=None,
                   help="solute atom indices, ZERO-BASED, e.g. '0-11' or "
                        "'0,1,2'. Default: the first molecule in the "
                        "file.")
    p.add_argument("--qm-radius", type=float, default=3.5)
    p.add_argument("--qm-exclude", default=None,
                   help="comma-separated chemical formulas that never enter "
                        "the QM region however close they come, e.g. "
                        "'C10H22' to leave decane in the point-charge "
                        "environment. Whole molecules only. A molecule "
                        "containing a solute atom is unaffected.")
    p.add_argument("--freeze-beyond", type=float, default=None)
    # embedding
    p.add_argument("--pc-scale", type=float, default=1.0,
                   help="1 = full electrostatic embedding, 0 = mechanical")
    p.add_argument("--keep-vacuum", action="store_true",
                   help="at --pc-scale 1, still run the vacuum SCF in "
                        "optimization and MD. It cancels from the energy "
                        "and forces and is skipped by default there; keep "
                        "it to record the bracket's QM increment per step. "
                        "Single points and force checks always run it.")
    p.add_argument("--pc-cutoff", type=float, default=12.0,
                   help="only embed charges within this distance (A) of the QM region")
    p.add_argument("--charge-mode", default=None, choices=["static", "live"],
                   help="live (default): re-predict the charges and "
                        "dipoles at every step; with the charge-response "
                        "term (on by default) the forces are exact. static: "
                        "freeze them after the first evaluation; the default "
                        "only with --charge-refresh, or with "
                        "--no-charge-response for --check-forces and "
                        "--thermostat nve")
    p.add_argument("--charge-response", default=None,
                   action=argparse.BooleanOptionalAction,
                   help="include the charge-response term dE/dq*dq/dR in the "
                        "forces of live charges, so they are the exact "
                        "gradient of the energy (one orca_vpot run and one "
                        "backward pass through MACE-POLAR per step). On by "
                        "default with live MACE-POLAR charges at --pc-scale "
                        "> 0; --no-charge-response leaves it out")
    p.add_argument("--core-multipoles", default=None,
                   choices=["core", "system"],
                   help="where the core's multipoles in E_perm^class come "
                        "from. core (default with MACE-POLAR charges): the "
                        "ML(C) pass on the isolated core, unpolarized, like "
                        "the vacuum density E_QM^pc - E_QM^vac starts from. "
                        "system: the ML(S) pass, already polarized by the "
                        "environment (the default with --charge-file). The "
                        "environment's multipoles come from ML(S) either way")
    p.add_argument("--lr-subtraction", default="pairwise",
                   choices=["pairwise", "model"],
                   help="how to remove the ML core-environment electrostatics")
    p.add_argument("--charge-file", default=None,
                   help="use fixed charges from a file instead of MACE-POLAR")
    p.add_argument("--polar-model", default="polar-1-m",
                   choices=["polar-1-s", "polar-1-m", "polar-1-l"])
    # QM
    p.add_argument("--orca", default=os.environ.get("ORCA_BIN"),
                   help="full path to the ORCA executable. ORCA needs "
                        "the FULL path for its parallel startup. "
                        "Defaults to $ORCA_BIN.")
    p.add_argument("--orca-dir", default="orca_ee")
    p.add_argument("--qm-method", default="wB97X-D3")
    p.add_argument("--grid", default=None,
                   help="ORCA integration-grid keyword, e.g. DEFGRID3. The "
                        "DFT gradient neglects the derivative of the "
                        "quadrature weights with respect to atomic "
                        "positions, so a coarse grid leaves a small, "
                        "step-size-independent error in the analytic force "
                        "that no SCF tightening removes. Pass DEFGRID3 for "
                        "force-critical work.")
    p.add_argument("--scf-convergence", default="TightSCF",
                   help="ORCA SCF convergence keyword. Added only if "
                        "--qm-method does not already carry one, so the two "
                        "can never conflict. Use "
                        "VeryTightSCF to test whether a force-check residual "
                        "is SCF-limited.")
    p.add_argument("--qm-basis", default="def2-SVP")
    p.add_argument("--qm-charge", type=int, default=0)
    p.add_argument("--qm-mult", type=int, default=1)
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--maxcore", type=int, default=3000)
    # ML
    p.add_argument("--ml-model", default="polar", choices=["polar", "off"],
                   help="potential used for the WHOLE cluster. 'polar' "
                        "(MACE-POLAR-1) also supplies the embedding charges "
                        "from the same evaluation, so the electrostatics "
                        "removed are the ones actually present in E_ML. "
                        "'off' (MACE-OFF23) has no charges: usable only "
                        "with --pc-scale 0 or --charge-file.")
    p.add_argument("--mace-size", default="medium",
                   choices=["small", "medium", "large"])
    p.add_argument("--mace-model-file", default=None,
                   help="path to your own MACE model for the ML potential")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--no-dipoles", action="store_true",
                   help="embed with the model's MONOPOLES ONLY. For "
                        "MACE-POLAR those carry only ~5%% of the molecular "
                        "dipole (ethanol: 0.10 D of 1.94 D), so this "
                        "underpolarizes the QM region by ~20x. Diagnostic "
                        "use only.")
    p.add_argument("--smearing-width", type=float, default=None,
                   help="A. Gaussian width of the ML model's charge density, "
                        "for --validate-lr. Read from the model when "
                        "possible.")
    p.add_argument("--dipole-delta", type=float, default=0.1,
                   help="A. Separation of the +-q pair representing each "
                        "atomic dipole. Field error ~ (delta/2r)^2.")
    p.add_argument("--exclude-radius", type=float, default=0.0,
                   help="drop the embedding charges of every whole molecule "
                        "with an atom closer than this (A) to any QM atom, "
                        "from both the QM embedding and E_perm^class")
    # run
    p.add_argument("--fmax", type=float, default=0.02)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--optimizer", default="LBFGS", choices=["BFGS", "LBFGS", "FIRE"])
    p.add_argument("--traj", default="qmml_ee.traj")
    p.add_argument("--restart", default="qmml_ee.pckl")
    p.add_argument("--per-term", action="store_true",
                   help="with --check-forces, also finite-difference EACH "
                        "energy term against its own analytic force")
    p.add_argument("--check-forces", action="store_true")
    p.add_argument("--single-point", action="store_true",
                   help="energy decomposition at the input geometry, then exit")
    # molecular dynamics
    p.add_argument("--md", action="store_true",
                   help="run molecular dynamics instead of an optimization")
    p.add_argument("--md-steps", type=int, default=1000)
    p.add_argument("--timestep", type=float, default=0.5,
                   help="fs. 0.5 with unconstrained X-H bonds")
    p.add_argument("--temperature", type=float, default=300.0, help="K")
    p.add_argument("--thermostat", default="langevin",
                   choices=["langevin", "nve"],
                   help="langevin absorbs the force noise a file-based SCF "
                        "injects; nve is for the energy-drift test that "
                        "tells you whether the settings are usable at all")
    p.add_argument("--friction", type=float, default=0.01,
                   help="Langevin friction in 1/fs")
    p.add_argument("--charge-refresh", type=int, default=0,
                   help="with --charge-mode static, re-predict the frozen "
                        "embedding charges every N MD steps (0 = never). Each "
                        "refresh is a small energy discontinuity: use only "
                        "with a thermostat. Live charges need no refresh.")
    p.add_argument("--inspect", action="store_true",
                   help="report molecules, QM region and embedding set, "
                        "write qm_region.xyz, then exit (no ORCA, no ML)")
    p.add_argument("--validate-lr", action="store_true",
                   help="compare the pairwise charge reconstruction with the "
                        "model's own electrostatic term, then exit. Run this "
                        "once per system: the difference is energy removed in "
                        "excess of what the ML model contains.")
    args = p.parse_args(argv)
    if args.charge_response and args.charge_file:
        p.error("--charge-response needs charges the model can "
                "differentiate; a --charge-file is fixed")
    if args.charge_response and args.charge_mode == "static":
        p.error("--charge-response needs --charge-mode live: frozen charges "
                "do not respond to the geometry")
    # response term on by default for live MACE-POLAR charges at lambda > 0
    response_possible = (args.pc_scale != 0.0 and not args.charge_file
                         and args.ml_model == "polar"
                         and not args.mace_model_file)
    if args.core_multipoles == "core" and args.charge_file:
        p.error("--core-multipoles core needs the ML(C) pass's multipoles; "
                "a --charge-file has none. Use --core-multipoles system.")
    if args.core_multipoles is None:
        args.core_multipoles = "system" if args.charge_file else "core"
    if args.charge_response is None:
        args.charge_response = (response_possible
                                and args.charge_mode != "static"
                                and args.charge_refresh == 0)
    charge_mode_default = args.charge_mode is None
    if charge_mode_default:
        if args.charge_response:
            args.charge_mode = "live"
        else:
            # without the response term only frozen charges give exact forces
            exact = args.check_forces or (args.md and args.thermostat == "nve")
            args.charge_mode = ("static" if exact or args.charge_refresh > 0
                                else "live")

    atoms = read(args.structure)
    atoms.pbc = False
    molecules = find_molecules(atoms)

    if args.solute:
        solute = []
        try:
            for part in args.solute.split(","):
                if "-" in part:
                    a, b = part.split("-")
                    lo, hi = int(a), int(b)
                    if hi < lo:
                        raise ValueError(f"range '{part}' is reversed")
                    solute.extend(range(lo, hi + 1))
                else:
                    solute.append(int(part))
        except ValueError as exc:
            p.error(f"--solute: cannot parse '{args.solute}' ({exc}). "
                    f"Use zero-based indices like '0-11' or '0,1,2'.")
        if not solute:
            p.error("--solute selected no atoms")
        bad = [i for i in solute if not 0 <= i < len(atoms)]
        if bad:
            p.error(f"--solute: indices {bad} are outside 0..{len(atoms) - 1} "
                    f"(indices are ZERO-based; a 1-based list from a viewer "
                    f"needs shifting)")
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

    # --exclude-radius: drop the charges of whole molecules near the QM region
    zero = set()
    if args.exclude_radius > 0:
        qm_pos = atoms.positions[qm]
        qm_set = set(qm)
        for mol in molecules:
            outside = [i for i in mol if i not in qm_set]
            if not outside:
                continue
            d = min(np.linalg.norm(qm_pos - atoms.positions[i],
                                   axis=1).min() for i in mol)
            if d < args.exclude_radius:
                zero.update(outside)

    print(f"structure     : {args.structure} ({len(atoms)} atoms, "
          f"{len(molecules)} molecules)")
    print(f"solute        : {len(solute)} atoms -> "
          f"{atoms[solute].get_chemical_formula()}")
    print(f"QM region     : {len(qm)} atoms -> {atoms[qm].get_chemical_formula()}")
    qm_whole, qm_partial = composition(atoms, molecules, qm)
    env_whole, env_partial = composition(
        atoms, molecules, [i for i in range(len(atoms)) if i not in set(qm)])
    print(f"QM molecules  : {format_composition(qm_whole)}")
    print(f"environment   : {format_composition(env_whole)}")
    if exclude:
        print(f"held out of QM: {', '.join(sorted(exclude))} "
              f"(embedding charges only)")
    if qm_partial or env_partial:
        print(f"WARNING: the QM boundary cuts through "
              f"{format_composition(qm_partial)}; whole-molecule selection "
              f"should make this impossible, so treat the result as suspect.")
    print(f"embedding     : pc_scale={args.pc_scale}  cutoff={args.pc_cutoff} A  "
          f"charge-mode={args.charge_mode}"
          f"{' (default)' if charge_mode_default else ''}"
          f"{' +response' if args.charge_response and args.pc_scale != 0.0 else ''}")
    if zero:
        print(f"excluded      : {len(zero)} charges within "
              f"{args.exclude_radius} A of the QM region")
    print(f"LR removal    : {args.lr_subtraction}"
          + (f", core multipoles from "
             f"{'ML(C)' if args.core_multipoles == 'core' else 'ML(S)'}"
             if args.lr_subtraction == "pairwise" and args.pc_scale != 0.0
             else ""))

    if args.lr_subtraction == "model" and not (args.single_point
                                               or args.check_forces):
        p.error("--lr-subtraction model contributes no forces (the model's "
                "electrostatic term has no per-atom decomposition), so an "
                "optimization would follow a gradient that is not the "
                "energy's. Use --single-point, or --lr-subtraction pairwise.")
    if args.charge_file and (args.lr_subtraction == "model"
                             or args.validate_lr):
        p.error("--lr-subtraction model and --validate-lr need the ML "
                "model's own separable electrostatic term, which file "
                "charges do not provide. Use --ml-model polar.")
    if args.md:
        # non-conservative settings
        if args.charge_mode == "live" and args.charge_refresh > 0:
            p.error("--charge-refresh re-predicts frozen charges; with "
                    "--charge-mode live they are re-predicted at every step "
                    "already. Drop --charge-refresh, or use --charge-mode "
                    "static (without --charge-response).")
        if (args.charge_mode == "live" and args.thermostat == "nve"
                and args.pc_scale != 0.0 and not args.charge_response):
            print("WARNING: --thermostat nve with --charge-mode live: the "
                  "forces omit dE/dq*dq/dR,\n         so the drift includes "
                  "that term as well as the SCF noise. Use\n         "
                  "--charge-mode static to test the forces alone.")
        if args.lr_subtraction != "pairwise":
            p.error("--md requires --lr-subtraction pairwise: the model term "
                    "contributes no forces.")
        if args.freeze_beyond is not None:
            print("WARNING: --freeze-beyond in MD makes the frozen shell "
                  "reflect pressure waves\n         back into the cluster. "
                  "Prefer no constraints, or a thermostat on the\n"
                  "         outer region.")
        if args.thermostat == "nve" and args.charge_refresh > 0:
            p.error("--charge-refresh introduces an energy discontinuity at "
                    "each refresh, which makes an NVE drift measurement "
                    "meaningless. Use --thermostat langevin, or set "
                    "--charge-refresh 0.")
    if (args.charge_mode == "live" and args.pc_scale != 0.0
            and not args.charge_response
            and not (args.single_point or args.check_forces or args.md)):
        print("note          : live charges; the forces omit the charge-"
              "response term dE/dq*dq/dR.\n                The optimizer "
              "steps on forces, so it converges where the computed force\n"
              "                vanishes; judge convergence by fmax, not by "
              "the energy.")

    if args.inspect:
        write("qm_region.xyz", atoms[qm])
        q_qm = atoms[qm].get_chemical_formula()
        print(f"\nwrote qm_region.xyz ({q_qm}) - view it with: ase gui "
              f"qm_region.xyz")
        print(f"check that --qm-charge {args.qm_charge} and --qm-mult "
              f"{args.qm_mult} describe THAT region, not the whole cluster.")
        return 0

    # --- calculators --------------------------------------------------
    from qmml.cluster import clean_orca_orbitals, resume_from_trajectory
    stale = clean_orca_orbitals(args.orca_dir)
    if stale:
        print(f"cleared       : stale SCF guess {stale}")

    if not args.orca:
        p.error("no ORCA executable given. Pass --orca /full/path/to/orca, "
                "or set ORCA_BIN in your environment. ORCA needs the FULL "
                "path for its parallel startup.")
    if not Path(args.orca).is_file():
        p.error(f"no ORCA executable at {args.orca!r}. Check the path or "
                f"$ORCA_BIN; a queued job fails here after the wait.")

    from qmml.orca import ORCAPointCharges, build_keywords
    keywords = build_keywords(args.qm_method, args.qm_basis,
                              args.scf_convergence,
                              extra=(args.grid,) if args.grid else ())
    if not args.qm_basis:
        print("WARNING: --qm-basis is empty; ORCA will use its default basis "
              "(fine for composite methods such as HF-3c, wrong otherwise)")
    blocks = [f"%maxcore {args.maxcore}"]
    if args.nprocs > 1:            # no %pal block for one process
        blocks.insert(0, f"%pal nprocs {args.nprocs} end")
    orca = ORCAPointCharges(
        command=args.orca, orcasimpleinput=keywords,
        orcablocks="\n".join(blocks),
        charge=args.qm_charge, mult=args.qm_mult, directory=args.orca_dir)

    ml_full, ml_core = build_ml_calculator(args), build_ml_calculator(args)

    if args.charge_file:
        provider = FileCharges(args.charge_file)
        q = np.atleast_1d(provider.q)
        if q.ndim != 1 or len(q) != len(atoms):
            p.error(f"--charge-file must hold one charge per atom: got shape "
                    f"{q.shape} for {len(atoms)} atoms")
        print(f"charge file   : sum = {q.sum():+.4f} e")
        print("NOTE: file charges are NOT the ML model's own, so the "
              "electrostatics removed\n      are not exactly those contained "
              "in E_ML. Prefer --ml-model polar.")
    else:
        provider = CalculatorCharges(ml_full, f"MACE-{args.ml_model}")
        if args.ml_model != "polar" and args.pc_scale != 0.0:
            p.error("--ml-model off has no atomic charges, so electrostatic "
                    "embedding is impossible. Use --ml-model polar, supply "
                    "--charge-file, or run mechanically with --pc-scale 0.")
    ml_name = (args.mace_model_file if args.mace_model_file
               else f"MACE-{args.ml_model}"
                    + (f" ({args.polar_model})" if args.ml_model == "polar"
                       else f" ({args.mace_size})"))
    src = "from a file" if args.charge_file else "from the SAME model"
    print(f"ML potential  : {ml_name}")
    if args.pc_scale != 0.0:
        print(f"charges       : {src}")

    try:
        calc = ElectrostaticQMML(
            qm, orca, ml_full, ml_core,
            charge_provider=provider, pc_scale=args.pc_scale,
            pc_cutoff=args.pc_cutoff, zero_charge_indices=zero,
            charge_mode=args.charge_mode, lr_subtraction=args.lr_subtraction,
            molecules=molecules, use_dipoles=not args.no_dipoles,
            dipole_delta=args.dipole_delta,
            charge_response=args.charge_response and args.pc_scale != 0.0,
            core_multipoles=args.core_multipoles,
            skip_vacuum=(args.pc_scale == 1.0 and not args.keep_vacuum
                         and not (args.single_point or args.check_forces
                                  or args.validate_lr)))
    except ValueError as exc:
        p.error(str(exc))
    if calc.skip_vacuum:
        print("QM runs       : one SCF per step, in the charges (at "
              "--pc-scale 1 the vacuum\n                energy cancels; "
              "--keep-vacuum runs it anyway)")
    atoms.calc = calc
    global LAST_CALC, LAST_ATOMS
    LAST_CALC, LAST_ATOMS = calc, atoms

    # --- LR reconstruction validation ---------------------------------
    if args.validate_lr:
        ml_full.get_potential_energy(atoms)      # populate charges
        core_m = None
        if calc.core_multipoles == "core":
            sub = atoms[qm]
            sub.pbc = False
            set_ml_state(sub, args.qm_charge, args.qm_mult)
            core_m = (calc.core_charge_provider.charges(sub),
                      calc.core_charge_provider.dipoles(sub))
        validate_lr_reconstruction(atoms, qm, provider,
                                   use_dipoles=not args.no_dipoles,
                                   delta=args.dipole_delta,
                                   sigma=args.smearing_width,
                                   core_multipoles=core_m)
        return 0

    # --- single point -------------------------------------------------
    if args.single_point:
        e = atoms.get_potential_energy()
        r = calc.info
        EV2KCAL = 23.060548                 # 1 eV in kcal/mol
        print("\nenergy decomposition (Eh)")
        print(f"  E_ML(full)                  {r['e_ml_full'] / Hartree:16.8f}")
        print(f"  E_QM(vac, core)             {r['e_qm_vac'] / Hartree:16.8f}")
        print(f"  QM electrostatics           {r['e_elec_qm'] / Hartree:+16.8f}"
              f"   ({r['e_elec_qm'] * EV2KCAL:+.2f} kcal/mol)")
        print(f"  ML electrostatics removed   {r['e_elec_ml_removed'] / Hartree:+16.8f}"
              f"   ({r['e_elec_ml_removed'] * EV2KCAL:+.2f} kcal/mol)")
        net = r['e_elec_qm'] - r['e_elec_ml_removed']
        scaled = args.pc_scale * net
        print(f"  net embedding (raw)         {net / Hartree:+16.8f}"
              f"   ({net * EV2KCAL:+.2f} kcal/mol)")
        print(f"  net embedding x pc_scale    {scaled / Hartree:+16.8f}"
              f"   ({scaled * EV2KCAL:+.2f} kcal/mol)   <- in TOTAL")
        print(f"  E_ML(QM region, subtracted) "
              f"{-r['e_ml_sub'] / Hartree:+16.8f}")
        print(f"  TOTAL                       {e / Hartree:16.8f}")
        print(f"  embedded atoms              {r['n_point_charges']}"
              f"   (net charge {r['q_env_sum']:+.4f} e)")
        print(f"  point charges in the SCF    {r['n_expanded_charges']}"
              f"   ({'monopoles + dipole pairs' if not args.no_dipoles else 'MONOPOLES ONLY - see --no-dipoles'})")
        check = (r['e_ml_full'] - r['e_ml_sub'] + r['e_qm_vac'] + scaled)
        if abs(check - e) > 1e-8 * max(1.0, abs(e)):
            print(f"  WARNING: terms do not sum to TOTAL "
                  f"({(check - e) / Hartree:+.2e} Eh)")

        if args.pc_scale == 0.0:
            print("\nNOTE: --pc-scale 0, so this IS mechanical embedding; "
                  "the electrostatic\n      terms are zero by construction, "
                  "not by physics.")
        elif r['n_point_charges'] == 0:
            print("\nWARNING: NO point charges were used, so no embedding "
                  "was applied.\n         Every environment atom was "
                  "filtered out by --pc-cutoff /\n         --exclude-radius, "
                  "or all charges are zero. The numbers above are\n"
                  "         mechanical embedding.")
        else:
            print("\nIf the net correction is small compared with the energy "
                  "differences you\ncare about, mechanical embedding was "
                  "adequate.")
        return 0

    # --- force check --------------------------------------------------
    if args.check_forces:
        # probe one core atom and one environment atom carrying a charge
        outside = np.array([i for i in range(len(atoms))
                            if i not in set(qm)], dtype=int)
        if args.pc_scale != 0.0:
            full = atoms.copy()
            set_ml_state(full, fragment_charge(full), calc.system_mult)
            q_probe = calc.embedding_charges(full)
            env_all = calc.environment(atoms, q_probe)
        else:
            env_all = outside
        test = [qm[0]] + ([int(env_all[0])] if len(env_all) else [])
        if len(env_all) == 0:
            if args.pc_scale != 0.0:
                # no environment: the lambda term would be zero
                print(f"\nERROR: --pc-scale {args.pc_scale} was requested "
                      f"but the QM region holds all\n       "
                      f"{len(atoms)} atoms, so there are no embedding "
                      f"charges and the lambda term is\n       "
                      f"identically zero. This would check the MECHANICAL "
                      f"gradient and report\n       it as if the "
                      f"embedding had been verified.\n\n"
                      f"       Use a QM radius that leaves an environment, "
                      f"e.g. --qm-radius 0 to put\n       only the solute "
                      f"in QM, and check that npc > 0 in the output.",
                      file=sys.stderr)
                return 1
            print("note          : the QM region holds every atom, so "
                  "the two ML terms cancel\n                identically "
                  "and this checks the QM gradient and the assembly, "
                  "not\n                the embedding. Use a QM radius "
                  "that leaves an environment.")
        print("\nnumerical force check at two step sizes "
              "(4 ORCA runs per displacement - be patient)")
        d1, d2 = 1e-2, 1e-3
        from qmml.orca import scf_is_tight
        w1, w2, verdict, rows, info = diagnose_forces(
            atoms, calc, test, d_large=d1, d_small=d2,
            scf_tight=scf_is_tight(keywords))
        for i, c, fa, fn in rows:
            print(f"  atom {i:3d} dir {c}: analytic {fa:12.6f}  numerical {fn:12.6f}")
        print(f"\nenergy reproducibility : {info['energy_noise_eV']:.2e} eV "
              f"(measured at fixed geometry)")
        print(f"largest force          : {info['max_force']:.4f} eV/A")
        print(f"max deviation  d={d1:g}  : {w1:.2e} eV/A   "
              f"(noise floor {info['floor_large']:.1e})")
        print(f"max deviation  d={d2:g} : {w2:.2e} eV/A   "
              f"(noise floor {info['floor_small']:.1e})")
        print(f"fit w(d) = A d^2 + B   : A = "
              f"{info['truncation_coeff']:.3g} eV/A^3, "
              f"B = {info['residual']:.2e} eV/A "
              f"({info['residual_frac_fmax'] * 100:.3f}% of max force)")
        print(f"verdict: {verdict}")

        if args.per_term:
            print("\n" + "-" * 70)
            print(f"PER-TERM finite differences at d={d2:g} - the term whose "
                  f"own\ndifference disagrees is the one carrying the "
                  f"residual")
            print("-" * 70)
            rows_t = per_term_force_check(atoms, calc, test, d=d2)
            worst = {}
            for i, c, term, ana, num, dev in rows_t:
                worst[term] = max(worst.get(term, 0.0), dev)
            print(f"  {'term':>16} {'max |analytic - numerical|':>28}")
            for term, dev in sorted(worst.items(), key=lambda kv: -kv[1]):
                flag = "  <-- carries the residual" if dev > 1e-4 else ""
                print(f"  {term:>16} {dev:28.3e} eV/A{flag}")
            print("\n  per coordinate:")
            for i, c, term, ana, num, dev in rows_t:
                if dev > 1e-5:
                    print(f"    atom {i:3d} dir {c}  {term:>16}: "
                          f"analytic {ana:+12.6f}  numerical {num:+12.6f}  "
                          f"dev {dev:.2e}")
        return 0

    # --- constraints --------------------------------------------------
    if args.freeze_beyond is not None:
        d = np.linalg.norm(atoms.positions[:, None, :]
                           - atoms.positions[solute][None, :, :], axis=2).min(axis=1)
        frozen = [i for i in range(len(atoms))
                  if d[i] > args.freeze_beyond and i not in set(qm)]
        atoms.set_constraint(FixAtoms(indices=frozen))
        print(f"frozen        : {len(frozen)} outer atoms")

    # --- molecular dynamics -------------------------------------------
    if args.md:
        return run_md(args, atoms, calc)

    # --- optimize -----------------------------------------------------
    Opt = {"BFGS": BFGS, "LBFGS": LBFGS, "FIRE": FIRE}[args.optimizer]
    # the optimizer restart file holds Hessian history only
    nframes = resume_from_trajectory(atoms, args.traj, args.restart)
    state_file = Path(args.traj).with_suffix(".embedding.npz")
    if nframes:
        print(f"resuming      : {args.traj} has {nframes} frames; continuing "
              f"from the last one")
        if calc.load_embedding_state(
                state_file, len(atoms)):
            print(f"              : reusing the embedding state in {state_file}")

    # append when resuming
    from ase.io.trajectory import Trajectory
    traj = Trajectory(args.traj, "a" if nframes else "w", atoms)
    try:
        opt = Opt(atoms, trajectory=traj, restart=args.restart, logfile="-")
    except Exception as exc:
        reason = exc or type(exc).__name__
        print(f"note          : discarding unreadable restart file ({reason})")
        Path(args.restart).unlink(missing_ok=True)
        opt = Opt(atoms, trajectory=traj, restart=args.restart, logfile="-")

    # saved at every step, so a killed run resumes on the same surface
    opt.attach(calc.save_embedding_state, 1, state_file)
    converged = opt.run(fmax=args.fmax, steps=args.steps)

    if calc.save_embedding_state(state_file):
        print(f"saved         : embedding state -> {state_file}")
    out_xyz = Path(args.traj).with_suffix(".optimized.xyz")
    write(out_xyz, atoms)
    print(f"\nfinal energy  : {atoms.get_potential_energy() / Hartree:.8f} Eh")
    print(f"ORCA runs     : {getattr(calc, 'n_orca_runs', calc.ncalls)} "
          f"in {calc.ncalls} force evaluations")
    print(f"wrote         : {out_xyz} and {args.traj}")
    if not converged:
        fmax_now = np.sqrt((atoms.get_forces() ** 2).sum(axis=1).max())
        print(f"\nNOT CONVERGED: fmax = {fmax_now:.4f} eV/A > {args.fmax} "
              f"after {args.steps} steps.\nRerun the same command to "
              f"continue from the last trajectory frame.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
