"""With the charge-response term, live-charge forces are the energy's
gradient. Stand-ins replace ORCA (closed-form energy in point charges,
nonlinear in the charges) and MACE-POLAR (smooth position-dependent
monopoles and dipoles); the calculator's own code paths are tested.
"""

import unittest

import numpy as np
from ase import Atoms

from qmml import embedding as qmml_ee

KE = qmml_ee.KE


class StandInQM:
    """E = E_vac(R) + KE sum z_c Q_k / r_ck - alpha/2 |F(R_0)|^2
    (the last term polarizes one site, so dE/dQ depends on the charges)."""

    def __init__(self, z, alpha=0.3):
        self.z = np.asarray(z, float)
        self.alpha = alpha
        self.charge, self.mult = 0, 1
        self.pc_pos = np.zeros((0, 3))
        self.pc_q = np.zeros(0)
        self.results = {}

    def set_point_charges(self, positions, charges):
        self.pc_pos = np.asarray(positions, float)
        self.pc_q = np.asarray(charges, float)

    def _evaluate(self, atoms):
        R = atoms.positions
        e = 0.5 * np.sum((R - R.mean(axis=0)) ** 2)        # E_vac
        f = -(R - R.mean(axis=0))
        f_pc = np.zeros_like(self.pc_pos)
        if len(self.pc_q):
            d = R[:, None, :] - self.pc_pos[None, :, :]     # (c, k, 3)
            r = np.linalg.norm(d, axis=2)
            zq = KE * self.z[:, None] * self.pc_q[None, :]
            e += np.sum(zq / r)
            pair = (zq / r**3)[..., None] * d
            f += pair.sum(axis=1)
            f_pc -= pair.sum(axis=0)
            # polarization of site 0
            d0, r0 = d[0], r[0]
            field = KE * np.sum((self.pc_q / r0**3)[:, None] * d0, axis=0)
            e -= 0.5 * self.alpha * field @ field
            for k in range(len(self.pc_q)):
                jac = (np.eye(3) / r0[k]**3
                       - 3 * np.outer(d0[k], d0[k]) / r0[k]**5)
                g = self.alpha * KE * self.pc_q[k] * jac @ field
                f[0] += g
                f_pc[k] -= g
        self.results = {"energy": e, "forces": f, "pc_forces": f_pc}
        self._atoms = atoms.copy()

    def get_potential_energy(self, atoms):
        self._evaluate(atoms)
        return self.results["energy"]

    def get_forces(self, atoms):
        self._evaluate(atoms)
        return self.results["forces"]

    def potential_at(self, points):
        R = self._atoms.positions
        d = R[:, None, :] - points[None, :, :]
        r = np.linalg.norm(d, axis=2)
        v = KE * np.sum(self.z[:, None] / r, axis=0)
        d0, r0 = d[0], r[0]
        field = KE * np.sum((self.pc_q / r0**3)[:, None] * d0, axis=0)
        v -= self.alpha * KE * (d0 / r0[:, None]**3) @ field
        return v


class StandInML:
    """A pair potential with exact forces; it carries no charges."""

    def __init__(self):
        self.results = {}

    def get_potential_energy(self, atoms):
        R = atoms.positions
        d = R[:, None, :] - R[None, :, :]
        r2 = (d ** 2).sum(axis=2)
        w = np.exp(-r2 / 4.0)
        np.fill_diagonal(w, 0.0)
        self.results = {"energy": 0.5 * w.sum(),
                        "forces": 0.5 * (w[..., None] * d).sum(axis=1)}
        return self.results["energy"]

    def get_forces(self, atoms):
        self.get_potential_energy(atoms)
        return self.results["forces"]


class StandInCharges:
    """Monopoles and dipoles that depend smoothly on every position."""

    def __init__(self, c, p):
        self.c, self.p = np.asarray(c, float), p

    def _multipoles(self, R):
        d = R[:, None, :] - R[None, :, :]
        w = np.exp(-(d ** 2).sum(axis=2) / 3.0)
        np.fill_diagonal(w, 0.0)
        q = self.c * np.tanh(w.sum(axis=1))
        mu = self.p * (w[..., None] * d).sum(axis=1)
        return q, mu

    def charges(self, atoms):
        return self._multipoles(atoms.positions)[0]

    def dipoles(self, atoms):
        return self._multipoles(atoms.positions)[1]

    def response_forces(self, atoms, weights, h=1e-6):
        R0 = atoms.positions.copy()
        out = []
        for g, hm in weights:
            f = np.zeros_like(R0)
            for a in range(len(R0)):
                for c in range(3):
                    val = []
                    for s in (+1, -1):
                        R = R0.copy()
                        R[a, c] += s * h
                        q, mu = self._multipoles(R)
                        val.append(g @ q + (0.0 if hm is None
                                            else np.sum(hm * mu)))
                    f[a, c] = -(val[0] - val[1]) / (2 * h)
            out.append(f)
        return out


def system():
    rng = np.random.default_rng(7)
    core = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.4, 1.0, 0.0]])
    mols = [core]
    for centre in ([3.2, 0.5, 0.4], [-1.5, -2.8, 0.9], [0.3, 1.2, 3.4]):
        mols.append(np.asarray(centre) + rng.normal(0, 0.5, (3, 3)))
    atoms = Atoms("OHH" * 4, positions=np.vstack(mols))
    molecules = [list(range(3 * i, 3 * i + 3)) for i in range(4)]
    return atoms, molecules


def build(response, mode="live", lam=1.0, skip_vacuum=False,
          core="system"):
    """core='core' takes the core's multipoles in E_perm^class from a
    second charge model evaluated on the core alone, as ML(C) does."""
    atoms, molecules = system()
    core_provider = (StandInCharges(c=[-0.7, 0.35, 0.35], p=0.08)
                     if core == "core" else None)
    calc = qmml_ee.ElectrostaticQMML(
        [0, 1, 2], StandInQM(z=[-0.6, 0.3, 0.3]), StandInML(), StandInML(),
        charge_provider=StandInCharges(c=[-0.8, 0.4, 0.4] * 4, p=0.05),
        pc_scale=lam, molecules=molecules, charge_mode=mode,
        charge_response=response, skip_vacuum=skip_vacuum,
        core_multipoles=core, core_charge_provider=core_provider,
        verbose=False)
    atoms.calc = calc
    return atoms, calc


def fd_error(atoms, h=1e-5):
    f = atoms.get_forces().copy()
    base = atoms.positions.copy()
    worst = 0.0
    for a in range(len(atoms)):
        for c in range(3):
            e = []
            for s in (+1, -1):
                atoms.positions = base.copy()
                atoms.positions[a, c] += s * h
                e.append(atoms.get_potential_energy())
            worst = max(worst, abs(-(e[0] - e[1]) / (2 * h) - f[a, c]))
    atoms.positions = base
    return worst, float(np.abs(f).max())


class TestChargeResponse(unittest.TestCase):

    def test_live_forces_miss_the_term_without_it(self):
        atoms, _ = build(response=False)
        err, fmax = fd_error(atoms)
        self.assertGreater(err, 1e-3 * fmax,
                           "the stand-in charges should respond visibly")

    def test_response_makes_live_forces_exact(self):
        for lam in (1.0, 0.4):
            atoms, calc = build(response=True, lam=lam)
            err, fmax = fd_error(atoms)
            self.assertLess(err, 1e-6, f"lambda={lam}: {err:.2e} eV/A")
            self.assertGreater(calc.info["f_response_max"], 1e-3)

    def test_vacuum_skipped_path_is_exact(self):
        # lambda = 1: one SCF, in the charges
        atoms, calc = build(response=True, lam=1.0, skip_vacuum=True)
        err, _ = fd_error(atoms)
        self.assertTrue(calc.info["vacuum_skipped"])
        self.assertLess(err, 1e-6)

    def test_energy_only_call_leaves_no_incomplete_forces(self):
        atoms, calc = build(response=True)
        atoms.get_potential_energy()
        self.assertNotIn("forces", calc.results)
        f_after = atoms.get_forces().copy()
        ref, _ = build(response=True)
        np.testing.assert_allclose(f_after, ref.get_forces(), atol=1e-12)

    def test_each_lambda_piece_is_exact(self):
        atoms, calc = build(response=True, lam=0.7)
        rows = qmml_ee.per_term_force_check(atoms, calc, range(len(atoms)),
                                            d=1e-5)
        worst = max(dev for *_, dev in rows)
        self.assertLess(worst, 1e-6)

    def test_static_mode_refuses_the_response(self):
        with self.assertRaises(ValueError):
            build(response=True, mode="static")


class TestCoreMultipolesFromCore(unittest.TestCase):
    """E_perm^class with the isolated core's multipoles (ML(C))."""

    def test_response_makes_live_forces_exact(self):
        for lam in (1.0, 0.4):
            atoms, calc = build(response=True, lam=lam, core="core")
            err, _ = fd_error(atoms)
            self.assertEqual(calc.info["core_multipoles"], "core")
            self.assertLess(err, 1e-6, f"lambda={lam}: {err:.2e} eV/A")

    def test_vacuum_skipped_path_is_exact(self):
        atoms, calc = build(response=True, skip_vacuum=True, core="core")
        err, _ = fd_error(atoms)
        self.assertLess(err, 1e-6)

    def test_each_lambda_piece_is_exact(self):
        atoms, calc = build(response=True, lam=0.7, core="core")
        rows = qmml_ee.per_term_force_check(atoms, calc, range(len(atoms)),
                                            d=1e-5)
        self.assertLess(max(dev for *_, dev in rows), 1e-6)

    def test_energy_changes_only_by_the_classical_term(self):
        a_sys, c_sys = build(response=False, core="system")
        a_core, c_core = build(response=False, core="core")
        e_sys, e_core = (a_sys.get_potential_energy(),
                         a_core.get_potential_energy())
        # same QM side; only E_perm^class differs
        self.assertAlmostEqual(c_sys.info["e_elec_qm"],
                               c_core.info["e_elec_qm"], places=12)
        expect = -(c_core.info["e_elec_ml_removed"]
                   - c_sys.info["e_elec_ml_removed"])
        self.assertAlmostEqual(e_core - e_sys, expect, places=10)
        # and the classical term uses the core provider's multipoles
        atoms, _ = system()
        sub = atoms[[0, 1, 2]]
        prov = c_core.core_charge_provider
        cp, cq, _ = qmml_ee.expand_multipoles(
            sub.positions, prov.charges(sub), prov.dipoles(sub), 0.1)
        env = c_core.env_fixed
        q_all = c_core.charge_provider.charges(atoms)
        mu_all = c_core.charge_provider.dipoles(atoms)
        ep, eq, _ = qmml_ee.expand_multipoles(
            atoms.positions[env], q_all[env], mu_all[env], 0.1)
        self.assertAlmostEqual(qmml_ee.coulomb_interaction(cp, cq, ep, eq)[0],
                               c_core.info["e_elec_ml_removed"], places=12)

    def test_static_mode_freezes_the_core_multipoles(self):
        atoms, calc = build(response=False, mode="static", core="core")
        atoms.get_potential_energy()
        q0 = calc.qc_fixed.copy()
        atoms.positions[1] += [0.05, -0.03, 0.02]
        atoms.get_potential_energy()
        np.testing.assert_array_equal(calc.qc_fixed, q0)
        err, _ = fd_error(atoms)
        self.assertLess(err, 1e-6)

    def test_default_with_model_charges_is_core(self):
        ml_full, ml_core = StandInML(), StandInML()
        calc = qmml_ee.ElectrostaticQMML(
            [0, 1, 2], StandInQM(z=[-0.6, 0.3, 0.3]), ml_full, ml_core,
            charge_provider=qmml_ee.CalculatorCharges(ml_full),
            verbose=False)
        self.assertEqual(calc.core_multipoles, "core")
        self.assertIs(calc.core_charge_provider.calc, ml_core)

    def test_file_charges_cannot_use_core(self):
        atoms, molecules = system()
        with self.assertRaises(ValueError):
            qmml_ee.ElectrostaticQMML(
                [0, 1, 2], StandInQM(z=[-0.6, 0.3, 0.3]), StandInML(),
                StandInML(), charges=np.zeros(len(atoms)),
                core_multipoles="core", verbose=False)


class TestExpansionVJP(unittest.TestCase):
    """dE/dmu through the expansion, checked on an arbitrary function."""

    def test_matches_finite_difference(self):
        rng = np.random.default_rng(3)
        R = rng.normal(0, 2, (4, 3))
        q = rng.normal(0, 0.5, 4)
        mu = rng.normal(0, 0.3, (4, 3))
        target = rng.normal(0, 3, (5, 3))

        def energy(mu_):
            pos, Q, _ = qmml_ee.expand_multipoles(R, q, mu_, 0.1)
            r = np.linalg.norm(pos[:, None] - target[None], axis=2)
            return np.sum(Q[:, None] / r) + 0.1 * np.sum(Q**2 * pos[:, 0])

        pos, Q, _ = qmml_ee.expand_multipoles(R, q, mu, 0.1)
        r = np.linalg.norm(pos[:, None] - target[None], axis=2)
        phi = (1 / r).sum(axis=1) + 0.2 * Q * pos[:, 0]
        d = pos[:, None] - target[None]
        g = -(Q[:, None, None] * d / r[..., None]**3).sum(axis=1)
        g[:, 0] += 0.1 * Q**2
        _, d_mu = qmml_ee.multipole_expansion_vjp(q, mu, 0.1, phi, g)
        h = 1e-6
        for a in range(4):
            for c in range(3):
                m1, m2 = mu.copy(), mu.copy()
                m1[a, c] += h
                m2[a, c] -= h
                num = (energy(m1) - energy(m2)) / (2 * h)
                self.assertAlmostEqual(d_mu[a, c], num, places=5)


if __name__ == "__main__":
    unittest.main()
