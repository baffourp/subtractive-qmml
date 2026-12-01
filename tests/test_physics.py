"""Multipole expansion and the Coulomb kernels."""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import Trajectory
from ase.units import Bohr, Hartree

from qmml import cluster as qmml_cluster
from qmml import embedding as qmml_ee
from qmml import geometry as geom
from qmml import orca as orca_pc
from helpers import CLUSTER, DATA, MDSTART, ROOT, SCRIPTS, SMALL, load


class TestMultipoles(unittest.TestCase):
    """Expansion of atomic dipoles into point charges."""

    def test_expansion_preserves_charge_and_dipole(self):
        rng = np.random.default_rng(0)
        pos = rng.normal(scale=3.0, size=(6, 3))
        q = rng.normal(scale=0.3, size=6)
        q -= q.mean()                                  # neutral input
        mu = rng.normal(scale=0.2, size=(6, 3))
        delta = 0.05
        p, qq, owner = qmml_ee.expand_multipoles(pos, q, mu, delta=delta)

        self.assertEqual(len(p), len(qq))
        self.assertEqual(len(owner), len(qq))
        self.assertTrue(set(np.unique(owner)) <= set(range(6)),
                        "every charge must be owned by a real atom, or the "
                        "point-charge forces are scattered to the wrong "
                        "atoms")
        self.assertAlmostEqual(qq.sum(), q.sum(), places=10,
                               msg="the dipole pairs are neutral, so the "
                                   "expansion must not change total charge")
        # dipole about the origin
        d_in = (q[:, None] * pos).sum(0) + mu.sum(0)
        d_out = (qq[:, None] * p).sum(0)
        np.testing.assert_allclose(d_out, d_in, atol=1e-8,
                                   err_msg="expanded charges must reproduce "
                                           "the input dipole exactly")

    def test_zero_dipole_adds_no_charges(self):
        pos = np.zeros((3, 3))
        pos[1, 0] = 1.0
        pos[2, 1] = 1.0
        q = np.array([0.1, -0.2, 0.1])
        p, qq, owner = qmml_ee.expand_multipoles(pos, q, np.zeros((3, 3)))
        self.assertEqual(len(qq), 3,
                         "with no dipoles the expansion must reduce to the "
                         "monopoles, so --no-dipoles costs nothing")


# ---------------------------------------------------------------------------


class TestCoulomb(unittest.TestCase):
    """`coulomb_interaction` returns (energy, forces_a, forces_b)."""

    def test_bare_kernel_is_proportional_to_sum_qq_over_r(self):
        rng = np.random.default_rng(1)
        pa, pb = rng.normal(size=(4, 3)) * 4, rng.normal(size=(5, 3)) * 4 + 8
        qa, qb = rng.normal(size=4), rng.normal(size=5)
        got = qmml_ee.coulomb_interaction(pa, qa, pb, qb)[0]
        ref = sum(qa[i] * qb[j] / np.linalg.norm(pa[i] - pb[j])
                  for i in range(4) for j in range(5))
        k = got / ref
        self.assertAlmostEqual(k, qmml_ee.KE, places=10,
                               msg="the prefactor must be the Coulomb "
                                   "constant in eV*A/e^2; a wrong constant "
                                   "scales every embedding term silently")

    def test_bare_forces_are_the_exact_gradient(self):
        """The energy path calls the kernel with sigma=None, so these
        forces enter the total gradient and must be exact."""
        rng = np.random.default_rng(7)
        pa = rng.normal(size=(3, 3)) * 2
        pb = rng.normal(size=(4, 3)) * 2 + 6
        qa, qb = rng.normal(size=3), rng.normal(size=4)
        _, fa, _ = qmml_ee.coulomb_interaction(pa, qa, pb, qb)
        d = 1e-6
        for i in range(len(pa)):
            for c in range(3):
                pp, pm = pa.copy(), pa.copy()
                pp[i, c] += d
                pm[i, c] -= d
                ep = qmml_ee.coulomb_interaction(pp, qa, pb, qb)[0]
                em = qmml_ee.coulomb_interaction(pm, qa, pb, qb)[0]
                self.assertAlmostEqual(
                    fa[i, c], -(ep - em) / (2 * d), places=4,
                    msg=f"analytic force on a[{i}][{c}] disagrees with "
                        f"finite differences")

    def test_smearing_weakens_and_converges_to_bare(self):
        pa = np.array([[0.0, 0.0, 0.0]])
        pb = np.array([[6.0, 0.0, 0.0]])
        qa, qb = np.array([1.0]), np.array([-1.0])
        bare = qmml_ee.coulomb_interaction(pa, qa, pb, qb)[0]
        tight = qmml_ee.coulomb_interaction(pa, qa, pb, qb, sigma=0.01)[0]
        wide = qmml_ee.coulomb_interaction(pa, qa, pb, qb, sigma=3.0)[0]
        self.assertAlmostEqual(tight, bare, places=6,
                               msg="erf damping -> 1 as sigma -> 0")
        self.assertLess(abs(wide), abs(bare),
                        "smearing must weaken the interaction")

    def test_energy_path_uses_the_bare_kernel(self):
        """ElectrostaticQMML.calculate calls the kernel without sigma (the
        smeared branch's forces are approximate)."""
        import inspect
        src = inspect.getsource(qmml_ee.ElectrostaticQMML.calculate)
        self.assertIn("coulomb_interaction", src)
        for line in src.splitlines():
            if "coulomb_interaction(" in line:
                tail = src.split(line, 1)[1][:400]
                self.assertNotIn("sigma=", line + tail.split(")")[0],
                                 "smeared kernel reached the energy path")

    def test_symmetry(self):
        rng = np.random.default_rng(2)
        pa, pb = rng.normal(size=(3, 3)), rng.normal(size=(3, 3)) + 5
        qa, qb = rng.normal(size=3), rng.normal(size=3)
        self.assertAlmostEqual(
            qmml_ee.coulomb_interaction(pa, qa, pb, qb)[0],
            qmml_ee.coulomb_interaction(pb, qb, pa, qa)[0], places=10)

    def test_coincident_atoms_rejected(self):
        p = np.zeros((1, 3))
        with self.assertRaises(ValueError):
            qmml_ee.coulomb_interaction(p, np.array([1.0]), p.copy(),
                                        np.array([1.0]))


# ---------------------------------------------------------------------------



class TestChargeSummary(unittest.TestCase):
    """Charge-model inspection: quantities with known answers."""

    DECANE = DATA / "decane.xyz"
    BOX = DATA / "decane_water.xyz"

    def test_centrosymmetry_detection(self):
        d = load(self.DECANE)
        self.assertTrue(qmml_ee.is_centrosymmetric(d.positions, d.numbers),
                        "all-anti decane has an inversion center at the "
                        "midpoint of the central C-C bond")
        w = Atoms("OHH", positions=[[0, 0, 0], [0.76, 0.59, 0],
                                    [-0.76, 0.59, 0]])
        self.assertFalse(qmml_ee.is_centrosymmetric(w.positions, w.numbers))

    def test_centrosymmetry_is_not_fooled_by_a_small_distortion(self):
        d = load(self.DECANE)
        pos = d.positions.copy()
        pos[0] += [0.01, 0.0, 0.0]
        self.assertFalse(
            qmml_ee.is_centrosymmetric(pos, d.numbers),
            "a 0.01 A displacement is ten times the tolerance and must "
            "break the match, or the check would pass on anything")

    def test_centrosymmetry_ignores_element_identity_mismatch(self):
        """Two atoms in inversion-related positions do not make a pair
        unless they are the same element."""
        a = Atoms("CO", positions=[[-1.0, 0, 0], [1.0, 0, 0]])
        self.assertFalse(qmml_ee.is_centrosymmetric(a.positions, a.numbers))

    def test_dipole_of_a_known_pair(self):
        """+-1 e separated by 1 A is 1 e*A, which is 4.8032 D."""
        pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
        d = qmml_ee.fragment_dipole(pos, [-1.0, 1.0])
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0, places=12)
        self.assertAlmostEqual(
            float(np.linalg.norm(d)) * qmml_ee.EANG_TO_DEBYE, 4.803204,
            places=5)

    def test_atomic_dipoles_add_to_the_monopole_dipole(self):
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        mu = np.array([[0.0, 0.3, 0.0], [0.0, 0.3, 0.0]])
        d = qmml_ee.fragment_dipole(pos, [0.0, 0.0], mu)
        np.testing.assert_allclose(d, [0.0, 0.6, 0.0], atol=1e-12)

    def test_summary_of_the_contact_box(self):
        box = load(self.BOX)
        mols = qmml_cluster.find_molecules(box)
        q = np.zeros(len(box))
        mu = np.zeros((len(box), 3))
        mu[:, 2] = 0.05
        s = qmml_ee.summarise_charges(box, mols, q, mu, delta=0.1)
        self.assertEqual(len(s["fragments"]), 12, "4 decanes and 8 waters")
        self.assertEqual(sorted(s["by_element"]), ["C", "H", "O"])
        self.assertEqual(s["expansion"]["n_extra"], 2 * len(box),
                         "every nonzero atomic dipole becomes two charges")
        self.assertAlmostEqual(s["expansion"]["max_abs_q"], 0.5, places=9,
                               msg="|mu| / delta = 0.05 / 0.1")
        self.assertTrue(any(f["centrosymmetric"] for f in s["fragments"]),
                        "the decanes in the box keep their inversion center")

    def test_summary_reports_a_charged_fragment(self):
        box = load(self.DECANE)
        mols = qmml_cluster.find_molecules(box)
        q = np.zeros(len(box))
        q[0] = 0.25
        s = qmml_ee.summarise_charges(box, mols, q)
        self.assertAlmostEqual(s["total_charge"], 0.25)
        self.assertAlmostEqual(s["fragments"][0]["net"], 0.25)

    @staticmethod
    def _run_script(atoms_path, q, dc):
        """Drive the checker with a stubbed model and capture its output."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "check_ml_charges", SCRIPTS / "check_ml_charges.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        class Stub:
            results = {"charges": q, "density_coefficients": dc}

        original = qmml_ee.build_ml_calculator
        qmml_ee.build_ml_calculator = lambda args: Stub()
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                rc = mod.main(["--structure", str(atoms_path)])
        finally:
            qmml_ee.build_ml_calculator = original
        return rc, buf.getvalue()

    def test_script_passes_a_sane_model(self):
        d = load(self.DECANE)
        q = np.where(d.numbers == 6, -0.18, 0.0818181818)
        q -= q.mean()
        dc = np.zeros((len(d), 4))
        dc[:, 0] = q
        rc, out = self._run_script(self.DECANE, q, dc)
        self.assertEqual(rc, 0, out)
        self.assertIn("centrosymmetric", out)
        self.assertNotIn("[FAIL]", out)

    def test_script_fails_a_charged_fragment(self):
        d = load(self.DECANE)
        q = np.zeros(len(d))
        q[0] = 0.5
        dc = np.zeros((len(d), 4))
        dc[:, 0] = q
        rc, out = self._run_script(self.DECANE, q, dc)
        self.assertEqual(rc, 1)
        self.assertIn("[FAIL]", out)

    def test_script_fails_a_broken_dipole_on_a_symmetric_molecule(self):
        """A dipole on a centrosymmetric molecule is reported."""
        d = load(self.DECANE)
        q = np.zeros(len(d))
        dc = np.zeros((len(d), 4))
        dc[0, 3] = 0.3                       # x component on one atom only
        rc, out = self._run_script(self.DECANE, q, dc)
        self.assertEqual(rc, 1)
        self.assertIn("out of domain", out)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
