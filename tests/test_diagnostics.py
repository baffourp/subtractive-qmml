"""Force-check verdicts, per-term attribution and the residual fit."""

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


class _Harmonic:
    """Harmonic calculator with an exact gradient, optional energy noise
    and an optional force error. Central differences are exact for a
    quadratic, so any deviation comes from the injected noise or error."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, r0, k=2.0, noise=0.0, force_scale=1.0, seed=0,
                 force_offset=0.0):
        self.r0 = np.array(r0, dtype=float)
        self.k, self.noise, self.force_scale = k, noise, force_scale
        self.force_offset = force_offset
        self.rng = np.random.default_rng(seed)
        self.results = {}
        self.calls = 0

    def reset(self):
        self.results = {}

    def _compute(self, atoms):
        d = atoms.positions - self.r0
        e = 0.5 * self.k * float((d ** 2).sum())
        if self.noise:
            e += self.rng.normal(scale=self.noise)    # fresh every call
        self.calls += 1
        f = -self.k * d * self.force_scale
        if self.force_offset:
            f = f + self.force_offset      # constant, d-independent
        self.results = {"energy": e, "forces": f}

    def get_potential_energy(self, atoms=None):
        if atoms is None:
            raise ValueError("needs atoms")
        self._compute(atoms)
        return self.results["energy"]

    def get_forces(self, atoms=None):
        self._compute(atoms)
        return self.results["forces"]

    def get_property(self, name, atoms=None, allow_calculation=True):
        self._compute(atoms)
        return self.results[{"energy": "energy", "free_energy": "energy",
                             "forces": "forces"}[name]]

    def calculation_required(self, *a, **kw):
        return True


class TestForceCheckVerdict(unittest.TestCase):
    """The force check compares the finite-difference deviation with the
    measured noise floor of the energy, so a deviation at that floor is not
    reported as a missing term."""

    def _atoms(self):
        a = load(SMALL)
        a.positions[0] += 0.12          # off the minimum, so forces are real
        return a

    def test_noise_is_measured_not_assumed(self):
        a = self._atoms()
        quiet = _Harmonic(load(SMALL).positions, noise=0.0)
        # not exactly zero: the probe displacement changes the energy slightly
        self.assertLess(qmml_ee.measure_energy_noise(a, quiet), 1e-9)
        loud = _Harmonic(load(SMALL).positions, noise=1e-6)
        eps = qmml_ee.measure_energy_noise(a, loud)
        self.assertGreater(eps, 1e-8)
        self.assertLess(eps, 1e-4)

    def test_noise_estimate_is_not_a_single_sample(self):
        """Four probes give a usable sd across seeds."""
        a = self._atoms()
        got = [qmml_ee.measure_energy_noise(
            a, _Harmonic(load(SMALL).positions, noise=1e-6, seed=s))
            for s in range(8)]
        for g in got:
            self.assertGreater(g, 2e-7, f"sigma badly underestimated: {g:.1e}")
            self.assertLess(g, 5e-6, f"sigma badly overestimated: {g:.1e}")

    def test_exact_gradient_no_noise_is_consistent(self):
        a = self._atoms()
        a.calc = calc = _Harmonic(load(SMALL).positions)
        _, w_small, verdict, _, _ = qmml_ee.diagnose_forces(a, calc, [0])
        self.assertLess(w_small, 1e-9)
        self.assertIn("CONSISTENT", verdict)

    def test_deviation_at_the_noise_floor_is_not_a_missing_term(self):
        """An exact gradient whose finite-difference deviation sits at the
        floor must not be called a missing term, over several seeds.
        """
        verdicts = []
        for seed in range(6):
            a = self._atoms()
            a.calc = calc = _Harmonic(load(SMALL).positions, noise=1e-6,
                                      seed=seed)
            w_large, w_small, verdict, _, info = qmml_ee.diagnose_forces(
                a, calc, [0])
            verdicts.append(verdict)
            self.assertGreater(w_small, 1e-6,
                               "noise should raise the deviation above "
                               "zero, or this test proves nothing")
            self.assertGreater(info["energy_noise_eV"], 0.0)
            self.assertGreater(info["floor_small"], info["floor_large"],
                               "a smaller step must have a HIGHER floor")
        bad = [v for v in verdicts if "MISSING TERM" in v]
        self.assertEqual(bad, [], f"{len(bad)}/6 seeds raised a false "
                                  f"MISSING TERM alarm")

    def test_wrong_gradient_is_caught(self):
        """A 10% error in the forces is reported."""
        a = self._atoms()
        a.calc = calc = _Harmonic(load(SMALL).positions, noise=1e-12,
                                  force_scale=1.10)
        _, w_small, verdict, _, info = qmml_ee.diagnose_forces(a, calc, [0])
        self.assertIn("MISSING TERM", verdict)
        self.assertGreater(w_small, 10 * info["floor_small"])

    def test_residual_fit_recovers_a_known_constant_error(self):
        """A constant force offset on a harmonic reference comes back as B
        in w(d) = A d^2 + B."""
        for offset in (1e-4, 1e-3, 5e-3):
            a = self._atoms()
            a.calc = calc = _Harmonic(load(SMALL).positions, noise=1e-12,
                                      force_offset=offset)
            *_, info = qmml_ee.diagnose_forces(a, calc, [0])
            self.assertAlmostEqual(
                info["residual"], offset, delta=0.05 * offset,
                msg=f"fit did not recover a {offset:g} eV/A constant error")
            self.assertLess(abs(info["truncation_coeff"]), 1e-3,
                            "a harmonic reference has zero truncation, so A "
                            "must come out ~0")

    def test_small_residual_is_distinguished_from_a_missing_term(self):
        """A small residual (here 0.045% of the largest force) reads
        differently from both a clean pass and a missing term."""
        cases = {1e-4: ("CONSISTENT", "small residual"),
                 2e-2: ("MISSING TERM", None)}
        for offset, (want, also) in cases.items():
            a = self._atoms()
            a.calc = calc = _Harmonic(load(SMALL).positions, noise=1e-12,
                                      force_offset=offset)
            *_, verdict, _, info = qmml_ee.diagnose_forces(a, calc, [0])
            self.assertIn(want, verdict,
                          f"offset {offset:g} (={info['residual_frac_fmax']*100:.3f}% "
                          f"of fmax) gave: {verdict[:60]}")
            if also:
                self.assertIn(also, verdict)

    def test_info_reports_the_force_scale(self):
        a = self._atoms()
        a.calc = calc = _Harmonic(load(SMALL).positions)
        *_, info = qmml_ee.diagnose_forces(a, calc, [0])
        for key in ("energy_noise_eV", "floor_large", "floor_small",
                    "max_force", "ratio"):
            self.assertIn(key, info)
        self.assertGreater(info["max_force"], 0.0)


# ---------------------------------------------------------------------------


class _TwoTerm:
    """E = E_a + E_b with independently controllable analytic forces, so a
    deliberate error can be planted in ONE term."""

    def __init__(self, r0, bad_scale=1.0):
        self.r0 = np.array(r0, float)
        self.bad = bad_scale
        self.info = {}
        self.results = {}

    def reset(self):
        self.results = {}

    def _c(self, atoms):
        d = atoms.positions - self.r0
        e_a = 0.5 * 2.0 * float((d ** 2).sum())
        e_b = 0.5 * 0.5 * float((d ** 2).sum())
        f_a = -2.0 * d
        f_b = -0.5 * d * self.bad
        self.info = {"e_ml_full": e_a, "e_ml_sub": 0.0, "e_qm_vac": e_b,
                     "f_terms": {"ml_full": f_a,
                                 "ml_core": np.zeros_like(d),
                                 "qm_vac": f_b}}
        self.results = {"energy": e_a + e_b, "forces": f_a + f_b}

    def get_potential_energy(self, atoms=None):
        self._c(atoms)
        return self.results["energy"]

    def get_property(self, name, atoms=None, allow_calculation=True):
        self._c(atoms)
        return self.results["energy" if name != "forces" else "forces"]

    def calculation_required(self, *a, **k):
        return True


class TestPerTermForceCheck(unittest.TestCase):
    """The per-term check attributes a residual to a single energy term."""

    def _worst(self, bad):
        a = load(SMALL)
        a.positions[0] += 0.1
        a.calc = c = _TwoTerm(load(SMALL).positions, bad_scale=bad)
        rows = qmml_ee.per_term_force_check(a, c, [0], d=1e-4)
        worst = {}
        for i, k, term, ana, num, dev in rows:
            worst[term] = max(worst.get(term, 0.0), dev)
        return worst

    def test_correct_terms_all_agree(self):
        for term, dev in self._worst(1.0).items():
            self.assertLess(dev, 1e-9,
                            f"{term} disagrees with its own energy even "
                            f"though the force is exact")

    def test_a_wrong_term_is_named_and_the_others_are_not(self):
        worst = self._worst(1.15)
        self.assertGreater(worst["qm_vac"], 1e-3,
                           "the planted 15% error was not detected")
        for term in ("ml_full", "ml_core"):
            self.assertLess(worst[term], 1e-9,
                            f"{term} was blamed for an error planted in "
                            f"qm_vac - the attribution is useless if it "
                            f"smears across terms")

    def test_every_term_is_covered(self):
        """Every term in f_terms has an energy in the map."""
        import inspect
        src = inspect.getsource(qmml_ee.per_term_force_check)
        for term in ("ml_full", "ml_core", "qm_vac", "lambda_qm_elec",
                     "lambda_ml_lr"):
            self.assertIn(term, src, f"{term} has no energy mapping")


# ---------------------------------------------------------------------------


class TestResidualFitHelper(unittest.TestCase):
    """The w(d) = A d^2 + B fit in qmml.geometry."""

    def test_matches_diagnose_forces_decomposition(self):
        for a_true, b_true in [(20.0, 5e-4), (0.0, 1e-3), (100.0, 0.0)]:
            d1, d2 = 1e-2, 1e-3
            w1 = a_true * d1 ** 2 + b_true
            w2 = a_true * d2 ** 2 + b_true
            a, b = geom.fit_residual(w1, w2, d1, d2)
            self.assertAlmostEqual(a, a_true, places=6)
            self.assertAlmostEqual(b, b_true, places=9)

    def test_residual_is_clamped_at_zero(self):
        a, b = geom.fit_residual(1e-3, 2e-3, 1e-2, 1e-3)
        self.assertGreaterEqual(b, 0.0,
                                "a negative residual is meaningless and "
                                "would print as one")


# ---------------------------------------------------------------------------


class TestEnvironmentIndices(unittest.TestCase):
    """environment_indices builds the same shell as the calculator."""

    def setUp(self):
        self.atoms = load(CLUSTER)
        self.mols = qmml_cluster.find_molecules(self.atoms)
        self.solute = max(self.mols, key=len)
        self.qm = qmml_cluster.select_qm_region(self.atoms, self.solute, 3.5,
                                                self.mols)
        self.q = np.full(len(self.atoms), 0.01)

    def test_shell_excludes_the_qm_region(self):
        env = qmml_ee.environment_indices(self.atoms, self.qm, self.q,
                                          molecules=self.mols,
                                          pc_cutoff=12.0)
        self.assertFalse(set(env) & set(self.qm))

    def test_shell_holds_whole_molecules(self):
        env = set(qmml_ee.environment_indices(self.atoms, self.qm, self.q,
                                              molecules=self.mols,
                                              pc_cutoff=4.5))
        for m in self.mols:
            inter = env & set(m)
            self.assertIn(len(inter), (0, len(m)),
                          "a partial molecule leaves the shell charged")

    def test_zero_charges_are_dropped(self):
        q = self.q.copy()
        q[:] = 0.0
        env = qmml_ee.environment_indices(self.atoms, self.qm, q,
                                          molecules=self.mols,
                                          pc_cutoff=12.0)
        self.assertEqual(len(env), 0,
                         "an atom with no charge contributes no embedding")

    def test_cutoff_is_monotone(self):
        sizes = [len(qmml_ee.environment_indices(
            self.atoms, self.qm, self.q, molecules=self.mols, pc_cutoff=r))
            for r in (4.0, 6.0, 12.0, 50.0)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(sizes[-1], len(self.atoms) - len(self.qm),
                         "a cutoff past the cluster embeds everything else")

    def test_calculator_uses_the_same_selection(self):
        """The calculator uses the same selection."""
        calc = qmml_ee.ElectrostaticQMML(
            self.qm, None, None, None, molecules=self.mols, pc_cutoff=6.0)
        np.testing.assert_array_equal(
            calc.environment(self.atoms, self.q),
            qmml_ee.environment_indices(self.atoms, self.qm, self.q,
                                        molecules=self.mols, pc_cutoff=6.0))


class _FakeInfo:
    def __init__(self, info):
        self.info = info


class TestDipoleDeltaScan(unittest.TestCase):
    """The delta scan's verdicts, driven by stubbed energies: no ORCA."""

    DELTAS = [0.1, 0.2, 0.4]

    def _run(self, e_qm, e_ml, fixed=None):
        """Feed one (e_qm, e_ml) pair per delta, in eV."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "scan_dipole_delta", SCRIPTS / "scan_dipole_delta.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        fixed = fixed if fixed is not None else [-100.0] * len(self.DELTAS)
        seq = iter(zip(e_qm, e_ml, fixed))

        def fake_main(argv):
            q, m, f = next(seq)
            qmml_ee.LAST_CALC = _FakeInfo({
                "e_elec_qm": q, "e_elec_ml_removed": m,
                "e_ml_full": f, "e_ml_sub": 0.0, "e_qm_vac": 0.0,
                "n_point_charges": 12, "n_expanded_charges": 24})
            return 0

        original_main, original_calc = qmml_ee.main, getattr(
            qmml_ee, "LAST_CALC", None)
        qmml_ee.main = fake_main
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                with redirect_stdout(buf):
                    rc = mod.main([
                        "--structure", str(SMALL), "--orca", sys.executable,
                        "--deltas", *[str(d) for d in self.DELTAS],
                        "--out", str(Path(tmp) / "scan.csv")])
            finally:
                qmml_ee.main = original_main
                if original_calc is not None:
                    qmml_ee.LAST_CALC = original_calc
        return rc, buf.getvalue()

    def test_flat_scan_is_called_flat(self):
        rc, out = self._run([-1.0, -1.0, -1.0], [-0.5, -0.5, -0.5])
        self.assertEqual(rc, 0)
        self.assertIn("FLAT", out)

    def test_drift_above_the_tolerance_is_reported(self):
        """0.1 eV is 2.3 kcal/mol, well past the 0.5 default."""
        rc, out = self._run([-1.0, -1.05, -1.1], [-0.5, -0.5, -0.5])
        self.assertEqual(rc, 0)
        self.assertIn("DELTA-DEPENDENT", out)

    def test_qm_drift_beyond_the_classical_drift_is_named(self):
        rc, out = self._run([-1.0, -1.05, -1.1], [-0.5, -0.502, -0.504])
        self.assertIn("overpolarization", out)

    def test_matched_drift_is_not_called_overpolarization(self):
        rc, out = self._run([-1.0, -1.05, -1.1], [-0.5, -0.55, -0.60])
        self.assertIn("drift together", out)
        self.assertNotIn("more than the classical sum", out,
                         "equal drifts must not be attributed to the density")
        self.assertIn("conservative", out,
                      "the one-sided nature of the bound must be stated")

    def test_a_moving_fixed_term_invalidates_the_scan(self):
        """E_ML and E_QM(vacuum) cannot depend on delta; if they moved,
        something else changed between runs."""
        rc, out = self._run([-1.0, -1.0, -1.0], [-0.5, -0.5, -0.5],
                            fixed=[-100.0, -100.01, -100.0])
        self.assertEqual(rc, 1)
        self.assertIn("INVALID", out)

    def test_csv_matches_the_table(self):
        import csv
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "scan_dipole_delta", SCRIPTS / "scan_dipole_delta.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        seq = iter([(-1.0, -0.5), (-1.02, -0.5), (-1.04, -0.5)])

        def fake_main(argv):
            q, m = next(seq)
            qmml_ee.LAST_CALC = _FakeInfo({
                "e_elec_qm": q, "e_elec_ml_removed": m,
                "e_ml_full": -100.0, "e_ml_sub": 0.0, "e_qm_vac": 0.0,
                "n_point_charges": 12, "n_expanded_charges": 24})
            return 0

        original = qmml_ee.main
        qmml_ee.main = fake_main
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scan.csv"
            try:
                with redirect_stdout(io.StringIO()):
                    mod.main(["--structure", str(SMALL), "--orca",
                              sys.executable, "--deltas", "0.1", "0.2", "0.4",
                              "--out", str(out)])
            finally:
                qmml_ee.main = original
            rows = list(csv.DictReader(out.open()))
        self.assertEqual([r["delta"] for r in rows], ["0.1", "0.2", "0.4"])
        self.assertAlmostEqual(float(rows[0]["net"]) if "net" in rows[0]
                               else float(rows[0]["net_kcal"]),
                               -0.5 * 23.060548, places=4)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
