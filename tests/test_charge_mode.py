"""Live and static charge modes: what a restart carries over."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from qmml import embedding as qmml_ee


def bare(mode, core_multipoles="core"):
    """The calculator's embedding state alone, without ORCA or a model."""
    calc = object.__new__(qmml_ee.ElectrostaticQMML)
    calc.charge_mode = mode
    calc.q_fixed = calc.mu_fixed = calc.env_fixed = None
    calc.qc_fixed = calc.muc_fixed = None
    calc.qm_indices = [0, 1, 2]
    calc.core_multipoles = core_multipoles
    return calc


class TestEmbeddingState(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "run.embedding.npz"

    def tearDown(self):
        self.tmp.cleanup()

    def test_live_run_keeps_membership_not_charges(self):
        live = bare("live")
        live.env_fixed = np.array([3, 4, 5])
        self.assertTrue(live.save_embedding_state(self.path))
        resumed = bare("live")
        self.assertTrue(resumed.load_embedding_state(self.path, 6))
        np.testing.assert_array_equal(resumed.env_fixed, [3, 4, 5])
        self.assertIsNone(resumed.q_fixed)

    def test_static_run_restores_charges_and_membership(self):
        static = bare("static")
        static.env_fixed = np.array([3, 4, 5])
        static.q_fixed = np.array([0.0, 0.0, 0.0, -0.8, 0.4, 0.4])
        static.mu_fixed = np.zeros((6, 3))
        self.assertTrue(static.save_embedding_state(self.path))
        resumed = bare("static")
        self.assertTrue(resumed.load_embedding_state(self.path, 6))
        np.testing.assert_array_equal(resumed.q_fixed, static.q_fixed)
        # a live run resumed from a static state re-predicts the charges
        live = bare("live")
        self.assertTrue(live.load_embedding_state(self.path, 6))
        self.assertIsNone(live.q_fixed)
        np.testing.assert_array_equal(live.env_fixed, [3, 4, 5])

    def test_static_run_restores_core_multipoles(self):
        static = bare("static")
        static.env_fixed = np.array([3, 4, 5])
        static.q_fixed = np.array([0.0, 0.0, 0.0, -0.8, 0.4, 0.4])
        static.mu_fixed = np.zeros((6, 3))
        static.qc_fixed = np.array([-0.7, 0.35, 0.35])
        static.muc_fixed = np.ones((3, 3))
        self.assertTrue(static.save_embedding_state(self.path))
        resumed = bare("static")
        self.assertTrue(resumed.load_embedding_state(self.path, 6))
        np.testing.assert_array_equal(resumed.qc_fixed, static.qc_fixed)
        np.testing.assert_array_equal(resumed.muc_fixed, static.muc_fixed)

    def test_state_without_core_multipoles_predicts_them(self):
        # a state without stored core multipoles
        np.savez(self.path, charges=np.zeros(6), env=np.array([3, 4, 5]),
                 dipoles=np.zeros((6, 3)))
        resumed = bare("static")
        out = StringIO()
        with redirect_stdout(out):
            self.assertTrue(resumed.load_embedding_state(self.path, 6))
        self.assertIsNone(resumed.qc_fixed)
        self.assertIn("no core multipoles", out.getvalue())

    def test_static_resume_from_live_state_predicts_charges(self):
        live = bare("live")
        live.env_fixed = np.array([3, 4, 5])
        live.save_embedding_state(self.path)
        static = bare("static")
        with redirect_stdout(StringIO()):
            self.assertTrue(static.load_embedding_state(self.path, 6))
        self.assertIsNone(static.q_fixed)

    def test_state_for_another_system_is_ignored(self):
        live = bare("live")
        live.env_fixed = np.array([3, 4, 9])
        live.save_embedding_state(self.path)
        with redirect_stdout(StringIO()):
            self.assertFalse(bare("live").load_embedding_state(self.path, 6))

    def test_state_of_another_qm_region_is_ignored(self):
        live = bare("live")
        live.env_fixed = np.array([3, 4, 5])
        live.save_embedding_state(self.path)
        other = bare("live")
        other.qm_indices = [0, 1, 2, 3]
        with redirect_stdout(StringIO()):
            self.assertFalse(other.load_embedding_state(self.path, 6))
        self.assertIsNone(other.env_fixed)


if __name__ == "__main__":
    unittest.main()
