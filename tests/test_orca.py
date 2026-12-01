"""The ORCA file interface and keyword assembly."""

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


class TestOrcaInterface(unittest.TestCase):
    @staticmethod
    def _noop_command(tmp):
        """A stand-in ORCA binary that exits 0 and writes nothing."""
        p = Path(tmp) / "noop.sh"
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
        return str(p)

    def _calc(self, tmp, **kw):
        kw.setdefault("command", self._noop_command(tmp))
        return orca_pc.ORCAPointCharges(
            orcasimpleinput="wB97X-D3 def2-SVP TightSCF",
            charge=0, mult=1, directory=tmp, **kw)

    def test_engrad_units(self):
        """ORCA writes Eh and Eh/Bohr; ASE wants eV and eV/A, and forces
        are minus the gradient."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.engrad"
            p.write_text("#\n2\n#\n-1.5\n#\n"
                         "0.1\n0.0\n0.0\n-0.1\n0.0\n0.0\n")
            e, f = orca_pc.ORCAPointCharges._read_engrad(p, 2)
            self.assertAlmostEqual(e, -1.5 * Hartree, places=9)
            self.assertAlmostEqual(f[0, 0], -0.1 * Hartree / Bohr, places=9)
            self.assertAlmostEqual(f[1, 0], +0.1 * Hartree / Bohr, places=9)

    def test_engrad_atom_count_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.engrad"
            p.write_text("#\n2\n#\n-1.5\n#\n0.1\n0\n0\n-0.1\n0\n0\n")
            with self.assertRaises(ValueError):
                orca_pc.ORCAPointCharges._read_engrad(p, 3)

    def test_termination_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "o.out"
            p.write_text("SCF NOT CONVERGED AFTER 125 CYCLES\n"
                         "ORCA TERMINATED NORMALLY\n")
            with self.assertRaises(RuntimeError):
                orca_pc.ORCAPointCharges._check_termination(p)
            p.write_text("some output and then a crash\n")
            with self.assertRaises(RuntimeError):
                orca_pc.ORCAPointCharges._check_termination(p)
            p.write_text("all good\nORCA TERMINATED NORMALLY\n")
            orca_pc.ORCAPointCharges._check_termination(p)   # must not raise
            with self.assertRaises(RuntimeError):
                orca_pc.ORCAPointCharges._check_termination(
                    Path(tmp) / "missing.out")

    def test_noautostart_and_stale_orbital_purge(self):
        """AutoStart is off and stale orbital files are deleted before
        every run."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for s in (".gbw", ".ges", ".engrad"):
                (d / f"orca_vac{s}").write_text("stale")
            calc = self._calc(tmp)
            try:
                calc.calculate(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.7]]))
            except Exception:
                pass          # no output to parse; only the input is tested
            line = (d / "orca_vac.inp").read_text().splitlines()[0]
            self.assertIn("NoAutoStart", line)
            self.assertIn("EnGrad", line)
            for s in (".gbw", ".ges", ".engrad"):
                self.assertFalse((d / f"orca_vac{s}").exists(),
                                 f"stale {s} survived into a fresh run")

    def test_autostart_true_is_still_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            calc = self._calc(tmp, autostart=True)
            calc._write_input(Atoms("H"), label="k")
            self.assertNotIn("NoAutoStart",
                             (Path(tmp) / "k.inp").read_text())

    def test_point_charge_file_and_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            calc = self._calc(tmp)
            calc.set_point_charges([[1.0, 2.0, 3.0]], [-0.5])
            calc._write_input(Atoms("H"), label="pc")
            text = (Path(tmp) / "pc.inp").read_text()
            self.assertIn("%pointcharges", text)
            pc = (Path(tmp) / "pc.pc").read_text().split()
            self.assertEqual(int(pc[0]), 1)
            self.assertAlmostEqual(float(pc[1]), -0.5)

    def test_setting_charges_invalidates_the_cache(self):
        """New charges at the same geometry invalidate the cached result."""
        with tempfile.TemporaryDirectory() as tmp:
            calc = self._calc(tmp)
            calc.results["energy"] = 1.0
            calc.set_point_charges([[0.0, 0.0, 0.0]], [0.1])
            self.assertNotIn("energy", calc.results)

    def test_mismatched_charge_arrays_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self._calc(tmp).set_point_charges([[0, 0, 0]], [0.1, 0.2])


# ---------------------------------------------------------------------------


class TestKeywordAssembly(unittest.TestCase):
    """The keyword line carries at most one SCF convergence keyword."""

    def _scf_tokens(self, line):
        toks = line.lower().split()
        return [t for t in toks
                if t in orca_pc.SCF_CONVERGENCE_KEYWORDS
                or t.startswith("scfconv")]

    def test_default_adds_one_convergence_keyword(self):
        line = orca_pc.build_keywords("wB97X-D3", "def2-SVP", verbose=False)
        self.assertEqual(self._scf_tokens(line), ["tightscf"])
        self.assertIn("wB97X-D3", line)
        self.assertIn("def2-SVP", line)

    def test_user_keyword_in_method_is_not_overridden(self):
        line = orca_pc.build_keywords("wB97X-D3 VeryTightSCF", "def2-SVP",
                                      verbose=False)
        self.assertEqual(self._scf_tokens(line), ["verytightscf"],
                         f"driver overrode the user's setting: {line}")

    def test_explicit_scf_argument(self):
        line = orca_pc.build_keywords("wB97X-D3", "def2-SVP",
                                      scf="VeryTightSCF", verbose=False)
        self.assertEqual(self._scf_tokens(line), ["verytightscf"])

    def test_scfconv_numeric_form_is_recognised(self):
        line = orca_pc.build_keywords("wB97X-D3 SCFCONV10", "def2-SVP",
                                      verbose=False)
        self.assertEqual(self._scf_tokens(line), ["scfconv10"])

    def test_conflicting_user_keywords_raise(self):
        with self.assertRaises(ValueError):
            orca_pc.build_keywords("wB97X-D3 TightSCF VeryTightSCF",
                                   "def2-SVP", verbose=False)

    def test_never_two_convergence_keywords(self):
        """The invariant, over every combination of method, basis and
        explicit SCF argument."""
        for method in ("wB97X-D3", "wB97X-D3 VeryTightSCF",
                       "PBE0 LooseSCF", "HF-3c", "B3LYP D4"):
            for basis in ("def2-SVP", "def2-TZVP", ""):
                for scf in ("TightSCF", "VeryTightSCF", None, ""):
                    line = orca_pc.build_keywords(method, basis, scf=scf,
                                                  verbose=False)
                    self.assertLessEqual(
                        len(self._scf_tokens(line)), 1,
                        f"two SCF keywords from "
                        f"({method!r}, {basis!r}, {scf!r}): {line}")

    def test_scf_is_tight_tracks_the_assembled_line(self):
        """scf_is_tight recognizes VeryTightSCF and tighter."""
        for method, scf, want in (
                ("wB97X-D3", "TightSCF", False),
                ("wB97X-D3", "VeryTightSCF", True),
                ("wB97X-D3", "ExtremeSCF", True),
                ("wB97X-D3", "NormalSCF", False),
                ("wB97X-D3 SCFCONV8", None, False),
                ("wB97X-D3 SCFCONV9", None, True),
                ("wB97X-D3 SCFCONV12", None, True),
                ("wB97X-D3 VeryTightSCF", None, True)):
            line = orca_pc.build_keywords(method, "def2-SVP", scf=scf,
                                          verbose=False)
            self.assertEqual(orca_pc.scf_is_tight(line), want,
                             f"scf_is_tight({line!r}) should be {want}")

    def test_empty_basis_is_dropped_not_rendered_as_blank(self):
        line = orca_pc.build_keywords("HF-3c", "", verbose=False)
        self.assertNotIn("  ", line)
        self.assertTrue(line.startswith("HF-3c"))


# ---------------------------------------------------------------------------


if __name__ == "__main__":
    unittest.main(verbosity=2)
