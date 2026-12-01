"""API hygiene, restart fidelity, and documentation that matches the code."""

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


class TestApiHygiene(unittest.TestCase):
    def test_no_get_charges_override(self):
        """`get_charges` belongs to the ASE calculator API, so the
        embedding accessors are named embedding_charges and
        embedding_dipoles instead."""
        # check the class __dict__ (hasattr is True via ASE's mixin)
        for klass in (qmml_ee.ElectrostaticQMML, orca_pc.ORCAPointCharges):
            self.assertNotIn("get_charges", klass.__dict__,
                             f"{klass.__name__} overrides ASE's "
                             f"get_charges")
        for name in ("embedding_charges", "embedding_dipoles"):
            self.assertTrue(hasattr(qmml_ee.ElectrostaticQMML, name),
                            f"{name} missing - renamed without updating "
                            f"the scripts that call it?")

    def test_build_ml_calculator_is_module_level(self):
        self.assertTrue(callable(qmml_ee.build_ml_calculator))


# ---------------------------------------------------------------------------


class TestRestart(unittest.TestCase):
    def test_resume_restores_positions_and_momenta(self):
        """A restart resumes positions and momenta from the last frame."""
        atoms = load(SMALL)
        with tempfile.TemporaryDirectory() as tmp:
            traj_path = str(Path(tmp) / "t.traj")
            moved = atoms.copy()
            moved.positions += 0.1
            moved.set_momenta(np.full((len(moved), 3), 0.01))
            with Trajectory(traj_path, "w") as t:
                t.write(atoms)
                t.write(moved)
            fresh = load(SMALL)
            buf = io.StringIO()
            with redirect_stdout(buf):
                n = qmml_cluster.resume_from_trajectory(
                    fresh, traj_path, str(Path(tmp) / "t.pckl"))
            self.assertEqual(n, 2)
            np.testing.assert_allclose(fresh.positions, moved.positions,
                                       atol=1e-10)
            self.assertGreater(np.abs(fresh.get_momenta()).max(), 0,
                               "momenta dropped - an MD restart would "
                               "silently resume from a cold structure")

    def test_missing_and_empty_trajectory_are_safe(self):
        atoms = load(SMALL)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(qmml_cluster.resume_from_trajectory(
                atoms, str(Path(tmp) / "nope.traj"), "x.pckl"), 0)
            empty = Path(tmp) / "empty.traj"
            empty.write_bytes(b"")
            self.assertEqual(qmml_cluster.resume_from_trajectory(
                atoms, str(empty), "x.pckl"), 0)


# ---------------------------------------------------------------------------


class TestDocumentedFlagsExist(unittest.TestCase):
    """Every command-line flag the documentation names must exist in the
    parser of the script it is attributed to.
    """

    DOCS = ["README.md"]
    SCRIPT_NAMES = ["qmml_ee.py", "qmml_cluster.py", "scan_radius.py",
               "scan_embedding.py", "benchmark_vs_fullqm.py", "ml_only.py",
               "prepare_md.py", "preflight.py", "check_pcgrad.py",
               "check_ml_charges.py", "scan_dipole_delta.py"]
    # flags belonging to other programs that the docs legitimately mention
    EXTERNAL = {"--dependency", "--format", "--upgrade",
                "--break-system-packages", "--help", "--version"}

    _cache = {}

    @classmethod
    def _help(cls, script):
        if script not in cls._cache:
            import subprocess
            r = subprocess.run([sys.executable, str(SCRIPTS / script), "--help"],
                               capture_output=True, text=True, timeout=120)
            cls._cache[script] = r.stdout
        return cls._cache[script]

    @classmethod
    def _all_help(cls):
        return "\n".join(cls._help(s) for s in cls.SCRIPT_NAMES)

    @staticmethod
    def _code_blocks(text):
        import re
        return re.findall(r"```(?:bash|sh|console)?\n(.*?)```", text, re.S)

    def test_flags_in_command_blocks_match_their_script(self):
        import re
        pat = re.compile(r"^python3?\s+(\S+\.py)\s+(.*)$")
        bad = []
        for doc in self.DOCS:
            for block in self._code_blocks((ROOT / doc).read_text()):
                block = block.replace("\\\n", " ")       # line continuations
                for line in block.splitlines():
                    m = pat.match(line.strip())
                    if not m:
                        continue
                    script, rest = m.group(1), m.group(2)
                    if script not in self.SCRIPT_NAMES:
                        continue
                    help_text = self._help(script)
                    for tok in rest.split():
                        if not tok.startswith("--") or len(tok) <= 2:
                            continue
                        flag = tok.split("=")[0]
                        if flag in self.EXTERNAL:
                            continue
                        if flag not in help_text:
                            bad.append(f"{doc}: `{script} {flag}` - no such "
                                       f"flag in that parser")
        self.assertEqual(bad, [], "documentation names flags that do not "
                                  "exist:\n  " + "\n  ".join(bad))

    def test_no_unfilled_placeholders_in_the_readme(self):
        """The README must not carry placeholder text."""
        readme = (ROOT / "README.md").read_text()
        for phrase in ("has no recorded number", "TODO", "TBD",
                       "not yet measured"):
            self.assertNotIn(phrase, readme,
                             f"README still contains the placeholder "
                             f"{phrase!r}")

    def test_flags_mentioned_in_prose_exist_somewhere(self):
        """A flag named in running text rather than in a command block
        must still belong to some script's parser."""
        import re
        every = self._all_help()
        bad = []
        for doc in self.DOCS:
            text = (ROOT / doc).read_text()
            for flag in set(re.findall(r"`(--[a-z][a-z0-9-]+)[^`]*`", text)):
                if flag in self.EXTERNAL:
                    continue
                if flag not in every:
                    bad.append(f"{doc}: `{flag}` is not a flag of any script")
        self.assertEqual(bad, [], "documentation mentions unknown flags:\n  "
                                  + "\n  ".join(bad))


class TestCommandLines(unittest.TestCase):
    """Every entry point parses its arguments."""

    SCRIPT_NAMES = ["qmml_ee.py", "qmml_cluster.py", "scan_radius.py",
               "scan_embedding.py", "benchmark_vs_fullqm.py", "ml_only.py",
               "prepare_md.py", "check_pcgrad.py",
               "check_ml_charges.py", "scan_dipole_delta.py",
               "lambda_sweep.py", "rescore_core_multipoles.py",
               "make_proton_scan.py"]

    def test_help_exits_zero(self):
        import subprocess
        for s in self.SCRIPT_NAMES:
            with self.subTest(script=s):
                r = subprocess.run([sys.executable, str(SCRIPTS / s), "--help"],
                                   capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0,
                                 f"{s} --help failed:\n{r.stderr[-800:]}")
                self.assertIn("usage", r.stdout.lower())


# ---------------------------------------------------------------------------


if __name__ == "__main__":
    unittest.main(verbosity=2)
