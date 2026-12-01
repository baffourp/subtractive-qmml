"""ORCAPointCharges.potential_at against a stand-in orca_vpot.

The stand-in writes the potential of fixed partial charges, either with
the nuclei (total) or without them (electrons only), optionally scaled.
The point-charge forces it is checked against follow from the same
charges, so a units, sign or nuclear-term error has to be caught.
"""

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree

from qmml import orca as orca_pc

STAND_IN = r'''#!PYTHON
import json, sys
import numpy as np
m = json.load(open("fake_vpot.json"))
R = np.array(m["pos"]); z = np.array(m["z"]); Z = np.array(m["numbers"])
lines = open(sys.argv[3]).read().split("\n")
n = int(lines[0]); P = np.array([[float(v) for v in l.split()] for l in lines[1:1 + n]])
d = np.linalg.norm(P[:, None] - R[None], axis=2)
V = (z / d).sum(axis=1)
if m["mode"] == "electrons":
    V = V - (Z / d).sum(axis=1)
V = V * m["scale"]
with open(sys.argv[4], "w") as f:
    f.write(f"{n}\n")
    for p, v in zip(P, V):
        f.write(f"{p[0]:16.8f} {p[1]:16.8f} {p[2]:16.8f} {v:20.12e}\n")
'''


class TestPotentialAt(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        exe = d / "orca_vpot"
        exe.write_text(STAND_IN.replace("#!PYTHON", "#!" + sys.executable))
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        self.dir = d
        self.atoms = Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0],
                                             [-0.24, 0.93, 0]])
        self.z = np.array([-0.8, 0.4, 0.4])

    def tearDown(self):
        self.tmp.cleanup()

    def calc(self, mode="total", scale=1.0, method="wB97X-D3 def2-SVP"):
        R = self.atoms.positions / Bohr
        (self.dir / "fake_vpot.json").write_text(json.dumps(
            {"pos": R.tolist(), "z": self.z.tolist(),
             "numbers": self.atoms.numbers.tolist(),
             "mode": mode, "scale": scale}))
        c = orca_pc.ORCAPointCharges(str(self.dir / "orca"), method,
                                     directory=str(self.dir))
        rng = np.random.default_rng(1)
        pos = rng.normal(0, 1.0, (6, 3)) + np.array([3.0, 0, 0])
        q = rng.normal(0, 1.0, 6)
        c.set_point_charges(pos, q)
        # The force on each point charge from the partial charges, eV/A.
        d = pos[:, None] - self.atoms.positions[None]          # A
        r = np.linalg.norm(d, axis=2)
        field = (self.z[None, :, None] * d / r[..., None]**3).sum(axis=1)
        c.results["pc_forces"] = q[:, None] * field * Hartree * Bohr
        c._pc_atoms = self.atoms.copy()
        c._active_label = "orca_pc"
        return c, pos

    def expected(self, pts):
        r = np.linalg.norm(pts[:, None] - self.atoms.positions[None], axis=2)
        return (self.z / (r / Bohr)).sum(axis=1) * Hartree

    def test_total_potential_is_used_as_is(self):
        c, pos = self.calc("total")
        v = c.potential_at(pos)
        np.testing.assert_allclose(v, self.expected(pos), rtol=1e-8)
        self.assertEqual(c.vpot_nuclei, "included")
        self.assertLess(c.vpot_field_check, 1e-4)

    def test_electrons_only_gets_the_nuclei_added(self):
        c, pos = self.calc("electrons")
        v = c.potential_at(pos)
        np.testing.assert_allclose(v, self.expected(pos), rtol=1e-8)
        self.assertEqual(c.vpot_nuclei, "added")

    def test_wrong_units_are_caught(self):
        c, pos = self.calc("total", scale=Hartree)       # output in eV
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            c.potential_at(pos)

    def test_wrong_sign_is_caught(self):
        c, pos = self.calc("total", scale=-1.0)
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            c.potential_at(pos)

    def test_non_variational_method_is_refused(self):
        c, pos = self.calc("total", method="RI-MP2 def2-SVP")
        with self.assertRaisesRegex(RuntimeError, "not variational"):
            c.potential_at(pos)


if __name__ == "__main__":
    unittest.main()
