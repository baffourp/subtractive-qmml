"""Connectivity, QM-region selection and the contact guard."""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.io import Trajectory
from ase.units import Bohr, Hartree

from qmml import cluster as qmml_cluster
from qmml import embedding as qmml_ee
from qmml import geometry as geom
from qmml import orca as orca_pc
from helpers import CLUSTER, DATA, MDSTART, ROOT, SCRIPTS, SMALL, load


class TestMolecules(unittest.TestCase):
    """Connectivity, on which region selection, charge neutrality and the
    contact guard all depend."""

    def test_cluster_molecule_count(self):
        atoms = load(CLUSTER)
        mols = qmml_cluster.find_molecules(atoms)
        self.assertEqual(len(mols), 21, "ethanol + 20 H2O = 21 molecules")
        self.assertEqual(sum(len(m) for m in mols), len(atoms),
                         "every atom belongs to exactly one molecule")
        self.assertEqual(len({i for m in mols for i in m}), len(atoms),
                         "molecules must not overlap")

    def test_hydrogen_bonds_do_not_merge_molecules(self):
        """Hydrogen-bonded waters stay separate molecules (skin=0.0)."""
        atoms = load(MDSTART)
        mols = qmml_cluster.find_molecules(atoms)
        self.assertEqual(len(mols), 21)
        sizes = sorted(len(m) for m in mols)
        self.assertEqual(sizes, [3] * 20 + [9],
                         "20 waters of 3 atoms and one 9-atom ethanol; "
                         "anything else means molecules were merged")

    def test_region_is_whole_molecules_and_monotone(self):
        atoms = load(CLUSTER)
        mols = qmml_cluster.find_molecules(atoms)
        solute = max(mols, key=len)
        prev = set()
        for r in (0.0, 2.0, 3.5, 5.0, 20.0):
            qm = set(qmml_cluster.select_qm_region(atoms, solute, r, mols))
            self.assertTrue(set(solute) <= qm, "seed must always be in QM")
            for m in mols:
                inter = qm & set(m)
                self.assertIn(len(inter), (0, len(m)),
                              f"radius {r}: molecule split across the "
                              f"boundary - a partial molecule leaves the "
                              f"point-charge set with a net charge")
            self.assertTrue(prev <= qm, "region must grow with radius")
            prev = qm
        self.assertEqual(len(prev), len(atoms),
                         "a radius past the cluster must select everything, "
                         "which is what makes the full-QM reference row work")


# ---------------------------------------------------------------------------


class TestHBondCuts(unittest.TestCase):
    def test_trivial_regions_cut_nothing(self):
        atoms = load(MDSTART)
        self.assertEqual(geom.hbond_cuts(atoms, []), 0)
        self.assertEqual(geom.hbond_cuts(atoms, range(len(atoms))), 0,
                         "all-QM cuts no bonds - this is why the full-QM "
                         "reference row is exact")

    def test_known_counts(self):
        """Cut H-bond counts of 9, 13 and 6 at 3.0, 3.5 and 5.0 A."""
        atoms = load(MDSTART)
        mols = qmml_cluster.find_molecules(atoms)
        solute = max(mols, key=len)
        got = [geom.hbond_cuts(
            atoms, qmml_cluster.select_qm_region(atoms, solute, r, mols))
            for r in (3.0, 3.5, 5.0)]
        self.assertEqual(got, [9, 13, 6])


# ---------------------------------------------------------------------------


class TestContactGuard(unittest.TestCase):
    """Generated rigid-body frames must stay above the intermolecular
    contact floor, which defaults to 0.85x the input structure's closest
    contact."""

    def setUp(self):
        self.atoms = load(MDSTART)
        self.mols = qmml_cluster.find_molecules(self.atoms)
        self.mol_of = geom._mol_id(len(self.atoms), self.mols)
        self.base = geom.min_intermolecular(self.atoms.positions, self.mol_of)

    def _frames(self, **kw):
        buf = io.StringIO()
        with redirect_stdout(buf):
            frames, labels = geom.make_geometries(
                self.atoms, 4, 0.25, 0, mode="rigid", molecules=self.mols,
                solute=[], max_angle=10.0, **kw)
        return frames

    def test_default_floor_respected(self):
        for f in self._frames():
            c = geom.min_intermolecular(f.positions, self.mol_of)
            self.assertGreaterEqual(c, 0.85 * self.base - 1e-9,
                                    "frame below the default 0.85x floor")

    def test_absolute_floor_respected(self):
        for f in self._frames(min_contact=1.60):
            c = geom.min_intermolecular(f.positions, self.mol_of)
            self.assertGreaterEqual(c, 1.60 - 1e-9)

    def test_impossible_floor_raises_rather_than_silently_passing(self):
        with self.assertRaises(RuntimeError):
            self._frames(min_contact=3.0, max_tries=5)

    def test_frames_still_move(self):
        """Frames are displaced, not damped to zero."""
        rms = [np.sqrt(((f.positions - self.atoms.positions) ** 2)
                       .sum(1).mean()) for f in self._frames()[1:]]
        self.assertGreater(min(rms), 0.02,
                           "guard damped the frames into immobility")

    def test_rigid_mode_preserves_internal_geometry_exactly(self):
        """Intramolecular distances are identical in every rigid frame."""
        ref = self.atoms.positions
        for f in self._frames()[1:]:
            for m in self.mols:
                if len(m) < 2:
                    continue
                i = list(m)
                d0 = np.linalg.norm(ref[i][:, None] - ref[i][None], axis=-1)
                d1 = np.linalg.norm(f.positions[i][:, None]
                                    - f.positions[i][None], axis=-1)
                np.testing.assert_allclose(
                    d1, d0, atol=1e-9,
                    err_msg="rigid mode changed an internal distance")

    def test_unguarded_call_still_works(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            frames, _ = geom.make_geometries(self.atoms, 2, 0.05, 0,
                                              mode="rattle")
        self.assertEqual(len(frames), 2)
        self.assertIn("NOT checked", buf.getvalue(),
                      "an unguarded run must say so out loud")



class TestMixedSolvent(unittest.TestCase):
    """A solute at a two-component interface: decane must be able to stay
    out of the QM region, and the solute must not be guessed wrong."""

    @staticmethod
    def decane(origin):
        """A zig-zag C10H22, bonded within and isolated from its neighbours."""
        pos, sym = [], []
        carbons = []
        for k in range(10):
            c = np.array([1.27 * k, 0.45 * (-1) ** k, 0.0]) + np.asarray(origin)
            carbons.append(c)
            pos.append(c)
            sym.append("C")
        for k, c in enumerate(carbons):
            pos.extend([c + [0.0, 0.0, 1.09], c + [0.0, 0.0, -1.09]])
            sym.extend(["H", "H"])
        pos.append(carbons[0] + [-1.09, 0.0, 0.0])
        sym.append("H")
        pos.append(carbons[-1] + [1.09, 0.0, 0.0])
        sym.append("H")
        return sym, pos

    @staticmethod
    def water(origin):
        o = np.asarray(origin, dtype=float)
        return (["O", "H", "H"],
                [o, o + [0.76, 0.59, 0.0], o + [-0.76, 0.59, 0.0]])

    def setUp(self):
        """Benzene as a stand-in chromophore, three decanes on one side,
        three waters on the other, all within reach of the solute."""
        sym, pos = [], []
        ring = molecule("C6H6")
        sym.extend(ring.get_chemical_symbols())
        pos.extend(ring.positions)

        for k in range(3):
            s, p = self.decane([-6.0, 5.5 + 4.2 * k, 0.0])
            sym.extend(s)
            pos.extend(p)
        for k in range(3):
            s, p = self.water([0.0, -5.0 - 2.6 * k, 0.0])
            sym.extend(s)
            pos.extend(p)

        self.atoms = Atoms(symbols=sym, positions=np.array(pos))
        self.atoms.pbc = False
        self.mols = qmml_cluster.find_molecules(self.atoms)
        self.solute = list(range(len(ring)))

    def test_fragments_are_resolved(self):
        """Alkane chains and waters are resolved as separate molecules."""
        formulas = sorted(qmml_cluster.molecule_formula(self.atoms, m)
                          for m in self.mols)
        self.assertEqual(formulas, ["C10H22"] * 3 + ["C6H6"] + ["H2O"] * 3)

    def test_exclusion_keeps_decane_out_and_water_in(self):
        qm = qmml_cluster.select_qm_region(
            self.atoms, self.solute, 4.0, self.mols, exclude={"C10H22"})
        whole, partial = qmml_cluster.composition(self.atoms, self.mols, qm)
        self.assertEqual(whole.get("C10H22", 0), 0,
                         "an excluded species must never enter the QM region")
        self.assertGreater(whole.get("H2O", 0), 0,
                           "waters within the radius must still be promoted, "
                           "or the test proves nothing about selectivity")
        self.assertEqual(whole.get("C6H6"), 1)
        self.assertEqual(partial, {}, "no molecule may be cut")

    def test_exclusion_only_removes_the_named_species(self):
        """Everything the unexcluded call selects, minus the decanes."""
        plain = set(qmml_cluster.select_qm_region(
            self.atoms, self.solute, 4.0, self.mols))
        picky = set(qmml_cluster.select_qm_region(
            self.atoms, self.solute, 4.0, self.mols, exclude={"C10H22"}))
        decane = {i for m in self.mols
                  if qmml_cluster.molecule_formula(self.atoms, m) == "C10H22"
                  for i in m}
        self.assertTrue(picky <= plain)
        self.assertEqual(plain - picky, plain & decane)
        self.assertTrue(plain & decane,
                        "with no exclusion a decane must be inside 4.0 A, "
                        "otherwise the comparison is vacuous")

    def test_solute_is_never_excluded_by_its_own_formula(self):
        qm = qmml_cluster.select_qm_region(
            self.atoms, self.solute, 0.0, self.mols, exclude={"C6H6"})
        self.assertEqual(sorted(qm), self.solute,
                         "excluding the solute's formula must not drop the "
                         "solute itself")

    def test_default_solute_is_the_first_fragment(self):
        """The solute is written first; decane is larger, so a
        largest-fragment rule would pick a solvent molecule."""
        self.assertEqual(sorted(qmml_cluster.default_solute(self.atoms,
                                                            self.mols)),
                         self.solute)

    def test_default_solute_refuses_a_solvent_written_first(self):
        """With a decane written first, its formula recurs in the box and
        the default must refuse rather than embed a solvent molecule."""
        n = len(self.solute)
        order = list(range(n, n + 32)) + self.solute + \
            list(range(n + 32, len(self.atoms)))
        atoms = self.atoms[order]
        with self.assertRaises(ValueError) as cm:
            qmml_cluster.default_solute(atoms,
                                        qmml_cluster.find_molecules(atoms))
        self.assertIn("--solute", str(cm.exception))
        self.assertIn("C10H22", str(cm.exception))

    def test_default_solute_accepts_a_unique_largest(self):
        atoms = load(CLUSTER)
        mols = qmml_cluster.find_molecules(atoms)
        self.assertEqual(qmml_cluster.default_solute(atoms, mols),
                         max(mols, key=len),
                         "one ethanol among waters is unambiguous")

    def test_unknown_formula_is_rejected(self):
        with self.assertRaises(ValueError) as cm:
            qmml_cluster.parse_exclude(self.atoms, self.mols, "C12H26")
        self.assertIn("C12H26", str(cm.exception))
        self.assertEqual(
            qmml_cluster.parse_exclude(self.atoms, self.mols, "C10H22"),
            {"C10H22"})
        self.assertEqual(
            qmml_cluster.parse_exclude(self.atoms, self.mols, None), set())

    def test_composition_sums_to_the_whole_box(self):
        qm = qmml_cluster.select_qm_region(
            self.atoms, self.solute, 4.0, self.mols, exclude={"C10H22"})
        env = [i for i in range(len(self.atoms)) if i not in set(qm)]
        qw, _ = qmml_cluster.composition(self.atoms, self.mols, qm)
        ew, _ = qmml_cluster.composition(self.atoms, self.mols, env)
        total = {}
        for d in (qw, ew):
            for f, n in d.items():
                total[f] = total.get(f, 0) + n
        self.assertEqual(total, {"C6H6": 1, "C10H22": 3, "H2O": 3},
                         "every molecule must be counted once, in exactly "
                         "one of the two regions")


# ---------------------------------------------------------------------------


if __name__ == "__main__":
    unittest.main(verbosity=2)
