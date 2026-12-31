# subtractive-qmml

Subtractive (ONIOM-style) QM/ML embedding of a quantum-mechanical core in an
environment described by the machine-learned interatomic potential
MACE-POLAR-1, with ORCA as the QM program and ASE as the driver. Mechanical
and electrostatic embedding are two settings of one energy expression, and
the embedding charges are the MLIP's own atomic monopoles and dipoles.

This repository accompanies

> G. B. Pipim and N. V. Tkachenko, *Subtractive QM/ML Embedding with
> Machine-Learned Multipoles: Theory, Implementation and Limits*,
> ChemRxiv (2026),
> [doi:10.26434/chemrxiv.15014961/v1](https://doi.org/10.26434/chemrxiv.15014961/v1).

The paper and its Supplemental Information give the full derivations and
results; this README summarizes the theory, explains how to run the code,
and maps every table and figure to the script and data that produced it.

---

## Theory

### Energy

The system $S$ is partitioned into a QM core $C$ and its environment
$S-C$. The energy is

$$
E = E_{\mathrm{ML}}(S) - E_{\mathrm{ML}}(C) + E_{\mathrm{QM}}^{\mathrm{vac}}(C)
  + \lambda\left[\left(E_{\mathrm{QM}}^{\mathrm{pc}}(C) - E_{\mathrm{QM}}^{\mathrm{vac}}(C)\right) - E_{\mathrm{perm}}^{\mathrm{class}}\right]
$$

- $E_{\mathrm{ML}}(S)$, $E_{\mathrm{ML}}(C)$: MACE-POLAR-1 on the whole system and on the isolated core.
- $E_{\mathrm{QM}}^{\mathrm{vac}}(C)$: QM energy of the isolated core.
- $E_{\mathrm{QM}}^{\mathrm{pc}}(C)$: QM energy of the core in the embedding point charges.
- $E_{\mathrm{perm}}^{\mathrm{class}}$: bare Coulomb interaction between the embedding charges and the core's own MLIP multipoles.

$\lambda = 0$ (`--pc-scale 0`) is mechanical embedding. $\lambda = 1$ (the
default) is electrostatic embedding; the vacuum energy then cancels,

$$
E = E_{\mathrm{ML}}(S) - E_{\mathrm{ML}}(C) + (1-\lambda)E_{\mathrm{QM}}^{\mathrm{vac}}(C) + \lambda E_{\mathrm{QM}}^{\mathrm{pc}}(C) - \lambda E_{\mathrm{perm}}^{\mathrm{class}},
$$

so electrostatic embedding needs one SCF per step, in the charges. The
energy is linear in $\lambda$, so the two endpoints give every intermediate
$\lambda$.

**Where the multipoles come from.** The environment's monopoles and atomic
dipoles are taken from the MLIP pass that gives $E_{\mathrm{ML}}(S)$; the QM
core is embedded in these charges. The core's multipoles in
$E_{\mathrm{perm}}^{\mathrm{class}}$ are taken from the pass that gives
$E_{\mathrm{ML}}(C)$, the isolated core, because
$E_{\mathrm{QM}}^{\mathrm{pc}} - E_{\mathrm{QM}}^{\mathrm{vac}}$ starts from the
core's vacuum density (`--core-multipoles core`, the default; `system` takes
them from the whole system). Electrostatic embedding therefore needs no MLIP
evaluation beyond those of mechanical embedding.

**Why a bare Coulomb sum.** The embedding charges enter the QM Hamiltonian
as bare points, so the term removed on the MLIP side describes the same bare
charge distribution. The model's own electrostatic energy is a smeared
long-range term about an order of magnitude smaller.

### What the bracket contains

Write $E_{\mathrm{QM}}^{\mathrm{pc}} - E_{\mathrm{QM}}^{\mathrm{vac}} = E_{\mathrm{perm}}^{\mathrm{QM}} + E_{\mathrm{pol}}$,
the interaction of the core's vacuum charge distribution with the embedding
potential plus the energy released as it relaxes. The bracket becomes

$$
\lambda\left[E_{\mathrm{pol}} + \Delta E_{\mathrm{res}}\right], \qquad
\Delta E_{\mathrm{res}} = E_{\mathrm{perm}}^{\mathrm{QM}} - E_{\mathrm{perm}}^{\mathrm{class}},
$$

where $\Delta E_{\mathrm{res}}$ is the residual between the QM and classical
descriptions of the same permanent interaction. MACE-POLAR-1 is polarizable,
so $E_{\mathrm{ML}}(S) - E_{\mathrm{ML}}(C)$ already contains the MLIP's
polarization. The environment's response to the core enters
$E_{\mathrm{perm}}^{\mathrm{QM}}$ and $E_{\mathrm{perm}}^{\mathrm{class}}$
equally and cancels within the bracket; the core's polarization is described
by the MLIP and, at $\lambda = 1$, also by $E_{\mathrm{pol}}$, so the scheme
overpolarizes the core.

The point charges carry no electrons, so the bracket adds only Coulomb and
core-polarization terms. Pauli repulsion, dispersion and charge transfer
between core and environment come from $E_{\mathrm{ML}}(S) - E_{\mathrm{ML}}(C)$
at every $\lambda$.

### Analytic gradient

For a core atom $a$ and an environment atom $b$,

$$
\mathbf{F}_a = \mathbf{F}_a^{\mathrm{ML}(S)} - \mathbf{F}_a^{\mathrm{ML}(C)} + \mathbf{F}_a^{\mathrm{vac}}
 + \lambda\Big[\mathbf{F}_a^{\mathrm{pc}-\mathrm{vac}} - \sum_{i\in a}\mathbf{F}_i^{\mathrm{class}}\Big],
\qquad
\mathbf{F}_b = \mathbf{F}_b^{\mathrm{ML}(S)} + \lambda\sum_{i\in b}\left(\mathbf{F}_i^{\mathrm{pc}} - \mathbf{F}_i^{\mathrm{class}}\right),
$$

where $\mathbf{F}_i^{\mathrm{pc}}$ is ORCA's gradient on expanded charge $i$
and each expanded charge's force is summed onto the atom that owns it.

The embedding charges are predicted by the MLIP and depend on the geometry,
so the gradient also contains a charge-response term,

$$
\mathbf{F}_c^{\mathrm{resp}} = -\lambda\sum_a\left(\frac{\partial\mathcal{B}}{\partial q_a}\frac{\partial q_a}{\partial\mathbf{R}_c}
 + \frac{\partial\mathcal{B}}{\partial\boldsymbol{\mu}_a}\cdot\frac{\partial\boldsymbol{\mu}_a}{\partial\mathbf{R}_c}\right),
$$

with $\mathcal{B}$ the bracket at fixed multipoles. For each expanded charge
$Q_k$ at $\mathbf{r}_k$, $\partial E_{\mathrm{QM}}^{\mathrm{pc}}/\partial Q_k$ is the
electrostatic potential of the core's nuclei and density at $\mathbf{r}_k$
(Hellmann–Feynman), evaluated with `orca_vpot` and checked against ORCA's
point-charge gradient. The derivatives are carried through the dipole
expansion to $\partial\mathcal{B}/\partial q_a$ and
$\partial\mathcal{B}/\partial\boldsymbol{\mu}_a$, and one backward pass of
MACE-POLAR-1 returns the whole sum: through the isolated-core evaluation for
the core's multipoles and through the whole-system evaluation for the
environment's. No response equations are solved.

The term is on by default for live (re-predicted) charges. Freezing the
charges after the first evaluation (`--charge-mode static`) also gives a
conservative surface, but a different one, on which the atomic dipoles stay
fixed in the laboratory frame.

### Atomic dipoles as point charges

ORCA's embedding interface accepts monopoles only. Each atomic dipole
$\boldsymbol{\mu}_a$ is represented by a neutral pair

$$
q_\pm = \pm\frac{|\boldsymbol{\mu}_a|}{\delta}\quad\text{at}\quad \mathbf{R}_a \pm \frac{\delta}{2}\hat{\boldsymbol{\mu}}_a ,
$$

next to the monopole $q_a$ at the nucleus. The pair reproduces
$\boldsymbol{\mu}_a$ exactly, its quadrupole vanishes by symmetry, and the
leading error in the field is the octupole term, of relative order
$(\delta/2r)^2$. The default is $\delta = 0.1$ Å (`--dipole-delta`).

### Embedding charges

An environment molecule contributes its charges if any of its atoms lies
within the cutoff (`--pc-cutoff`, 12 Å in the paper) of any core atom.
Molecules enter whole, identified by covalent-radius connectivity, and
membership is fixed at the first evaluation while the charges move with
their atoms. `--exclude-radius` drops the charges of every whole molecule
with an atom within that distance of the QM region, from both the QM
embedding and $E_{\mathrm{perm}}^{\mathrm{class}}$.

### Vertical energy differences

For a state of another charge or multiplicity, the MLIP, the QM region and
full QM are all given that state. With mechanical embedding the error of an
energy difference is

$$
\varepsilon_{\mathrm{QM/ML}} = \varepsilon_{\mathrm{ML}}(S) - \varepsilon_{\mathrm{ML}}(C),
$$

the MLIP's error on the whole system minus its error on the QM region
alone. For an excitation that keeps the charge and multiplicity, the MLIP
terms and $E_{\mathrm{perm}}^{\mathrm{class}}$ cancel, and the two embeddings
give the excitation of the QM region in vacuum and in the MLIP's charges.

---

## Installation

```bash
git clone https://github.com/baffourp/subtractive-qmml.git
cd subtractive-qmml
pip install -e ".[ml,dev]"        # or ./bootstrap_env.sh to build a venv
export ORCA_BIN=/full/path/to/orca
```

- **ORCA** is licensed separately and is not installed by this package.
  `ORCA_BIN` must be the full path to the executable, and `orca_vpot` must sit
  next to it (it is part of the ORCA distribution).
- The core library and the test suite need only numpy, scipy and ase; the
  `ml` extra adds torch (below 2.16, which mace-torch cannot import),
  mace-torch and graph_electrostatics.
- MACE-POLAR-1 (`polar-1-m`) is downloaded to `~/.cache/mace` on first use.
- `scripts/build_water_cluster.py` and `scripts/build_il_cluster.py` also
  need RDKit.

Versions used for the paper: Python 3.12, ASE 3.29.0, mace-torch
0.3.16, graph_electrostatics 0.4.0 (pinned; later releases break the model),
torch 2.14, ORCA 6.0.1 (6.1 for the charge-response checks).

Check an installation with

```bash
pytest
python scripts/preflight.py --orca $ORCA_BIN
```

---

## Usage

The command-line driver is `qmml-ee` (equivalently `python scripts/qmml_ee.py`).

```bash
# single point, electrostatic embedding, ethanol + waters within 3.5 A in QM,
# with the energy decomposition printed
qmml-ee --structure data/md_start.xyz --single-point --qm-radius 3.5 --inspect

# the same with mechanical embedding
qmml-ee --structure data/md_start.xyz --single-point --qm-radius 3.5 --pc-scale 0

# geometry optimization
qmml-ee --structure data/ethanol_water.xyz --qm-radius 0 --fmax 0.02

# constant-energy dynamics with the charge-response term and a finer grid
qmml-ee --structure data/md_start.xyz --qm-radius 0 --md --thermostat nve \
    --md-steps 1000 --timestep 0.5 --grid DEFGRID3

# finite-difference check of the analytic forces, term by term
qmml-ee --structure data/ethanol_4w.xyz --qm-radius 0 --check-forces --per-term
```

Common options: `--solute` (zero-based indices; default the largest
molecule), `--qm-method` and `--qm-basis` (default ωB97X-D3/def2-SVP),
`--qm-charge`, `--qm-mult`, `--nprocs`, `--maxcore`, `--exclude-radius`,
`--charge-mode`, `--no-charge-response`. `qmml-ee --help` lists everything.

From Python:

```python
from qmml.embedding import ElectrostaticQMML
```

`cluster/submit_benchmark.sh` is an example SLURM script for the trajectory
benchmarks; edit the ORCA path, environment and partition for your site.

---

## Reproducing the paper

All QM calculations use ORCA; unless stated otherwise the QM level is
ωB97X-D3/def2-SVP. "Full QM" is the same code path with a QM radius larger
than the cluster. Result files are in `results/` (see below).

| Paper | What | Script | Data |
|---|---|---|---|
| Table 1 | Acetate in ethylammonium nitrate | `benchmark_vs_fullqm.py` (solute 0–6) | `data/acetate_ean.xyz`, `data/trajectories/md_acetate_ean.traj`, `results/benchmark_acetate_wmv_r0.csv` |
| Table 2, rows 1–3 | Terms of the bracket at r = 3.5 Å | `qmml-ee --single-point --inspect` | `data/md_start.xyz` |
| Table 2, rows 4, 5 | Estimates from the model's own Gaussian electrostatics | `qmml-ee --validate-lr`, `scan_separability.py` | `data/md_start.xyz` |
| Table 3 | Bracket split into E_pol and ΔE_res | ORCA `! MOREAD NoIter` on the converged vacuum orbitals with the embedding charges of the single point | `data/ethanol_4w.xyz` |
| Table 4 | p-Nitroaniline charge-transfer excitation (TDA, ωB97X-D3/def2-TZVP) | `benchmark_excitation.py`, then `reanalyze_excitation.py` | `data/pna_water.xyz`, `data/trajectories/md_pna_water.traj`, `results/excitation_pna_*.csv` |
| Fig. 3, Table S4 | Trajectory benchmark, three QM levels | `benchmark_vs_fullqm.py`, `ml_vs_fullqm.py` | `data/trajectories/md_sample.traj`, `results/benchmark_{svp,tzvpd,wmv}_*.csv` |
| Fig. 4, Table S9 | QM-region size, rigid-body frames | `scan_radius.py --rigid-frames`, `ml_only.py` | `data/md_start.xyz` |
| Text, relative energies | Ethanol + 4 waters, five rigid-body frames | `benchmark_vs_fullqm.py --mode rigid --freeze-solute --nframes 5` | `data/ethanol_4w.xyz` |
| Figs. 5, 6, Tables S7, S8 | Vertical energy differences (ΔSCF, ωB97M-V/def2-TZVPD): Fe(II) spin gaps, phenolate detachment (Fig. 5), [Co(NH3)6]3+ spin gaps and electron attachment (Fig. 6) | `screen_delta_scf.py`, then `qmml_delta_scf.py --screen-dir data/frames` | `data/fe_aqua*.xyz`, `data/phenolate_water.xyz`, `data/co_ammine*.xyz`, `data/frames/`, `results/screen_delta_scf.csv`, `results/qmml_dscf_*.csv` |
| Tables S1, S2, S12 | Force consistency, per-term check, NVE, frozen charges | `qmml-ee --check-forces --per-term`, `qmml-ee --md --thermostat nve` | `data/ethanol_4w.xyz`, `data/md_start.xyz` |
| Table S3, Fig. S1 | Dipole-expansion parameter δ | `scan_dipole_delta.py` | `data/ethanol_4w.xyz` |
| Table S5 | Error against λ | `lambda_sweep.py` | `results/benchmark_*.csv` |
| Table S6 | Other choices of the removed term | `rescore_removal.py` | `results/benchmark_wmv_r35.csv` |
| Table S10 | Core multipoles from the whole system vs the isolated core | `rescore_core_multipoles.py` | `results/benchmark_*.csv` |
| Table S11 | Proton-transfer scan (ωB97M-V/def2-TZVPD) | `make_proton_scan.py`, then `benchmark_vs_fullqm.py` | `results/proton_scan_wmv.csv` |

Example: the ωB97M-V/def2-TZVPD trajectory benchmark with ethanol alone in
the QM region, and its λ scan:

```bash
python scripts/benchmark_vs_fullqm.py --structure data/ethanol_water.xyz \
    --trajectory data/trajectories/md_sample.traj --nframes 25 \
    --qm-method wB97M-V --qm-basis def2-TZVPD --qm-radius 0 \
    --nprocs 16 --out benchmark_wmv_r0.csv
python scripts/lambda_sweep.py results/benchmark_wmv_r0.csv
```

Errors are taken about each column's own mean over the frames, the
convention of the paper.

---

## Data

- `data/*.xyz`: input structures of every system, with formal charges where
  the system is ionic. `md_start.xyz` is the equilibrated 69-atom ethanol +
  20 water cluster.
- `data/trajectories/`: the MLIP trajectories (Langevin, 0.5 fs, 1 ps ramp to
  300 K, then 30 ps) from which the benchmark frames are drawn:
  `md_sample.traj` (ethanol + 20 waters) and `md_acetate_ean.traj` (acetate in
  ethylammonium nitrate), and `md_pna_water.traj` (p-nitroaniline + 32
  waters). Frames are referenced as `traj:<index>`.
- `data/frames/<case>/f<k>/initial.inp`: the five frames of each vertical
  energy difference, as the ORCA inputs of the full-QM screen. `<case>` is
  `fe_gap_water` and `fe_gap3_water` (Fe(II) quintet → singlet and
  → triplet in 55 waters), `phenolate_vde` (phenolate detachment in 55
  waters), and `co_gap3`, `co_gap5`, `co_vea2`, `co_vea4` (Co(III) singlet →
  triplet and → quintet, and electron attachment to the Co(II) doublet and
  quartet), bare and with `_water` in 55 waters. `qmml_delta_scf.py
  --screen-dir data/frames` reads them.
- `results/`: the benchmark outputs. Relative energies (`*_rel`, kcal/mol)
  are each frame minus the first; absolute energies (`*_abs`) are in eV.
  - `benchmark_<level>_<config>.csv`: trajectory benchmarks.
    `<level>` is `svp` (ωB97X-D3/def2-SVP), `tzvpd` (ωB97X-D3/def2-TZVPD) or
    `wmv` (ωB97M-V/def2-TZVPD); `<config>` is `r0` (ethanol alone),
    `r35` (waters within 3.5 Å added) or `r35_ex20` (same, with the
    charges within 2 Å of the QM region dropped).
    `electrostatic_rel` uses the core's multipoles from the isolated core, as
    in the paper; `electrostatic_rel_core_S` and `electrostatic_abs_core_S`
    are the values with the core's multipoles taken from the whole system, and
    `e_perm_S`, `e_perm_C` the two classical sums (kcal/mol). The `wmv`
    files also carry the MLIP alone (`mlip_rel`, `mlip_abs`); at the other
    two levels `ml_vs_fullqm.py` adds it.
  - `benchmark_acetate_wmv_r0.csv`, `proton_scan_wmv.csv`: same columns.
  - `excitation_pna_roots.csv`, `excitation_pna_band.csv`: p-nitroaniline
    excitation energies per frame and configuration, as followed roots and as
    the intensity-weighted band centers of Table 4 (`run` is `full`, `vac` or
    `pc`; `config` is `r0`, `r0_ex20` or `r22`).
  - `screen_delta_scf.csv`: MLIP against full QM for the vertical energies,
    including the [Co(NH3)6]3+ spin gaps and electron attachments, bare and
    in 55 waters, on the frames in `data/frames/co_*`.
  - `qmml_dscf_<case>.csv`: QM/ML against full QM for the vertical energies
    of Figs. 5 and 6 and Table S7, per frame and QM region (`config` is `r0`,
    the solute alone, or `r22`, the waters within 2.2 Å added). `ml_de_ev`,
    `full_de_ev`, `mech_de_ev` and `elec_de_ev` are the energy differences
    from the MLIP alone, full QM, and mechanical and electrostatic embedding,
    in eV.

---

## Repository layout

```
qmml/        the package: embedding calculator (embedding.py), ORCA interface
             with point charges and orca_vpot (orca.py), molecule detection and
             QM-region selection (cluster.py), frame generation (geometry.py)
scripts/     command-line tools for every calculation in the paper
tests/       unit tests (no ORCA or MACE needed)
data/        input structures and MLIP trajectories
results/     benchmark outputs behind the paper's tables and figures
cluster/     example SLURM script
```

## Tests

```bash
pytest
```

The suite checks the multipole expansion, the Coulomb kernels and their
forces, the charge-response chain rule against finite differences with
stand-in models, the ORCA input and output handling, region selection and
restarts. It needs neither ORCA nor MACE.

## Not included

SI Section 5 (Tables S13 and S14) evaluates MACE-POLAR-1 on the core inside
the environment's charge densities. That calculation needs a modified model
evaluation and is not part of this package.

---

## Citation and license

Please cite the paper above if you use this code (see `CITATION.cff`).
Released under the MIT license.
