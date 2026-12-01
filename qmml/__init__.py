"""Subtractive QM/ML embedding with machine-learned multipoles.

    E = E_ML(S) - E_ML(C) + E_QM^vac(C)
          + lambda [ ( E_QM^pc(C) - E_QM^vac(C) ) - E_perm^class ]

S is the full system, C the QM core, lambda (`pc_scale`) 0 for mechanical
and 1 for electrostatic embedding. See README.md.
"""

__version__ = "0.1.0"

from qmml.embedding import (  # noqa: F401
    ElectrostaticQMML,
    CalculatorCharges,
    FileCharges,
    build_ml_calculator,
    coulomb_interaction,
    diagnose_forces,
    expand_multipoles,
    measure_energy_noise,
    per_term_force_check,
)
from qmml.orca import (  # noqa: F401
    ORCAPointCharges,
    build_keywords,
)
from qmml.cluster import (  # noqa: F401
    find_molecules,
    select_qm_region,
    resume_from_trajectory,
)
from qmml.geometry import (  # noqa: F401
    make_geometries,
    min_intermolecular,
    hbond_cuts,
    fit_residual,
)

__all__ = [n for n in dir() if not n.startswith("_")]
