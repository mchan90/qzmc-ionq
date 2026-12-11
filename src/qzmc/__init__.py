"""qDRIFT+QZMC pipeline for IonQ Forte, ported from our earlier superconducting-hardware code.

QZMC: Han, Park, Choi, npj Quantum Information 11, 46 (2025). Numerical post-processing
routines are ported verbatim (MPI scaffolding removed); the vectorized fast paths agree
with the verbatim ones to < 2e-16.
"""

from qzmc.molecule import MolecularSystem, build_ch4, build_h2, build_molecule
from qzmc.postprocess import (
    compute_F_approx_deriv_from_amplitudes,
    compute_F_approx_from_amplitudes,
    estimate_energy,
    get_minimum_valid_x,
    mitigate_amplitudes,
)
from qzmc.qdrift_pool import QdriftPool, build_qdrift_pool
