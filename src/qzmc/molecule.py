"""Molecular setup for the qDRIFT+QZMC pipeline: pyscf/ffsim active space + reference energies.

Mirrors the pyscf stage of our earlier CH4 pipeline:
RHF → ffsim.MolecularData.from_scf(active_space) → (h1, h2, constant), plus
full-space FCI and the exact active-space ground energy as references.

Regression anchors (CH4 R_eq, STO-3G, C-1s frozen): norb=8, nelec=(4,4),
e_hf=-39.72681, e_fci=-39.80569.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


CH4_ATOM = '''
    C   0.00000   0.00000   0.00000
    H   0.62760   0.62760   0.62760
    H  -0.62760  -0.62760   0.62760
    H   0.62760  -0.62760  -0.62760
    H  -0.62760   0.62760  -0.62760
    '''


@dataclass
class MolecularSystem:
    """Active-space molecular data + reference energies for one geometry."""

    name: str
    norb: int
    nelec: tuple[int, int]
    h1: np.ndarray            # active-space one-body tensor
    h2: np.ndarray            # active-space two-body tensor
    e_vacuum: float           # mol_hamiltonian.constant (core + nuclear)
    e_hf: float               # RHF total energy
    e_fci: float              # full-space FCI total energy (pyscf)
    e_exact_active: float     # exact ground energy of the *active-space* Hamiltonian
    mol_data: object          # ffsim.MolecularData (state prep, linear_operator)

    @property
    def n_qubit(self) -> int:
        return 2 * self.norb


def build_molecule(
    atom: str,
    name: str,
    basis: str = "sto-3g",
    active_space: Optional[Sequence[int]] = None,
    symmetry: bool = False,
) -> MolecularSystem:
    """RHF + active-space ffsim Hamiltonian + FCI / exact-active references."""
    import ffsim
    from pyscf import fci, gto, scf
    from scipy.sparse.linalg import eigsh

    mol = gto.M(atom=atom, basis=basis, symmetry=symmetry)
    mol.build()
    mf = scf.RHF(mol).run()

    mol_data = ffsim.MolecularData.from_scf(mf, active_space=active_space)
    norb, nelec = mol_data.norb, mol_data.nelec
    ham = mol_data.hamiltonian

    cisolver = fci.FCI(mf)
    e_fci, _ = cisolver.kernel()

    ham_op = ffsim.linear_operator(ham, norb=norb, nelec=nelec)
    dim = ham_op.shape[0]
    if dim <= 512:
        e_exact_active = float(np.linalg.eigvalsh(ham_op @ np.eye(dim))[0])
    else:
        e_exact_active = float(eigsh(ham_op, k=1, which="SA")[0][0])

    return MolecularSystem(
        name=name,
        norb=norb,
        nelec=nelec,
        h1=np.array(ham.one_body_tensor),
        h2=np.array(ham.two_body_tensor),
        e_vacuum=float(ham.constant),
        e_hf=float(mf.e_tot),
        e_fci=float(e_fci),
        e_exact_active=e_exact_active,
        mol_data=mol_data,
    )


def build_h2(bond_length: float = 0.735) -> MolecularSystem:
    """H2 / STO-3G, full space (norb=2, 4 qubits JW without tapering)."""
    atom = f"H 0 0 0; H 0 0 {bond_length}"
    return build_molecule(atom, name=f"H2_R{bond_length:g}")


def build_ch4() -> MolecularSystem:
    """CH4 R_eq / STO-3G with C-1s frozen (legacy regression target: 16 qubits).

    symmetry=True matters: the legacy *hardware* pipeline used symmetry-adapted
    orbitals, which zero out many h2 elements — pool L=1240, λ=14.078 vs
    L=4552, λ=21.03 with symmetry=False (33 % smaller qDRIFT λ for free).
    """
    from pyscf import gto

    mol = gto.M(atom=CH4_ATOM, basis="sto-3g", symmetry=True)
    active = range(1, mol.nao_nr())
    return build_molecule(CH4_ATOM, name="CH4_Req", active_space=active, symmetry=True)


def exact_amplitudes(
    system: MolecularSystem,
    times: np.ndarray,
) -> np.ndarray:
    """Exact A(t)=⟨ψ_HF|e^{−iHt}|ψ_HF⟩ on the active space (legacy compute_amplitudes math).

    Dense eigendecomposition of the ffsim linear operator — fine up to ~CH4 size
    (dim 4900); use the Lanczos route from the legacy notebook beyond that.
    """
    import ffsim

    ham_op = ffsim.linear_operator(
        system.mol_data.hamiltonian, norb=system.norb, nelec=system.nelec
    )
    dim = ham_op.shape[0]
    h_dense = ham_op @ np.eye(dim)
    eigen_e, eigen_v = np.linalg.eigh(h_dense)
    psi = ffsim.hartree_fock_state(system.norb, system.nelec)
    vec = eigen_v.conj().T @ psi
    weights = np.abs(vec) ** 2
    return np.array([np.sum(weights * np.exp(-1j * t * eigen_e)) for t in times])
