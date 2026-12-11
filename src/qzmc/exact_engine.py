"""Fast exact evaluation of the control-free Hadamard-test signal (QPU-0 scan engine).

Computes z(t) = ⟨φ0|φ1⟩ with φ0 = U|vac⟩, φ1 = Prep† U Prep|vac⟩ for a qDRIFT
realization U = Π_k e^{−iθ_k P_k} by direct statevector algebra on the system
register (no ancilla): the real/imag circuits measure ⟨Z_anc⟩ = Re z / Im z.
Equivalence to the compiled hardware circuits is checked in
experiments/h2_exact_compile.py and experiments/h2_qdrift_compile.py.
"""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

from qzmc.qdrift_pool import QdriftPool


class HadamardTestEngine:
    """Exact z(t, index) for one molecule + pool, with cached Pauli matrices.

    Supports the sliced scheme (n_slices=r ≥ 1): U = Π_slices [e^{−iDt/r} · Π e^{−iθP}]
    with D the exact diagonal propagator (diag_op from qdrift_pool.diagonal_terms).
    r=0 reproduces the legacy off-diagonal-only scheme (D as scalar shift e_HF).
    """

    def __init__(
        self,
        norb: int,
        nelec: tuple[int, int],
        pool: QdriftPool,
        diag_op: "SparsePauliOp | None" = None,
        prep_circuit=None,
    ) -> None:
        self.pool = pool
        self.n_qubit = 2 * norb
        dim = 2 ** self.n_qubit

        if prep_circuit is None:
            import ffsim

            prep = ffsim.qiskit.PrepareHartreeFockJW(norb, nelec)
            prep_circuit = __import__("qiskit").QuantumCircuit(self.n_qubit)
            prep_circuit.append(prep, range(self.n_qubit))
        self._prep_u = Operator(prep_circuit).data  # (dim, dim) exact unitary

        self.vac = np.zeros(dim, dtype=complex)
        self.vac[0] = 1.0
        self.hf = Statevector(prep_circuit).data  # Prep|vac⟩

        self._pauli_mats = [
            SparsePauliOp(p).to_matrix(sparse=True) for p in pool.paulis
        ]
        self.d_vec: np.ndarray | None = None
        if diag_op is not None:
            self.d_vec = np.real(diag_op.to_matrix(sparse=True).diagonal())
        self._v_eig: tuple[np.ndarray, np.ndarray] | None = None
        # Strang (2nd-order) splitting: D half-layers around each slice's V block.
        # Circuit cost ≈ identical (adjacent half-layers merge); error dt² → dt³/slice.
        self.strang: bool = False

    def _evolve(self, v: np.ndarray, index: list[int], t: float, n_slices: int = 0) -> np.ndarray:
        """Apply U (circuit order): qDRIFT rotations, θ_k = factors[l_k]·t/N_total,
        with an exact diagonal phase layer e^{−iDt/r} after each of the r slices."""
        n_total = len(index)
        dt = t / n_total
        out = v
        if n_slices <= 0:
            for l in index:
                theta = self.pool.factors[l] * dt
                out = np.cos(theta) * out - 1j * np.sin(theta) * (self._pauli_mats[l] @ out)
            return out

        if self.d_vec is None:
            raise ValueError("sliced evolution requires diag_op at construction")
        if n_total % n_slices != 0:
            raise ValueError(f"len(index)={n_total} not divisible by n_slices={n_slices}")
        per = n_total // n_slices
        k = 0
        if self.strang:
            half = np.exp(-1j * self.d_vec * (t / (2 * n_slices)))
            for _ in range(n_slices):
                out = half * out
                for _ in range(per):
                    theta = self.pool.factors[index[k]] * dt
                    out = np.cos(theta) * out - 1j * np.sin(theta) * (self._pauli_mats[index[k]] @ out)
                    k += 1
                out = half * out
            return out
        diag_phase = np.exp(-1j * self.d_vec * (t / n_slices))
        for _ in range(n_slices):
            for _ in range(per):
                theta = self.pool.factors[index[k]] * dt
                out = np.cos(theta) * out - 1j * np.sin(theta) * (self._pauli_mats[index[k]] @ out)
                k += 1
            out = diag_phase * out
        return out

    def measured_z(self, index: list[int], t: float, n_slices: int = 0) -> complex:
        """z = ⟨φ0|φ1⟩; the real/imag circuits' ancilla ⟨Z⟩ are Re z / Im z."""
        if t == 0.0:
            return 1.0 + 0.0j
        phi0 = self._evolve(self.vac, index, t, n_slices)
        phi1 = self._prep_u.conj().T @ self._evolve(self.hf, index, t, n_slices)
        return complex(np.vdot(phi0, phi1))

    # ---- deterministic arms (method comparison) --------------------------- #

    def _evolve_trotter(self, v: np.ndarray, t: float, n_slices: int) -> np.ndarray:
        """First-order deterministic Trotter: per slice apply ALL pool terms with
        θ_j = c_j·(t/r) (fixed order), then the exact diagonal layer."""
        if self.d_vec is None:
            raise ValueError("trotter evolution requires diag_op")
        dt = t / n_slices
        out = v

        def v_block(w: np.ndarray) -> np.ndarray:
            for j in range(len(self.pool)):
                theta = self.pool.coeffs[j] * dt
                w = np.cos(theta) * w - 1j * np.sin(theta) * (self._pauli_mats[j] @ w)
            return w

        if self.strang:
            half = np.exp(-1j * self.d_vec * dt / 2)
            for _ in range(n_slices):
                out = half * v_block(half * out)
            return out
        diag_phase = np.exp(-1j * self.d_vec * dt)
        for _ in range(n_slices):
            out = diag_phase * v_block(out)
        return out

    def measured_z_trotter(self, t: float, n_slices: int) -> complex:
        if t == 0.0:
            return 1.0 + 0.0j
        phi0 = self._evolve_trotter(self.vac, t, n_slices)
        phi1 = self._prep_u.conj().T @ self._evolve_trotter(self.hf, t, n_slices)
        return complex(np.vdot(phi0, phi1))

    def _evolve_exact_v(self, v: np.ndarray, t: float, n_slices: int) -> np.ndarray:
        """Exact-V arm: e^{−iV·t/r} applied exactly (dense eigh, cached), then D layer."""
        if self.d_vec is None:
            raise ValueError("exact-V evolution requires diag_op")
        if self._v_eig is None:
            v_mat = sum(
                float(self.pool.coeffs[j]) * self._pauli_mats[j].toarray()
                for j in range(len(self.pool))
            )
            self._v_eig = np.linalg.eigh(v_mat)
        ev, u_mat = self._v_eig
        dt = t / n_slices
        prop = (u_mat * np.exp(-1j * ev * dt)) @ u_mat.conj().T
        out = v
        if self.strang:
            half = np.exp(-1j * self.d_vec * dt / 2)
            for _ in range(n_slices):
                out = half * (prop @ (half * out))
            return out
        diag_phase = np.exp(-1j * self.d_vec * dt)
        for _ in range(n_slices):
            out = diag_phase * (prop @ out)
        return out

    def measured_z_exact_v(self, t: float, n_slices: int) -> complex:
        if t == 0.0:
            return 1.0 + 0.0j
        phi0 = self._evolve_exact_v(self.vac, t, n_slices)
        phi1 = self._prep_u.conj().T @ self._evolve_exact_v(self.hf, t, n_slices)
        return complex(np.vdot(phi0, phi1))
