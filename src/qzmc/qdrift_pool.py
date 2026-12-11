"""qDRIFT Pauli pool for molecular Hamiltonians (JW, off-diagonal terms by default).

`build_qdrift_pool` is our earlier CH4 routine verbatim: hopping / density-hopping / all-different
two-body terms as individual Pauli strings. With include_diagonal=False the
diagonal part of H (density, density-density, constant) never enters the pool —
it is handled analytically in post-processing via the e_HF phase shift.

Regression anchors (CH4, STO-3G, C-1s frozen): L=1240, λ=14.078 Ha.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from qiskit.quantum_info import SparsePauliOp


def build_qdrift_pool(
    h1: np.ndarray,
    h2: np.ndarray,
    norb: int,
    include_diagonal: bool = False,
    tol: float = 1e-12,
) -> tuple[list[str], np.ndarray]:
    """Legacy verbatim: JW Pauli pool (strings, coefficients) from active-space tensors."""
    pool_dict: defaultdict[str, float] = defaultdict(float)
    n_qubits = 2 * norb

    def get_q(p: int, s: int) -> int:
        return p + s * norb

    def create(idx: int) -> SparsePauliOp:
        z = ['Z' if x < idx else 'I' for x in range(n_qubits)]
        z[idx] = 'X'
        op_x = SparsePauliOp("".join(z[::-1]), 0.5)
        z[idx] = 'Y'
        op_y = SparsePauliOp("".join(z[::-1]), -0.5j)
        return op_x + op_y

    def annihilate(idx: int) -> SparsePauliOp:
        z = ['Z' if x < idx else 'I' for x in range(n_qubits)]
        z[idx] = 'X'
        op_x = SparsePauliOp("".join(z[::-1]), 0.5)
        z[idx] = 'Y'
        op_y = SparsePauliOp("".join(z[::-1]), 0.5j)
        return op_x + op_y

    # 1. Density
    if include_diagonal:
        for s in (0, 1):
            for p in range(norb):
                c = -0.5 * h1[p, p]
                sum_q = sum(2 * h2[p, p, q, q] - h2[p, q, q, p] for q in range(norb))
                c -= 0.25 * sum_q
                if abs(c) > tol:
                    chars = ['I'] * n_qubits
                    chars[get_q(p, s)] = 'Z'
                    pool_dict["".join(chars[::-1])] += c

        # 2. Density-Density
        for I in range(n_qubits):
            p, s_p = I % norb, I // norb
            for J in range(I + 1, n_qubits):
                q, s_q = J % norb, J // norb
                c = 0.25 * h2[p, p, q, q] if s_p != s_q else 0.25 * (h2[p, p, q, q] - h2[p, q, q, p])
                if abs(c) > tol:
                    chars = ['I'] * n_qubits
                    chars[get_q(p, s_p)] = 'Z'
                    chars[get_q(q, s_q)] = 'Z'
                    pool_dict["".join(chars[::-1])] += c

    # 3. Hopping
    for s in (0, 1):
        for p in range(norb):
            for q in range(p + 1, norb):
                c = h1[p, q]
                sum_r = sum(h2[p, q, r, r] - 0.5 * h2[p, r, r, q] for r in range(norb))
                c = 0.5 * (c + sum_r)
                if abs(c) > tol:
                    idx_p, idx_q = sorted((get_q(p, s), get_q(q, s)))
                    for p_char in ('X', 'Y'):
                        chars = ['I'] * n_qubits
                        for i in range(idx_p + 1, idx_q):
                            chars[i] = 'Z'
                        chars[idx_p] = p_char
                        chars[idx_q] = p_char
                        pool_dict["".join(chars[::-1])] += c

    # 4. Density-Hopping
    for s_pq in (0, 1):
        for p in range(norb):
            for q in range(p + 1, norb):
                for s_r in (0, 1):
                    for r in range(norb):
                        if s_pq == s_r and (r == p or r == q):
                            continue
                        c = -0.25 * h2[p, q, r, r] if s_pq != s_r else -0.25 * (h2[p, q, r, r] - h2[p, r, r, q])
                        if abs(c) > tol:
                            idx_p, idx_q = sorted((get_q(p, s_pq), get_q(q, s_pq)))
                            idx_r = get_q(r, s_r)
                            for p_char in ('X', 'Y'):
                                chars = ['I'] * n_qubits
                                for i in range(idx_p + 1, idx_q):
                                    chars[i] = 'Z'
                                chars[idx_r] = 'I' if chars[idx_r] == 'Z' else 'Z'
                                chars[idx_p] = p_char
                                chars[idx_q] = p_char
                                pool_dict["".join(chars[::-1])] += c

    # 5. All Different
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            for k in range(n_qubits):
                for l in range(k + 1, n_qubits):
                    if (i, j) >= (k, l) or len({i, j, k, l}) < 4:
                        continue

                    p, s_i = i % norb, i // norb
                    q, s_j = j % norb, j // norb
                    r, s_k = k % norb, k // norb
                    s_idx, s_l = l % norb, l // norb

                    term1 = h2[p, r, q, s_idx] if (s_i == s_k and s_j == s_l) else 0.0
                    term2 = h2[p, s_idx, q, r] if (s_i == s_l and s_j == s_k) else 0.0
                    v_ijkl = term1 - term2

                    if abs(v_ijkl) > tol:
                        op = create(i) @ create(j) @ annihilate(l) @ annihilate(k)
                        op = op + op.adjoint()
                        for pauli_str, rel_coeff in op.to_list():
                            if pauli_str == 'I' * n_qubits:
                                continue
                            final_coeff = v_ijkl * rel_coeff.real
                            if abs(final_coeff) > tol:
                                pool_dict[pauli_str] += final_coeff

    filtered_items = [(p_str, c) for p_str, c in pool_dict.items() if abs(c) > tol]

    if not filtered_items:
        return [], np.array([])

    paulis, coeffs = zip(*filtered_items)
    return list(paulis), np.array(coeffs)


@dataclass(frozen=True)
class QdriftPool:
    """qDRIFT sampling data derived from a Pauli pool (legacy naming preserved)."""

    paulis: list[str]
    coeffs: np.ndarray
    probs: np.ndarray = field(init=False)
    factors: np.ndarray = field(init=False)
    lambda_sum: float = field(init=False)

    def __post_init__(self) -> None:
        abs_c = np.abs(self.coeffs)
        lam = float(np.sum(abs_c))
        object.__setattr__(self, "lambda_sum", lam)
        object.__setattr__(self, "probs", abs_c / lam)
        object.__setattr__(self, "factors", lam * np.sign(self.coeffs))

    def __len__(self) -> int:
        return len(self.paulis)

    @classmethod
    def from_tensors(cls, h1: np.ndarray, h2: np.ndarray, norb: int,
                     include_diagonal: bool = False) -> "QdriftPool":
        paulis, coeffs = build_qdrift_pool(h1, h2, norb, include_diagonal=include_diagonal)
        return cls(paulis=paulis, coeffs=coeffs)


def diagonal_terms(h1: np.ndarray, h2: np.ndarray, norb: int) -> SparsePauliOp:
    """Diagonal (I/Z-only) part D of the JW Hamiltonian, excluding the identity/constant.

    Used for the exact diagonal propagator e^{−iDt/r} between qDRIFT slices.
    The dropped identity component is a global phase that cancels in the
    control-free Hadamard-test interference (and ⟨vac|H_active|vac⟩ = 0, so the
    post-processing shift for sliced amplitudes is exactly e_vacuum).
    """
    paulis, coeffs = build_qdrift_pool(h1, h2, norb, include_diagonal=True)
    diag = [(p, c) for p, c in zip(paulis, coeffs) if set(p) <= {"I", "Z"}]
    return SparsePauliOp([p for p, _ in diag], np.array([c for _, c in diag]))


def sample_qdrift_indices(
    pool: QdriftPool,
    n_steps: int,
    nmc: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Draw qDRIFT term indices: one length-n_steps draw per MC sample (legacy get_qDRIFT_indices)."""
    return [
        [int(rng.choice(len(pool), p=pool.probs)) for _ in range(n_steps)]
        for _ in range(nmc)
    ]
