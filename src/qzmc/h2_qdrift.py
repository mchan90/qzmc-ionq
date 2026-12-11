"""Sliced qDRIFT Hadamard-test circuits for H2 (4q JW + ancilla q4), hand-built for IonQ native lowering.

Same evolution as exact_engine.HadamardTestEngine._evolve (the QPU-0 reference): per slice the
drawn pool terms e^{−iθ_k P_k}, θ_k = factors[l_k]·t/N, then the exact diagonal layer e^{−iD t/r}
(D = qdrift_pool.diagonal_terms, Z + ZZ only); Strang variant = D(τ/2)·[V-block·D(τ)]…·V-block·D(τ/2).
Hand construction (instead of PauliEvolutionGate synthesis) fixes the 2q structure:
  * weight-4 pool term: 1q basis change, CX(0,1) CX(2,3) RZZ(2θ; q1,q3) CX(2,3) CX(0,1), undo → 5 2q;
  * D layer: Rz per Z term, one RZZ per ZZ term (6 for H2) → native arbitrary-angle ZZ.
Lowering: `pretranspile` (parametric, basis rz/sx/x/cz/rzz) fixes the gate structure once; after
binding t, `lower_bound` maps each gate 1:1 to GPI/GPI2/ZZ with virtual-Z frames, reducing ZZ angles
into (−0.25, 0.25] turns with Z⊗Z frame corrections — identical native structure for every t
(incl. the t=0 reference).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from qzmc.qdrift_pool import QdriftPool

ANC = 4


def _pauli_rotation(qc: QuantumCircuit, pauli: str, theta) -> None:
    """e^{−iθP} for a weight-4 Pauli string (qiskit order: pauli[0] acts on q3)."""
    ops = {3 - i: p for i, p in enumerate(pauli)}
    if sorted(ops) != [0, 1, 2, 3] or "I" in ops.values() or "Z" in ops.values():
        raise ValueError(f"expected a weight-4 X/Y string, got {pauli}")
    for q, p in ops.items():
        if p == "X":
            qc.h(q)
        else:  # Y → Z via S†, H
            qc.sdg(q)
            qc.h(q)
    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.rzz(2 * theta, 1, 3)
    qc.cx(2, 3)
    qc.cx(0, 1)
    for q, p in ops.items():
        qc.h(q)
        if p == "Y":
            qc.s(q)


def _diag_layer(qc: QuantumCircuit, diag: SparsePauliOp, tau) -> None:
    """e^{−iτD}: Rz(2cτ) per Z_i, RZZ(2cτ) per Z_iZ_j (all terms commute)."""
    for label, c in zip(diag.paulis.to_labels(), diag.coeffs):
        zs = [3 - i for i, p in enumerate(label) if p == "Z"]
        ang = 2 * float(np.real(c)) * tau
        if len(zs) == 1:
            qc.rz(ang, zs[0])
        elif len(zs) == 2:
            qc.rzz(ang, zs[0], zs[1])
        else:
            raise ValueError(f"unexpected diagonal term {label}")


class H2QdriftCircuits:
    """real/imag circuits for one qDRIFT draw `index` (length N, divisible by n_slices)."""

    def __init__(self, pool: QdriftPool, diag: SparsePauliOp, n_slices: int,
                 strang: bool = False) -> None:
        self.pool, self.diag, self.r, self.strang = pool, diag, n_slices, strang
        self.t = Parameter("t")

    def _evolution(self, qc: QuantumCircuit, index: list[int]) -> None:
        n = len(index)
        if n % self.r:
            raise ValueError(f"N={n} not divisible by r={self.r}")
        per, dt, tau = n // self.r, self.t / n, self.t / self.r
        k = 0
        if self.strang:
            _diag_layer(qc, self.diag, tau / 2)
        for s in range(self.r):
            for _ in range(per):
                _pauli_rotation(qc, self.pool.paulis[index[k]], self.pool.factors[index[k]] * dt)
                k += 1
            last = s == self.r - 1
            _diag_layer(qc, self.diag, tau / 2 if (self.strang and last) else tau)

    def _base(self, index: list[int]) -> QuantumCircuit:
        qc = QuantumCircuit(5, 5)
        qc.h(ANC)
        qc.cx(ANC, 0)
        qc.cx(ANC, 2)
        self._evolution(qc, index)
        qc.cx(ANC, 2)
        qc.cx(ANC, 0)
        return qc

    def real(self, index: list[int]) -> QuantumCircuit:
        qc = self._base(index)
        qc.h(ANC)
        qc.measure(range(5), range(5))
        return qc

    def imag(self, index: list[int]) -> QuantumCircuit:
        qc = self._base(index)
        qc.sdg(ANC)
        qc.h(ANC)
        qc.measure(range(5), range(5))
        return qc


def pretranspile(qc: QuantumCircuit) -> QuantumCircuit:
    """Parametric optimization in the {rz, sx, x, cz, rzz} basis (fixes the native structure)."""
    from qiskit import transpile

    return transpile(qc, basis_gates=["rz", "sx", "x", "cz", "rzz"], optimization_level=3)


def lower_bound(pre: QuantumCircuit) -> QuantumCircuit:
    """1:1 native lowering of a *bound* pretranspiled circuit (virtual-Z frames, see module doc).

    rzz(φ) = e^{−iφ/2 ZZ} = ZZ(φ/2π); θ → θ − k/2 with k chosen so θ ∈ (−0.25, 0.25], each
    ZZ(1/2) = −i Z⊗Z absorbed as frame += π on both qubits (global phase dropped).
    cz → ZZ(0.25) with frame += 3π/2 on both (as qzmc.h2_exact.lower_to_native).
    """
    from qiskit_ionq import GPI2Gate, GPIGate, ZZGate

    out = QuantumCircuit(pre.num_qubits, pre.num_clbits)
    frame = [0.0] * pre.num_qubits
    two_pi = 2 * np.pi
    for inst in pre.data:
        name = inst.operation.name
        qs = [pre.find_bit(q).index for q in inst.qubits]
        if name == "rz":
            frame[qs[0]] += float(inst.operation.params[0])
        elif name == "sx":
            out.append(GPI2Gate((-frame[qs[0]] / two_pi) % 1.0), [out.qubits[qs[0]]])
        elif name == "x":
            out.append(GPIGate((-frame[qs[0]] / two_pi) % 1.0), [out.qubits[qs[0]]])
        elif name == "cz":
            out.append(ZZGate(0.25), [out.qubits[q] for q in qs])
            for q in qs:
                frame[q] += 1.5 * np.pi
        elif name == "rzz":
            theta = float(inst.operation.params[0]) / two_pi
            k = int(np.ceil(theta / 0.5 - 0.5))  # θ − k/2 ∈ (−0.25, 0.25]
            out.append(ZZGate(theta - 0.5 * k), [out.qubits[q] for q in qs])
            if k % 2:
                for q in qs:
                    frame[q] += np.pi
        elif name == "measure":
            out.measure(qs[0], pre.find_bit(inst.clbits[0]).index)
        elif name == "barrier":
            continue
        else:
            raise ValueError(f"unexpected gate after basis translation: {name}")
    return out
