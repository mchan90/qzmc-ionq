"""Sector-exact compiled control-free Hadamard-test circuits for H2/STO-3G (4q JW + ancilla).

Why this works: in the JW register (ffsim order q0=0α, q1=1α, q2=0β, q3=1β) the H2 Hamiltonian
couples HF=|q0,q2 occupied⟩ only to DE=|q1,q3 occupied⟩ (pair excitation, g = 4·0.04523 Ha at R_eq),
and the vacuum is an exact eigenstate. The Hadamard test only ever touches span{vac, HF, DE}, so the
propagator U' = e^{−i(H − e_vac)t} restricted to that span is a 2×2 unitary on the HF/DE block
(identity on vac). Symmetric Euler form of that block:

    e^{−i(δσz + gσx)t} = e^{−iασz} e^{−iβσx} e^{−iασz},
    sin β = (g/ω) sin ωt,  α = −½ arg(cos ωt − i(δ/ω) sin ωt),  ω = √(δ² + g²),

times the block phase e^{−imt}, m = (d_HF + d_DE)/2 − e_vac. On hardware:
  * e^{−iασz}  → single-qubit Rz layer, Z_b = (Z1 + Z3 − Z0 − Z2)/4  (= +1 HF, −1 DE, 0 vac);
  * e^{−imt}   → single-qubit Rz layer, N/2 = Σ(1 − Z_i)/4 (global scalar dropped);
  * e^{−iβσx}  → CX ladder (pivot q0) maps HF/DE to differ only in q0 with q1 = 1 (vac: q1 = 0),
                 then CRx(2β) q1→q0, then ladder back. Exact on the sector only — NOT the full-Fock
                 e^{−iHt}; this is a classically precompiled propagator (same status as the KAK compile
                 of the 2q-reduced H2 in Han et al. npj QI 2025), so the run tests the QZMC estimator +
                 hardware noise, not Hamiltonian-simulation scalability.

Ideal final system register: 0000 (ancilla-0 branch) or 1111 (ancilla-1 branch, DE component after
un-prep); any other bitstring is a detected error → free post-selection.

Angles are qiskit Parameters so the circuit is transpiled to IonQ native gates ONCE and the numeric
angles are bound afterwards — the t=0 reference therefore keeps the identical native gate structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from qzmc.molecule import MolecularSystem
from qzmc.qdrift_pool import build_qdrift_pool

ANC = 4  # ancilla qubit index; system = q0..q3


@dataclass(frozen=True)
class H2Block:
    """2×2 HF/DE block of H − e_vac (Ha) and the derived Euler-angle map."""

    d_hf: float
    d_de: float
    g: float
    e_vac: float
    hf_index: int
    de_index: int

    @property
    def delta(self) -> float:
        return 0.5 * (self.d_hf - self.d_de)

    @property
    def m(self) -> float:
        return 0.5 * (self.d_hf + self.d_de) - self.e_vac

    def angles(self, t: float) -> tuple[float, float, float]:
        """(α, β, φ_m = m·t) such that the compiled block = e^{−iφ_m} e^{−iασz} e^{−iβσx} e^{−iασz}."""
        omega = float(np.hypot(self.delta, self.g))
        s, c = np.sin(omega * t), np.cos(omega * t)
        beta = float(np.arcsin(self.g / omega * s))
        alpha = float(-0.5 * np.angle(c - 1j * self.delta / omega * s))
        return alpha, beta, self.m * t

    def amplitude(self, t: float) -> complex:
        """Ideal Hadamard-test signal z(t) = ⟨HF|e^{−i(H−e_vac)t}|HF⟩ (closed form)."""
        omega = float(np.hypot(self.delta, self.g))
        return complex(np.exp(-1j * self.m * t)
                       * (np.cos(omega * t) - 1j * self.delta / omega * np.sin(omega * t)))


def h2_block(system: MolecularSystem) -> H2Block:
    """Extract the HF/DE block from the full 16×16 JW Hamiltonian (identity fixed by H[vac,vac]=e_vac)."""
    paulis, coeffs = build_qdrift_pool(system.h1, system.h2, system.norb, include_diagonal=True)
    from qiskit.quantum_info import SparsePauliOp

    h = SparsePauliOp(paulis, coeffs).simplify().to_matrix()
    h = h + (system.e_vacuum - h[0, 0].real) * np.eye(h.shape[0])
    hf_index = 0b0101  # little-endian: q0, q2 occupied (ffsim PrepareHartreeFockJW, nelec=(1,1))
    de_index = 0b1010
    couplings = np.abs(h[hf_index]).copy()
    couplings[hf_index] = 0.0
    if int(np.argmax(couplings)) != de_index or np.sum(couplings > 1e-10) != 1:
        raise ValueError("HF does not couple to DE alone — block assumption violated")
    return H2Block(d_hf=float(h[hf_index, hf_index].real), d_de=float(h[de_index, de_index].real),
                   g=float(h[hf_index, de_index].real), e_vac=system.e_vacuum,
                   hf_index=hf_index, de_index=de_index)


class H2ExactCircuits:
    """Parametric real/imag Hadamard-test circuits; bind (α, β, φ_m) per MC time sample."""

    def __init__(self) -> None:
        self.alpha = Parameter("alpha")
        self.beta = Parameter("beta")
        self.phi_m = Parameter("phi_m")

    def _rz_layers(self, qc: QuantumCircuit, with_m: bool) -> None:
        # e^{−iα Z_b}: Rz(θ)=e^{−iθZ/2} ⇒ θ = +α/2 on q1,q3 and −α/2 on q0,q2.
        # e^{−iφ_m N/2} (global scalar dropped): Rz(−φ_m/2) on every system qubit.
        for q, sgn in ((0, -1), (1, 1), (2, -1), (3, 1)):
            angle = sgn * self.alpha / 2
            if with_m:
                angle = angle - self.phi_m / 2
            qc.rz(angle, q)

    def _base(self) -> QuantumCircuit:
        qc = QuantumCircuit(5, 5)
        qc.h(ANC)
        qc.cx(ANC, 0)
        qc.cx(ANC, 2)                      # controlled HF prep
        self._rz_layers(qc, with_m=True)   # e^{−iφ_m N/2} e^{−iα Z_b}
        for q in (1, 2, 3):
            qc.cx(0, q)                    # HF→(1,1,0,1), DE→(0,1,0,1), vac→0
        qc.crx(2 * self.beta, 1, 0)        # e^{−iβσx} on the block, vac untouched (q1=0)
        for q in (3, 2, 1):
            qc.cx(0, q)
        self._rz_layers(qc, with_m=False)  # e^{−iα Z_b}
        qc.cx(ANC, 2)
        qc.cx(ANC, 0)                      # controlled HF un-prep
        return qc

    def real(self) -> QuantumCircuit:
        qc = self._base()
        qc.h(ANC)
        qc.measure(range(5), range(5))
        return qc

    def imag(self) -> QuantumCircuit:
        qc = self._base()
        qc.sdg(ANC)
        qc.h(ANC)
        qc.measure(range(5), range(5))
        return qc

    def bind(self, qc: QuantumCircuit, block: H2Block, t: float) -> QuantumCircuit:
        a, b, pm = block.angles(t)
        params = {p.name: p for p in qc.parameters}
        values = {"alpha": a, "beta": b, "phi_m": pm}
        return qc.assign_parameters({params[k]: v for k, v in values.items() if k in params})


def ancilla_z(counts: dict[str, int], postselect: bool) -> tuple[float, int]:
    """⟨Z_anc⟩ from 5-bit counts (qiskit key order q4…q0). postselect keeps system ∈ {0000, 1111}.

    Returns (⟨Z⟩, n_kept). Bitstrings may contain spaces (multiple registers) — stripped.
    """
    num, kept = 0, 0
    for key, n in counts.items():
        bits = key.replace(" ", "")
        anc, sysbits = bits[0], bits[1:]
        if postselect and sysbits not in ("0000", "1111"):
            continue
        num += n if anc == "0" else -n
        kept += n
    return (num / kept if kept else float("nan")), kept


def to_native_compact(qc: QuantumCircuit, system: str) -> QuantumCircuit:
    """Transpile (parametric) `qc` to IonQ native gates and shrink back to its own width.

    Native transpile against the backend pads to the device width (36q) and may permute
    qubits; we map every physical qubit back to its virtual index via the final layout so the
    result acts on qubits 0..n−1 exactly like `qc` (ancilla stays at ANC, clbits unchanged).
    """
    from qiskit import transpile

    from resource_estimator import _native_backend

    nat = transpile(qc, backend=_native_backend(system), optimization_level=1)
    v_of_p = {p: v for v, p in enumerate(nat.layout.final_index_layout())}
    out = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for inst in nat.data:
        idx = [v_of_p[nat.find_bit(q).index] for q in inst.qubits]
        cl = [nat.find_bit(c).index for c in inst.clbits]
        out.append(inst.operation, [out.qubits[i] for i in idx], [out.clbits[c] for c in cl])
    return out


def lower_to_native(qc: QuantumCircuit) -> QuantumCircuit:
    """Hand lowering to IonQ native gates with virtual-Z frame tracking (Rz costs no pulse).

    qiskit-ionq's own translation turns every Rz into physical GPI/GPI2 pulses (183 1q for this
    circuit); here: (1) qiskit optimizes `qc` in the {rz, sx, x, cz} basis (parameters kept),
    (2) each qubit carries a frame f (logical = Rz(f)·native), and
        rz(λ) → f += λ                              (no gate)
        sx    → GPI2(−f/2π)   [Rz(−f)·Rx(π/2)·Rz(f), global phase dropped]
        x     → GPI(−f/2π)
        cz    → ZZ(0.25) and f += 3π/2 on both qubits
                [CZ ∝ Rz(π/2)⊗Rz(π/2) · e^{+iπ/4 ZZ},  e^{+iπ/4 ZZ} ∝ ZZ(0.25)·Rz(π)⊗Rz(π)]
    Final frames are dropped (Z-basis measurement). Conventions (qiskit-ionq, turns):
    GPI(φ)=[[0,e^{−2πiφ}],[e^{2πiφ},0]], GPI2(φ)=(1/√2)[[1,−ie^{−2πiφ}],[−ie^{2πiφ},1]],
    ZZ(θ)=exp(−iπθ Z⊗Z). Exactness is asserted numerically in experiments/h2_exact_compile.py.
    """
    from qiskit import transpile
    from qiskit_ionq import GPI2Gate, GPIGate, ZZGate

    pre = transpile(qc, basis_gates=["rz", "sx", "x", "cz"], optimization_level=3)
    out = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    frame: list = [0.0] * qc.num_qubits
    two_pi = 2 * np.pi
    for inst in pre.data:
        name = inst.operation.name
        qs = [pre.find_bit(q).index for q in inst.qubits]
        if name == "rz":
            frame[qs[0]] = frame[qs[0]] + inst.operation.params[0]
        elif name == "sx":
            out.append(GPI2Gate(-frame[qs[0]] / two_pi), [out.qubits[qs[0]]])
        elif name == "x":
            out.append(GPIGate(-frame[qs[0]] / two_pi), [out.qubits[qs[0]]])
        elif name == "cz":
            out.append(ZZGate(0.25), [out.qubits[q] for q in qs])
            for q in qs:
                frame[q] = frame[q] + 1.5 * np.pi
        elif name == "measure":
            cl = [pre.find_bit(c).index for c in inst.clbits]
            out.measure(qs[0], cl[0])
        elif name == "barrier":
            continue
        else:
            raise ValueError(f"unexpected gate after basis translation: {name}")
    return out


def wrap_phases(qc: QuantumCircuit) -> QuantumCircuit:
    """Reduce bound GPI/GPI2 phases to [0, 1) turns (gate action is 1-periodic in φ)."""
    from qiskit_ionq import GPI2Gate, GPIGate

    out = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for inst in qc.data:
        op = inst.operation
        if op.name in ("gpi", "gpi2"):
            phi = float(op.params[0]) % 1.0
            op = GPIGate(phi) if op.name == "gpi" else GPI2Gate(phi)
        out.append(op, inst.qubits, inst.clbits)
    return out
