"""Resource & fidelity estimator for IonQ Forte: gate counts, expected fidelity, runtime, credit burn.

Transpiles a circuit to the target's native gateset (Forte: GPI/GPI2 + ZZ), counts native
1q/2q gates, and combines them with the device's *live* characterization (fidelity + timing,
pulled from the IonQ API) to predict per-circuit success probability, wall-clock time, and
gate-shot cost. Used as the pre-hardware shot-budget gate: never run on HW before
the simulator pre-check and this estimate agree.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import requests
from qiskit import QuantumCircuit, transpile

from ionq_auth import FORTE_ENTERPRISE, load_token

_API_URL = "https://api.ionq.co/v0.4"


@dataclass(frozen=True)
class DeviceSpec:
    """Live device characterization snapshot (fidelities dimensionless, times in seconds)."""

    backend: str
    date: str
    qubits: int
    fid_1q: float
    fid_2q: float
    fid_spam: float
    t_1q: float
    t_2q: float
    t_readout: float
    t_reset: float
    t1: float
    t2: float


@dataclass(frozen=True)
class GateShotPrice:
    """IonQ gate-shot pricing (USD). Defaults = Forte 1 / Forte Enterprise 1.

    Source: Azure Quantum pricing (learn.microsoft.com/azure/quantum/pricing, 2026-04-23),
    cross-checked against the IonQ research-credits estimator. The EM-off per-execution
    minimum matched the billed amount of a test job exactly (2026-06-16).

    Cost per program execution (one circuit):
        max( min_per_execution(em), r1·N_1q·shots + r2·N_2q·shots )
    The minimum applies PER circuit, so a batch of K circuits costs Σ_k max(min, gateshot_cost_k).
    """

    usd_per_1q_gateshot: float = 0.0001645
    usd_per_2q_gateshot: float = 0.001121
    min_em_off: float = 25.7899
    min_em_on: float = 168.195

    def min_per_execution(self, error_mitigation: bool) -> float:
        return self.min_em_on if error_mitigation else self.min_em_off

    @classmethod
    def aria(cls) -> "GateShotPrice":
        return cls(usd_per_1q_gateshot=0.000220, usd_per_2q_gateshot=0.000975,
                   min_em_off=12.4166, min_em_on=97.50)


@dataclass
class Estimate:
    backend: str
    n_qubits: int
    n_1q: int
    n_2q: int
    depth: int
    shots: int
    est_fidelity: float  # per-shot success probability proxy
    est_runtime_s: float  # serial wall-clock for all shots (gate time only)
    gateshots_1q: int
    gateshots_2q: int
    est_cost_usd: float
    cost_floored: bool  # True if the per-execution minimum dominates the gate-shot cost
    error_mitigation: bool
    spec: DeviceSpec
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Resource estimate — {self.backend} (char. {self.spec.date})",
            f"  qubits used / device : {self.n_qubits} / {self.spec.qubits}",
            f"  native 1q / 2q gates : {self.n_1q} / {self.n_2q}   depth {self.depth}",
            f"  est. circuit fidelity: {self.est_fidelity:.4f}  "
            f"(1q {self.spec.fid_1q:.4f}, 2q {self.spec.fid_2q:.4f}, spam {self.spec.fid_spam:.4f})",
            f"  shots                : {self.shots}",
            f"  gate-shots 1q / 2q   : {self.gateshots_1q:,} / {self.gateshots_2q:,}",
            f"  est. runtime (serial): {self.est_runtime_s:.2f} s",
        ]
        em = "on" if self.error_mitigation else "off"
        floor = "  ← at per-execution floor" if self.cost_floored else ""
        lines.append(f"  est. cost/circuit    : ${self.est_cost_usd:,.4f} (EM {em}){floor}")
        for w in self.warnings:
            lines.append(f"  ⚠️  {w}")
        return "\n".join(lines)


@functools.lru_cache(maxsize=8)
def _native_backend(system: str = FORTE_ENTERPRISE):
    """Cached native-gateset QPU backend (its Target drives transpilation).

    Cached because constructing it triggers a network qubit-count lookup; building it per
    circuit would make batch estimation slow and fragile (timeout → wrong qubit count).
    """
    from ionq_auth import get_qpu

    return get_qpu(system, gateset="native")


@functools.lru_cache(maxsize=8)
def fetch_device_spec(system: str = FORTE_ENTERPRISE) -> DeviceSpec:
    """Pull the current characterization for a QPU (e.g. 'forte-enterprise-1') from the IonQ API."""
    be = system if system.startswith("qpu.") else f"qpu.{system}"
    headers = {"Authorization": f"apiKey {load_token()}"}
    r = requests.get(f"{_API_URL}/backends/{be}/characterizations", headers=headers, timeout=20)
    r.raise_for_status()
    chars = r.json().get("characterizations", [])
    if not chars:
        raise RuntimeError(f"No characterization available for {be}.")
    d = chars[0]
    fid, tim = d["fidelity"], d["timing"]
    return DeviceSpec(
        backend=be,
        date=d.get("date", "?"),
        qubits=d.get("qubits", 0),
        fid_1q=fid["1q"]["median"],
        fid_2q=fid["2q"]["median"],
        fid_spam=fid["spam"]["median"],
        t_1q=tim["1q"],
        t_2q=tim["2q"],
        t_readout=tim["readout"],
        t_reset=tim["reset"],
        t1=tim["t1"],
        t2=tim["t2"],
    )


def estimate(
    circuit: QuantumCircuit,
    system: str = FORTE_ENTERPRISE,
    shots: int = 1000,
    price: GateShotPrice = GateShotPrice(),
    error_mitigation: bool = False,
    spec: DeviceSpec | None = None,
) -> Estimate:
    """Estimate resources for running `circuit` on a Forte system.

    Fidelity model: independent depolarizing per native gate, plus SPAM per measured qubit —
    P_success ≈ fid_1q^n1q · fid_2q^n2q · fid_spam^n_measured. This is an optimistic upper
    bound (ignores crosstalk and idle dephasing); use it for relative comparison and as the
    bias-variance pre-check baseline, not as an absolute fidelity promise.

    Cost = max(per-execution minimum, gate-shot cost). The minimum is PER circuit; for a batch
    use `batch_cost`. error_mitigation=False (debiasing off) per project policy.
    """
    spec = spec or fetch_device_spec(system)
    # Native gateset counts (GPI/GPI2 = 1q, ZZ/MS = 2q) on the actual target.
    native = transpile(
        circuit, backend=_native_backend(system), optimization_level=1
    )
    ops = native.count_ops()
    n_2q = ops.get("zz", 0) + ops.get("ms", 0)
    n_1q = ops.get("gpi", 0) + ops.get("gpi2", 0)
    n_measured = ops.get("measure", 0)
    n_qubits = circuit.num_qubits

    fidelity = (
        spec.fid_1q**n_1q * spec.fid_2q**n_2q * spec.fid_spam ** max(n_measured, 1)
    )
    runtime = shots * (n_1q * spec.t_1q + n_2q * spec.t_2q + n_measured * spec.t_readout)
    gs_1q, gs_2q = n_1q * shots, n_2q * shots

    gateshot_cost = (
        gs_1q * price.usd_per_1q_gateshot + gs_2q * price.usd_per_2q_gateshot
    )
    floor = price.min_per_execution(error_mitigation)
    cost = max(floor, gateshot_cost)

    warnings: list[str] = []
    if n_qubits > spec.qubits:
        warnings.append(f"circuit uses {n_qubits}q > device {spec.qubits}q")
    if n_qubits > 29:
        warnings.append("exceeds 29q cloud-simulator limit — no noisy pre-check possible")

    return Estimate(
        backend=spec.backend,
        n_qubits=n_qubits,
        n_1q=n_1q,
        n_2q=n_2q,
        depth=native.depth(),
        shots=shots,
        est_fidelity=fidelity,
        est_runtime_s=runtime,
        gateshots_1q=gs_1q,
        gateshots_2q=gs_2q,
        est_cost_usd=cost,
        cost_floored=gateshot_cost < floor,
        error_mitigation=error_mitigation,
        spec=spec,
        warnings=warnings,
    )


def batch_cost(estimates: list[Estimate]) -> dict[str, float]:
    """Aggregate credit burn for a batch of circuits (e.g. one per qDRIFT sample).

    The per-execution minimum applies to each circuit independently, so total = Σ cost_i.
    Reports how much of the bill is forced by the floor vs. actual gate-shots — the key
    qDRIFT pacing signal (many shallow circuits ⇒ floor-dominated).
    """
    total = sum(e.est_cost_usd for e in estimates)
    n_floored = sum(e.cost_floored for e in estimates)
    floor_usd = sum(e.est_cost_usd for e in estimates if e.cost_floored)
    return {
        "n_circuits": len(estimates),
        "total_usd": total,
        "n_at_floor": n_floored,
        "floor_usd": floor_usd,
        "gateshot_usd": total - floor_usd,
    }
