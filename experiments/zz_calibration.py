"""Independent Ramsey calibration of native arbitrary-angle ZZ(θ) on Forte: per-gate phase error vs θ, split into ZZ and single-qubit parts.

Each circuit runs 5 disjoint pairs (a, b) in parallel, pair p with its own θ_p ∈ THETAS:
    a: GPI2(0) · [ZZ(θ_p) on (a,b)]^K · GPI2(φ_an) · measure        b: (GPI(0) if b-state 1) · measure
With b in a Z eigenstate, ZZ(θ)=exp(−iπθ Z_aZ_b) acts on a as Rz(±2πθ) (sign = +1 for |0⟩, −1 for |1⟩), so the
ideal accumulated Rz angle is α = ±2πθK. Two analysis phases (φ_an = 0, 0.25 turn) give two quadratures; α and the
contrast C are fitted by least squares against the exact single-qubit response. Per-gate phase error
δ = (α_meas − α_ideal)/K; with b=|0⟩ / |1⟩:  δ0 = e_zz + e_1q,  δ1 = −e_zz + e_1q  ⇒  e_zz = (δ0 − δ1)/2, e_1q = (δ0 + δ1)/2.
Circuits: 2 quadratures × 2 b-states × N_REP repeats (job order = repeat-major → drift). Floor-limited shots.

  prepare --tag T   |   submit --tag T --backend sim|forte-enterprise-1 [--yes-spend] [--noise-model M]
  retrieve --tag T  |   analyze --tag T  |  selftest
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np
from qiskit import QuantumCircuit
from qiskit_ionq import GPI2Gate, GPIGate, ZZGate

DATA = Path(__file__).resolve().parent / "data" / "zz_cal"
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
THETAS = [0.0, 0.01, -0.01, 0.03, -0.03]
K, N_REP = 16, 3
FLOOR_USD, USD_1Q, USD_2Q = 25.7899, 0.0001645, 0.001121
N_Q = 10


def circuit(quad: int, b_state: int, thetas=THETAS, k: int = K) -> QuantumCircuit:
    qc = QuantumCircuit(N_Q, N_Q)
    for (a, b), th in zip(PAIRS, thetas):
        if b_state:
            qc.append(GPIGate(0.0), [b])
        qc.append(GPI2Gate(0.0), [a])
        for _ in range(k):
            qc.append(ZZGate(th), [a, b])
        qc.append(GPI2Gate(0.25 * quad), [a])
    qc.measure(range(N_Q), range(N_Q))
    return qc


def labels() -> list[str]:
    return [f"r{r}_b{b}_q{q}" for r in range(N_REP) for b in (0, 1) for q in (0, 1)]


def single_qubit_response(alpha: float, quad: int) -> float:
    """⟨Z⟩ of GPI2(0.25·quad)·Rz(α)·GPI2(0)|0⟩ (exact, global phases irrelevant)."""
    rz = np.diag([np.exp(-0.5j * alpha), np.exp(0.5j * alpha)])
    psi = np.asarray(GPI2Gate(0.25 * quad).to_matrix()) @ rz @ np.asarray(GPI2Gate(0.0).to_matrix()) @ np.array([1, 0])
    return float(abs(psi[0]) ** 2 - abs(psi[1]) ** 2)


_GRID = np.linspace(-np.pi, np.pi, 7201)
_RESP = np.array([[single_qubit_response(a, q) for a in _GRID] for q in (0, 1)])


def fit_alpha(m0: float, m1: float) -> tuple[float, float]:
    """(α, C) minimizing Σ_q (m_q − C·f_q(α))² with C ≥ 0 (C solved in closed form per α)."""
    num = m0 * _RESP[0] + m1 * _RESP[1]
    den = _RESP[0] ** 2 + _RESP[1] ** 2
    c = np.clip(num / den, 0, None)
    sse = (m0 - c * _RESP[0]) ** 2 + (m1 - c * _RESP[1]) ** 2
    i = int(np.argmin(sse))
    return float(_GRID[i]), float(c[i])


def z_of_qubit(counts: dict[str, int], q: int) -> float:
    tot = sum(counts.values())
    s = 0
    for key, n in counts.items():
        bits = key.replace(" ", "")
        s += n if bits[N_Q - 1 - q] == "0" else -n
    return s / tot


def wrap(x: float) -> float:
    return float((x + np.pi) % (2 * np.pi) - np.pi)


def analyze_counts(per_label: dict[str, dict[str, int]]) -> list[dict]:
    rows = []
    for r in range(N_REP):
        for p, ((a, _), th) in enumerate(zip(PAIRS, THETAS)):
            d = {}
            for b in (0, 1):
                m = [z_of_qubit(per_label[f"r{r}_b{b}_q{q}"], a) for q in (0, 1)]
                alpha, c = fit_alpha(*m)
                ideal = (1 if b == 0 else -1) * 2 * np.pi * th * K
                d[b] = (wrap(alpha - ideal) / K, c)
            e_zz = (d[0][0] - d[1][0]) / 2
            e_1q = (d[0][0] + d[1][0]) / 2
            rows.append({"rep": r, "pair": PAIRS[p], "theta": th, "delta_b0": d[0][0], "delta_b1": d[1][0],
                         "C_b0": d[0][1], "C_b1": d[1][1], "e_zz_rad": e_zz, "e_1q_rad": e_1q,
                         "e_zz_turn": e_zz / (2 * np.pi)})
    return rows


def ideal_counts(qc: QuantumCircuit, shots: int = 0) -> dict[str, int]:
    """Exact per-pair simulation (pairs are independent) → product-distribution counts (or probabilities×1e6)."""
    probs_q = {}
    for (a, b) in PAIRS:
        sub = QuantumCircuit(2)
        for inst in qc.data:
            qs = [qc.find_bit(x).index for x in inst.qubits]
            if inst.operation.name != "measure" and set(qs) <= {a, b}:
                sub.append(inst.operation, [sub.qubits[0 if x == a else 1] for x in qs])
        from qiskit.quantum_info import Operator
        psi = Operator(sub).data[:, 0]
        p = np.abs(psi) ** 2  # index = b_bit*2 + a_bit
        probs_q[a] = p[0] + p[2]  # P(a=0)
        probs_q[b] = p[0] + p[1]  # P(b=0)
    # report as marginal-consistent pseudo-counts: one key per qubit pattern is overkill — encode marginals only
    n = 10 ** 6
    out: dict[str, int] = {}
    # build independent-qubit product counts for the measured marginals (sufficient for z_of_qubit)
    keys = [""]
    weights = [1.0]
    for q in reversed(range(N_Q)):
        p0 = probs_q[q]
        keys = [k + bit for k in keys for bit in "01"]
        weights = [w * pw for w in weights for pw in (p0, 1 - p0)]
    for k, w in zip(keys, weights):
        if w > 1e-12:
            out[k] = int(round(w * n))
    return out


def cmd_selftest(_: argparse.Namespace) -> None:
    worst = 0.0
    for b in (0, 1):
        per = {f"r{r}_b{b}_q{q}": ideal_counts(circuit(q, b)) for r in range(N_REP) for q in (0, 1)}
        per.update({f"r{r}_b{1 - b}_q{q}": ideal_counts(circuit(q, 1 - b)) for r in range(N_REP) for q in (0, 1)})
        rows = analyze_counts(per)
        worst = max(worst, max(abs(x["e_zz_rad"]) + abs(x["e_1q_rad"]) for x in rows))
    # injected error: θ → θ − 0.003 on every ZZ (offset model) must be recovered as e_zz ≈ −0.003 turn
    inj = {}
    for r in range(N_REP):
        for b in (0, 1):
            for q in (0, 1):
                inj[f"r{r}_b{b}_q{q}"] = ideal_counts(circuit(q, b, thetas=[t - 0.003 for t in THETAS]))
    rec = analyze_counts(inj)
    print(f"selftest ideal: max |e| = {worst:.2e} rad; injected offset −0.003 turn → recovered "
          f"{np.mean([x['e_zz_turn'] for x in rec]):+.5f} turn (e_1q {np.mean([x['e_1q_rad'] for x in rec]):+.1e} rad)")


def run_dir(tag: str) -> Path:
    return DATA / tag


def cmd_prepare(a: argparse.Namespace) -> None:
    d = run_dir(a.tag)
    if (d / "manifest.json").exists():
        raise SystemExit(f"{d}/manifest.json exists — refusing to overwrite")
    qc = circuit(0, 1)
    o = qc.count_ops()
    n1, n2 = o.get("gpi", 0) + o.get("gpi2", 0), o.get("zz", 0)
    shots = int(FLOOR_USD / (n1 * USD_1Q + n2 * USD_2Q))
    man = {"tag": a.tag, "created": datetime.now(timezone.utc).isoformat(), "pairs": PAIRS, "thetas": THETAS,
           "K": K, "n_rep": N_REP, "labels": labels(), "shots": shots, "native_counts_max": [n1, n2],
           "est_cost_usd": len(labels()) * FLOOR_USD, "jobs": []}
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"prepared {a.tag}: {len(labels())} circuits, native ≤ (1q {n1}, 2q {n2}), shots {shots}, "
          f"est. ${man['est_cost_usd']:,.2f}")


def build(lab: str) -> QuantumCircuit:
    _, b, q = lab.split("_")
    qc = circuit(int(q[1]), int(b[1]))
    qc.name = lab
    return qc


def cmd_submit(a: argparse.Namespace) -> None:
    from ionq_auth import get_qpu, get_simulator

    d = run_dir(a.tag)
    man = json.loads((d / "manifest.json").read_text())
    if man["jobs"]:
        raise SystemExit(f"already submitted: {man['jobs']}")
    circs = [build(lab) for lab in man["labels"]]
    if a.backend == "sim":
        job = get_simulator(noise_model=a.noise_model, gateset="native").run(circs, shots=man["shots"])
    else:
        if not a.yes_spend:
            raise SystemExit(f"QPU submit needs --yes-spend (est. ${man['est_cost_usd']:,.2f})")
        from qiskit_ionq import ErrorMitigation
        job = get_qpu(a.backend, gateset="native").run(circs, shots=man["shots"],
                                                       error_mitigation=ErrorMitigation.NO_DEBIASING)
    man["jobs"].append({"backend": a.backend, "noise_model": a.noise_model, "job_id": job.job_id(),
                        "submitted": datetime.now(timezone.utc).isoformat()})
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"submitted {len(circs)} circuits → {a.backend}, job {job.job_id()}")


def cmd_retrieve(a: argparse.Namespace) -> None:
    from ionq_auth import get_qpu, get_simulator

    d = run_dir(a.tag)
    man = json.loads((d / "manifest.json").read_text())
    info = man["jobs"][-1]
    be = (get_simulator(noise_model=info["noise_model"], gateset="native") if info["backend"] == "sim"
          else get_qpu(info["backend"], gateset="native"))
    job = be.retrieve_job(info["job_id"])
    st = job.status()
    print(f"job {info['job_id']}: {st}")
    if st.name != "DONE":
        return
    counts = job.get_counts()
    counts = [counts] if isinstance(counts, dict) else counts
    if len(counts) != len(man["labels"]):
        raise SystemExit(f"got {len(counts)} count dicts for {len(man['labels'])} circuits")
    (d / "counts.json").write_text(json.dumps(
        {lab: {k: int(v) for k, v in c.items()} for lab, c in zip(man["labels"], counts)}))
    print(f"saved counts for {len(counts)} circuits")


def cmd_analyze(a: argparse.Namespace) -> None:
    d = run_dir(a.tag)
    man = json.loads((d / "manifest.json").read_text())
    per = json.loads((d / "counts.json").read_text())
    rows = analyze_counts(per)
    print(f"{a.tag}: backend {man['jobs'][-1]['backend']}, K={K}, shots {man['shots']}")
    print("  θ (turn) | e_zz per gate (turn)            | e_1q per gate (rad)        | contrast b0/b1")
    for th in THETAS:
        rs = [x for x in rows if x["theta"] == th]
        ez = np.array([x["e_zz_turn"] for x in rs])
        e1 = np.array([x["e_1q_rad"] for x in rs])
        print(f"  {th:+.3f}   | {ez.mean():+.5f} (reps {np.round(ez, 5).tolist()}) | "
              f"{e1.mean():+.4f} (reps {np.round(e1, 4).tolist()}) | "
              f"{np.mean([x['C_b0'] for x in rs]):.2f}/{np.mean([x['C_b1'] for x in rs]):.2f}")
    (d / "analysis.json").write_text(json.dumps(rows, indent=1, default=list))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "retrieve", "analyze"):
        sub.add_parser(name).add_argument("--tag", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--tag", required=True)
    s.add_argument("--backend", required=True, choices=["sim", "forte-enterprise-1", "forte-1"])
    s.add_argument("--noise-model", default="forte-enterprise-1")
    s.add_argument("--yes-spend", action="store_true")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "submit": cmd_submit, "retrieve": cmd_retrieve, "analyze": cmd_analyze,
     "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
