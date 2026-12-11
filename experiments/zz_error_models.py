"""Fit coherent native-ZZ error models to retrieved qDRIFT-arm data (no-ps ⟨Z_anc⟩): which ZZ-angle map θ→f(θ) explains it."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
from qiskit import QuantumCircuit
from qiskit_ionq import ZZGate

from h2_arms_campaign import Builder
from h2_exact_compile import native_anc_z
from qzmc.h2_exact import ancilla_z

DATA = Path(__file__).resolve().parent / "data" / "h2_arms"


def remap(qc: QuantumCircuit, f) -> QuantumCircuit:
    out = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for inst in qc.data:
        op = inst.operation
        if op.name == "zz" and abs(float(op.params[0]) - 0.25) > 1e-12:
            op = ZZGate(f(float(op.params[0])))
        out.append(op, inst.qubits, inst.clbits)
    return out


def main() -> None:
    tag = sys.argv[1]
    man = json.loads((DATA / tag / "manifest.json").read_text())
    cnt = json.loads((DATA / tag / "counts.json").read_text())
    build = Builder(man)
    labs = [f"qd-{k}_{n}" for n in range(man["nmc"]) for k in ("re", "im")]
    circs = {lab: build(lab) for lab in labs}
    meas = np.array([ancilla_z(cnt[lab], postselect=False)[0] for lab in labs])
    angles = np.concatenate([[float(i.operation.params[0]) for i in c.data if i.operation.name == "zz"
                              and abs(float(i.operation.params[0]) - 0.25) > 1e-12] for c in circs.values()])
    print(f"arbitrary-angle ZZ: n={len(angles)}, θ range [{angles.min():+.3f}, {angles.max():+.3f}] turns, "
          f"frac negative {np.mean(angles < 0):.2f}")
    models = {"ideal": [lambda th: th],
              "scale (1+κ)θ": [lambda th, k=k: (1 + k) * th for k in np.linspace(0.0, 0.12, 13)],
              "neg scale": [lambda th, k=k: th if th >= 0 else (1 + k) * th for k in np.linspace(-0.2, 0.2, 9)],
              "pos scale": [lambda th, k=k: (1 + k) * th if th >= 0 else th for k in np.linspace(-0.2, 0.2, 9)],
              "neg→|θ|": [lambda th: abs(th)],
              "neg scale wide": [lambda th, k=k: th if th >= 0 else (1 + k) * th for k in np.linspace(0.0, 1.2, 25)],
              "2D neg×pos": [lambda th, kn=kn, kp=kp: (1 + kp) * th if th >= 0 else (1 + kn) * th
                             for kn in np.linspace(0.0, 1.0, 11) for kp in np.linspace(-0.2, 0.3, 11)],
              "offset θ+c": [lambda th, c=c: th + c for c in np.linspace(-0.01, 0.01, 21)]}
    for name, fs in models.items():
        best = None
        for j, f in enumerate(fs):
            pred = np.array([native_anc_z(remap(circs[lab], f)) for lab in labs])
            g = float(np.dot(pred, meas) / np.dot(pred, pred))
            sse = float(np.sum((meas - g * pred) ** 2))
            if best is None or sse < best[0]:
                best = (sse, j, g)
        print(f"  {name:14s}: best idx {best[1]:3d}/{len(fs)} SSE {best[0]:.3f} (gain {best[2]:.3f})", flush=True)
    print(f"  shot-noise SSE expectation ≈ {np.sum((1 - meas ** 2) / man['shots']):.3f}")


if __name__ == "__main__":
    main()
