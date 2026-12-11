"""Diagnose a retrieved h2_arms run: per-circuit fit z_meas = g·z_ideal + δ, |t| / execution-order trends, and angle-scale κ fit."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np

from qzmc.exact_engine import HadamardTestEngine
from qzmc.h2_exact import ancilla_z, h2_block
from qzmc.molecule import build_h2
from qzmc.qdrift_pool import QdriftPool, diagonal_terms
from subsample_variance import energy_err

DATA = Path(__file__).resolve().parent / "data" / "h2_arms"


def main() -> None:
    tag = sys.argv[1]
    man = json.loads((DATA / tag / "manifest.json").read_text())
    cnt = json.loads((DATA / tag / "counts.json").read_text())
    s = build_h2(man["bond_length"])
    blk = h2_block(s)
    pool = QdriftPool.from_tensors(s.h1, s.h2, s.norb)
    eng = HadamardTestEngine(s.norb, s.nelec, pool, diag_op=diagonal_terms(s.h1, s.h2, s.norb))
    T = np.array(man["times"])
    nmc, r = man["nmc"], man["r"]
    pos = {lab: i for i, lab in enumerate(man["order"])}

    def ideal(arm: str, n: int, t: float) -> complex:
        return blk.amplitude(t) if arm == "ex" else eng.measured_z(man["draws"][n], t, r)

    for ps in (True, False):
        for arm in ("ex", "qd"):
            z0 = np.array([ideal(arm, n, t) for n, t in enumerate(T)])
            zr = np.array([ancilla_z(cnt[f"{arm}-re_{n}"], ps)[0] for n in range(nmc)])
            zi = np.array([ancilla_z(cnt[f"{arm}-im_{n}"], ps)[0] for n in range(nmc)])
            refs = np.array([ancilla_z(cnt[f"{arm}-ref_{k}"], ps)[0] for k in range(man["n_ref"])])
            zm = zr + 1j * zi
            # global fit zm = g z0 + δ
            X = np.zeros((2 * nmc, 4)); y = np.concatenate([zr, zi])
            X[:nmc, 0], X[:nmc, 1], X[:nmc, 2] = z0.real, -z0.imag, 1
            X[nmc:, 0], X[nmc:, 1], X[nmc:, 3] = z0.imag, z0.real, 1
            (gr, gi, dr, di), *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ np.array([gr, gi, dr, di])
            binom = np.sqrt(np.mean(1 - y ** 2) / man["shots"])
            corr = np.corrcoef(np.concatenate([z0.real, z0.imag]), y)[0, 1]
            print(f"[ps={ps}] {arm}: corr(meas, ideal)={corr:.3f}  g={gr:+.3f}{gi:+.3f}i  δ=({dr:+.3f},{di:+.3f})  "
                  f"resid sd {resid.std():.3f} vs binomial {binom:.3f}  refs {refs.mean():.3f}")
            # phase of z_meas/z_ideal vs t (coherent angle error ⇒ phase ∝ t)
            ok = np.abs(z0) > 0.3
            ph = np.angle(zm[ok] / z0[ok])
            slope = np.polyfit(T[ok], ph, 1)[0]
            print(f"      arg(z_meas/z_ideal) vs t: slope {slope:+.4f} rad per unit t  (n={ok.sum()})")
            # angle-scale κ: z_meas ≈ g·z_ideal((1+κ)t) — scan κ
            best = None
            for kappa in np.linspace(-0.10, 0.10, 41):
                zk = np.array([ideal(arm, n, (1 + kappa) * t) for n, t in enumerate(T)])
                g = np.vdot(zk, zm) / np.vdot(zk, zk)
                sse = float(np.sum(np.abs(zm - g * zk) ** 2))
                if best is None or sse < best[1]:
                    best = (kappa, sse, g)
            sse0 = float(np.sum(np.abs(zm - (np.vdot(z0, zm) / np.vdot(z0, z0)) * z0) ** 2))
            print(f"      best κ = {best[0]:+.3f} (SSE {best[1]:.3f} vs κ=0 {sse0:.3f}, |g| {abs(best[2]):.3f})")
            # execution-order trend of gain: first vs second half of submission order
            half = np.array([pos[f"{arm}-re_{n}"] for n in range(nmc)]) < len(man["order"]) / 2
            for name, m in (("1st half", half), ("2nd half", ~half)):
                g = np.vdot(z0[m], zm[m]) / np.vdot(z0[m], z0[m])
                print(f"      {name}: |g| {abs(g):.3f} arg {np.angle(g):+.3f}  E err {energy_err(s, T[m], zr[m], zi[m], float(refs.mean())):+.2f} mHa")


if __name__ == "__main__":
    main()
