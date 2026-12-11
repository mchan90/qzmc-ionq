"""Energy spread vs MC sample count m from ONE campaign dataset (m-out-of-n bootstrap), validated against independent replicas.

`subsample_curve(times, zr, zi, refs, system, ms)` is the analysis routine for the hardware data:
for each m it draws n_boot resamples of size m (with replacement) of the per-sample (t, Re, Im)
triples (refs resampled too), re-runs mitigation + F̃ root, and reports mean error, std and the
no-root fraction. `main()` checks on synthetic campaigns (global-depolarizing hardware model, live
forte-1 char) that the single-dataset bootstrap std tracks the true replica std at each m, for the
exact arm (H2 closed-form block, shots 1500, A from native 22/12) and the qDRIFT arm (β=1, r=4,
shots 430, A from native 39/48).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np

from qzmc.postprocess import estimate_energy, mitigate_amplitudes


def energy_err(system, times, zr, zi, ref) -> float:
    n = len(times)
    amps, n_fail = mitigate_amplitudes(zr, np.full(n, ref), zi)
    e, _ = estimate_energy(times, amps, system.e_exact_active - 1, system.e_exact_active + 1,
                           shift=system.e_vacuum, n_fail=n_fail)
    return np.nan if e is None else (e - system.e_exact_active) * 1e3


def subsample_curve(times, zr, zi, refs, system, ms, n_boot=500, rng=None) -> list[dict]:
    rng = rng or np.random.default_rng(0)
    refs = np.asarray(refs)
    out = []
    for m in ms:
        errs = np.array([energy_err(system, times[i], zr[i], zi[i],
                                    float(rng.choice(refs, len(refs)).mean()))
                         for i in (rng.integers(0, len(times), m) for _ in range(n_boot))])
        ok = errs[np.isfinite(errs)]
        out.append({"m": m, "mean_mHa": float(ok.mean()), "std_mHa": float(ok.std()),
                    "fail_frac": float(1 - len(ok) / n_boot)})
    return out


def main() -> None:
    from qzmc.exact_engine import HadamardTestEngine
    from qzmc.h2_exact import h2_block
    from qzmc.molecule import build_h2
    from qzmc.qdrift_pool import QdriftPool, diagonal_terms, sample_qdrift_indices
    from resource_estimator import fetch_device_spec

    system = build_h2()
    block = h2_block(system)
    pool = QdriftPool.from_tensors(system.h1, system.h2, system.norb)
    diag = diagonal_terms(system.h1, system.h2, system.norb)
    engine = HadamardTestEngine(system.norb, system.nelec, pool, diag_op=diag)
    spec = fetch_device_spec("forte-1")
    f1, f2, fs = spec.fid_1q, spec.fid_2q, spec.fid_spam
    rng = np.random.default_rng(20261120)
    n_full, n_ref, ms = 90, 5, [10, 20, 30, 45, 60, 90]

    arms = {
        "exact": dict(beta=float(sys.argv[1]) if len(sys.argv) > 1 else 2.0, shots=1500, A=f1 ** 22 * f2 ** 12 * fs ** 5,
                      z=lambda ts: np.array([block.amplitude(t) for t in ts])),
        "qdrift": dict(beta=1.0, shots=430, A=f1 ** 39 * f2 ** 48 * fs ** 5,
                       z=lambda ts: np.array([engine.measured_z(i, t, 4) for i, t in
                                              zip(sample_qdrift_indices(pool, 4, len(ts), rng), ts)])),
    }

    def campaign(arm: dict, n: int):
        times = rng.normal(0, np.sqrt(2) * arm["beta"], n)
        z = arm["z"](times)
        samp = lambda v: 2 * rng.binomial(arm["shots"], float(np.clip((1 + v) / 2, 0, 1))) / arm["shots"] - 1
        zr = np.array([samp(arm["A"] * v.real) for v in z])
        zi = np.array([samp(arm["A"] * v.imag) for v in z])
        refs = np.array([samp(arm["A"]) for _ in range(n_ref)])
        return times, zr, zi, refs

    for name, arm in arms.items():
        print(f"== {name} arm (A={arm['A']:.3f}, shots {arm['shots']}, β={arm['beta']}) ==", flush=True)
        true = {}
        for m in ms:  # independent replicas of an m-sample campaign
            errs = []
            for _ in range(150):
                t, zr, zi, refs = campaign(arm, m)
                errs.append(energy_err(system, t, zr, zi, float(refs.mean())))
            e = np.array(errs)
            ok = e[np.isfinite(e)]
            true[m] = (ok.mean(), ok.std(), 1 - len(ok) / len(e))
        for d in range(3):  # three independent single datasets of size n_full
            t, zr, zi, refs = campaign(arm, n_full)
            curve = subsample_curve(t, zr, zi, refs, system, ms, n_boot=400, rng=rng)
            print(f"  dataset {d}: E_err(n={n_full}) = {energy_err(system, t, zr, zi, float(refs.mean())):+.2f} mHa")
            for c in curve:
                tm, ts, tf = true[c["m"]]
                print(f"    m={c['m']:3d}: boot std {c['std_mHa']:6.2f} (fail {c['fail_frac']:.2f}) | "
                      f"true std {ts:6.2f} (fail {tf:.2f}), true mean {tm:+6.2f}", flush=True)


if __name__ == "__main__":
    main()
