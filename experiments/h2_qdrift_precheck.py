"""Pre-QPU estimate for the H2 sliced-qDRIFT arm under the virtual-Z native lowering: bias, RMSE, cost.

Stage A (noiseless): qDRIFT channel + Trotter-slicing bias vs (β, r, strang), exact z per draw.
Stage B (hardware model): same as scan.run_replica — global depolarizing survival A from the
*lowered* native counts (experiments/h2_qdrift_compile.py: r=2/4/8, N=r → 2q 26/48/92, 1q ≈ 24/39/71;
Strang +6 2q), binomial shots, n_ref shared t=0 references, legacy mitigation + F̃ root.
⚠️ Global-depolarizing model (optimistic, no coherent error).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np

from qzmc.exact_engine import HadamardTestEngine
from qzmc.molecule import build_h2
from qzmc.postprocess import estimate_energy, mitigate_amplitudes
from qzmc.qdrift_pool import QdriftPool, diagonal_terms, sample_qdrift_indices
from resource_estimator import fetch_device_spec

FLOOR_USD, USD_1Q, USD_2Q = 25.7899, 0.0001645, 0.001121
COUNTS = {(2, False): (24, 26), (4, False): (39, 48), (8, False): (71, 92),
          (2, True): (26, 32), (4, True): (42, 54), (8, True): (74, 98)}
RESULTS = Path(__file__).resolve().parent / "results"


def energy_err(system, times, amps, n_fail=0) -> float:
    e, _ = estimate_energy(times, amps, system.e_exact_active - 1, system.e_exact_active + 1,
                           shift=system.e_vacuum, n_fail=n_fail)
    return np.nan if e is None else (e - system.e_exact_active) * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--configs", nargs="+", default=["1:4:0", "2:4:0", "1:2:0", "2:8:0"],
                    help="beta:r:strang (stage B)")
    ap.add_argument("--nmc", type=int, nargs="+", default=[60, 100, 150])
    ap.add_argument("--shots", type=int, nargs="+", default=[430, 860])
    ap.add_argument("--n-ref", type=int, default=5)
    args = ap.parse_args()

    system = build_h2()
    pool = QdriftPool.from_tensors(system.h1, system.h2, system.norb)
    diag = diagonal_terms(system.h1, system.h2, system.norb)
    engines = {}
    for s in (False, True):
        engines[s] = HadamardTestEngine(system.norb, system.nelec, pool, diag_op=diag)
        engines[s].strang = s
    rng = np.random.default_rng(1120)
    rows = []

    if args.stage == "A":
        for beta in (1.0, 2.0):
            for r in (2, 4, 8):
                for s in (False, True):
                    errs = []
                    for _ in range(args.reps):
                        times = rng.normal(0, np.sqrt(2) * beta, 2000)
                        idx = sample_qdrift_indices(pool, r, 2000, rng)
                        amps = np.array([engines[s].measured_z(idx[i], times[i], r) for i in range(2000)])
                        errs.append(energy_err(system, times, amps))
                    e = np.array(errs)
                    rows.append({"beta": beta, "r": r, "strang": s, "mean_mHa": float(np.nanmean(e)),
                                 "std_mHa": float(np.nanstd(e)), "n_valid": int(np.isfinite(e).sum())})
                    print(f"β={beta} r={r} strang={s!s:5}: bias {np.nanmean(e):+.2f} ± {np.nanstd(e):.2f} mHa "
                          f"(nmc 2000, {np.isfinite(e).sum()}/{args.reps})", flush=True)
    else:
        spec = fetch_device_spec("forte-1")
        f1, f2, fs = spec.fid_1q, spec.fid_2q, spec.fid_spam
        print(f"forte-1 {spec.date}: 1q {f1} 2q {f2} spam {fs}")
        for cfg in args.configs:
            beta, r, s = float(cfg.split(":")[0]), int(cfg.split(":")[1]), cfg.split(":")[2] == "1"
            n1, n2 = COUNTS[(r, s)]
            surv = f1 ** n1 * f2 ** n2 * fs ** 5
            per_shot = n1 * USD_1Q + n2 * USD_2Q
            for shots in args.shots:
                for nmc in args.nmc:
                    errs = []
                    for _ in range(args.reps):
                        times = rng.normal(0, np.sqrt(2) * beta, nmc)
                        idx = sample_qdrift_indices(pool, r, nmc, rng)
                        z = np.array([engines[s].measured_z(idx[i], times[i], r) for i in range(nmc)])
                        samp = lambda v: 2 * rng.binomial(shots, float(np.clip((1 + v) / 2, 0, 1))) / shots - 1
                        mr = np.array([samp(surv * v.real) for v in z])
                        mi = np.array([samp(surv * v.imag) for v in z])
                        ref = float(np.mean([samp(surv) for _ in range(args.n_ref)]))
                        amps, n_fail = mitigate_amplitudes(mr, np.full(nmc, ref), mi)
                        errs.append(energy_err(system, times, amps, n_fail))
                    e = np.array(errs)
                    ok = e[np.isfinite(e)]
                    n_exec = 2 * nmc + args.n_ref
                    cost = n_exec * max(FLOOR_USD, shots * per_shot)
                    row = {"beta": beta, "r": r, "strang": s, "shots": shots, "nmc": nmc, "A": surv,
                           "n1q": n1, "n2q": n2, "bias_mHa": float(ok.mean()), "std_mHa": float(ok.std()),
                           "rmse_mHa": float(np.sqrt(np.mean(ok ** 2))), "n_valid": int(len(ok)),
                           "reps": args.reps, "n_exec": n_exec, "cost_usd": float(cost)}
                    rows.append(row)
                    print(f"β={beta} r={r} s={int(s)} A={surv:.3f} shots {shots:4d} nmc {nmc:3d}: bias "
                          f"{row['bias_mHa']:+6.2f} std {row['std_mHa']:5.2f} RMSE {row['rmse_mHa']:5.2f} mHa "
                          f"valid {len(ok)}/{args.reps} | exec {n_exec} ${cost:,.0f}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"h2_qdrift_precheck_stage{args.stage}_reps{args.reps}.json"
    if out.exists():
        raise SystemExit(f"{out} exists — refusing to overwrite")
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
