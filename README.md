# qDRIFT vs. exactly compiled QZMC for H₂ on IonQ Forte

Code, raw hardware data and figures behind the closeout report of the IonQ Research Credits project
*"Estimating Molecular Ground-State Energies via qDRIFT-Enhanced QZMC on Trapped-Ion Hardware"* (2026).

QZMC (Quantum Zeno Monte Carlo) estimates ground-state energies from control-free Hadamard-test amplitudes at
randomly sampled evolution times: Han, Park, Choi, *npj Quantum Information* **11**, 46 (2025).

## What is here

| Report item | Produced by | Data |
|---|---|---|
| Fig. 1, energy errors, spread vs. number of samples | `experiments/h2_arms_campaign.py analyze`, `experiments/make_figures.py` | `experiments/data/h2_arms/qpu_ent_n90/` |
| Fig. 2, ZZ scale error κ | `experiments/zz_calibration.py analyze`, `experiments/make_figures.py` | `experiments/data/zz_cal/qpu_ent/` |
| Predicted qDRIFT bias vs. κ (Fig. 2 right) | `experiments/kappa_bias_prediction.py` (with `zz_error_models.py`) | `.../qpu_ent_n90/kappa_bias_8pts.json` |
| Phase drift ∝ t in the qDRIFT circuits | `experiments/hw_diagnose.py` | `.../qpu_ent_n90/` |
| ZZ gates per qDRIFT circuit (48, of which 28 depend on t) | `experiments/h2_exact_compile.py`, `experiments/h2_qdrift_compile.py` | — |
| Pre-hardware cost/precision estimates (Scope) | `experiments/h2_qdrift_precheck.py` | `experiments/results/h2_qdrift_precheck_stage{A,B}_*.json` |
| All headline numbers | `experiments/make_figures.py` | `figures/numbers.json` |

`src/qzmc/` holds the pipeline: molecular setup (`molecule.py`), Jordan–Wigner pool and diagonal part
(`qdrift_pool.py`), exact Hadamard-test signal (`exact_engine.py`), QZMC estimator (`postprocess.py`), and the two
H₂ circuit families with their IonQ-native lowering (`h2_exact.py`, `h2_qdrift.py`). The lowering maps circuits to
GPI/GPI2/ZZ and treats Rz as a virtual frame change, so it emits no physical pulse for Rz.

## Experiment in one paragraph

H₂/STO-3G at R = 0.735 Å, 4-qubit Jordan–Wigner register plus one ancilla. The two sets of circuits differ only in the
time-evolution circuit:
- **exact circuits:** the propagator restricted to the Hartree–Fock symmetry sector, compiled with fixed-angle ZZ(0.25)
  gates;
- **qDRIFT circuits:** 4 slices, one sampled Pauli term per slice, with the exact diagonal propagator in every slice.

Everything else is shared: β = 1, 90 Monte Carlo time samples, 427 shots, 5 t = 0 references each, error
mitigation off. Both kinds of circuits ran alternately in a single 370-circuit job on Forte Enterprise-1 (2026-11-20).

The primary analysis post-selects shots whose system bits end in 0000 or 1111. A separate 12-circuit Ramsey job
(2026-11-21) calibrated native ZZ(θ) angles on the same device.

## Reproduce the figures (no QPU, no network)

```bash
uv sync
uv run python experiments/h2_arms_campaign.py analyze --tag qpu_ent_n90
uv run python experiments/zz_calibration.py analyze --tag qpu_ent
uv run python experiments/make_figures.py
```

`kappa_bias_prediction.py` writes `kappa_bias_8pts.json`. It refuses to overwrite an existing file, so delete or move
that file before regenerating it. Submitting new jobs (`prepare` / `submit` / `retrieve`) needs an IonQ API key in
`IONQ_API_KEY` or `api_keys/api_key`. QPU submission also requires the explicit `--yes-spend` flag.

## Acknowledgment

This work used the IonQ Research Credits Program. Hardware: IonQ Forte Enterprise-1.

## License

MIT (see `LICENSE`).
