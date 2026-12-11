"""Predict the qDRIFT-arm energy bias from an independently calibrated ZZ angle scale κ (zz_calibration) on the exact campaign circuits."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np

from h2_arms_campaign import Builder
from h2_exact_compile import native_anc_z
from qzmc.molecule import build_h2
from subsample_variance import energy_err
from zz_error_models import remap

DATA = Path(__file__).resolve().parent / "data" / "h2_arms"


def main() -> None:
    tag = sys.argv[1]
    kappas = [float(x) for x in sys.argv[2:]] or [0.0, 0.08, 0.094, 0.11]
    man = json.loads((DATA / tag / "manifest.json").read_text())
    s = build_h2(man["bond_length"])
    build = Builder(man)
    T = np.array(man["times"])
    circ = {(k, n): build(f"qd-{k}_{n}") for n in range(man["nmc"]) for k in ("re", "im")}
    out = {}
    for kap in kappas:
        f = lambda th, kap=kap: (1 + kap) * th
        zr = np.array([native_anc_z(remap(circ[("re", n)], f)) for n in range(man["nmc"])])
        zi = np.array([native_anc_z(remap(circ[("im", n)], f)) for n in range(man["nmc"])])
        out[kap] = energy_err(s, T, zr, zi, 1.0)
        print(f"κ={kap:+.3f}: noiseless miscalibrated E err {out[kap]:+.2f} mHa "
              f"(shift vs κ=0: {out[kap] - out.get(0.0, out[kap]):+.2f})", flush=True)
    res = DATA / tag / f"kappa_bias_{len(kappas)}pts.json"
    if res.exists():
        raise SystemExit(f"{res} exists — refusing to overwrite")
    res.write_text(json.dumps({"kappa": kappas, "E_err_mHa": [out[k] for k in kappas],
                               "model": "noiseless native circuits, arbitrary-angle ZZ θ→(1+κ)θ"}, indent=1))


if __name__ == "__main__":
    main()
