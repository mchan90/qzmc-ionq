"""Closeout-report figures and headline numbers from the stored hardware data (no QPU, no network).

Inputs (all under experiments/data/):
  h2_arms/qpu_ent_n90/{manifest,counts,analysis}.json   paired H2 campaign (exact vs qDRIFT arm)
  h2_arms/qpu_ent_n90/kappa_bias_8pts.json              noiseless prediction vs ZZ angle scale κ
  zz_cal/qpu_ent/{manifest,analysis}.json               independent ZZ(θ) Ramsey calibration
Outputs: figures/fig1_h2_paired.{png,pdf}, figures/fig2_zz_calibration.{png,pdf}, figures/numbers.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "data"
OUT = ROOT / "figures"

# validated categorical slots 1–2 (dataviz reference palette, light mode) + text/grid tokens
C_EX, C_QD = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
CHEM_ACC = 1.6  # mHa

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "legend.frameon": False, "lines.linewidth": 2.0,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
})


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def kappa_fit(rows: list[dict]) -> dict:
    th = np.array([r["theta"] for r in rows])
    e = np.array([r["e_zz_turn"] for r in rows])
    k = float(np.sum(th * e) / np.sum(th ** 2))
    resid = e - k * th
    se = float(np.sqrt(np.sum(resid ** 2) / (len(e) - 1) / np.sum(th ** 2)))
    pos, neg = th > 0, th < 0
    return {"kappa": k, "kappa_se": se,
            "kappa_pos": float(np.sum(th[pos] * e[pos]) / np.sum(th[pos] ** 2)),
            "kappa_neg": float(np.sum(th[neg] * e[neg]) / np.sum(th[neg] ** 2)),
            "e_zz_at_theta0_turn": float(np.mean(e[th == 0])),
            "e_1q_rad_max_abs": float(np.max(np.abs([r["e_1q_rad"] for r in rows])))}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    camp = DATA / "h2_arms" / "qpu_ent_n90"
    man, ana = load(camp / "manifest.json"), load(camp / "analysis.json")
    kb = load(camp / "kappa_bias_8pts.json")
    zman, zrows = load(DATA / "zz_cal" / "qpu_ent" / "manifest.json"), load(DATA / "zz_cal" / "qpu_ent" / "analysis.json")
    kf = kappa_fit(zrows)

    arms = [("ex", "Exact", C_EX, "o"), ("qd", "qDRIFT (r=4)", C_QD, "s")]
    # ---------------- Figure 1: paired H2 result (post-selected) ----------------
    fig, a1 = plt.subplots(1, 1, figsize=(3.6, 3.0))
    for i, (key, name, col, mk) in enumerate(arms):
        d = ana[f"{key}_psTrue"]
        sig = d["sigma_curve"][-1]["std_mHa"]
        a1.errorbar(i, d["err_mHa"], yerr=sig, fmt=mk, ms=7, mfc=col, mec=col, ecolor=col,
                    elinewidth=1.5, capsize=3, mew=1.5)
        a1.annotate(f"{d['err_mHa']:+.1f}".replace("-", "\u2212"), (i, d["err_mHa"]), xytext=(-10, 0),
                    textcoords="offset points", ha="right", va="center", color=INK, fontsize=8)
    a1.axhspan(-CHEM_ACC, CHEM_ACC, color=GRID, lw=0)
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_xticks([0, 1], [a[1] for a in arms])
    a1.set_xlim(-0.6, 1.6)
    a1.set_ylabel("Energy error  E − E$_{\\rm exact}$  (mHa)")
    a1.set_title("H$_2$ ground-state energy, Forte Enterprise-1", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_h2_paired.{ext}")
    plt.close(fig)

    # ---------------- Figure 2: ZZ calibration → predicted bias ----------------
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    th = np.array([r["theta"] for r in zrows]); e = np.array([r["e_zz_turn"] for r in zrows])
    b1.axhline(0, color=INK2, lw=0.8)
    xs = np.linspace(-0.035, 0.035, 2)
    b1.plot(xs, kf["kappa"] * xs, "-", color=INK2, lw=2, label=f"fit: ZZ(θ) → (1+κ)θ, κ = {kf['kappa']:+.3f}")
    b1.plot(th, e, "o", ms=6, mfc=INK, mec="white", mew=1.0, label="measured (3 repeats)")
    b1.set_xlabel("Requested ZZ angle θ (turns)")
    b1.set_ylabel("Phase error per ZZ gate (turns)")
    b1.set_title(f"Independent ZZ(θ) Ramsey calibration (K={zman['K']})", fontsize=9, color=INK, loc="left")
    b1.legend(loc="upper left", fontsize=7.5)

    kap, ee = np.array(kb["kappa"]), np.array(kb["E_err_mHa"])
    meas = ana["qd_psTrue"]; msig = meas["sigma_curve"][-1]["std_mHa"]
    b2.axhspan(meas["err_mHa"] - msig, meas["err_mHa"] + msig, color=C_QD, alpha=0.15, lw=0)
    b2.axhline(meas["err_mHa"], color=C_QD, lw=1.2, ls="--")
    b2.annotate(f"measured: {meas['err_mHa']:+.0f} ± {msig:.0f} mHa".replace("-", "\u2212"), (0.002, meas["err_mHa"] - msig),
                xytext=(0, -3), textcoords="offset points", fontsize=7.5, color=INK, va="top")
    b2.axvspan(min(kf["kappa_neg"], kf["kappa_pos"]), max(kf["kappa_neg"], kf["kappa_pos"]), color=GRID, lw=0)
    b2.axvline(kf["kappa"], color=INK2, lw=1.0)
    b2.annotate(f"calibrated κ = {kf['kappa']:.3f}", (kf["kappa"], -20), xytext=(-4, 0), textcoords="offset points",
                fontsize=7.5, color=INK, va="center", ha="right")
    b2.plot(kap, ee, "-", color=INK, lw=2, marker="o", ms=4, label="prediction (noiseless, same circuits)")
    b2.axhline(0, color=INK2, lw=0.8)
    b2.set_xlabel("ZZ angle scale error κ")
    b2.set_ylabel("Predicted energy error (mHa)")
    b2.set_title("ZZ error → bias of qDRIFT circuits", fontsize=9, color=INK, loc="left")
    b2.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_zz_calibration.{ext}")
    plt.close(fig)

    # ---------------- headline numbers ----------------
    k_interp = float(np.interp(kf["kappa"], kap, ee))
    numbers = {
        "campaign": {"backend": man["jobs"][-1]["backend"], "job_id": man["jobs"][-1]["job_id"],
                     "n_circuits": len(man["order"]), "nmc": man["nmc"], "shots": man["shots"],
                     "beta": man["beta"], "r": man["r"], "n_ref": man["n_ref"],
                     "est_cost_usd": man["est_cost_usd"]},
        "energy_err_mHa": {k: {"err": v["err_mHa"], "sigma_m_max": v["sigma_curve"][-1]["std_mHa"],
                               "kept_frac": v["kept_frac"], "ref_mean": float(np.mean(v["refs"]))}
                           for k, v in ana.items()},
        "zz_calibration": {"job_id": zman["jobs"][-1]["job_id"], "n_circuits": len(zman["labels"]),
                           "shots": zman["shots"], **kf},
        "kappa_prediction": {"E_err_at_kappa_fit_mHa": k_interp,
                             "E_err_at_kappa0_mHa": float(ee[kap == 0][0])},
    }
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
