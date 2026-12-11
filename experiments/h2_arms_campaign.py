"""Paired H2 campaign: exact-compile arm vs sliced-qDRIFT arm, identical in every variable except qDRIFT.

Shared: β, time samples t_ν, nmc, shots, n_ref, mitigation, post-selection, device, job (circuits of
both arms interleaved per ν, so drift exposure is the same). Only difference: the evolution circuit
(exact sector propagator, native 22/12 vs qDRIFT r=4 N=4 draw, native ~39/48).
Run dir experiments/data/h2_arms/<tag>/: manifest.json (times, draws, order, counts, char, jobs),
counts.json, analysis.json. QPU submission requires --yes-spend.

  prepare  --tag T --seed S [--nmc 90 --shots 430 --n-ref 5 --beta 1 --r 4]
  submit   --tag T --backend sim|forte-1|forte-enterprise-1 [--yes-spend]
  retrieve --tag T
  analyze  --tag T
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np

from qzmc.h2_exact import H2ExactCircuits, ancilla_z, h2_block, lower_to_native, wrap_phases
from qzmc.h2_qdrift import H2QdriftCircuits, lower_bound, pretranspile
from qzmc.molecule import build_h2
from qzmc.qdrift_pool import QdriftPool, diagonal_terms, sample_qdrift_indices
from subsample_variance import energy_err, subsample_curve

DATA = Path(__file__).resolve().parent / "data" / "h2_arms"
FLOOR_USD, USD_1Q, USD_2Q = 25.7899, 0.0001645, 0.001121
ARMS = ("ex", "qd")


def run_dir(tag: str) -> Path:
    return DATA / tag


def load(tag: str) -> dict:
    return json.loads((run_dir(tag) / "manifest.json").read_text())


def save(tag: str, man: dict) -> None:
    (run_dir(tag) / "manifest.json").write_text(json.dumps(man, indent=1))


class Builder:
    """Native circuits for every manifest label: '<arm>-<re|im|ref>_<k>'."""

    def __init__(self, man: dict) -> None:
        system = build_h2(man["bond_length"])
        self.block = h2_block(system)
        self.ex = H2ExactCircuits()
        self.ex_nat = {"re": lower_to_native(self.ex.real()), "im": lower_to_native(self.ex.imag())}
        pool = QdriftPool.from_tensors(system.h1, system.h2, system.norb)
        diag = diagonal_terms(system.h1, system.h2, system.norb)
        self.qd = H2QdriftCircuits(pool, diag, man["r"])
        self.man = man

    def __call__(self, label: str):
        arm, rest = label.split("-")
        kind, k = rest.split("_")
        k = int(k)
        t = 0.0 if kind == "ref" else self.man["times"][k]
        if arm == "ex":
            qc = wrap_phases(self.ex.bind(self.ex_nat["re" if kind == "ref" else kind], self.block, t))
        else:
            idx = self.man["ref_draws"][k] if kind == "ref" else self.man["draws"][k]
            logical = self.qd.imag(idx) if kind == "im" else self.qd.real(idx)
            pre = pretranspile(logical)
            qc = lower_bound(pre.assign_parameters({pre.parameters[0]: t}))
        qc.name = label
        return qc


def native_counts(qc) -> tuple[int, int]:
    o = qc.count_ops()
    return int(o.get("gpi", 0) + o.get("gpi2", 0)), int(o.get("zz", 0))


def cmd_prepare(a: argparse.Namespace) -> None:
    d = run_dir(a.tag)
    if (d / "manifest.json").exists():
        raise SystemExit(f"{d}/manifest.json exists — refusing to overwrite")
    rng = np.random.default_rng(a.seed)
    system = build_h2(a.bond_length)
    pool = QdriftPool.from_tensors(system.h1, system.h2, system.norb)
    times = rng.normal(0.0, np.sqrt(2) * a.beta, a.nmc).tolist()
    draws = sample_qdrift_indices(pool, a.r, a.nmc, rng)
    ref_draws = sample_qdrift_indices(pool, a.r, a.n_ref, rng)
    ref_at = set(np.linspace(0, a.nmc, a.n_ref, endpoint=False, dtype=int).tolist())
    order, r = [], 0
    for nu in range(a.nmc):
        if nu in ref_at:
            order += [f"ex-ref_{r}", f"qd-ref_{r}"]
            r += 1
        order += [f"ex-re_{nu}", f"qd-re_{nu}", f"ex-im_{nu}", f"qd-im_{nu}"]
    from resource_estimator import fetch_device_spec
    spec = fetch_device_spec("forte-1")
    man = {"tag": a.tag, "created": datetime.now(timezone.utc).isoformat(), "molecule": "H2",
           "bond_length": a.bond_length, "beta": a.beta, "seed": a.seed, "nmc": a.nmc,
           "shots": a.shots, "n_ref": a.n_ref, "r": a.r, "times": times, "draws": draws,
           "ref_draws": ref_draws, "order": order,
           "char_at_prepare": {"forte-1": [spec.date, spec.fid_1q, spec.fid_2q, spec.fid_spam]},
           "jobs": []}
    build = Builder(man)
    counts, cost = {}, 0.0
    for lab in order:
        n1, n2 = native_counts(build(lab))
        counts[lab] = [n1, n2]
        cost += max(FLOOR_USD, a.shots * (n1 * USD_1Q + n2 * USD_2Q))
    ex2 = {c[1] for l, c in counts.items() if l.startswith("ex")}
    qd2 = {c[1] for l, c in counts.items() if l.startswith("qd")}
    assert ex2 == {12} and qd2 == {4 + 11 * a.r}, (ex2, qd2)
    man["native_counts"] = counts
    man["est_cost_usd"] = cost
    # spot-check native circuits against the exact engine before anything is submitted
    from h2_exact_compile import native_anc_z
    from qzmc.exact_engine import HadamardTestEngine
    diag = diagonal_terms(system.h1, system.h2, system.norb)
    eng = HadamardTestEngine(system.norb, system.nelec, pool, diag_op=diag)
    worst = 0.0
    for nu in rng.choice(a.nmc, 3, replace=False):
        nu = int(nu)
        zq = eng.measured_z(draws[nu], times[nu], a.r)
        ze = build.block.amplitude(times[nu])
        worst = max(worst, abs(native_anc_z(build(f"qd-re_{nu}")) - zq.real),
                    abs(native_anc_z(build(f"qd-im_{nu}")) - zq.imag),
                    abs(native_anc_z(build(f"ex-re_{nu}")) - ze.real),
                    abs(native_anc_z(build(f"ex-im_{nu}")) - ze.imag))
    assert worst < 1e-10, worst
    man["native_check_max_err"] = worst
    d.mkdir(parents=True)
    save(a.tag, man)
    n1q = [c[0] for l, c in counts.items() if l.startswith("qd")]
    print(f"prepared {a.tag}: {len(order)} circuits (qd 1q {min(n1q)}–{max(n1q)}, 2q {qd2}; ex 22/12), "
          f"native check {worst:.1e}, est. QPU ${cost:,.2f}")


def cmd_submit(a: argparse.Namespace) -> None:
    from ionq_auth import get_qpu, get_simulator

    man = load(a.tag)
    if man["jobs"]:
        raise SystemExit(f"already submitted: {man['jobs']}")
    build = Builder(man)
    circs = [build(lab) for lab in man["order"]]
    if a.backend == "sim":
        opts = {} if a.sampler_seed is None else {"sampler_seed": a.sampler_seed}
        job = get_simulator(noise_model=a.noise_model, gateset="native").run(circs, shots=man["shots"], **opts)
    else:
        if not a.yes_spend:
            raise SystemExit(f"QPU submit needs --yes-spend (est. ${man['est_cost_usd']:,.2f})")
        from qiskit_ionq import ErrorMitigation  # EM off exactly as the billed 06-16 sanity job
        job = get_qpu(a.backend, gateset="native").run(
            circs, shots=man["shots"], error_mitigation=ErrorMitigation.NO_DEBIASING)
    man["jobs"].append({"backend": a.backend, "job_id": job.job_id(), "noise_model": a.noise_model,
                        "submitted": datetime.now(timezone.utc).isoformat()})
    save(a.tag, man)
    print(f"submitted {len(circs)} circuits → {a.backend}, job {job.job_id()}")


def cmd_retrieve(a: argparse.Namespace) -> None:
    from ionq_auth import get_qpu, get_simulator

    man = load(a.tag)
    info = man["jobs"][-1]
    backend = (get_simulator(noise_model=info.get("noise_model", "forte-1"), gateset="native") if info["backend"] == "sim"
               else get_qpu(info["backend"], gateset="native"))
    job = backend.retrieve_job(info["job_id"])
    status = job.status()
    print(f"job {info['job_id']}: {status}")
    if status.name != "DONE":
        return
    counts = job.get_counts()
    counts = [counts] if isinstance(counts, dict) else counts
    if len(counts) != len(man["order"]):
        raise SystemExit(f"got {len(counts)} count dicts for {len(man['order'])} circuits")
    out = {lab: {k: int(v) for k, v in c.items()} for lab, c in zip(man["order"], counts)}
    (run_dir(a.tag) / "counts.json").write_text(json.dumps(out))
    print(f"saved counts for {len(out)} circuits")


def cmd_analyze(a: argparse.Namespace) -> None:
    man = load(a.tag)
    counts = json.loads((run_dir(a.tag) / "counts.json").read_text())
    system = build_h2(man["bond_length"])
    times = np.array(man["times"])
    nmc, ms = man["nmc"], [m for m in (10, 20, 30, 45, 60, 90, 120) if m <= man["nmc"]]
    print(f"{a.tag}: backend {man['jobs'][-1]['backend']}, nmc {nmc}, shots {man['shots']}, β {man['beta']}")
    print(f"  E_exact(active) {system.e_exact_active:.6f}  E_HF {system.e_hf:.6f} "
          f"(corr {(system.e_exact_active - system.e_hf) * 1e3:.2f} mHa)")
    result = {}
    for ps in (True, False):
        z = {lab: ancilla_z(c, postselect=ps) for lab, c in counts.items()}
        for arm in ARMS:
            refs = np.array([z[f"{arm}-ref_{k}"][0] for k in range(man["n_ref"])])
            zr = np.array([z[f"{arm}-re_{n}"][0] for n in range(nmc)])
            zi = np.array([z[f"{arm}-im_{n}"][0] for n in range(nmc)])
            kept = np.mean([z[l][1] for l in z if l.startswith(arm)]) / man["shots"]
            err = energy_err(system, times, zr, zi, float(refs.mean()))
            curve = subsample_curve(times, zr, zi, refs, system, ms, n_boot=500,
                                    rng=np.random.default_rng(0))
            print(f"  ps={ps!s:5} {arm}: refs {np.round(refs, 3).tolist()} kept {kept:.3f} → "
                  f"E err {err:+.2f} mHa; σ(m): " + ", ".join(f"{c['m']}:{c['std_mHa']:.1f}" for c in curve))
            result[f"{arm}_ps{ps}"] = {"err_mHa": err, "refs": refs.tolist(), "kept_frac": float(kept),
                                       "sigma_curve": curve}
    (run_dir(a.tag) / "analysis.json").write_text(json.dumps(result, indent=1))


def cmd_probe(a: argparse.Namespace) -> None:
    """Submit only the given labels (e.g. one t=0 reference per arm) — device check before the main run."""
    from ionq_auth import get_qpu
    from qiskit_ionq import ErrorMitigation

    man = load(a.tag)
    if not a.yes_spend:
        raise SystemExit(f"QPU probe needs --yes-spend (~${FLOOR_USD * len(a.labels):,.2f})")
    build = Builder(man)
    circs = [build(lab) for lab in a.labels]
    job = get_qpu(a.backend, gateset="native").run(
        circs, shots=man["shots"], error_mitigation=ErrorMitigation.NO_DEBIASING)
    man.setdefault("probes", []).append({"backend": a.backend, "job_id": job.job_id(), "labels": a.labels,
                                         "submitted": datetime.now(timezone.utc).isoformat()})
    save(a.tag, man)
    print(f"probe {a.labels} → {a.backend}, job {job.job_id()}")


def cmd_probe_result(a: argparse.Namespace) -> None:
    from ionq_auth import get_qpu

    man = load(a.tag)
    info = man["probes"][-1]
    job = get_qpu(info["backend"], gateset="native").retrieve_job(info["job_id"])
    st = job.status()
    print(f"probe job {info['job_id']}: {st}")
    if st.name != "DONE":
        return
    counts = job.get_counts()
    counts = [counts] if isinstance(counts, dict) else counts
    info["counts"] = {lab: {k: int(v) for k, v in c.items()} for lab, c in zip(info["labels"], counts)}
    save(a.tag, man)
    for lab, c in info["counts"].items():
        z_all, n_all = ancilla_z(c, postselect=False)
        z_ps, n_ps = ancilla_z(c, postselect=True)
        print(f"  {lab}: ⟨Z_anc⟩ no-ps {z_all:.3f} | ps {z_ps:.3f} (kept {n_ps}/{n_all} = {n_ps / n_all:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--tag", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--nmc", type=int, default=90)
    p.add_argument("--shots", type=int, default=430)
    p.add_argument("--n-ref", type=int, default=5)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--r", type=int, default=4)
    p.add_argument("--bond-length", type=float, default=0.735)
    s = sub.add_parser("submit")
    s.add_argument("--tag", required=True)
    s.add_argument("--backend", required=True, choices=["sim", "forte-1", "forte-enterprise-1"])
    s.add_argument("--yes-spend", action="store_true")
    s.add_argument("--sampler-seed", type=int, default=None, help="cloud-sim sampling seed")
    s.add_argument("--noise-model", default="forte-1", help="cloud-sim noise model")
    r = sub.add_parser("retrieve")
    r.add_argument("--tag", required=True)
    n = sub.add_parser("analyze")
    n.add_argument("--tag", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--backend", required=True, choices=["forte-1", "forte-enterprise-1"])
    pr.add_argument("--labels", nargs="+", required=True)
    pr.add_argument("--yes-spend", action="store_true")
    prr = sub.add_parser("probe-result")
    prr.add_argument("--tag", required=True)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "submit": cmd_submit, "retrieve": cmd_retrieve, "analyze": cmd_analyze,
     "probe": cmd_probe, "probe-result": cmd_probe_result}[a.cmd](a)


if __name__ == "__main__":
    main()
