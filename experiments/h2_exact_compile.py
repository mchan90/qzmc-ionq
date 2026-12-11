"""Verify the sector-exact H2 Hadamard-test circuits (exactness, native structure, counts, cost) before any QPU use."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector

from qzmc.h2_exact import ANC, H2ExactCircuits, h2_block, lower_to_native, to_native_compact, wrap_phases
from qzmc.molecule import build_h2, exact_amplitudes


def native_anc_z(qc) -> float:
    """⟨Z_anc⟩ by explicit numpy application of each native gate's to_matrix() (qiskit
    Statevector hangs/OOMs on qiskit-ionq native circuits)."""
    n = qc.num_qubits
    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1.0
    for inst in qc.data:
        if inst.operation.name in ("measure", "barrier"):
            continue
        qs = [qc.find_bit(q).index for q in inst.qubits]
        k = len(qs)
        u = np.asarray(inst.operation.to_matrix()).reshape((2,) * (2 * k))
        # tensor axis for qubit q is n-1-q (big-endian array of little-endian qubits);
        # to_matrix is little-endian in its own qubits → reverse the gate's axis order.
        axes = [n - 1 - q for q in qs][::-1]
        psi = np.tensordot(u, psi, axes=(list(range(k, 2 * k)), axes))
        psi = np.moveaxis(psi, list(range(k)), axes)
    p = np.abs(psi) ** 2
    anc_axis = n - 1 - ANC
    p_anc = p.sum(axis=tuple(a for a in range(n) if a != anc_axis))
    return float(p_anc[0] - p_anc[1])


def anc_z_statevector(qc) -> float:
    sv = Statevector(qc.remove_final_measurements(inplace=False))
    p = sv.probabilities([ANC])
    return float(p[0] - p[1])


def main() -> None:
    system = build_h2()
    block = h2_block(system)
    print(f"block: d_hf={block.d_hf:.6f} d_de={block.d_de:.6f} g={block.g:.6f} e_vac={block.e_vac:.6f}")
    rng = np.random.default_rng(7)
    times = rng.normal(0, np.sqrt(2) * 2.0, 12)

    # [1] closed-form block amplitude vs exact A(t)·e^{i e_vac t}
    z_ref = exact_amplitudes(system, times) * np.exp(1j * system.e_vacuum * times)
    z_blk = np.array([block.amplitude(t) for t in times])
    print(f"[1] max|z_block − z_exact| = {np.max(np.abs(z_blk - z_ref)):.2e}")

    # [2] logical circuits (statevector) vs z_exact
    fac = H2ExactCircuits()
    re_c, im_c = fac.real(), fac.imag()
    err = 0.0
    for t, z in zip(times, z_ref):
        zr = anc_z_statevector(fac.bind(re_c, block, t))
        zi = anc_z_statevector(fac.bind(im_c, block, t))
        err = max(err, abs(zr - z.real), abs(zi - z.imag))
    print(f"[2] logical circuit max|⟨Z⟩ − (Re,Im) z_exact| = {err:.2e}")

    # [3] native transpile ONCE with parameters, then bind (t=0 reference keeps structure)
    from resource_estimator import estimate, fetch_device_spec

    q_re = to_native_compact(re_c, "forte-1")
    print(f"[3a] qiskit-ionq translation (reference): {dict(q_re.count_ops())}")
    nat_re = lower_to_native(re_c)
    nat_im = lower_to_native(im_c)
    print(f"[3] native real ops {dict(nat_re.count_ops())}")
    print(f"    native imag ops {dict(nat_im.count_ops())}")
    print(f"    remaining params real {sorted(p.name for p in nat_re.parameters)}")
    b0, bt = fac.bind(nat_re, block, 0.0), fac.bind(nat_re, block, float(times[0]))
    same = b0.count_ops() == bt.count_ops() and len(b0.data) == len(bt.data)
    print(f"    bound t=0 vs t={times[0]:.3f}: identical structure = {same}")

    # [4] native circuit exactness (if gate matrices available)
    try:
        err = 0.0
        for t, z in zip(times[:6], z_ref[:6]):
            zr = native_anc_z(wrap_phases(fac.bind(nat_re, block, t)))
            zi = native_anc_z(wrap_phases(fac.bind(nat_im, block, t)))
            err = max(err, abs(zr - z.real), abs(zi - z.imag))
        print(f"[4] native circuit max|⟨Z⟩ − z_exact| = {err:.2e}")
    except Exception as exc:  # noqa: BLE001
        print(f"[4] native statevector unavailable: {type(exc).__name__}: {exc}")

    # [5] fidelity / cost from the lowered native counts + live char (explicit; no silent fallback)
    ops = nat_re.count_ops()
    n1, n2 = ops.get("gpi", 0) + ops.get("gpi2", 0), ops.get("zz", 0)
    per_shot = n1 * 0.0001645 + n2 * 0.001121
    print(f"[5] lowered native counts: 1q {n1}, 2q {n2}; per-shot ${per_shot:.4f}, "
          f"floor-break shots {25.7899 / per_shot:.0f}")
    for sysname in ("forte-1", "forte-enterprise-1"):
        spec = fetch_device_spec(sysname)
        if None in (spec.fid_1q, spec.fid_2q, spec.fid_spam):
            print(f"    {sysname} ({spec.date}): char incomplete {spec.fid_1q, spec.fid_2q, spec.fid_spam} — not estimated")
            continue
        a = spec.fid_1q ** n1 * spec.fid_2q ** n2 * spec.fid_spam ** 5
        print(f"    {sysname} ({spec.date}): fid 1q {spec.fid_1q} 2q {spec.fid_2q} spam {spec.fid_spam} → A ≈ {a:.3f}")


if __name__ == "__main__":
    main()
