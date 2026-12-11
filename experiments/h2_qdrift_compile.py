"""Verify H2 sliced-qDRIFT circuits (logical + native) against exact_engine and report native counts per (r, N, strang)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
from qiskit.quantum_info import Statevector

from h2_exact_compile import native_anc_z
from qzmc.exact_engine import HadamardTestEngine
from qzmc.h2_qdrift import ANC, H2QdriftCircuits, lower_bound, pretranspile
from qzmc.molecule import build_h2
from qzmc.qdrift_pool import QdriftPool, diagonal_terms, sample_qdrift_indices


def logical_z(qc) -> float:
    p = Statevector(qc.remove_final_measurements(inplace=False)).probabilities([ANC])
    return float(p[0] - p[1])


def main() -> None:
    system = build_h2()
    pool = QdriftPool.from_tensors(system.h1, system.h2, system.norb)
    diag = diagonal_terms(system.h1, system.h2, system.norb)
    print(f"pool {pool.paulis} λ={pool.lambda_sum:.5f}; diag terms {len(diag)}")
    rng = np.random.default_rng(3)
    for strang in (False, True):
        engine = HadamardTestEngine(system.norb, system.nelec, pool, diag_op=diag)
        engine.strang = strang
        for r, n in ((2, 2), (4, 4), (4, 8), (8, 8)):
            fac = H2QdriftCircuits(pool, diag, r, strang)
            err_l = err_n = 0.0
            counts = set()
            for _ in range(4):
                idx = sample_qdrift_indices(pool, n, 1, rng)[0]
                t = float(rng.normal(0, 2.0))
                z = engine.measured_z(idx, t, r)
                re_c, im_c = fac.real(idx), fac.imag(idx)
                b = {fac.t: t}
                err_l = max(err_l, abs(logical_z(re_c.assign_parameters(b)) - z.real),
                            abs(logical_z(im_c.assign_parameters(b)) - z.imag))
                pre_re, pre_im = pretranspile(re_c), pretranspile(im_c)
                nat_re = lower_bound(pre_re.assign_parameters({pre_re.parameters[0]: t}))
                nat_im = lower_bound(pre_im.assign_parameters({pre_im.parameters[0]: t}))
                nat_0 = lower_bound(pre_re.assign_parameters({pre_re.parameters[0]: 0.0}))
                err_n = max(err_n, abs(native_anc_z(nat_re) - z.real), abs(native_anc_z(nat_im) - z.imag))
                o, o0 = nat_re.count_ops(), nat_0.count_ops()
                assert o == o0, (o, o0)
                counts.add((o.get("gpi", 0) + o.get("gpi2", 0), o.get("zz", 0)))
            print(f"strang={strang!s:5} r={r} N={n}: logical err {err_l:.1e}, native err {err_n:.1e}, "
                  f"native (1q, 2q) {sorted(counts)}")


if __name__ == "__main__":
    main()
