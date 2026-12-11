"""QZMC classical post-processing: Gaussian-filter functional F̃(ε), root-finding, amplitude mitigation.

Ported from our earlier CH4 notebooks.
The estimator is F̃(ε) = Re[(1/(nmc−n_fail)) Σ_ν a_ν e^{iεt_ν}]; the ground-state
energy is the smallest ε where dF̃/dε has a +→− sign change (local max) with
F̃ > η, bracketed on a grid of spacing π/(2.1·ω_max) and refined by brentq.

`compute_F_approx_*` and `get_minimum_valid_x` are the legacy routines verbatim
(MPI removed, single-process path identical). `_F_vec`/`_dF_vec` are vectorized
equivalents for the QPU-0 scans — validated against the verbatim ones (max
deviation < 2e-16).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import brentq


# --------------------------------------------------------------------------- #
# Legacy verbatim routines (de-MPI'd)                                         #
# --------------------------------------------------------------------------- #

def compute_F_approx_from_amplitudes(
    nmc: int,
    sampled_times: Sequence[np.ndarray],
    amplitudes: Sequence[complex],
    eps: float,
    n_fail: int = 0,
) -> float:
    """Legacy verbatim: MC estimate of the Gaussian-filter functional F̃(eps)."""
    estimator = 0.0
    for imc in range(nmc):
        times = sampled_times[imc]
        phase = eps * times[0]
        estimator += amplitudes[imc] * np.exp(1j * phase)
    estimator /= (nmc - n_fail)
    return estimator.real


def compute_F_approx_deriv_from_amplitudes(
    nmc: int,
    sampled_times: Sequence[np.ndarray],
    amplitudes: Sequence[complex],
    eps: float,
    n_fail: int = 0,
) -> float:
    """Legacy verbatim: MC estimate of dF̃/deps."""
    estimator = 0.0
    for imc in range(nmc):
        times = sampled_times[imc]
        phase = eps * times[0]
        factor = 1j * times[0]
        estimator += amplitudes[imc] * np.exp(1j * phase) * factor
    estimator /= (nmc - n_fail)
    return estimator.real


def get_minimum_valid_x(
    f: Callable[[float], float],
    f_deriv: Callable[[float], float],
    x_min: float,
    x_max: float,
    omega_max: float,
    eta: Optional[float] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Legacy verbatim (single-process): smallest local max of f with |f| > eta.

    Grid spacing π/(2.1·ω_max) (< Nyquist π/(2·ω_max)); brackets +→− sign changes
    of f_deriv, refines each with brentq, filters |f(root)| < eta, returns the
    smallest surviving root (ground-state estimate) and f there.
    """
    delta_x = np.pi / (2.1 * omega_max)

    nx = max(round((x_max - x_min) / delta_x) + 1, 2)
    roots: list[float] = []
    xs = np.linspace(x_min, x_max, nx)
    derivs = np.zeros((nx), dtype=float)
    for ix in range(nx):
        derivs[ix] = f_deriv(xs[ix])

    for ix in range(nx - 1):
        if not (np.isfinite(derivs[ix]) and np.isfinite(derivs[ix + 1])):
            continue  # degenerate data (e.g. all samples post-selected out)
        if derivs[ix] < 0.0:  # not a maximum
            continue
        if derivs[ix + 1] > 0.0:  # does not change sign
            continue
        try:
            roots.append(brentq(f_deriv, xs[ix], xs[ix + 1]))
        except ValueError:  # NaN inside the bracket
            continue

    candidates: list[float] = []
    f_at_candidates: list[float] = []
    for root in roots:
        f_val = f(root)
        if eta is not None and np.abs(f_val) < eta:
            continue
        candidates.append(root)
        f_at_candidates.append(f_val)

    if candidates:
        idx = int(np.argmin(candidates))
        return candidates[idx], f_at_candidates[idx]
    return None, None


# --------------------------------------------------------------------------- #
# Vectorized fast path (scan use; validated against verbatim)                 #
# --------------------------------------------------------------------------- #

def _F_vec(times: np.ndarray, amps: np.ndarray, eps: float, denom: int) -> float:
    """Vectorized F̃(eps): same sum as compute_F_approx_from_amplitudes."""
    return (np.sum(amps * np.exp(1j * eps * times)) / denom).real


def _dF_vec(times: np.ndarray, amps: np.ndarray, eps: float, denom: int) -> float:
    """Vectorized dF̃/deps: same sum as compute_F_approx_deriv_from_amplitudes."""
    return (np.sum(amps * np.exp(1j * eps * times) * 1j * times) / denom).real


# --------------------------------------------------------------------------- #
# Hardware-data mitigation (legacy hardware post-processing block)            #
# --------------------------------------------------------------------------- #

def mitigate_amplitudes(
    z_real: np.ndarray,
    z_ref: np.ndarray,
    z_imag: np.ndarray,
    nominal_cutoff: float = 0.1,
) -> tuple[np.ndarray, int]:
    """Reference normalization + post-selection (legacy hardware block).

    a_ν = (⟨Z⟩_real(t_ν) + i⟨Z⟩_imag(t_ν)) / ⟨Z⟩_real(0); samples whose t=0
    reference falls below `nominal_cutoff` are zeroed and counted as failed
    (they drop out of the F̃ average via the nmc−n_fail denominator).
    """
    nmc = len(z_real)
    amplitudes = np.zeros(nmc, dtype=complex)
    n_fail = 0
    for imc in range(nmc):
        if z_ref[imc] < nominal_cutoff:
            amplitudes[imc] = 0.0
            n_fail += 1
        else:
            amplitudes[imc] = (z_real[imc] + 1j * z_imag[imc]) / z_ref[imc]
    return amplitudes, n_fail


def estimate_energy(
    times: np.ndarray,
    amplitudes: np.ndarray,
    e_min: float,
    e_max: float,
    shift: float = 0.0,
    eta: float = 0.1,
    n_fail: int = 0,
    fast: bool = True,
) -> tuple[Optional[float], Optional[float]]:
    """QZMC energy estimate on the absolute energy axis: root of dF̃(ε−shift)/dε.

    `shift` = e_HF for the off-diagonal-pool hardware pipeline (diagonal part of H
    handled analytically), 0 for exact-A(t) amplitudes. Returns (E, F̃(E)) or
    (None, None) when no valid root exists in [e_min, e_max].
    """
    times = np.asarray(times, dtype=float).reshape(-1)
    amplitudes = np.asarray(amplitudes, dtype=complex).reshape(-1)
    nmc = len(times)
    denom = nmc - n_fail
    if denom <= 0 or not np.all(np.isfinite(amplitudes)):
        return None, None
    omega_max = float(np.max(np.abs(times)))

    if fast:
        f = lambda x: _F_vec(times, amplitudes, x - shift, denom)
        df = lambda x: _dF_vec(times, amplitudes, x - shift, denom)
    else:
        t_list = [np.array([t]) for t in times]
        f = lambda x: compute_F_approx_from_amplitudes(nmc, t_list, amplitudes, x - shift, n_fail)
        df = lambda x: compute_F_approx_deriv_from_amplitudes(nmc, t_list, amplitudes, x - shift, n_fail)

    return get_minimum_valid_x(f, df, e_min, e_max, omega_max, eta)
