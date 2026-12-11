"""Credential loading and IonQ provider/backend factory for the qDRIFT+QZMC pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from qiskit_ionq import IonQProvider
from qiskit_ionq.ionq_backend import IonQQPUBackend, IonQSimulatorBackend

# Repo-local key file (gitignored). Env vars take precedence.
_KEY_FILE = Path(__file__).resolve().parent.parent / "api_keys" / "api_key"

# IonQ systems relevant to this project (P6). Cloud simulator is 29q; HW is 36q.
FORTE_ENTERPRISE = "forte-enterprise-1"  # Basel, currently available
FORTE_1 = "forte-1"  # College Park
NoiseModel = Literal["ideal", "aria-1", "forte-1", "forte-enterprise-1"]


def load_token() -> str:
    """Resolve the IonQ API token.

    Order: IONQ_API_KEY / IONQ_API_TOKEN env → repo `api_keys/api_key` file.
    """
    token = os.getenv("IONQ_API_KEY") or os.getenv("IONQ_API_TOKEN")
    if token:
        return token.strip()
    if _KEY_FILE.exists():
        return _KEY_FILE.read_text().strip()
    raise RuntimeError(
        "No IonQ token found: set IONQ_API_KEY or create api_keys/api_key."
    )


def get_provider(token: str | None = None) -> IonQProvider:
    """Build an authenticated IonQProvider."""
    return IonQProvider(token=token or load_token())


def get_simulator(
    provider: IonQProvider | None = None,
    noise_model: NoiseModel = "ideal",
    gateset: Literal["qis", "native"] = "qis",
) -> IonQSimulatorBackend:
    """IonQ cloud simulator (29 qubits). `noise_model` selects the device noise profile.

    With a non-ideal model the simulator samples real counts for the requested shots;
    with "ideal" it returns exact probabilities (shots forced to 1 server-side).
    """
    provider = provider or get_provider()
    backend = provider.get_backend("ionq_simulator", gateset=gateset)
    backend.set_options(noise_model=noise_model)
    return backend


def get_qpu(
    system: str = FORTE_ENTERPRISE,
    provider: IonQProvider | None = None,
    gateset: Literal["qis", "native"] = "qis",
) -> IonQQPUBackend:
    """IonQ trapped-ion QPU backend (e.g. forte-enterprise-1, forte-1)."""
    provider = provider or get_provider()
    return provider.get_backend(f"ionq_qpu.{system}", gateset=gateset)
