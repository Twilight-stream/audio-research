"""Float64, zero-lag signal metrics; no optional scoring libraries required.

Orthogonal subspaces follow Ochiai/Iwamoto et al., arXiv:2404.14860 (2024).
These projections use zero lag, not BSS Eval's time-shifted distortion filters.
"""

from typing import Any

import numpy as np


def _wave(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().double().numpy()
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError("audio must be real")
    audio = np.asarray(raw, dtype=np.float64)
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("audio must be nonempty finite mono [L]")
    return audio


def _pair(est: Any, ref: Any) -> tuple[np.ndarray, np.ndarray]:
    estimate, reference = _wave(est), _wave(ref)
    if estimate.shape != reference.shape:
        raise ValueError("estimate and reference lengths must match")
    return estimate, reference


def _check_eps(eps: float) -> None:
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    """Zero-mean SI-SDR; normalize estimate energy before numerical regularization.

    This keeps the epsilon floor scale invariant. A zero estimate scores
    10*log10(eps); references with centered energy <1e-12 are invalid.
    """
    _check_eps(eps)
    estimate, reference = _pair(est, ref)
    estimate, reference = estimate - estimate.mean(), reference - reference.mean()
    energy = float(reference @ reference)
    if energy < 1e-12:
        raise ValueError("SI-SDR requires non-silent, nonconstant reference energy >= 1e-12")
    norm = float(np.linalg.norm(estimate))
    if norm == 0:
        return float(10 * np.log10(eps))
    estimate = estimate / norm
    projected = (estimate @ reference / energy) * reference
    error = estimate - projected
    return float(10 * np.log10((projected @ projected + eps) / (error @ error + eps)))


def scaled_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    """Amplitude-preserving SDR: 10 log10((||ref||²+eps)/(||ref-est||²+eps))."""
    _check_eps(eps)
    estimate, reference = _pair(est, ref)
    error = reference - estimate
    return float(10 * np.log10((reference @ reference + eps) / (error @ error + eps)))


def noise_attenuation_db(est: np.ndarray, mix: np.ndarray, max_db: float = 120.0,
                         eps: float = 1e-12) -> float:
    """Inactive-target attenuation; exactly silent output returns max_db."""
    _check_eps(eps)
    if not np.isfinite(max_db) or max_db <= 0:
        raise ValueError("max_db must be finite and positive")
    estimate, mixture = _pair(est, mix)
    if not np.any(estimate):
        return float(max_db)
    return float(min(max_db, 10 * np.log10((mixture @ mixture + eps) / (estimate @ estimate + eps))))


def orthogonal_error_decomposition(est: np.ndarray, target: np.ndarray,
        interferer: np.ndarray | None = None, noise: np.ndarray | None = None,
        eps: float = 1e-12) -> dict[str, float | np.ndarray]:
    """Nested least-squares projections, safe for silent/collinear basis columns.

    Returns s_target + e_interf + e_noise + e_artif = est. Ratio metrics use
    energy sums with epsilon and are clipped to [-60,120] dB.
    """
    _check_eps(eps)
    estimate, speech = _pair(est, target)
    interference = np.zeros_like(speech) if interferer is None else _pair(est, interferer)[1]
    background = np.zeros_like(speech) if noise is None else _pair(est, noise)[1]

    def project(columns: list[np.ndarray]) -> np.ndarray:
        columns = [x / np.linalg.norm(x) for x in columns if x @ x >= eps]
        if not columns:
            return np.zeros_like(estimate)
        basis = np.column_stack(columns)
        return basis @ np.linalg.lstsq(basis, estimate, rcond=None)[0]

    speech_energy = float(speech @ speech)
    s_target = ((estimate @ speech) / (speech_energy + eps)) * speech if speech_energy >= eps else np.zeros_like(speech)
    p_si = project([speech, interference])
    p_sin = project([speech, interference, background])
    e_interf, e_noise, e_artif = p_si - s_target, p_sin - p_si, estimate - p_sin

    def ratio(numerator: np.ndarray, denominator: np.ndarray) -> float:
        return float(np.clip(10 * np.log10((numerator @ numerator + eps) /
                                          (denominator @ denominator + eps)), -60, 120))

    return {"s_target": s_target, "e_interf": e_interf, "e_noise": e_noise, "e_artif": e_artif,
            "sar_db": ratio(p_sin, e_artif), "sir_db": ratio(s_target, e_interf),
            "sdr_db": ratio(s_target, estimate - s_target)}


def try_pesq(est: np.ndarray, ref: np.ndarray, sr: int = 16000) -> float | None:
    """Return None when PESQ is absent or cannot score the signal."""
    estimate, reference = _pair(est, ref)
    if sr != 16000:
        raise ValueError("only 16000 Hz is supported")
    try:
        from pesq import pesq
    except ImportError:
        return None
    try:
        value = float(pesq(sr, reference, estimate, "wb"))
    except (ValueError, RuntimeError):
        return None
    return value if np.isfinite(value) else None


def try_stoi(est: np.ndarray, ref: np.ndarray, sr: int = 16000) -> float | None:
    """Return None when STOI is absent or cannot score the signal."""
    estimate, reference = _pair(est, ref)
    if sr != 16000:
        raise ValueError("only 16000 Hz is supported")
    try:
        from pystoi import stoi
    except ImportError:
        return None
    try:
        value = float(stoi(reference, estimate, sr, extended=False))
    except (ValueError, RuntimeError):
        return None
    return value if np.isfinite(value) else None
