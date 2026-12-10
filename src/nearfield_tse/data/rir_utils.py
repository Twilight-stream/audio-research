"""16 kHz shoebox acoustics and delay-free RIR supervision.

References: Neri et al., arXiv:2605.07694; Shi et al., arXiv:2505.14433;
Abel & Huang, AES 121 (2006), paper 6985 (normalized echo density).
The finite-order ISM is specular and band independent, not a diffuse-tail model.
"""

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from math import erfc, gcd, sqrt
from pathlib import Path
import subprocess
import sys

import numpy as np

SAMPLE_RATE = 16000
SPEED_OF_SOUND = 343.0


def _mono(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("audio must be a nonempty finite mono array")
    return signal


def strip_propagation_delay(rir: np.ndarray, peak_align_idx: int = 8) -> tuple[np.ndarray, int]:
    """Align the absolute peak to sample 8, preserving length and pre-ringing.

    Shifts never wrap: removed samples are discarded and exposed samples zeroed.
    As specified, peak detection assumes the direct path is the largest arrival.
    """
    rir = _mono(rir)
    if not isinstance(peak_align_idx, int) or not 0 <= peak_align_idx < len(rir):
        raise ValueError("peak_align_idx must be an integer within the RIR")
    peak = int(np.argmax(np.abs(rir)))
    shift = peak_align_idx - peak
    aligned = np.zeros_like(rir)
    if shift >= 0:
        aligned[shift:] = rir[:len(rir) - shift]
    else:
        aligned[:len(rir) + shift] = rir[-shift:]
    return aligned, peak


def decompose_rir(aligned_rir: np.ndarray, sr: int = SAMPLE_RATE,
                  direct_ms: float = 2.0, early_ms: float = 50.0,
                  taper_ms: float = 1.0) -> dict[str, np.ndarray]:
    """Partition using nested raised-cosine cumulative masks centered at cuts.

    Direct includes pre-peak samples. Complementary masks preserve every sample;
    taper_ms is the total crossfade width, not a change of propagation alignment.
    """
    rir = _mono(aligned_rir)
    if (sr != SAMPLE_RATE or not np.isfinite([direct_ms, early_ms, taper_ms]).all()
            or not 0 < direct_ms < early_ms or taper_ms < 0):
        raise ValueError("require 16 kHz, 0 < direct_ms < early_ms, taper_ms >= 0")
    peak = int(np.argmax(np.abs(rir)))
    width = round(taper_ms * sr / 1000)
    times = np.arange(len(rir), dtype=np.float64)

    def before(ms: float) -> np.ndarray:
        cut = peak + round(ms * sr / 1000)
        if width == 0:
            return (times < cut).astype(np.float64)
        phase = np.clip((times - cut + width / 2) / width, 0, 1)
        return 0.5 * (1 + np.cos(np.pi * phase))

    direct_mask, early_mask = before(direct_ms), before(early_ms)
    direct = (rir * direct_mask).astype(np.float32)
    early = (rir * (early_mask - direct_mask)).astype(np.float32)
    late = (rir - (direct + early)).astype(np.float32)
    return {"rir_direct": direct, "rir_early": early, "rir_late": late,
            "rir_target_early": (direct + early).astype(np.float32)}


def estimate_acoustic_params(rir: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """T20 Schroeder regression, 20 ms Hann-weighted NED and 2 ms DRR.

    NED counts weighted samples > one local standard deviation from the local
    mean, divided by erfc(1/sqrt(2)); windows advance by 1 ms from the peak.
    Mixing timestamps refer to window centers relative to the direct peak.
    No threshold crossing gives 0.4 s; silence/isolated impulses give 0.015 s.
    Finite-order ISM T20 estimates may differ from the requested Sabine RT60.
    """
    signal = _mono(rir).astype(np.float64)
    if sr != SAMPLE_RATE:
        raise ValueError("only 16000 Hz is supported")
    peak = int(np.argmax(np.abs(signal)))
    tail = signal[peak:]
    energy = tail * tail
    rt60, mixing = 0.05, 0.015
    if np.count_nonzero(energy) > 2:
        edc = np.cumsum(energy[::-1])[::-1]
        db = 10 * np.log10(np.maximum(edc / max(edc[0], 1e-300), 1e-30))
        fit = (db >= -25) & (db <= -5)
        if fit.sum() >= 3:
            slope = np.polyfit(np.flatnonzero(fit) / sr, db[fit], 1)[0]
            if np.isfinite(slope) and slope < -1e-6:
                rt60 = float(np.clip(-60 / slope, 0.05, 2.0))
        size, step = round(0.020 * sr), round(0.001 * sr)
        padded = np.pad(tail, (0, max(0, size - len(tail))))
        frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::step]
        frames = frames[:int(0.4 * sr / step) + 1]
        weights = np.hanning(size)
        weights /= weights.sum()
        mean = np.sum(frames * weights, axis=1)
        centered = frames - mean[:, None]
        variance = np.sum(centered**2 * weights, axis=1)
        ned = np.sum((np.abs(centered) > np.sqrt(variance)[:, None]) * weights, axis=1) / erfc(1 / sqrt(2))
        crossings = np.flatnonzero((ned >= 0.9) & (variance > max(float(energy.max()), 1e-300) * 1e-12))
        mixing = float(np.clip((crossings[0] * step + size / 2) / sr, 0.015, 0.4)) if crossings.size else 0.4
    cut = min(len(signal), peak + round(0.002 * sr))
    direct = np.sum(signal[:cut]**2)
    reverb = np.sum(signal[cut:]**2)
    drr = float(np.clip(10 * np.log10((direct + 1e-12) / (reverb + 1e-12)), -30, 60))
    return {"rt60_s": rt60, "t_mix_s": mixing, "drr_db": drr}


@dataclass
class RoomAcousticScene:
    """Raw float32 mono RIRs at 16 kHz, in the requested source order.

    rt60_s is the requested Sabine decay; t_mix_s is measured (median over RIRs).
    Positions are included to make distances and wall clearance auditable.
    """

    rirs: list[np.ndarray]
    distances_m: list[float]
    room_dims_m: tuple[float, float, float]
    room_volume_m3: float
    mic_wall_distances_m: tuple[float, ...]
    rt60_s: float
    t_mix_s: float
    drr_db_list: list[float]
    mic_position_m: tuple[float, float, float]
    source_positions_m: list[tuple[float, float, float]]
    backend: str


@lru_cache(maxsize=9)
def _image_indices(order: int) -> np.ndarray:
    grid = np.arange(-order, order + 1)
    indices = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    indices = indices[np.abs(indices).sum(axis=1) <= order]
    indices.setflags(write=False)
    return indices


@lru_cache(maxsize=1)
def _pra_import_check() -> tuple[bool, str]:
    """Check native import and RIR computation, including torch/OpenMP coexistence.

    Some installed builds abort rather than raise ImportError. Never suppress an
    OpenMP conflict with KMP_DUPLICATE_LIB_OK. The result is cached per process;
    configure native runtime environment variables before starting Python.
    """
    if importlib.util.find_spec("pyroomacoustics") is None:
        return False, "pyroomacoustics is not installed"
    try:
        smoke = ("import numpy as np; import scipy.signal; import torch; import pyroomacoustics as pra; "
                 "r=pra.ShoeBox([5.,6.,3.],fs=16000,materials=pra.Material(0.3),max_order=2); "
                 "r.add_microphone_array(np.array([[2.],[2.],[1.5]])); "
                 "r.add_source([2.5,2.,1.5]); r.compute_rir(); "
                 "assert np.isfinite(r.rir[0][0]).all()")
        probe = subprocess.run([sys.executable, "-B", "-c", smoke],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return probe.returncode == 0, probe.stderr.strip() or f"native smoke check exit code {probe.returncode}"


class ShoeboxRIRGenerator:
    """Random Sabine shoebox with real geometric image-source attenuation.

    Geometry is rejection-sampled for clearance, requested distances and strictly
    decreasing measured DRR for all source pairs separated by at least 0.25 m.
    DRR is not universally monotone for arbitrary room
    positions; this explicitly selects physically valid monotone scenes instead
    of rescaling reflected energy to fabricate a distance cue. NumPy's order 8
    truncates the late tail. PRA supports orders through 32; None uses inverse
    Sabine absorption/order with order bounded to [4,32]. Finite caps cannot
    guarantee a complete requested RT60 decay in every room.
    """

    def __init__(self, backend: str = "auto", max_order: int | None = 8,
                 sample_rate: int = SAMPLE_RATE, max_attempts: int = 256) -> None:
        if backend not in ("auto", "pra", "numpy_ism"):
            raise ValueError("backend must be auto, pra or numpy_ism")
        if sample_rate != SAMPLE_RATE:
            raise ValueError("require 16000 Hz")
        if max_order is not None and (isinstance(max_order, bool) or not isinstance(max_order, int)
                                      or not 1 <= max_order <= 32):
            raise ValueError("max_order must be None or an integer in [1, 32]")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.max_order, self.max_attempts = max_order, max_attempts
        self.backend = "numpy_ism"
        self.backend_note = "explicit NumPy ISM selection"
        if backend in ("auto", "pra"):
            usable, reason = _pra_import_check()
            if usable:
                try:
                    import pyroomacoustics as pra
                    self.backend = "pra"
                except ImportError as exc:
                    reason = str(exc)
            self.backend_note = "pyroomacoustics available" if self.backend == "pra" else reason
        if self.backend == "numpy_ism":
            self.max_order = 8 if max_order is None else max_order
            if self.max_order > 8:
                raise ValueError("NumPy ISM requires max_order in [1, 8]")

    def _numpy_rir(self, dims: np.ndarray, mic: np.ndarray, source: np.ndarray,
                   reflection: float) -> np.ndarray:
        assert self.max_order is not None  # NumPy's None default resolves to 8.
        indices = _image_indices(self.max_order)
        odd = indices % 2 != 0
        images = indices * dims + np.where(odd, dims - source, source)
        distances = np.linalg.norm(images - mic, axis=1)
        amplitudes = reflection ** np.abs(indices).sum(axis=1) / (4 * np.pi * distances)
        delays = distances * SAMPLE_RATE / SPEED_OF_SOUND
        lower = np.floor(delays).astype(np.int64)
        fraction = delays - lower
        rir = np.zeros(int(lower.max()) + 2, dtype=np.float64)
        np.add.at(rir, lower, amplitudes * (1 - fraction))
        np.add.at(rir, lower + 1, amplitudes * fraction)
        return rir.astype(np.float32)

    def generate(self, distances_m: list[float] | tuple[float, ...],
                 rng: np.random.Generator) -> RoomAcousticScene:
        distances = np.asarray(distances_m, dtype=np.float64)
        if distances.ndim != 1 or not len(distances) or not np.isfinite(distances).all() or np.any(distances <= 0):
            raise ValueError("distances_m must be a nonempty sequence of finite positive distances")
        # The largest possible clearance-respecting diagonal is an absolute limit.
        if distances.max() >= np.linalg.norm(np.array([9.0, 9.0, 4.0]) - 0.6):
            raise ValueError("requested distance cannot fit within the room ranges")
        for _ in range(self.max_attempts):
            dims = rng.uniform([3, 3, 2.4], [9, 9, 4])
            mic = rng.uniform(0.3, dims - 0.3)
            sources = []
            for distance in distances:
                directions = rng.normal(size=(512, 3))
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                candidates = mic + distance * directions
                valid = ((candidates >= 0.3) & (candidates <= dims - 0.3)).all(axis=1)
                if not valid.any():
                    break
                sources.append(candidates[np.flatnonzero(valid)[0]])
            if len(sources) != len(distances):
                continue
            rt60 = float(rng.uniform(0.15, 0.9))
            volume = float(np.prod(dims))
            surface = float(2 * (dims[0]*dims[1] + dims[1]*dims[2] + dims[0]*dims[2]))
            absorption = float(np.clip(0.161 * volume / (surface * rt60), 0.001, 0.999))
            if self.backend == "numpy_ism":
                rirs = [self._numpy_rir(dims, mic, s, sqrt(1 - absorption)) for s in sources]
            else:
                # Keep modules out of instance state so datasets can spawn workers.
                import pyroomacoustics as pra
                reflection_order = self.max_order
                if reflection_order is None:
                    absorption, reflection_order = pra.inverse_sabine(rt60, dims)
                    reflection_order = int(np.clip(reflection_order, 4, 32))
                room = pra.ShoeBox(dims, fs=SAMPLE_RATE, materials=pra.Material(absorption),
                                        max_order=reflection_order, air_absorption=False)
                room.add_microphone_array(mic[:, None])
                for source in sources:
                    room.add_source(source)
                room.compute_rir()
                rirs = [np.asarray(r, dtype=np.float32) for r in room.rir[0]]
            params = [estimate_acoustic_params(r) for r in rirs]
            order = np.argsort(distances)
            if any(distances[b] - distances[a] >= 0.25 and params[a]["drr_db"] <= params[b]["drr_db"]
                   for i, a in enumerate(order) for b in order[i + 1:]):
                continue
            return RoomAcousticScene(rirs, distances.tolist(), tuple(dims.tolist()), volume,
                tuple(np.concatenate((mic, dims - mic)).tolist()), rt60,
                float(np.median([p["t_mix_s"] for p in params])), [p["drr_db"] for p in params],
                tuple(mic.tolist()), [tuple(s.tolist()) for s in sources], self.backend)
        raise RuntimeError("could not sample valid monotone-DRR geometry; increase max_attempts or reduce distances")


def load_real_rir(wav_path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read mono float32 audio (downmix channels), resampling with a polyphase FIR.

    Uses soundfile when installed, otherwise scipy.io.wavfile for WAV files.
    FLAC requires soundfile. This loader is also used for manifest audio.
    """
    if target_sr != SAMPLE_RATE:
        raise ValueError("only 16000 Hz output is supported")
    try:
        import soundfile as sf
    except ImportError:
        from scipy.io import wavfile
        sr, audio = wavfile.read(wav_path)
        if np.issubdtype(audio.dtype, np.integer):
            info = np.iinfo(audio.dtype)
            midpoint = (info.max + 1) / 2 if info.min == 0 else 0
            audio = (audio.astype(np.float64) - midpoint) / (midpoint or -info.min)
    else:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    audio = _mono(audio)
    if sr != target_sr:
        from scipy.signal import resample_poly
        divisor = gcd(int(sr), target_sr)
        audio = resample_poly(audio, target_sr // divisor, int(sr) // divisor).astype(np.float32)
    return _mono(audio)
