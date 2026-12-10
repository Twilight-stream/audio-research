"""Dynamic, level-randomized mixtures with conserved full-reverb components."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.signal import fftconvolve, lfilter

from nearfield_tse.contracts import AudioMeta
from .rir_utils import (SAMPLE_RATE, SPEED_OF_SOUND, ShoeboxRIRGenerator, _mono,
                        decompose_rir, strip_propagation_delay)

SCENARIO_PROBABILITIES = {"indoor_multi": 0.55, "indoor_empty": 0.20,
                          "indoor_single": 0.15, "outdoor_freefield": 0.10}
WAVEFORM_KEYS = ("mixture", "target", "target_full_reverb", "interferer", "noise")


def random_segment(audio: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """Random crop or random-offset zero padding, independently of source distance."""
    audio = _mono(audio)
    if length < 1:
        raise ValueError("segment length must be positive")
    if len(audio) >= length:
        offset = int(rng.integers(len(audio) - length + 1))
        return audio[offset:offset + length].copy()
    result = np.zeros(length, dtype=np.float32)
    offset = int(rng.integers(length - len(audio) + 1))
    result[offset:offset + len(audio)] = audio
    return result


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio.astype(np.float64)**2)))


def _normalize(audio: np.ndarray) -> tuple[np.ndarray, float]:
    rms = _rms(audio)
    gain = 1 / rms if rms > 1e-12 else 0.0
    return (audio * gain).astype(np.float32), gain


class NearfieldMixtureSynthesizer:
    """Use aligned RIRs, independent crops, randomized SIR/SNR and shared scaling.

    synthesize takes at least three independent dry utterances (fewer are allowed
    when the forced scenario uses fewer speakers). Target-mode supervision uses
    the same dry crop and gain as its full-reverb mixture component. SIR is
    relative to the aggregate interferer, SNR to all full-reverb speech. Silent
    inputs stay silent; datasets reject silent speech records rather than invent
    speech. Returned sir_db/snr_db describe sampled, pre-limit ratios.
    """

    def __init__(self, segment_sec: float = 4.0, sample_rate: int = SAMPLE_RATE,
                 scenario_probabilities: Mapping[str, float] | None = None,
                 min_gap_m: float = 0.5, target_mode: str = "early_reverb",
                 rir_generator: ShoeboxRIRGenerator | None = None) -> None:
        if sample_rate != SAMPLE_RATE or not np.isfinite(segment_sec) or segment_sec <= 0:
            raise ValueError("require 16000 Hz and positive finite segment_sec")
        if not np.isfinite(min_gap_m) or not 0.3 < min_gap_m <= 3.0:
            raise ValueError("min_gap_m must lie in (0.3, 3.0]")
        if target_mode not in ("early_reverb", "direct", "full_reverb"):
            raise ValueError("unknown target_mode")
        probs = dict(SCENARIO_PROBABILITIES if scenario_probabilities is None else scenario_probabilities)
        if set(probs) != set(SCENARIO_PROBABILITIES):
            raise ValueError("scenario_probabilities must specify all four scenarios")
        values = np.asarray(list(probs.values()), dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values < 0) or not np.isclose(values.sum(), 1.0):
            raise ValueError("scenario probabilities must be finite, nonnegative and sum to 1")
        self.length = round(segment_sec * sample_rate)
        if self.length < 1:
            raise ValueError("segment_sec must cover at least one sample")
        self.scenarios, self.probabilities = tuple(probs), values / values.sum()
        self.min_gap_m, self.target_mode = min_gap_m, target_mode
        self.rir_generator = rir_generator or ShoeboxRIRGenerator()

    def sample_scenario(self, rng: np.random.Generator) -> str:
        return str(rng.choice(self.scenarios, p=self.probabilities))

    def synthesize(self, speech_signals: Sequence[np.ndarray], noise: np.ndarray,
                   rng: np.random.Generator, scenario: str | None = None,
                   utt_id: str = "synthetic", transcript: str | None = None) -> dict[str, Any]:
        scenario = self.sample_scenario(rng) if scenario is None else scenario
        if scenario not in SCENARIO_PROBABILITIES:
            raise ValueError(f"unknown scenario {scenario!r}")
        active = scenario != "indoor_empty"
        target_distance = float(rng.uniform(0.3, 1.5)) if active else None
        if scenario in ("indoor_multi", "indoor_empty"):
            count = int(rng.integers(1, 3))
        elif scenario == "outdoor_freefield":
            count = int(rng.integers(0, 2))
        else:
            count = 0
        lower = float(target_distance) + self.min_gap_m if active else 1.8
        if scenario == "outdoor_freefield":
            lower = max(lower, 3.15)  # Keep uniform query sampling up to 3m unambiguous.
        interferer_distances = rng.uniform(lower, 4.5, size=count).tolist()
        distances = ([float(target_distance)] if active else []) + interferer_distances
        if len(speech_signals) < len(distances):
            raise ValueError(f"scenario needs {len(distances)} independent speech signals")
        if scenario == "outdoor_freefield":
            rirs = [self._freefield_rir(d) for d in distances]
            rt60, mixing, volume = 0.05, 0.015, 10.0
        else:
            scene = self.rir_generator.generate(distances, rng)
            rirs = scene.rirs
            rt60, mixing, volume = scene.rt60_s, scene.t_mix_s, scene.room_volume_m3
        components, target = [], np.zeros(self.length, dtype=np.float32)
        for i, rir in enumerate(rirs):
            aligned, _ = strip_propagation_delay(rir)
            # Crop/offset before convolution, independently per speaker and distance.
            dry = random_segment(speech_signals[i], self.length, rng)
            full = fftconvolve(dry, aligned, mode="full")[:self.length].astype(np.float32)
            full, gain = _normalize(full)
            components.append(full)
            if active and i == 0:
                if self.target_mode == "full_reverb":
                    target = full.copy()
                else:
                    parts = decompose_rir(aligned)
                    key = "rir_target_early" if self.target_mode == "early_reverb" else "rir_direct"
                    target = (fftconvolve(dry, parts[key])[:self.length] * gain).astype(np.float32)
        target_full = components[0].copy() if active else np.zeros(self.length, dtype=np.float32)
        others = components[1:] if active else components
        interferer = np.sum(others, axis=0, dtype=np.float32) if others else np.zeros_like(target_full)
        sir_db, snr_db = float(rng.uniform(-10, 10)), float(rng.uniform(-5, 20))
        if active:
            target_gain = 10 ** (float(rng.uniform(-6, 6)) / 20)
            target *= np.float32(target_gain)
            target_full *= np.float32(target_gain)
            if others:
                interferer, _ = _normalize(interferer)
                interferer *= np.float32(_rms(target_full) / 10 ** (sir_db / 20))
        speech_sum = (target_full + interferer).astype(np.float32)
        noise_scaled, _ = _normalize(random_segment(noise, self.length, rng))
        reference_rms = _rms(speech_sum)
        noise_scaled *= np.float32(reference_rms / 10 ** (snr_db / 20))
        mixture = (speech_sum + noise_scaled).astype(np.float32)
        peak = max(float(np.max(np.abs(x))) for x in (mixture, target, target_full, interferer, noise_scaled))
        scale = np.float32(min(1.0, 0.95 / max(peak, 1e-8)))
        mixture, target, target_full, interferer, noise_scaled = [
            (x * scale).astype(np.float32) for x in (mixture, target, target_full, interferer, noise_scaled)]
        # Re-sum scaled float32 components so conservation also holds bitwise.
        mixture = (target_full + interferer + noise_scaled).astype(np.float32)
        if scenario == "indoor_multi":
            low, high = float(target_distance) + 0.15, min(interferer_distances) - 0.15
        elif not active:
            low, high = 0.3, min(interferer_distances) - 0.3
        else:
            low, high = float(target_distance) + 0.2, 3.0
        query = float(rng.uniform(low, max(low, high)))
        meta = AudioMeta(utt_id=utt_id, scenario=scenario, target_distance_m=target_distance,
            interferer_distances_m=tuple(interferer_distances), rt60_s=rt60,
            t_mix_s=mixing, room_volume_m3=volume, transcript=transcript if active else None,
            is_target_active=active)
        return {"mixture": mixture, "target": target, "target_full_reverb": target_full,
                "interferer": interferer, "noise": noise_scaled, "is_target_active": active,
                "query_radius": np.float32(query), "room_params": np.log(np.array(
                    [max(rt60, 0.05), max(mixing, 0.015), max(volume, 10.0)], dtype=np.float64)).astype(np.float32),
                "meta": meta, "sir_db": sir_db, "snr_db": snr_db, "scale": scale}

    @staticmethod
    def _freefield_rir(distance: float) -> np.ndarray:
        delay = round(distance * SAMPLE_RATE / SPEED_OF_SOUND)
        rir = np.zeros(delay + 256, dtype=np.float32)
        rir[delay] = np.float32(1 / (4 * np.pi * distance))
        if distance > 1.5:
            # A gentle one-pole HF rolloff, not a claim of full atmospheric modeling.
            cutoff = 7500 / (1 + 0.15 * (distance - 1.5))
            pole = float(np.exp(-2 * np.pi * cutoff / SAMPLE_RATE))
            rir = lfilter([1 - pole], [1, -pole], rir).astype(np.float32)
        return rir
