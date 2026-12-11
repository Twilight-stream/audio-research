"""Manifest pointers, synthetic speech/noise and reproducible PyTorch batches."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from nearfield_tse.contracts import AudioMeta

from .mixer import NearfieldMixtureSynthesizer, WAVEFORM_KEYS
from .rir_utils import SAMPLE_RATE, ShoeboxRIRGenerator, load_real_rir


@dataclass
class AudioRecord:
    """Read-only pointer to a lab utterance; no audio is copied by manifests."""

    utt_id: str
    wav_path: str
    speaker_id: str
    duration_s: float
    transcript: str | None = None
    language: str | None = None

    def __post_init__(self) -> None:
        if any(not isinstance(v, str) or not v for v in (self.utt_id, self.wav_path, self.speaker_id)):
            raise ValueError("utt_id, wav_path and speaker_id must be nonempty strings")
        if not np.isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError("duration_s must be finite and positive")


def load_manifest(jsonl_path: str | Path) -> list[AudioRecord]:
    """Read UTF-8 JSONL without opening or copying referenced audio files."""
    result = []
    with Path(jsonl_path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                result.append(AudioRecord(**json.loads(line)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid manifest {jsonl_path}, line {line_no}: {exc}") from exc
    return result


def save_manifest(records: Iterable[AudioRecord], jsonl_path: str | Path) -> None:
    """Write metadata only; paths remain unchanged, including relative paths."""
    with Path(jsonl_path).open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(asdict(record), ensure_ascii=False, allow_nan=False) + "\n")


class SyntheticSignalSource:
    """Pitch-modulated harmonics, formant envelopes, syllable pauses and pink noise.

    Speaker timbre uses a stable digest rather than Python's process-salted hash.
    These are speech-like test signals, not intelligible synthetic speech.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError("only 16000 Hz is supported")

    def speech(self, speaker_id: str, length: int, rng: np.random.Generator) -> np.ndarray:
        if length < 1:
            raise ValueError("length must be positive")
        signature = int.from_bytes(hashlib.blake2b(speaker_id.encode(), digest_size=8).digest(), "little")
        timbre = np.random.default_rng(signature)
        time = np.arange(length, dtype=np.float64) / SAMPLE_RATE
        pitch = timbre.uniform(95, 220)
        f0 = pitch * (1 + 0.025 * np.sin(2 * np.pi * rng.uniform(2, 5) * time + rng.uniform(0, 2*np.pi)))
        phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
        harmonics = np.arange(1, min(48, int(7000 / pitch)) + 1, dtype=np.float64)
        formants = timbre.uniform([400, 1100, 2200], [850, 2000, 3400])
        frequencies = harmonics * pitch
        spectral = sum(np.exp(-0.5 * ((frequencies - f) / width)**2)
                       for f, width in zip(formants, [180, 250, 350]))
        amplitudes = (0.1 + spectral) / harmonics**0.7
        signal = np.sum(amplitudes[:, None] * np.sin(harmonics[:, None] * phase
                        + timbre.uniform(0, 2*np.pi, size=(len(harmonics), 1))), axis=0)
        envelope = np.zeros(length, dtype=np.float64)
        cursor = int(rng.integers(0, min(length, 1600)))
        while cursor < length:
            size = min(int(rng.integers(1200, 5000)), length - cursor)
            envelope[cursor:cursor + size] = np.sin(np.linspace(0, np.pi, size))**2
            cursor += size + int(rng.integers(300, 2400))
        signal = signal * envelope
        peak = max(float(np.max(np.abs(signal))), 1e-12)
        return (0.7 * signal / peak).astype(np.float32)

    def noise(self, length: int, rng: np.random.Generator) -> np.ndarray:
        if length < 1:
            raise ValueError("length must be positive")
        white = rng.normal(size=length)
        spectrum = np.fft.rfft(white)
        frequencies = np.fft.rfftfreq(length, 1 / SAMPLE_RATE)
        spectrum /= np.sqrt(np.maximum(frequencies, 30))
        spectrum[0] = 0
        noise = np.fft.irfft(spectrum, n=length)
        return (noise / max(float(np.sqrt(np.mean(noise**2))), 1e-12)).astype(np.float32)


class NearfieldTSEDataset(Dataset[dict[str, Any]]):
    """Float32 mono mixtures with explicit epoch/worker RNG separation.

    val/test seed only from (base_seed, index), independent of access order or
    workers. Training adds epoch, worker id and that worker's per-index access
    count. Call set_epoch before creating each epoch's worker iterator; with
    persistent workers, recreate workers to propagate epoch changes. Manifest
    splits are caller-owned: this class does not infer speaker-disjoint splits.
    """

    def __init__(self, speech_manifest: str | Path | None = None,
                 noise_manifest: str | Path | None = None, split: str = "train",
                 segment_sec: float = 4.0, num_examples: int = 1000,
                 base_seed: int = 42, target_mode: str = "early_reverb",
                 rir_backend: str = "auto", min_gap_m: float = 0.5,
                 scenario_probabilities: Mapping[str, float] | None = None,
                 synthesizer: NearfieldMixtureSynthesizer | None = None,
                 speaker_label_map: Mapping[str, int] | None = None) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        if not isinstance(num_examples, int) or num_examples < 1 or not isinstance(base_seed, int) or base_seed < 0:
            raise ValueError("num_examples must be positive and base_seed nonnegative integers")
        self.split, self.num_examples, self.base_seed = split, num_examples, base_seed
        self.source = SyntheticSignalSource()
        self.synthesizer = synthesizer or NearfieldMixtureSynthesizer(segment_sec=segment_sec,
            target_mode=target_mode, min_gap_m=min_gap_m, scenario_probabilities=scenario_probabilities,
            rir_generator=ShoeboxRIRGenerator(backend=rir_backend))
        self.length = self.synthesizer.length
        self.speech_manifest = Path(speech_manifest) if speech_manifest is not None else None
        self.noise_manifest = Path(noise_manifest) if noise_manifest is not None else None
        self.speech_records = load_manifest(self.speech_manifest) if self.speech_manifest is not None else []
        self.noise_records = load_manifest(self.noise_manifest) if self.noise_manifest is not None else []
        if self.speech_manifest is not None and not self.speech_records:
            raise ValueError("speech manifest is empty")
        if self.noise_manifest is not None and not self.noise_records:
            raise ValueError("noise manifest is empty")
        self._by_speaker: dict[str, list[AudioRecord]] = {}
        for record in self.speech_records:
            self._by_speaker.setdefault(record.speaker_id, []).append(record)
        speakers = sorted(self._by_speaker) if self.speech_records else [f"synthetic_{i:03d}" for i in range(16)]
        self.speaker_to_idx = {speaker: i for i, speaker in enumerate(speakers)}
        # Legacy target_spk_idx stays split-local. V2 classifier labels must use
        # training identities, never coincidentally equal validation indices.
        self.set_speaker_label_map(speaker_label_map if speaker_label_map is not None
                                   else self.speaker_to_idx if split == "train" else {})
        # Dynamic scenarios can require up to three distinct identities.
        multi = self.synthesizer.probabilities[self.synthesizer.scenarios.index("indoor_multi")] > 0
        empty = self.synthesizer.probabilities[self.synthesizer.scenarios.index("indoor_empty")] > 0
        outdoor = self.synthesizer.probabilities[self.synthesizer.scenarios.index("outdoor_freefield")] > 0
        required = 3 if multi else 2 if empty or outdoor else 1
        if len(speakers) < required:
            raise ValueError(f"configured scenarios require at least {required} distinct speakers")
        self._epoch = 0
        self._accesses: dict[tuple[int, int], int] = {}

    def __len__(self) -> int:
        return self.num_examples

    @property
    def num_speakers(self) -> int:
        return len(self.speaker_to_idx)

    def set_speaker_label_map(self, mapping: Mapping[str, int]) -> None:
        """Install a training-class identity map; unseen speakers receive -1."""
        if any(not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, int) or v < 0
               for k, v in mapping.items()) or len(set(mapping.values())) != len(mapping):
            raise ValueError("speaker labels must map strings to unique nonnegative integers")
        self._speaker_label_map = dict(mapping)

    def set_epoch(self, epoch: int) -> None:
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self._epoch = epoch
        self._accesses.clear()

    def _rng(self, index: int) -> np.random.Generator:
        seed = [self.base_seed, index]
        if self.split == "train":
            worker = get_worker_info()
            worker_id = worker.id + 1 if worker is not None else 0
            key = (worker_id, index)
            count = self._accesses.get(key, 0)
            self._accesses[key] = count + 1
            seed.extend([self._epoch, worker_id, count])
        return np.random.default_rng(np.random.SeedSequence(seed))

    @staticmethod
    def _read(record: AudioRecord, manifest: Path) -> np.ndarray:
        path = Path(record.wav_path)
        return load_real_rir(path if path.is_absolute() else manifest.parent / path)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not isinstance(index, int) or not 0 <= index < len(self):
            raise IndexError(index)
        rng = self._rng(index)
        count = min(3, len(self.speaker_to_idx))
        ids = rng.choice(list(self.speaker_to_idx), size=count, replace=False).tolist()
        speech, records = [], []
        for speaker_id in ids:
            if self.speech_manifest is None:
                audio = self.source.speech(speaker_id, self.length + self.length // 2, rng)
                records.append(None)
            else:
                choices = self._by_speaker[speaker_id]
                record = choices[int(rng.integers(len(choices)))]
                audio = self._read(record, self.speech_manifest)
                records.append(record)
                if not np.any(audio):
                    raise ValueError(f"silent speech record {record.utt_id!r}")
            speech.append(audio)
        if self.noise_manifest is None:
            noise = self.source.noise(self.length + self.length // 2, rng)
        else:
            record = self.noise_records[int(rng.integers(len(self.noise_records)))]
            noise = self._read(record, self.noise_manifest)
        transcript = records[0].transcript if records[0] is not None else None
        example = self.synthesizer.synthesize(speech, noise, rng,
            utt_id=f"{self.split}_{index:08d}", transcript=transcript)
        example["target_spk_idx"] = self.speaker_to_idx[ids[0]] if example["is_target_active"] else -1
        example["target_speaker_idx"] = self._speaker_label_map.get(ids[0], -1) if example["is_target_active"] else -1
        example.update(_supervision_metadata(example["meta"]))
        return example


def _supervision_metadata(meta: AudioMeta) -> dict[str, Any]:
    """V2 scalars; room_params order remains [log RT60, log t_mix, log volume]."""
    room = (meta.rt60_s, meta.t_mix_s, meta.room_volume_m3)
    valid = meta.scenario in {"indoor_multi", "indoor_empty", "indoor_single"} and all(
        value is not None and math.isfinite(value) and value > 0 for value in room)
    return {"room_params_valid": valid,
            "target_distance_m": meta.target_distance_m if meta.is_target_active and meta.target_distance_m is not None else -1.,
            "min_interferer_distance_m": min(meta.interferer_distances_m, default=-1.)}


def collate_tse_batch(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed segments: audio [B,L], room [B,3], scalar fields [B]."""
    if not batch:
        raise ValueError("cannot collate an empty batch")
    result = {key: torch.from_numpy(np.stack([x[key] for x in batch]).astype(np.float32))
              for key in (*WAVEFORM_KEYS, "room_params")}
    for key, dtype in (("is_target_active", torch.bool), ("query_radius", torch.float32),
                       ("target_spk_idx", torch.long)):
        result[key] = torch.tensor([x[key] for x in batch], dtype=dtype)
    result["metas"] = [x["meta"] for x in batch]
    for key, dtype in (("room_params_valid", torch.bool), ("target_distance_m", torch.float32),
                       ("min_interferer_distance_m", torch.float32)):
        result[key] = torch.tensor([x.get(key, _supervision_metadata(x["meta"])[key]) for x in batch], dtype=dtype)
    result["target_speaker_idx"] = torch.tensor([x.get("target_speaker_idx", -1) for x in batch], dtype=torch.long)
    return result
