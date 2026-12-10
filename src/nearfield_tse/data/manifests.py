"""Read-only 16 kHz LibriSpeech/noise scanners; manifests reference audio in place."""

import logging
import math
from pathlib import Path
import re

import numpy as np

from .dataset import AudioRecord
from .rir_utils import load_real_rir

LOGGER = logging.getLogger(__name__)
# Hours are fractional; all other statistics are integer counters.
ScanStats = dict[str, int | float]
ESC_FOLD = re.compile(r"^([1-5])-")


def summarize_records(records: list[AudioRecord]) -> ScanStats:
    """Count retained records/identities and sum header durations, without audio I/O."""
    return {"kept": len(records), "total_speakers": len({r.speaker_id for r in records}),
            "total_hours": math.fsum(r.duration_s for r in records) / 3600}


def _stats() -> ScanStats:
    return {**summarize_records([]), "scanned": 0, "skipped_short": 0,
            "missing_transcript": 0, "corrupt": 0, "silent_skipped": 0,
            "wrong_sample_rate": 0, "fold_skipped": 0, "transcript_errors": 0}


def _audio_paths(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"audio directory does not exist: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".wav", ".flac"))


def _duration(path: Path) -> tuple[float, int]:
    """Header duration with soundfile; WAV-only SciPy fallback if unavailable."""
    try:
        import soundfile as sf
    except ImportError:
        if path.suffix.lower() != ".wav":
            raise ValueError("FLAC scanning requires soundfile")
        from scipy.io import wavfile
        try:
            sr, audio = wavfile.read(path, mmap=True)
        except ValueError:
            sr, audio = wavfile.read(path)  # E.g. 24-bit WAV cannot be memory mapped.
        frames = len(audio)
    else:
        info = sf.info(path)
        sr, frames = info.samplerate, info.frames
    if sr <= 0 or frames <= 0:
        raise ValueError("empty audio or invalid sample rate")
    return frames / sr, int(sr)


def _minimum(seconds: float) -> None:
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("minimum duration must be finite and nonnegative")


def _inspect(path: Path, minimum: float, stats: ScanStats,
             check_non_silent: bool = False) -> float | None:
    try:
        duration, sr = _duration(path)
        if sr != 16000:
            stats["wrong_sample_rate"] += 1
            LOGGER.warning("Skipping non-16-kHz audio (%s Hz): %s", sr, path)
            return None
        if duration < minimum:
            stats["skipped_short"] += 1
            return None
        if check_non_silent and not np.any(load_real_rir(path)):
            stats["silent_skipped"] += 1
            return None
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        stats["corrupt"] += 1
        LOGGER.warning("Skipping unreadable audio %s: %s", path, exc)
        return None
    return float(duration)


def scan_librispeech_split(split_dir: Path, language: str = "en",
        min_duration_s: float = 1.0, check_non_silent: bool = False) -> tuple[list[AudioRecord], ScanStats]:
    """Scan speaker/chapter audio and chapter-local transcripts in sorted order.

    total_speakers counts retained speakers. Missing transcripts are checked
    before audio decoding. Conflicting transcript IDs or duplicate retained
    utterance IDs are rejected instead of silently creating ambiguous gold text.
    """
    root = Path(split_dir).resolve()
    _minimum(min_duration_s)
    paths, stats = _audio_paths(root), _stats()
    transcripts: dict[tuple[Path, str], str] = {}
    for path in sorted(root.rglob("*.trans.txt")):
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError) as exc:
            stats["transcript_errors"] += 1
            LOGGER.warning("Skipping unreadable transcript %s: %s", path, exc)
            continue
        for line in lines:
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or not parts[1].strip():
                continue
            utt_id, text = parts[0], parts[1].strip()
            key = (path.parent, utt_id)
            if key in transcripts and transcripts[key] != text:
                raise ValueError(f"conflicting transcript for {utt_id!r}: {path}")
            transcripts[key] = text
    records: list[AudioRecord] = []
    seen = set()
    for path in paths:
        stats["scanned"] += 1
        text = transcripts.get((path.parent, path.stem))
        if text is None:
            stats["missing_transcript"] += 1
            continue
        relative = path.relative_to(root)
        if len(relative.parts) != 3:
            stats["corrupt"] += 1
            LOGGER.warning("Skipping unexpected LibriSpeech layout: %s", path)
            continue
        duration = _inspect(path, min_duration_s, stats, check_non_silent)
        if duration is None:
            continue
        if path.stem in seen:
            raise ValueError(f"duplicate LibriSpeech utt_id {path.stem!r}: {path}")
        seen.add(path.stem)
        records.append(AudioRecord(path.stem, str(path.resolve()), f"ls_{relative.parts[0]}",
                                   duration, text, language))
    stats.update(summarize_records(records))
    return records, stats


def scan_noise_dir(root_dir: Path, source_tag: str, min_duration_s: float = 0.5,
        fold_filter: set[int] | None = None) -> tuple[list[AudioRecord], ScanStats]:
    """Scan noise, optionally selecting official ESC-50 filename folds.

    rel_stem uses forward slashes for nested paths. A requested fold selection
    with no matching filenames raises even if the directory contains other noise.
    Duration/corruption filtering happens after fold selection.
    """
    root = Path(root_dir).resolve()
    _minimum(min_duration_s)
    if not isinstance(source_tag, str) or not source_tag.strip():
        raise ValueError("source_tag must be nonempty")
    if fold_filter is not None and (not fold_filter or any(isinstance(x, bool) or not isinstance(x, int)
                                                          or x not in range(1, 6) for x in fold_filter)):
        raise ValueError("fold_filter must be a nonempty subset of {1,2,3,4,5}")
    stats, records, matches, seen = _stats(), [], 0, set()
    for path in _audio_paths(root):
        stats["scanned"] += 1
        if fold_filter is not None:
            fold = ESC_FOLD.match(path.name)
            if fold is None or int(fold.group(1)) not in fold_filter:
                stats["fold_skipped"] += 1
                continue
        matches += 1
        duration = _inspect(path, min_duration_s, stats)
        if duration is None:
            continue
        rel_stem = path.relative_to(root).with_suffix("").as_posix()
        utt_id = f"{source_tag}_{rel_stem}"
        if utt_id in seen:
            raise ValueError(f"duplicate noise utt_id {utt_id!r}: {path}")
        seen.add(utt_id)
        records.append(AudioRecord(utt_id, str(path.resolve()), source_tag, duration))
    if fold_filter is not None and matches == 0:
        raise ValueError(f"no ESC-50 files match folds {sorted(fold_filter)} under {root}")
    stats.update(summarize_records(records))
    return records, stats
