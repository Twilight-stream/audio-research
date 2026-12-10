"""Build six zero-copy JSONL manifests from staged LibriSpeech, WHAM and ESC-50."""

import argparse
from collections.abc import Sequence
import json
import logging
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nearfield_tse.data.dataset import AudioRecord, save_manifest
from nearfield_tse.data.manifests import scan_librispeech_split, scan_noise_dir, summarize_records

LOGGER = logging.getLogger(__name__)
SPEECH_SPLITS = {"train": "train-clean-100", "val": "dev-clean", "test": "test-clean"}
NOISE_SPLITS = {"train": "tr", "val": "cv", "test": "tt"}
ESC_FOLDS = {"train": {1, 2, 3}, "val": {4}, "test": {5}}


def _assert_disjoint(pools: dict[str, list[AudioRecord]], kind: str) -> None:
    seen: set[str] = set()
    for split, records in pools.items():
        paths = {r.wav_path for r in records}
        if seen & paths:
            raise ValueError(f"{kind} audio paths overlap across splits at {split}")
        seen.update(paths)


def build_manifests(librispeech_dir: Path, output_dir: Path, wham_noise_dir: Path | None = None,
        esc50_dir: Path | None = None, min_speech_sec: float = 1.5, min_noise_sec: float = .5,
        check_non_silent: bool = False) -> dict[str, Any]:
    """Scan first, enforce fold/path separation, then write metadata only."""
    librispeech_dir, output_dir = Path(librispeech_dir).resolve(), Path(output_dir).resolve()
    if not librispeech_dir.is_dir():
        raise FileNotFoundError(f"LibriSpeech root does not exist: {librispeech_dir}")
    if not any((librispeech_dir / name).is_dir() for name in SPEECH_SPLITS.values()):
        raise ValueError(f"no recognized LibriSpeech splits under {librispeech_dir}")
    for path in (wham_noise_dir, esc50_dir):
        if path is not None and not Path(path).is_dir():
            raise FileNotFoundError(f"noise root does not exist: {path}")
    summary: dict[str, Any] = {"sources": {"librispeech": str(librispeech_dir),
        "wham_noise": str(Path(wham_noise_dir).resolve()) if wham_noise_dir is not None else None,
        "esc50": str(Path(esc50_dir).resolve()) if esc50_dir is not None else None},
        "options": {"min_speech_sec": min_speech_sec, "min_noise_sec": min_noise_sec,
            "check_non_silent": check_non_silent, "sample_rate": 16000,
            "esc50_folds": {k: sorted(v) for k, v in ESC_FOLDS.items()}}, "splits": {}}
    speech_pools, noise_pools = {}, {}
    for split, speech_name in SPEECH_SPLITS.items():
        speech_root = librispeech_dir / speech_name
        speech, speech_stats = [], summarize_records([])
        if speech_root.is_dir():
            speech, speech_stats = scan_librispeech_split(speech_root, min_duration_s=min_speech_sec,
                                                         check_non_silent=check_non_silent)
        else:
            LOGGER.warning("Missing optional LibriSpeech split: %s", speech_root)
        speech_pools[split] = speech
        noise, sources = [], {}
        if wham_noise_dir is not None:
            noise_root = Path(wham_noise_dir) / NOISE_SPLITS[split]
            if noise_root.is_dir():
                pool, stats = scan_noise_dir(noise_root, f"wham_{NOISE_SPLITS[split]}", min_noise_sec)
                noise.extend(pool)
                sources["wham"] = {"path": str(noise_root.resolve()), "stats": stats}
            else:
                LOGGER.warning("Missing optional WHAM split: %s", noise_root)
        if esc50_dir is not None:
            pool, stats = scan_noise_dir(Path(esc50_dir), "esc50", min_noise_sec, ESC_FOLDS[split])
            noise.extend(pool)
            sources["esc50"] = {"path": str(Path(esc50_dir).resolve()), "stats": stats}
        noise_pools[split] = noise
        noise_stats = {k: sum(s["stats"].get(k, 0) for s in sources.values())
                       for k in sorted({key for source in sources.values() for key in source["stats"]})}
        noise_stats.update(summarize_records(noise))
        summary["splits"][split] = {
            "speech": {"path": str(speech_root), "manifest": str(output_dir / f"speech_{split}.jsonl"), "stats": speech_stats},
            "noise": {"manifest": str(output_dir / f"noise_{split}.jsonl"), "stats": noise_stats, "sources": sources}}
    _assert_disjoint(speech_pools, "speech")
    _assert_disjoint(noise_pools, "noise")
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPEECH_SPLITS:
        save_manifest(speech_pools[split], output_dir / f"speech_{split}.jsonl")
        save_manifest(noise_pools[split], output_dir / f"noise_{split}.jsonl")
    (output_dir / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False,
        indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--librispeech-dir", type=Path, required=True)
    parser.add_argument("--wham-noise-dir", type=Path)
    parser.add_argument("--esc50-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--min-speech-sec", type=float, default=1.5)
    parser.add_argument("--min-noise-sec", type=float, default=.5)
    parser.add_argument("--check-non-silent", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        summary = build_manifests(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Kind    Split   Kept  Speakers  Hours")
    for split, pools in summary["splits"].items():
        for kind, pool in pools.items():
            stats = pool["stats"]
            print(f"{kind:<7} {split:<5} {stats['kept']:>6} {stats['total_speakers']:>9} {stats['total_hours']:>7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
