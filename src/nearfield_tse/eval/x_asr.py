"""Optional X-ASR online transducer with full-feed and chunked decode modes.

Artifact layout: Gilgamesh-J/X-ASR, X-ASR-zh-en/deployment/README.md.
Both modes use the SAME streaming model; offline_full is not an offline model.
"""

from collections.abc import Callable
from pathlib import Path
import re
from typing import Any, Protocol

import numpy as np


class ASRBackend(Protocol):
    def transcribe(self, wav: np.ndarray, sr: int = 16000) -> str:
        """Transcribe 16 kHz mono float32 audio."""
        ...


def _infer_chunk_ms(artifacts: dict[str, Path]) -> int | None:
    names = [p.name for p in artifacts.values()] + [artifacts["encoder"].parent.name]
    values = {int(value) for name in names for value in re.findall(r"(?<!\d)(\d+)ms", name)}
    if len(values) > 1 or 0 in values:
        raise ValueError(f"mismatched or invalid X-ASR chunk sizes: {sorted(values)}")
    return next(iter(values)) if values else None


def resolve_xasr_artifacts(model_dir: str | Path) -> dict[str, Path]:
    """Resolve exactly four artifacts directly inside ONE chunk directory.

    No recursive search or combining sibling directories. Chunk size metadata
    is validated here and exposed as XASRTranscriber.chunk_ms (custom default 160).
    """
    root = Path(model_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"X-ASR model directory does not exist: {root}")
    artifacts = {}
    for role, pattern in (("tokens", "tokens.txt"), ("encoder", "encoder*.onnx"),
                          ("decoder", "decoder*.onnx"), ("joiner", "joiner*.onnx")):
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if not matches:
            raise FileNotFoundError(f"missing {role} ({pattern}) in {root}; pass one complete chunk directory")
        if len(matches) != 1:
            raise ValueError(f"ambiguous {role} in {root}: {[p.name for p in matches]}")
        if matches[0].resolve().parent != root:
            raise ValueError(f"{role} resolves outside the selected chunk directory")
        artifacts[role] = matches[0]
    _infer_chunk_ms(artifacts)
    return artifacts


class XASRTranscriber:
    """Fresh utterance streams; tail zeros, finalization and exhaustive draining.

    Streaming feeds chunks without sleeping and decodes after every feed. Tail
    padding is chunked too; offline_full feeds speech plus tail in one call.
    The injected factory takes the same kwargs as OnlineRecognizer.from_transducer.
    """

    def __init__(self, model_dir: str | Path, mode: str = "streaming",
                 chunk_ms: int | None = None, tail_pad_sec: float | None = None,
                 provider: str = "cpu", num_threads: int = 4,
                 decoding_method: str = "greedy_search",
                 _recognizer_factory: Callable[..., Any] | None = None) -> None:
        if mode not in ("offline_full", "streaming"):
            raise ValueError("mode must be offline_full or streaming")
        self.artifacts = resolve_xasr_artifacts(model_dir)
        inferred = _infer_chunk_ms(self.artifacts)
        chunk_ms = (inferred or 160) if chunk_ms is None else chunk_ms
        if isinstance(chunk_ms, bool) or not isinstance(chunk_ms, int) or chunk_ms < 1:
            raise ValueError("chunk_ms must be a positive integer")
        if inferred is not None and chunk_ms != inferred:
            raise ValueError(f"chunk_ms={chunk_ms} disagrees with artifact chunk size {inferred}")
        if not isinstance(num_threads, int) or isinstance(num_threads, bool) or num_threads < 1:
            raise ValueError("num_threads must be a positive integer")
        self.mode, self.chunk_ms = mode, chunk_ms
        self.chunk_samples = round(chunk_ms * 16000 / 1000)
        tail_pad_sec = max(1.0, chunk_ms / 1000 + 0.5) if tail_pad_sec is None else tail_pad_sec
        if not np.isfinite(tail_pad_sec) or tail_pad_sec < 0:
            raise ValueError("tail_pad_sec must be finite and nonnegative")
        self.tail_pad_samples = round(tail_pad_sec * 16000)
        if _recognizer_factory is None:
            try:
                import sherpa_onnx
            except ImportError as exc:
                raise ImportError("X-ASR needs optional sherpa-onnx; install it before real inference") from exc
            _recognizer_factory = sherpa_onnx.OnlineRecognizer.from_transducer
        self._recognizer = _recognizer_factory(**{k: str(v) for k, v in self.artifacts.items()},
            num_threads=num_threads, sample_rate=16000, feature_dim=80,
            decoding_method=decoding_method, provider=provider)

    def transcribe(self, wav: np.ndarray, sr: int = 16000) -> str:
        wav = np.asarray(wav)
        if sr != 16000 or wav.ndim != 1 or wav.dtype != np.float32 or not np.isfinite(wav).all():
            raise ValueError("X-ASR requires finite mono float32 [L] at 16000 Hz")
        stream = self._recognizer.create_stream()

        def drain() -> None:
            while self._recognizer.is_ready(stream):
                self._recognizer.decode_stream(stream)

        tail = np.zeros(self.tail_pad_samples, dtype=np.float32)
        if self.mode == "offline_full":
            stream.accept_waveform(16000, np.concatenate((wav, tail)))
        else:
            for signal in (wav, tail):
                for start in range(0, len(signal), self.chunk_samples):
                    stream.accept_waveform(16000, signal[start:start + self.chunk_samples])
                    drain()
        stream.input_finished()
        drain()
        return self._recognizer.get_result(stream).strip()
