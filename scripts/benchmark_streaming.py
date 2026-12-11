"""Measure bounded-state V4 inference; RTF includes chunk dispatch and final flush.

Algorithmic latency is the model's window acquisition latency. Reported total
is algorithmic+mean computation, excluding device I/O and caller chunk capture
buffering (e.g. accumulating 160ms chunks). Fresh weights measure runtime only.
"""

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

import nearfield_tse.models
from nearfield_tse.eval import save_report
from nearfield_tse.models import StreamingNearfieldTSE, state_tensor_bytes
from nearfield_tse.registry import MODEL_REGISTRY
from nearfield_tse.utils.config import load_config
from nearfield_tse.utils.seed import seed_everything


def run_benchmark(config: str | Path, *, overrides: Sequence[str] | None = None,
        checkpoint: str | Path | None = None, device: str = "auto",
        chunk_ms: Sequence[float] = (6.25, 25., 160.), duration_sec: Sequence[float] = (4.,),
        warmup_chunks: int = 5, output_json: str | Path | None = None) -> dict[str, Any]:
    """Benchmark every duration/chunk pair with fresh state and synchronized timers."""
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto/cpu/cuda")
    selected = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if isinstance(warmup_chunks, bool) or not isinstance(warmup_chunks, int) or warmup_chunks < 0:
        raise ValueError("warmup_chunks must be a nonnegative integer")
    if not chunk_ms or not duration_sec or any(not math.isfinite(v) or v <= 0 for v in (*chunk_ms, *duration_sec)):
        raise ValueError("durations and chunks must be finite positive values")
    if any(round(v*16) < 1 for v in chunk_ms) or any(round(v*16000) < 1 for v in duration_sec):
        raise ValueError("durations and chunks must contain at least one sample")
    cfg = load_config(config, overrides)
    seed_everything(int(cfg.get("seed", 42)))
    model = MODEL_REGISTRY.build(cfg["model"]["name"], **cfg["model"]["params"])
    if not isinstance(model, StreamingNearfieldTSE):
        raise ValueError("benchmark requires streaming_nearfield_tse")
    source = "fresh"
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        ema = state.get("ema_state_dict")
        weights = ema["shadow"] if ema is not None else state["model_state_dict"]
        source = "ema" if ema is not None else "raw"
        model.load_state_dict(weights, strict=True)
    model = model.float().to(selected).eval()
    def sync() -> None:
        if selected.type == "cuda":
            torch.cuda.synchronize(selected)
    rows = []
    parameters = sum(p.numel() for p in model.parameters())
    with torch.inference_mode():
        for duration in duration_sec:
            length = round(duration*16000)
            waveform = torch.randn(1, length, device=selected)*.05
            for milliseconds in chunk_ms:
                chunk = round(milliseconds*16)
                warm = model.init_state(1, selected)
                for _ in range(warmup_chunks):
                    _, warm = model.forward_chunk(waveform[:, :min(chunk, length)], warm)
                del warm
                state = model.init_state(1, selected)
                initial_bytes = state_tensor_bytes(state)
                latencies, emitted = [], 0
                sync()
                start = time.perf_counter()
                for offset in range(0, length, chunk):
                    sync()
                    chunk_start = time.perf_counter()
                    output, state = model.forward_chunk(waveform[:, offset:offset+chunk], state)
                    sync()
                    latencies.append((time.perf_counter()-chunk_start)*1000)
                    emitted += output.shape[-1]
                output, state = model.flush(state)
                emitted += output.shape[-1]
                sync()
                wall = time.perf_counter()-start
                steady = latencies[warmup_chunks:] or latencies
                values = torch.tensor(steady, dtype=torch.float64)
                mean = float(values.mean())
                rows.append({"duration_sec": length/16000, "chunk_ms": chunk/16,
                    "chunk_samples": chunk, "mean_chunk_ms": mean, "p95_chunk_ms": float(values.quantile(.95)),
                    "wall_sec": wall, "rtf": wall/(length/16000), "algorithmic_latency_ms": model.algorithmic_latency_ms,
                    "ola_lookahead_samples": model.ola_lookahead_samples,
                    "total_latency_ms": model.algorithmic_latency_ms+mean, "parameters": parameters,
                    "state_bytes_start": initial_bytes, "state_bytes_end": state_tensor_bytes(state), "emitted_samples": emitted})
    report = {"device": str(selected), "precision": "fp32", "weights_source": source,
        "config": str(Path(config).resolve()), "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
        "warmup_chunks": warmup_chunks, "total_latency_definition": "algorithmic plus mean compute; excludes caller capture buffering",
        "results": rows}
    if output_json is not None:
        save_report(report, output_json)
    return report


def format_summary(report: dict[str, Any]) -> str:
    lines = ["| Audio s | Chunk ms | Algorithmic ms | Mean ms | P95 ms | Total ms | RTF | Parameters | State start/end bytes |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in report["results"]:
        lines.append(f"| {row['duration_sec']:.3f} | {row['chunk_ms']:.3f} | {row['algorithmic_latency_ms']:.3f} | "
            f"{row['mean_chunk_ms']:.3f} | {row['p95_chunk_ms']:.3f} | {row['total_latency_ms']:.3f} | "
            f"{row['rtf']:.4f} | {row['parameters']} | {row['state_bytes_start']}/{row['state_bytes_end']} |")
    return "\n".join(lines)+"\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v4_streaming_nearfield.yaml")
    parser.add_argument("--override", action="extend", nargs="+", default=[])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--chunk-ms", type=float, nargs="+", default=[6.25, 25., 160.])
    parser.add_argument("--duration-sec", type=float, nargs="+", default=[4.])
    parser.add_argument("--warmup-chunks", type=int, default=5)
    parser.add_argument("--output-json", type=Path)
    args = vars(parser.parse_args(argv))
    args["overrides"] = args.pop("override")
    try:
        report = run_benchmark(**args)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(format_summary(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
