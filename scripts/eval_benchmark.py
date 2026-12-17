"""Evaluate noisy-mixture or checkpoint baselines, optionally with real X-ASR."""

import argparse
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import replace
import logging
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

import nearfield_tse.models  # Register V0 and all approved future backbones.
from nearfield_tse.data import NearfieldTSEDataset
from nearfield_tse.contracts import ModelInput, ModelOutput
from nearfield_tse.eval import (ASRBackend, PolarOACalibrator, TSEBenchmarkEvaluator, XASRTranscriber,
                                passthrough_baseline, presence_gate_from_aux, save_report)
from nearfield_tse.registry import MODEL_REGISTRY
from nearfield_tse.utils.config import load_config
from nearfield_tse.utils.seed import seed_everything

LOGGER = logging.getLogger(__name__)


class _CalibratedModel(torch.nn.Module):
    """Preserve evaluator device/eval handling and keep calibrated specs coherent."""

    def __init__(self, model: Callable[[ModelInput], ModelOutput], calibrator: PolarOACalibrator,
                 presence_mute_threshold: float = 0.) -> None:
        super().__init__()
        self.model, self.calibrator = model, calibrator
        if not math.isfinite(presence_mute_threshold):
            raise ValueError("presence_mute_threshold must be finite")
        self.presence_mute_threshold = presence_mute_threshold

    def forward(self, inp: ModelInput) -> ModelOutput:
        out = self.model(inp)
        needs_gate = self.presence_mute_threshold > 0 or (self.calibrator.presence_gate_oa and self.calibrator.oa_weight > 0)
        gate = presence_gate_from_aux(out.aux, len(inp.mixture), inp.mixture.device) if needs_gate else None
        waveform = (self.calibrator.calibrate(out.est_wav, inp.mixture, presence_gate=gate)
                    if self.calibrator.presence_gate_oa else self.calibrator.calibrate(out.est_wav, inp.mixture))
        if self.presence_mute_threshold > 0 and gate is not None:
            # Mute after polar/OA so observation addition cannot undo the mute.
            waveform = torch.where(gate[:, None] < self.presence_mute_threshold, waveform*1e-3, waveform)
        with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
            spectrum = self.calibrator.stft.forward_stft(waveform)
            mix_spec = out.mix_spec
            if mix_spec.shape != spectrum.shape:
                mix_spec = self.calibrator.stft.forward_stft(inp.mixture.float())
        return replace(out, est_wav=waveform, est_spec=spectrum, mix_spec=mix_spec)


def run_evaluation(config: str | Path | dict[str, Any], *, overrides: Sequence[str] | None = None,
        checkpoint: str | Path | None = None, passthrough: bool = False, no_ema: bool = False,
        split: str = "val", max_samples: int = 200, batch_size: int = 4, device: str = "auto",
        xasr_dir: str | Path | None = None, xasr_mode: str = "streaming",
        xasr_provider: str = "cpu", xasr_threads: int = 4, perceptual: bool = False,
        output_json: str | Path | None = None, asr_backend: ASRBackend | None = None,
        oa_weight: float = 0., polar_alpha: float = 1., polar_gamma: float = 1.,
        presence_mute_threshold: float = 0., presence_gate_oa: bool = False) -> dict[str, Any]:
    """Evaluate with strict state loading and provenance in report['evaluation'].

    Model architecture comes from the supplied config/overrides; incompatible
    checkpoint weights fail strictly. EMA follows ModelEMA's {'shadow': ...}
    schema. Missing EMA falls back to raw weights; malformed EMA is an error.
    asr_backend is a dependency-free test/integration injection alternative.
    Validation's default mixing seed matches Trainer; test uses a separate seed.
    Paths in YAML retain existing project-CWD semantics. Dict configs are copied
    and must already have overrides applied (use load_config for YAML overrides).
    """
    if passthrough == (checkpoint is not None):
        raise ValueError("choose exactly one of checkpoint or passthrough")
    if split not in ("val", "test"):
        raise ValueError("split must be val or test")
    if asr_backend is not None and xasr_dir is not None:
        raise ValueError("choose asr_backend or xasr_dir, not both")
    if not math.isfinite(presence_mute_threshold):
        raise ValueError("presence_mute_threshold must be finite")
    if isinstance(config, dict):
        if overrides:
            raise ValueError("dict configs must have overrides applied before run_evaluation")
        cfg = deepcopy(config)
    else:
        cfg = load_config(config, overrides)
    if cfg.get("sample_rate", 16000) != 16000:
        raise ValueError("evaluation requires sample_rate=16000")
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    effective_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    if effective_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this PyTorch environment")
    base_data = dict(cfg.get("data", {}))
    split_overrides = cfg.get("validation_data" if split == "val" else "test_data", {})
    data = {**base_data, "base_seed": int(base_data.get("base_seed", seed)) + (1000003 if split == "val" else 2000003),
            **split_overrides, "split": split}
    dataset = NearfieldTSEDataset(**data)
    weights_source = "passthrough"
    model = passthrough_baseline
    if checkpoint is not None:
        model_cfg = cfg["model"]
        model = MODEL_REGISTRY.build(model_cfg["name"], **model_cfg["params"])
        # Keep optimizer tensors from training checkpoints off GPU during loading.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        ema = state.get("ema_state_dict")
        if not no_ema and ema is not None:
            if not isinstance(ema, dict) or not isinstance(ema.get("shadow"), dict):
                raise ValueError("ema_state_dict must contain a shadow state dictionary")
            weights, weights_source = ema["shadow"], "ema"
        else:
            weights, weights_source = state["model_state_dict"], "raw"
        model.load_state_dict(weights, strict=True)
        model.float().eval()
    frontend = getattr(model, "stft", None)
    frontend_params = {key: getattr(frontend, key) for key in ("n_fft", "win_length", "hop_length")} if frontend is not None else {}
    calibrator = PolarOACalibrator(oa_weight, polar_alpha, polar_gamma, presence_gate_oa=presence_gate_oa, **frontend_params)
    if not calibrator.is_identity or presence_mute_threshold > 0:
        model = _CalibratedModel(model, calibrator, presence_mute_threshold)
    if xasr_dir is not None:
        asr_backend = XASRTranscriber(xasr_dir, mode=xasr_mode, provider=xasr_provider,
                                      num_threads=xasr_threads)
    reference_notes = []
    if asr_backend is not None:
        cropped = sum(r.duration_s > dataset.length / 16000 for r in dataset.speech_records)
        if cropped:
            note = (f"{cropped} speech records exceed segment_sec: the existing dataset retains full utterance "
                    "transcripts after cropping. MER/CER/WER require full-utterance coverage or crop-aligned references.")
            LOGGER.warning(note)
            reference_notes.append(note)
    evaluator = TSEBenchmarkEvaluator(asr_backend=asr_backend, compute_perceptual=perceptual)
    report = evaluator.evaluate_model(model, dataset, max_samples=max_samples,
                                      batch_size=batch_size, device=effective_device)
    report["evaluation"] = {"config": str(Path(config).resolve()) if not isinstance(config, dict) else None,
        "checkpoint": str(Path(checkpoint).resolve()) if checkpoint is not None else None,
        "weights_source": weights_source, "model": cfg.get("model", {}).get("name") if checkpoint is not None else "passthrough",
        "split": split, "device": effective_device, "max_samples": max_samples, "batch_size": batch_size,
        "base_seed": data["base_seed"], "segment_sec": dataset.length / 16000,
        "speech_manifest": str(dataset.speech_manifest.resolve()) if dataset.speech_manifest is not None else None,
        "noise_manifest": str(dataset.noise_manifest.resolve()) if dataset.noise_manifest is not None else None,
        "asr": {"model_dir": str(Path(xasr_dir).resolve()), "mode": xasr_mode, "provider": xasr_provider,
                "num_threads": xasr_threads} if xasr_dir is not None else {"injected": True} if asr_backend is not None else None,
        "reference_notes": reference_notes,
        "calibration": {"oa_weight": oa_weight, "polar_alpha": polar_alpha, "polar_gamma": polar_gamma}}
    # Keep legacy default report dictionaries intact. Opting into either new
    # setting records both values, including explicitly disabled thresholds.
    if presence_mute_threshold != 0 or presence_gate_oa:
        report["evaluation"]["calibration"].update(presence_mute_threshold=presence_mute_threshold,
                                                  presence_gate_oa=bool(presence_gate_oa))
    if output_json is not None:
        save_report(report, output_json)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", action="extend", nargs="+", default=[], metavar="KEY=VAL")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--passthrough", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--xasr-dir", type=Path)
    parser.add_argument("--xasr-mode", choices=("streaming", "offline_full"), default="streaming")
    parser.add_argument("--xasr-provider", default="cpu")
    parser.add_argument("--xasr-threads", type=int, default=4)
    parser.add_argument("--perceptual", action="store_true")
    parser.add_argument("--oa-weight", type=float, default=0.)
    parser.add_argument("--polar-alpha", type=float, default=1.)
    parser.add_argument("--polar-gamma", type=float, default=1.)
    parser.add_argument("--presence-mute-threshold", type=float, default=0.)
    parser.add_argument("--presence-gate-oa", action="store_true")
    parser.add_argument("--output-json", type=Path)
    args = vars(parser.parse_args(argv))
    args["overrides"] = args.pop("override")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report = run_evaluation(**args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    # Emit bilingual summaries correctly even on Windows' legacy console codec.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(TSEBenchmarkEvaluator.format_markdown_summary(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
