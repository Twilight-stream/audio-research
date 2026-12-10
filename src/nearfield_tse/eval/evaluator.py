"""Golden evaluation against noisy mixture, physical components and ASR text."""

from collections.abc import Callable
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from nearfield_tse.contracts import ModelInput, ModelOutput, validate_model_io
from nearfield_tse.data import collate_tse_batch
from nearfield_tse.data.mixer import SCENARIO_PROBABILITIES
from nearfield_tse.stft import STFTFrontend
from .asr_metrics import aggregate_asr_metrics
from .metrics import (noise_attenuation_db, orthogonal_error_decomposition,
                      scaled_sdr, si_sdr, try_pesq, try_stoi)
from .x_asr import ASRBackend

ACTIVE_METRICS = ("si_sdr_db", "si_sdri_db", "sdr_db", "sdri_db", "sar_db", "sir_db")


def passthrough_baseline(inp: ModelInput) -> ModelOutput:
    """Return unprocessed mixture and its actual offline STFT."""
    frontend = STFTFrontend().to(inp.mixture.device)
    spec = frontend.forward_stft(inp.mixture)
    return ModelOutput(est_wav=inp.mixture, est_spec=spec, mix_spec=spec)


def _summary(records: list[dict[str, Any]], perceptual: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"num_samples": len(records),
        "num_active": sum(r["is_target_active"] for r in records),
        "num_signal_scored": sum(r["signal_scored"] for r in records)}
    result["num_inactive"] = result["num_samples"] - result["num_active"]
    for key in (*ACTIVE_METRICS, *(("pesq", "stoi") if perceptual else ())):
        values = [r[key] for r in records if r.get(key) is not None]
        result[key] = float(np.mean(values)) if values else None
    values = [r["empty_attenuation_db"] for r in records if r.get("empty_attenuation_db") is not None]
    result["empty_attenuation_db"] = float(np.mean(values)) if values else None
    result["empty_attenuation_db_mean"] = result["empty_attenuation_db"]
    result["empty_attenuation_db_median"] = float(np.median(values)) if values else None
    return result


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render overall and all scenario rows; unavailable metrics display as —."""
    columns = [("Samples", "num_samples"), ("SI-SDR", "si_sdr_db"), ("SI-SDRi", "si_sdri_db"),
               ("SDR", "sdr_db"), ("SDRi", "sdri_db"), ("SAR", "sar_db"), ("SIR", "sir_db"),
               ("Empty mean", "empty_attenuation_db_mean"), ("Empty median", "empty_attenuation_db_median")]
    lines = ["| Scenario | " + " | ".join(label for label, _ in columns) + " |",
             "| --- | " + " | ".join("---:" for _ in columns) + " |"]
    for name, values in [("overall", report["overall"]), *report["per_scenario"].items()]:
        cells = ["—" if values[key] is None else f"{values[key]:.3f}" for _, key in columns]
        lines.append("| " + name.replace("|", "\\|").replace("\n", " ") + " | " + " | ".join(cells) + " |")
    if report.get("asr") is not None:
        lines.extend(["", "| ASR metric | Value |", "| --- | ---: |"])
        for key, value in report["asr"].items():
            lines.append(f"| {key} | {'—' if value is None else f'{value:.6f}'} |")
    return "\n".join(lines) + "\n"


def save_report(report: dict[str, Any], path: str | Path) -> None:
    """Serialize before writing so NaNs are rejected without damaging an old file."""
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload, encoding="utf-8")


class TSEBenchmarkEvaluator:
    """Evaluate fixed-length batches without gradients or shuffled sampling.

    SI/scale-sensitive SDR use dataset target-mode supervision. OPD uses
    target_full_reverb + interferer + noise, the conserved physical mixture
    basis, so original target reverberation is not mislabeled as a new artifact.
    Active references with centered energy <1e-12 are explicitly unscored for
    signal metrics, retained for ASR and counted in num_active/num_signal_scored.
    torch modules move to device and enter eval mode; training mode is restored.
    A module's device is left at the requested inference device.
    """

    def __init__(self, asr_backend: ASRBackend | None = None, compute_perceptual: bool = False) -> None:
        self.asr_backend, self.compute_perceptual = asr_backend, compute_perceptual

    def evaluate_model(self, model_fn: Callable[[ModelInput], ModelOutput], dataset: Dataset,
                       max_samples: int | None = None, batch_size: int = 4,
                       device: str = "cpu") -> dict[str, Any]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if max_samples is not None and (isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 0):
            raise ValueError("max_samples must be None or a nonnegative integer")
        count = len(dataset) if max_samples is None else min(max_samples, len(dataset))
        loader = DataLoader(Subset(dataset, range(count)), batch_size=batch_size,
                            shuffle=False, collate_fn=collate_tse_batch)
        module = model_fn if isinstance(model_fn, torch.nn.Module) else None
        was_training = module.training if module is not None else None
        if module is not None:
            module.to(device).eval()
        records: list[dict[str, Any]] = []
        try:
            with torch.no_grad():
                for batch in loader:
                    mixture = batch["mixture"].to(device)
                    inp = ModelInput(mixture=mixture,
                        lengths=torch.full((mixture.shape[0],), mixture.shape[1], dtype=torch.long, device=device),
                        query_radius=batch["query_radius"].to(device))
                    out = model_fn(inp)
                    validate_model_io(inp, out)
                    estimates = out.est_wav.detach().cpu().numpy()
                    for i, meta in enumerate(batch["metas"]):
                        if meta.sample_rate != 16000:
                            raise ValueError("benchmark requires 16000 Hz metadata")
                        estimate = estimates[i]
                        mix, target = batch["mixture"][i].numpy(), batch["target"][i].numpy()
                        active = bool(batch["is_target_active"][i])
                        if active != meta.is_target_active:
                            raise ValueError("batch and metadata target activity disagree")
                        centered = target.astype(np.float64) - np.mean(target, dtype=np.float64)
                        scored = active and float(centered @ centered) >= 1e-12
                        metadata = asdict(meta)
                        metadata["interferer_distances_m"] = list(meta.interferer_distances_m)
                        record: dict[str, Any] = {"utt_id": meta.utt_id, "scenario": meta.scenario,
                            "is_target_active": active, "duration_s": len(mix) / 16000,
                            "signal_scored": scored, "ref": meta.transcript, "hyp": None,
                            "meta": metadata}
                        if scored:
                            record["si_sdr_db"] = si_sdr(estimate, target)
                            record["si_sdri_db"] = record["si_sdr_db"] - si_sdr(mix, target)
                            record["sdr_db"] = scaled_sdr(estimate, target)
                            record["sdri_db"] = record["sdr_db"] - scaled_sdr(mix, target)
                            opd = orthogonal_error_decomposition(estimate, batch["target_full_reverb"][i].numpy(),
                                batch["interferer"][i].numpy(), batch["noise"][i].numpy())
                            record.update({key: opd[key] for key in ("sar_db", "sir_db")})
                            if self.compute_perceptual:
                                record["pesq"], record["stoi"] = try_pesq(estimate, target), try_stoi(estimate, target)
                        elif not active:
                            record["empty_attenuation_db"] = noise_attenuation_db(estimate, mix)
                        if self.asr_backend is not None:
                            record["hyp"] = self.asr_backend.transcribe(estimate, sr=16000)
                        records.append(record)
        finally:
            if module is not None:
                module.train(bool(was_training))
        scenarios = dict.fromkeys(SCENARIO_PROBABILITIES)
        scenarios.update(dict.fromkeys(r["scenario"] for r in records))
        per_scenario = {}
        for scenario in scenarios:
            subset = [r for r in records if r["scenario"] == scenario]
            per_scenario[scenario] = _summary(subset, self.compute_perceptual)
            if self.asr_backend is not None:
                per_scenario[scenario]["asr"] = aggregate_asr_metrics(subset)
        return {"num_samples": len(records), "overall": _summary(records, self.compute_perceptual),
                "per_scenario": per_scenario, "asr": aggregate_asr_metrics(records) if self.asr_backend is not None else None,
                "projection_target": "target_full_reverb", "records": records}

    @staticmethod
    def format_markdown_summary(report: dict[str, Any]) -> str:
        return format_markdown_summary(report)

    @staticmethod
    def save_report(report: dict[str, Any], path: str | Path) -> None:
        save_report(report, path)
