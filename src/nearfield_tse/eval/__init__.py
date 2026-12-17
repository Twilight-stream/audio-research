"""Golden signal, bilingual ASR and scenario-wise benchmark evaluation."""

from .asr_metrics import EditStats, aggregate_asr_metrics, compute_edit_stats, normalize_and_tokenize
from .calibration import PolarOACalibrator, presence_gate_from_aux
from .evaluator import (TSEBenchmarkEvaluator, format_markdown_summary, passthrough_baseline, save_report)
from .metrics import (noise_attenuation_db, orthogonal_error_decomposition, scaled_sdr,
                      si_sdr, try_pesq, try_stoi)
from .x_asr import ASRBackend, XASRTranscriber, resolve_xasr_artifacts

__all__ = ["EditStats", "aggregate_asr_metrics", "compute_edit_stats", "normalize_and_tokenize",
    "TSEBenchmarkEvaluator", "format_markdown_summary", "passthrough_baseline", "save_report",
    "noise_attenuation_db", "orthogonal_error_decomposition", "scaled_sdr", "si_sdr", "try_pesq",
    "try_stoi", "ASRBackend", "XASRTranscriber", "resolve_xasr_artifacts", "PolarOACalibrator", "presence_gate_from_aux"]
