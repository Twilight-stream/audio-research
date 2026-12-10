"""Deterministic golden metrics, mock streaming and end-to-end CPU evaluation."""

import builtins
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from nearfield_tse.contracts import AudioMeta, ModelInput, ModelOutput
from nearfield_tse.data import NearfieldTSEDataset
from nearfield_tse.data.mixer import SCENARIO_PROBABILITIES
from nearfield_tse.eval import (EditStats, TSEBenchmarkEvaluator, XASRTranscriber,
    aggregate_asr_metrics, compute_edit_stats, format_markdown_summary,
    noise_attenuation_db, normalize_and_tokenize, orthogonal_error_decomposition,
    passthrough_baseline, resolve_xasr_artifacts, save_report, scaled_sdr, si_sdr,
    try_pesq, try_stoi)

ROOT = Path(__file__).resolve().parents[1]


def test_si_sdr_scaling_and_scale_sensitive_sdr() -> None:
    rng = np.random.default_rng(5)
    ref = rng.normal(size=1000)
    est = ref + 0.05 * rng.normal(size=1000)
    assert si_sdr(est, ref) == pytest.approx(si_sdr(est * 3.7, ref), abs=1e-12)
    assert si_sdr(est + 2, ref + 7) == pytest.approx(si_sdr(est, ref), abs=1e-12)
    assert scaled_sdr(est * 3.7, ref) < scaled_sdr(est, ref)
    assert si_sdr(torch.tensor(est), torch.tensor(ref)) == pytest.approx(si_sdr(est, ref))


def test_silent_reference_and_empty_attenuation() -> None:
    mix = np.random.default_rng(0).normal(size=256)
    for ref in [np.zeros(256), np.ones(256)]:
        with pytest.raises(ValueError, match="reference"):
            si_sdr(mix, ref)
    assert noise_attenuation_db(np.zeros(256), mix) == 120
    assert noise_attenuation_db(mix * .1, mix) == pytest.approx(20, abs=1e-9)
    assert noise_attenuation_db(np.zeros(256), np.zeros(256), max_db=90) == 90
    assert np.isfinite(si_sdr(np.zeros(256), mix))


@pytest.mark.parametrize("function", [si_sdr, scaled_sdr, noise_attenuation_db])
@pytest.mark.parametrize("bad", [np.zeros((1, 16)), np.zeros(0), np.array([np.nan]), np.ones(3, dtype=complex)])
def test_metric_bad_audio(function, bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        function(bad, np.ones(16))


def orthogonal_sources() -> tuple[np.ndarray, ...]:
    q, _ = np.linalg.qr(np.random.default_rng(19).normal(size=(512, 4)))
    return tuple((q * np.sqrt(512)).T)


def test_projection_reconstruction_orthogonality_and_oa() -> None:
    target, interferer, noise, artifact = orthogonal_sources()
    estimate = .8 * target + .3 * interferer + .2 * noise + .5 * artifact
    result = orthogonal_error_decomposition(estimate, target, interferer, noise)
    reconstructed = sum(result[k] for k in ("s_target", "e_interf", "e_noise", "e_artif"))
    assert np.max(np.abs(reconstructed - estimate)) < 1e-10
    for basis in (target, interferer, noise):
        assert abs(result["e_artif"] @ basis) < 1e-9
    vectors = [result[k] for k in ("s_target", "e_interf", "e_noise", "e_artif")]
    for i, vector in enumerate(vectors):
        for other in vectors[i+1:]:
            assert abs(vector @ other) < 1e-9
    mix = target + interferer + noise
    # Positive projection correlation satisfies Proposition 1's mild condition.
    scores = [orthogonal_error_decomposition((1-w)*estimate + w*mix, target, interferer, noise)["sar_db"]
              for w in (0., .2, .5, .8, 1.)]
    assert all(b > a for a, b in zip(scores, scores[1:]))
    assert scores[-1] == 120


@pytest.mark.parametrize("case", ["zero_interferer", "collinear", "all_zero", "no_optional"])
def test_projection_degenerate_bases(case: str) -> None:
    target, interferer, noise, artifact = orthogonal_sources()
    if case == "zero_interferer":
        interferer = np.zeros_like(target)
    elif case == "collinear":
        interferer, noise = target * 2, target * -3
    elif case == "all_zero":
        target, interferer, noise = [np.zeros_like(target) for _ in range(3)]
    elif case == "no_optional":
        interferer = noise = None
    est = target + artifact
    result = orthogonal_error_decomposition(est, target, interferer, noise)
    np.testing.assert_allclose(sum(result[k] for k in ("s_target", "e_interf", "e_noise", "e_artif")), est, atol=1e-10)
    assert all(np.isfinite(v).all() for v in result.values())


def test_projection_pure_combination_has_no_artifact() -> None:
    target, interferer, noise, _ = orthogonal_sources()
    result = orthogonal_error_decomposition(target + .4*interferer - .2*noise, target, interferer, noise)
    assert np.max(np.abs(result["e_artif"])) < 1e-10
    assert result["sar_db"] == 120


def test_perceptual_dependencies_missing_and_runtime_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__
    def absent(name, *args, **kwargs):
        if name in ("pesq", "pystoi"):
            raise ImportError("deliberately absent")
        return original_import(name, *args, **kwargs)
    signal = np.ones(16000)
    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", absent)
        assert try_pesq(signal, signal) is None and try_stoi(signal, signal) is None
    pesq_module, stoi_module = ModuleType("pesq"), ModuleType("pystoi")
    pesq_module.pesq = lambda sr, ref, est, mode: 4.5
    stoi_module.stoi = lambda ref, est, sr, extended: .99
    monkeypatch.setitem(sys.modules, "pesq", pesq_module)
    monkeypatch.setitem(sys.modules, "pystoi", stoi_module)
    assert try_pesq(signal, signal) == 4.5 and try_stoi(signal, signal) == .99
    def failed(*args, **kwargs):
        raise RuntimeError("unscorable clip")
    pesq_module.pesq = failed
    stoi_module.stoi = failed
    assert try_pesq(signal, signal) is None and try_stoi(signal, signal) is None


def test_bilingual_normalization_and_edit_counts() -> None:
    assert normalize_and_tokenize("你好, World! X-ASR 160ms。") == ["你", "好", "world", "x", "asr", "160ms"]
    assert normalize_and_tokenize("Hello, 世界! 测试 X-ASR 2026。") == ["hello", "世", "界", "测", "试", "x", "asr", "2026"]
    assert normalize_and_tokenize("ＨＥＬＬＯ！１２３　世界") == ["hello", "123", "世", "界"]
    assert compute_edit_stats("你好 world", "你们 world extra") == EditStats(1, 0, 1, 3, 4)
    assert compute_edit_stats("one two three", "one") == EditStats(0, 2, 0, 3, 1)
    assert compute_edit_stats("", "new words").errors == 2
    assert compute_edit_stats("", "new words").error_rate == 0


def test_corpus_mer_cer_wer_and_inactive_leakage() -> None:
    records = [
        {"ref": "你好", "hyp": "你", "is_target_active": True, "duration_s": 4},
        {"ref": "hello world", "hyp": "hello earth", "is_target_active": True, "duration_s": 4},
        {"ref": "好 morning", "hyp": "好 morning extra", "is_target_active": True, "duration_s": 4},
        {"ref": None, "hyp": "do not score", "is_target_active": True, "duration_s": 4},
        {"ref": "", "hyp": "also unscored", "is_target_active": True, "duration_s": 4},
        {"ref": None, "hyp": "hello 世界", "is_target_active": False, "duration_s": 10},
        {"ref": None, "hyp": "...", "is_target_active": False, "duration_s": 20},
    ]
    result = aggregate_asr_metrics(records)
    assert result == {"mer": .5, "zh_cer": .5, "en_wer": .5,
                      "leaked_tokens_per_min": 6., "leaked_utterance_rate": .5}
    assert all(value is None for value in aggregate_asr_metrics([]).values())
    with pytest.raises(ValueError, match="duration"):
        aggregate_asr_metrics([{**records[-1], "duration_s": 0}])


def artifacts(tmp_path: Path, chunk: str = "160ms") -> Path:
    root = tmp_path / f"chunk-{chunk}-model"
    root.mkdir()
    for name in ["tokens.txt", *(f"{role}-{chunk}.onnx" for role in ("encoder", "decoder", "joiner"))]:
        (root / name).write_bytes(b"mock")
    return root


def test_artifacts_valid_and_no_cross_directory_search(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    resolved = resolve_xasr_artifacts(root)
    assert set(resolved) == {"tokens", "encoder", "decoder", "joiner"}
    assert all(path.parent == root for path in resolved.values())
    with pytest.raises(FileNotFoundError, match="one complete chunk"):
        resolve_xasr_artifacts(tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_xasr_artifacts(tmp_path / "absent")


@pytest.mark.parametrize("role", ["tokens", "encoder", "decoder", "joiner"])
def test_artifacts_missing_role(tmp_path: Path, role: str) -> None:
    root = artifacts(tmp_path)
    next(root.glob("tokens.txt" if role == "tokens" else f"{role}*.onnx")).unlink()
    with pytest.raises(FileNotFoundError, match=role):
        resolve_xasr_artifacts(root)


def test_artifacts_duplicate_and_mismatched_chunks(tmp_path: Path) -> None:
    root = artifacts(tmp_path)
    (root / "encoder-int8-160ms.onnx").write_bytes(b"mock")
    with pytest.raises(ValueError, match="ambiguous encoder"):
        resolve_xasr_artifacts(root)
    (root / "encoder-int8-160ms.onnx").unlink()
    (root / "decoder-160ms.onnx").rename(root / "decoder-480ms.onnx")
    with pytest.raises(ValueError, match="mismatched"):
        resolve_xasr_artifacts(root)


class MockStream:
    def __init__(self) -> None:
        self.accepted, self.events = [], []
        self.pending, self.decoded, self.finished = 0, 0, False

    def accept_waveform(self, sr: int, wav: np.ndarray) -> None:
        assert sr == 16000 and wav.dtype == np.float32
        self.accepted.append(wav.copy())
        self.events.append("accept")
        self.pending += 2

    def input_finished(self) -> None:
        self.events.append("finished")
        self.finished = True
        self.pending += 1


class MockRecognizer:
    def __init__(self, **kwargs) -> None:
        self.config, self.streams = kwargs, []

    def create_stream(self) -> MockStream:
        stream = MockStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream: MockStream) -> bool:
        return stream.pending > 0

    def decode_stream(self, stream: MockStream) -> None:
        stream.events.append("decode")
        stream.pending -= 1
        stream.decoded += 1

    def get_result(self, stream: MockStream) -> str:
        assert stream.finished and stream.pending == 0
        return "  你好 World  "


@pytest.mark.parametrize("mode", ["offline_full", "streaming"])
def test_xasr_exact_feeding_finalization_and_fresh_streams(tmp_path: Path, mode: str) -> None:
    transcriber = XASRTranscriber(artifacts(tmp_path), mode=mode, _recognizer_factory=MockRecognizer)
    wav = np.arange(6001, dtype=np.float32) / 10000
    assert transcriber.chunk_samples == 2560 and transcriber.tail_pad_samples == 16000
    assert transcriber.transcribe(wav) == "你好 World"
    recognizer = transcriber._recognizer
    stream = recognizer.streams[0]
    combined = np.concatenate(stream.accepted)
    np.testing.assert_array_equal(combined[:len(wav)], wav)
    assert not combined[len(wav):].any() and len(combined) == len(wav) + 16000
    assert stream.finished and stream.decoded == 2 * len(stream.accepted) + 1
    if mode == "offline_full":
        assert len(stream.accepted) == 1
    else:
        assert max(map(len, stream.accepted)) <= 2560
        assert stream.events[:3] == ["accept", "decode", "decode"]
    config = recognizer.config
    assert config["feature_dim"] == 80 and config["sample_rate"] == 16000 and config["provider"] == "cpu"
    transcriber.transcribe(np.zeros(1, dtype=np.float32))
    assert len(recognizer.streams) == 2 and recognizer.streams[0] is not recognizer.streams[1]


def test_xasr_custom_artifacts_chunk_defaults_and_validation(tmp_path: Path) -> None:
    root = artifacts(tmp_path, "1920ms")
    transcriber = XASRTranscriber(root, _recognizer_factory=MockRecognizer)
    assert transcriber.chunk_ms == 1920 and transcriber.tail_pad_samples == round(2.42 * 16000)
    with pytest.raises(ValueError, match="disagrees"):
        XASRTranscriber(root, chunk_ms=160, _recognizer_factory=MockRecognizer)
    custom = tmp_path / "custom"
    custom.mkdir()
    for path in root.iterdir():
        (custom / path.name.replace("-1920ms", "")).write_bytes(b"mock")
    assert XASRTranscriber(custom, _recognizer_factory=MockRecognizer).chunk_ms == 160
    for kwargs in [{"mode": "bad"}, {"chunk_ms": 0}, {"tail_pad_sec": -1}, {"num_threads": 0}]:
        with pytest.raises(ValueError):
            XASRTranscriber(custom, _recognizer_factory=MockRecognizer, **kwargs)
    for wav, sr in [(np.ones(2, dtype=np.float64), 16000), (np.zeros((1, 4), np.float32), 16000),
                    (np.array([np.nan], dtype=np.float32), 16000), (np.zeros(4, np.float32), 8000)]:
        with pytest.raises(ValueError):
            transcriber.transcribe(wav, sr)


def test_xasr_absent_optional_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__
    def absent(name, *args, **kwargs):
        if name == "sherpa_onnx":
            raise ImportError("test missing runtime")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", absent)
    with pytest.raises(ImportError, match="optional sherpa-onnx"):
        XASRTranscriber(artifacts(tmp_path))


def test_download_dry_run_without_download_or_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "weights"
    result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/download_xasr.py"),
        "--dry-run", "--variant", "480ms", "--output-dir", str(output_dir)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["allow_patterns"] == ["deployment/models/chunk-480ms-model/*"]
    assert plan["repo_id"] == "Gilgamesh-J/X-ASR-zh-en" and not output_dir.exists()


def test_download_selective_call_and_missing_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    main = runpy.run_path(str(ROOT / "scripts/download_xasr.py"))["main"]
    calls = []
    module = ModuleType("modelscope.hub.snapshot_download")
    module.snapshot_download = lambda *args, **kwargs: calls.append((args, kwargs))
    monkeypatch.setitem(sys.modules, "modelscope.hub.snapshot_download", module)
    assert main(["--variant", "960ms", "--output-dir", str(tmp_path)]) == 0
    assert calls == [(("Gilgamesh-J/X-ASR-zh-en",), {
        "allow_patterns": ["deployment/models/chunk-960ms-model/*"], "local_dir": str(tmp_path)})]
    original_import = builtins.__import__
    def absent(name, *args, **kwargs):
        if name.startswith("modelscope"):
            raise ImportError("test missing downloader")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", absent)
    assert main([]) == 2
    assert "python -m pip install modelscope" in capsys.readouterr().err


def test_real_xasr_integration_when_available() -> None:
    if importlib.util.find_spec("sherpa_onnx") is None:
        pytest.skip("sherpa_onnx is not installed")
    model_dir = Path(os.environ.get("XASR_MODEL_DIR", str(ROOT / "checkpoints/x_asr/deployment/models/chunk-160ms-model")))
    if not model_dir.is_dir():
        pytest.skip("X-ASR weights absent; set XASR_MODEL_DIR to a complete chunk directory")
    transcriber = XASRTranscriber(model_dir)
    assert isinstance(transcriber.transcribe(np.zeros(16000, dtype=np.float32)), str)


class MockASRBackend:
    def transcribe(self, wav: np.ndarray, sr: int = 16000) -> str:
        assert sr == 16000 and wav.dtype == np.float32
        return "你好 world" if np.any(wav) else ""


def test_end_to_end_dataset_passthrough_and_oracle(tmp_path: Path) -> None:
    dataset = NearfieldTSEDataset(split="val", num_examples=12, rir_backend="numpy_ism")
    evaluator = TSEBenchmarkEvaluator(MockASRBackend())
    baseline = evaluator.evaluate_model(passthrough_baseline, dataset)
    references = [dataset[i]["target"] for i in range(len(dataset))]
    cursor = 0
    def oracle(inp: ModelInput) -> ModelOutput:
        nonlocal cursor
        assert not torch.is_grad_enabled()
        target = torch.from_numpy(np.stack(references[cursor:cursor + len(inp.mixture)]))
        cursor += len(inp.mixture)
        output = passthrough_baseline(inp)
        return replace(output, est_wav=target)
    oracle_report = evaluator.evaluate_model(oracle, dataset, batch_size=3)
    for report in (baseline, oracle_report):
        assert report["num_samples"] == 12
        assert set(report["per_scenario"]) == set(SCENARIO_PROBABILITIES)
        assert report["overall"]["num_active"] + report["overall"]["num_inactive"] == 12
        json.dumps(report, allow_nan=False)
        assert "| Scenario |" in format_markdown_summary(report)
        assert "| ASR metric |" in evaluator.format_markdown_summary(report)
    assert baseline["overall"]["si_sdri_db"] == 0 and baseline["overall"]["sdri_db"] == 0
    assert oracle_report["overall"]["si_sdri_db"] > baseline["overall"]["si_sdri_db"]
    has_inactive = oracle_report["overall"]["num_inactive"] > 0
    assert oracle_report["overall"]["empty_attenuation_db"] == (120 if has_inactive else None)
    assert oracle_report["asr"]["leaked_tokens_per_min"] == (0 if has_inactive else None)
    assert baseline["asr"]["mer"] is None  # synthetic signals have no gold text
    path = tmp_path / "reports/golden.json"
    evaluator.save_report(oracle_report, path)
    assert json.loads(path.read_text(encoding="utf-8")) == oracle_report


class TinyDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict:
        rng = np.random.default_rng(index)
        target, noise = rng.normal(size=(2, 1000)).astype(np.float32) * .1
        active = index != 3
        if not active:
            target *= 0
        if index == 2:
            target *= 0  # explicitly exercise silent active-reference exclusion
        return {"mixture": target + noise, "target": target, "target_full_reverb": target,
            "interferer": np.zeros_like(target), "noise": noise, "is_target_active": active,
            "query_radius": np.float32(1), "room_params": np.zeros(3, np.float32),
            "target_spk_idx": 0 if active else -1,
            "meta": AudioMeta(str(index), scenario=list(SCENARIO_PROBABILITIES)[index],
                transcript="你好 world", is_target_active=active)}


def test_evaluator_gold_text_limits_empty_and_module_mode(tmp_path: Path) -> None:
    class BaselineModule(torch.nn.Module):
        def forward(self, inp: ModelInput) -> ModelOutput:
            assert not self.training and not torch.is_grad_enabled()
            return passthrough_baseline(inp)
    module = BaselineModule().train()
    evaluator = TSEBenchmarkEvaluator(MockASRBackend(), compute_perceptual=True)
    report = evaluator.evaluate_model(module, TinyDataset(), max_samples=4)
    assert module.training and report["asr"]["mer"] == 0
    assert report["overall"]["num_signal_scored"] == 2
    assert report["overall"]["num_active"] == 3
    assert report["asr"]["leaked_tokens_per_min"] == 3 * 60 / (1000/16000)
    assert report["asr"]["zh_cer"] is None and report["asr"]["en_wer"] is None
    def silence(inp: ModelInput) -> ModelOutput:
        return replace(passthrough_baseline(inp), est_wav=torch.zeros_like(inp.mixture))
    silenced = evaluator.evaluate_model(silence, TinyDataset())
    assert silenced["overall"]["empty_attenuation_db_mean"] == 120
    assert silenced["overall"]["empty_attenuation_db_median"] == 120
    assert silenced["asr"]["leaked_tokens_per_min"] == 0
    assert evaluator.evaluate_model(module, TinyDataset(), max_samples=1)["num_samples"] == 1
    empty = evaluator.evaluate_model(module, TinyDataset(), max_samples=0)
    assert empty["num_samples"] == 0 and empty["overall"]["si_sdr_db"] is None
    path = tmp_path / "protected.json"
    path.write_text("unchanged", encoding="utf-8")
    with pytest.raises(ValueError):
        save_report({"bad": float("nan")}, path)
    assert path.read_text() == "unchanged"
    for kwargs in [{"batch_size": 0}, {"max_samples": -1}]:
        with pytest.raises(ValueError):
            evaluator.evaluate_model(module, TinyDataset(), **kwargs)


def test_evaluator_restores_mode_after_invalid_model_output() -> None:
    class BadModule(torch.nn.Module):
        def forward(self, inp: ModelInput) -> ModelOutput:
            out = passthrough_baseline(inp)
            return replace(out, est_wav=torch.full_like(out.est_wav, float("nan")))
    module = BadModule().train()
    with pytest.raises(ValueError, match="NaN"):
        TSEBenchmarkEvaluator().evaluate_model(module, TinyDataset())
    assert module.training
