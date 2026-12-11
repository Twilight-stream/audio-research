"""Two-tier causal proofs, exact streaming alignment, bounded state and PKD."""

from dataclasses import fields, is_dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from nearfield_tse.contracts import ModelInput, ModelOutput, validate_model_io
from nearfield_tse.eval import TSEBenchmarkEvaluator
from nearfield_tse.losses import StreamingPKDLoss
from nearfield_tse.models import (CausalBlindRoomEncoder, CausalConfidenceGatedSESE,
    CausalConv1d, CausalConv2d, CausalConvSwiGLU, CausalTemporalCore,
    CausalTFStreamBlock, FiLMModulator, StreamingNearfieldTSE, StreamingSTFTAdapter, state_tensor_bytes)
from nearfield_tse.registry import LOSS_REGISTRY, MODEL_REGISTRY
from nearfield_tse.train import Trainer, _LossAverages
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
MAX_DIFFS = {"spectral_causality": 0., "waveform_causality": 0., "stream_equivalence": 0., "adapter_equivalence": 0.}


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.manual_seed(71)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


@pytest.fixture(scope="module", autouse=True)
def numerical_report(tmp_path_factory):
    yield
    path = tmp_path_factory.getbasetemp() / "step7_numerical_checks.json"
    path.write_text(json.dumps(MAX_DIFFS, allow_nan=False), encoding="utf-8")
    print("V4_MAX_DIFFS="+json.dumps(MAX_DIFFS, sort_keys=True))


def update_max(key: str, difference: torch.Tensor) -> float:
    value = float(difference.abs().max()) if difference.numel() else 0.
    MAX_DIFFS[key] = max(MAX_DIFFS[key], value)
    return value


def tiny_model(**kwargs) -> StreamingNearfieldTSE:
    return StreamingNearfieldTSE(**{**dict(emb_dim=8, n_layers=2, n_heads=2, ffn_hidden_dim=16,
        cond_dim=8, spk_dim=8, sese_after_block=0), **kwargs})


def enable_conditioning(model: StreamingNearfieldTSE) -> None:
    # A zero-initialized FiLM would hide any leak inside conditioning branches.
    with torch.no_grad():
        for film in model.films:
            film.proj.weight.normal_(0, .03)
            film.proj.bias.normal_(0, .01)


def tensor_shapes(value):
    if isinstance(value, torch.Tensor):
        # Bounded slices must also own bounded storage, not a whole past stream.
        assert value.untyped_storage().nbytes() == value.numel()*value.element_size()
        return (tuple(value.shape), str(value.dtype))
    if is_dataclass(value):
        return {field.name: tensor_shapes(getattr(value, field.name)) for field in fields(value)
                if isinstance(getattr(value, field.name), (torch.Tensor, list, tuple)) or is_dataclass(getattr(value, field.name))}
    if isinstance(value, (list, tuple)):
        return [tensor_shapes(v) for v in value]
    return None


@pytest.mark.parametrize("length", [1, 16000, 16001, 32123])
@pytest.mark.parametrize("chunk_size", [73, 100, 400, 1600, 2560])
def test_adapter_exact_analysis_modified_synthesis_and_arbitrary_remainders(length: int, chunk_size: int) -> None:
    adapter = StreamingSTFTAdapter()
    x = torch.randn(1, length)*.1
    expected_spec = adapter.stft.forward_stft(x)
    # A nontrivial phase/magnitude change tests actual OLA, not just cancellation.
    def modify(spec):
        complex_spec = adapter.stft.spec_to_complex(spec)*(0.7+0.2j)
        return adapter.stft.complex_to_spec(complex_spec)
    expected_wave = adapter.stft.inverse_stft(modify(expected_spec), length)
    state = adapter.init_state(1)
    spectra, audio = [], []
    for offset in range(0, length, chunk_size):
        spec, state = adapter.analysis_chunk(x[:, offset:offset+chunk_size], state)
        spectra.append(spec)
        out, state = adapter.synthesis_chunk(modify(spec), state)
        audio.append(out)
        assert 0 <= state.remainder_count < adapter.stft.hop_length
    spec, state = adapter.flush_analysis(state)
    spectra.append(spec)
    out, state = adapter.synthesis_chunk(modify(spec), state)
    audio.append(out)
    actual_spec, actual_wave = torch.cat(spectra, dim=-1), torch.cat(audio, dim=-1)
    assert update_max("adapter_equivalence", actual_spec-expected_spec) < 1e-5
    assert update_max("adapter_equivalence", actual_wave-expected_wave) < 1e-5
    assert actual_wave.shape == x.shape and state.emitted == length


def test_adapter_startup_identity_flush_and_validation() -> None:
    adapter = StreamingSTFTAdapter()
    state = adapter.init_state(1)
    x = torch.randn(1, 1001)*.1
    pieces = []
    for offset in range(0, 400, 100):
        out, state = adapter.forward_chunk(x[:, offset:offset+100], state)
        assert out.shape[-1] == (100 if offset == 300 else 0)
        pieces.append(out)
    out, state = adapter.forward_chunk(x[:, 400:], state)
    pieces.append(out)
    out, state = adapter.flush(state)
    pieces.append(out)
    torch.testing.assert_close(torch.cat(pieces, dim=-1), x, atol=1e-6, rtol=0)
    assert state.finished
    with pytest.raises(ValueError):
        adapter.flush(state)
    with pytest.raises(ValueError):
        adapter.forward_chunk(x, state)
    with pytest.raises(ValueError):
        adapter.flush(adapter.init_state(1))
    with pytest.raises(ValueError):
        adapter.forward_chunk(x[:, :0], adapter.init_state(1))


@pytest.mark.parametrize("hop_length", [128, 160])
def test_adapter_rejects_fractional_left_padding_hops(hop_length: int) -> None:
    with pytest.raises(ValueError, match="left padding.*whole number of hops"):
        StreamingSTFTAdapter(win_length=400, hop_length=hop_length)


@pytest.mark.parametrize("kernel,dilation", [(1, 1), (3, 1), (4, 2), (8, 1)])
def test_causal_conv1d_exact_streaming_and_prefix(kernel: int, dilation: int) -> None:
    conv = CausalConv1d(8, 12, kernel, dilation)
    x = torch.randn(2, 8, 17, requires_grad=True)
    full = conv(x)
    state, parts = conv.init_state(2, "cpu"), []
    for start in range(0, 17, 3):
        out, state = conv.forward_chunk(x[:, :, start:start+3], state)
        parts.append(out)
    torch.testing.assert_close(torch.cat(parts, dim=-1), full, atol=5e-7, rtol=1e-6)
    changed = x.detach().clone()
    changed[..., 7:] += 2
    torch.testing.assert_close(full[..., :7], conv(changed)[..., :7], atol=0, rtol=0)
    full.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in conv.parameters())


@pytest.mark.parametrize("kernel,stride", [((3, 1), (1, 1)), ((3, 3), (2, 1)), ((5, 4), (1, 1))])
def test_causal_conv2d_exact_streaming(kernel: tuple, stride: tuple) -> None:
    conv = CausalConv2d(4, 8, kernel, stride)
    x = torch.randn(2, 4, 13, 17)
    state, parts = conv.init_state(2, 13, "cpu"), []
    for start in range(0, 17, 3):
        out, state = conv.forward_chunk(x[..., start:start+3], state)
        parts.append(out)
    torch.testing.assert_close(torch.cat(parts, dim=-1), conv(x), atol=5e-7, rtol=1e-6)


@pytest.mark.parametrize("kernel", [1, 3, 4, 8])
@pytest.mark.parametrize("length", [1, 2, 17])
def test_causal_swiglu_lengths_streaming_and_gradients(kernel: int, length: int) -> None:
    layer = CausalConvSwiGLU(8, 16, kernel)
    x = torch.randn(2, length, 8, requires_grad=True)
    full = layer(x)
    state, parts = layer.init_state(2, "cpu"), []
    for start in range(0, length, 3):
        out, state = layer.forward_chunk(x[:, start:start+3], state)
        parts.append(out)
    assert full.shape == x.shape
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=5e-7, rtol=1e-6)
    full.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


@pytest.mark.parametrize("mode", ["causal_gru", "causal_gla"])
@pytest.mark.parametrize("zero", [False, True])
def test_temporal_core_prefix_streaming_amp_and_gradients(mode: str, zero: bool) -> None:
    core = CausalTemporalCore(8, 2, mode)
    x = torch.zeros(2, 17, 8) if zero else torch.randn(2, 17, 8)
    x.requires_grad_()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        result = core(x)
    assert torch.isfinite(result).all()
    result.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
    with torch.no_grad():
        full = core(x)
        state, parts = core.init_state(2, "cpu"), []
        for start in range(0, 17, 3):
            out, state = core.forward_chunk(x[:, start:start+3], state)
            parts.append(out)
        torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-6, rtol=1e-6)
        changed = x.detach().clone()
        changed[:, 7:] += 5
        torch.testing.assert_close(full[:, :7], core(changed)[:, :7], atol=0, rtol=0)


def test_per_frame_film_identity_and_broadcast() -> None:
    film = FiLMModulator(12, 8)
    x, condition = torch.randn(2, 8, 13, 7), torch.randn(2, 7, 12)
    assert torch.equal(film(x, condition), x)
    with torch.no_grad():
        film.proj.weight.normal_(0, .1)
    expected = torch.stack([film(x[..., t:t+1], condition[:, t]) for t in range(7)], dim=-1).squeeze(-2)
    torch.testing.assert_close(film(x, condition), expected, atol=1e-6, rtol=1e-6)


def test_room_per_frame_norm_prefix_and_constant_statistics() -> None:
    encoder = CausalBlindRoomEncoder(8).eval()
    spec = torch.randn(2, 2, 33, 17)
    with torch.no_grad():
        embedding, prediction = encoder(spec)
        changed = spec.clone()
        changed[..., 7:] *= 50
        other_emb, other_pred = encoder(changed)
        torch.testing.assert_close(embedding[:, :7], other_emb[:, :7], atol=0, rtol=0)
        torch.testing.assert_close(prediction[:, :7], other_pred[:, :7], atol=0, rtol=0)
        state, emb, pred = encoder.init_state(2, 33, "cpu"), [], []
        initial_bytes = state_tensor_bytes(state)
        for start in range(0, 17, 3):
            e, p, state = encoder.forward_chunk(spec[..., start:start+3], state)
            emb.append(e)
            pred.append(p)
        torch.testing.assert_close(torch.cat(emb, dim=1), embedding, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(torch.cat(pred, dim=1), prediction, atol=2e-6, rtol=1e-5)
        assert state_tensor_bytes(state) == initial_bytes


def test_causal_sese_ema_reference_streaming_and_empty_gate() -> None:
    sese = CausalConfidenceGatedSESE(8, 8, 4)
    x = torch.randn(2, 8, 13, 17)
    full = sese(x)
    torch.testing.assert_close(full["presence_logits"], full["presence_logits_frames"].mean(dim=1), atol=0, rtol=0)
    h = torch.nn.functional.silu(sese.bottleneck(torch.cat((x.mean(2), x.amax(2)), dim=1)).transpose(1, 2))
    num, den, expected = torch.zeros(2, 8), torch.zeros(2, 1), []
    for t in range(17):
        conf = full["frame_logits"][:, t].sigmoid()[:, None]
        num, den = .98*num+conf*h[:, t], .98*den+conf
        emb = torch.nn.functional.normalize(sese.emb_proj(num/den.clamp_min(1e-6)), dim=-1, eps=1e-6)
        expected.append(emb*full["presence_logits_frames"][:, t].sigmoid()[:, None])
    torch.testing.assert_close(full["gated_spk"], torch.stack(expected, dim=1), atol=1e-6, rtol=1e-6)
    state, chunks = sese.init_state(2, "cpu"), []
    for start in range(0, 17, 3):
        aux, state = sese.forward_chunk(x[..., start:start+3], state)
        torch.testing.assert_close(aux["presence_logits"], aux["presence_logits_frames"].mean(dim=1), atol=0, rtol=0)
        chunks.append(aux["gated_spk"])
    torch.testing.assert_close(torch.cat(chunks, dim=1), full["gated_spk"], atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        sese.presence_head.weight.zero_()
        sese.presence_head.bias.fill_(-100)
    assert sese(x)["gated_spk"].abs().max() < 1e-30
    assert "spk_logits" not in sese.eval()(x)


@pytest.mark.parametrize("mode", ["causal_gru", "causal_gla"])
def test_two_tier_causality_at_all_requested_cut_points(mode: str) -> None:
    model = tiny_model(temporal_core=mode).eval()
    enable_conditioning(model)
    wav = torch.randn(1, 16000)*.1
    with torch.no_grad():
        baseline = model(ModelInput(wav))
        for split in (100, 399, 400, 1234, 8000):
            changed = wav.clone()
            changed[:, split:] += torch.randn_like(changed[:, split:])*.3
            result = model(ModelInput(changed))
            frames = torch.arange(baseline.est_spec.shape[-1])
            valid = (frames+1)*model.stft.hop_length <= split
            assert update_max("spectral_causality", result.est_spec[..., valid]-baseline.est_spec[..., valid]) < 1e-6
            end = max(0, split-model.ola_lookahead_samples)
            assert update_max("waveform_causality", result.est_wav[:, :end]-baseline.est_wav[:, :end]) < 1e-6
    assert model.ola_lookahead_samples == 399 and model.algorithmic_latency_ms == 25.


@pytest.mark.parametrize("mode", ["causal_gru", "causal_gla"])
@pytest.mark.parametrize("chunk_size", [100, 400, 1600, 2560])
@pytest.mark.parametrize("length", [16000, 16123])
def test_full_vs_chunk_plus_flush_equivalence(mode: str, chunk_size: int, length: int) -> None:
    model = tiny_model(temporal_core=mode).eval()
    enable_conditioning(model)
    x = torch.randn(1, length)*.1
    radius = torch.tensor([1.2])
    with torch.inference_mode():
        expected = model(ModelInput(x, query_radius=radius)).est_wav
        state, pieces = model.init_state(1, "cpu"), []
        for offset in range(0, length, chunk_size):
            output, state = model.forward_chunk(x[:, offset:offset+chunk_size], state, query_radius=radius)
            pieces.append(output)
        output, state = model.flush(state)
        pieces.append(output)
        actual = torch.cat(pieces, dim=-1)
    assert actual.shape == expected.shape
    assert update_max("stream_equivalence", actual-expected) < 1e-4
    assert state.audio.finished and state.audio.emitted == length


@pytest.mark.parametrize("mode", ["causal_gru", "causal_gla"])
def test_state_bytes_and_owned_storage_constant_after_4_and_30_seconds(mode: str) -> None:
    model = tiny_model(temporal_core=mode, freq_global_type="gated_fla").eval()
    with torch.inference_mode():
        state = model.init_state(1, "cpu")
        initial_bytes, shapes = state_tensor_bytes(state), tensor_shapes(state)
        x = torch.randn(1, 1600)*.05
        for index in range(300):
            _, state = model.forward_chunk(x, state)
            if index in (39, 299):
                assert state_tensor_bytes(state) == initial_bytes
                assert tensor_shapes(state) == shapes
        _, state = model.flush(state)
        assert state_tensor_bytes(state) == initial_bytes and tensor_shapes(state) == shapes


@pytest.mark.parametrize("mode,classes,expected", [("causal_gru", 0, 2826759), ("causal_gru", 251, 2839058),
    ("causal_gla", 0, 2793495), ("causal_gla", 251, 2805794)])
def test_default_registry_parameter_counts(mode: str, classes: int, expected: int) -> None:
    model = MODEL_REGISTRY.build("streaming_nearfield_tse", temporal_core=mode, num_speakers=classes)
    assert sum(p.numel() for p in model.parameters()) == expected
    assert 2_500_000 < expected < 4_500_000 and model.stft.causal


@pytest.mark.parametrize("mode", ["causal_gru", "causal_gla"])
def test_full_contract_default_radius_bf16_and_all_gradients(mode: str) -> None:
    model = tiny_model(temporal_core=mode, num_speakers=4)
    inp = ModelInput(torch.randn(2, 1001)*.1)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(inp)
    validate_model_io(inp, out)
    assert all(v.dtype == torch.float32 for v in out.aux.values())
    objective = out.est_wav.square().mean()+sum(v.square().mean() for v in out.aux.values())
    objective.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        default, explicit = model(inp), model(ModelInput(inp.mixture, query_radius=torch.full((2,), 1.5)))
        torch.testing.assert_close(default.est_wav, explicit.est_wav, atol=0, rtol=0)


@pytest.mark.parametrize("kwargs", [dict(causal=False), dict(temporal_core="mamba"),
    dict(sese_after_block=2), dict(room_ema_decay=1), dict(sese_decay=-1)])
def test_streaming_invalid_settings(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        tiny_model(**kwargs)


def output_pair():
    student = torch.randn(2, 1001, requires_grad=True)*.1
    student.retain_grad()
    teacher = torch.randn(2, 1001, requires_grad=True)*.1
    teacher.retain_grad()
    adapter = StreamingSTFTAdapter()
    spec = adapter.stft.forward_stft(student)
    return ModelOutput(student, spec, spec), ModelOutput(teacher, spec[:, :, :, :3], spec[:, :, :, :3])


def test_pkd_progress_shared_stft_teacher_detached_and_exact_identity() -> None:
    criterion = StreamingPKDLoss()
    assert [criterion.progressive_weight(p) for p in (0, .05, .1, 1)] == pytest.approx([0, .25, .5, .5])
    student, teacher = output_pair()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = criterion.distill_loss(student, teacher)
    assert torch.isfinite(loss) and loss.dtype == torch.float32 and loss > 0
    assert all(v > 0 and math.isfinite(v) for v in stats.values())
    loss.backward()
    assert student.est_wav.grad.abs().sum() > 0 and torch.isfinite(student.est_wav.grad).all()
    assert teacher.est_wav.grad is None
    assert criterion.distill_terms(student, student)[0] == 0
    with pytest.raises(ValueError):
        criterion.progressive_weight(-.1)
    assert StreamingPKDLoss(pkd_warmup_ratio=0).progressive_weight(0) == .5


def test_pkd_with_without_teacher_and_balanced_base_loss() -> None:
    criterion = StreamingPKDLoss(n_fft=512, win_length=400, hop_length=100)
    student, teacher = output_pair()
    batch = {"mixture": torch.randn_like(student.est_wav), "target": torch.randn_like(student.est_wav),
             "is_target_active": torch.tensor([True, False])}
    no_teacher, stats = criterion(student, batch)
    assert stats["loss_pkd"] == 0 and stats["pkd_weight"] == 0
    reanalyzed = criterion.base_loss.stft.forward_stft(student.est_wav)
    reference = ModelOutput(student.est_wav, reanalyzed, reanalyzed)
    torch.testing.assert_close(no_teacher, criterion.base_loss(reference, batch)[0], atol=0, rtol=0)
    distill = criterion.distill_loss(student, teacher)[0]
    with_teacher, stats = criterion(student, {**batch, "teacher_wav": teacher.est_wav, "pkd_progress": .05})
    torch.testing.assert_close(with_teacher, no_teacher+.25*distill)
    assert stats["loss_pkd"] > 0 and stats["pkd_weight"] == .25
    warm, stats = criterion(student, {**batch, "teacher_wav": teacher.est_wav, "pkd_progress": 0})
    torch.testing.assert_close(warm, no_teacher, atol=0, rtol=0)


def test_active_only_spectral_metric_averages() -> None:
    averages = _LossAverages()
    averages.add({"n_active": 2., "n_inactive": 0., "loss_active": 4., "loss_mag": 3., "loss_mel": 2., "artifact_ratio": .5}, 2)
    averages.add({"n_active": 0., "n_inactive": 4., "loss_active": 0., "loss_mag": 0., "loss_mel": 0., "artifact_ratio": 0.}, 4)
    summary = averages.summary("train")
    assert [summary[f"train_{key}"] for key in ("loss_active", "loss_mag", "loss_mel", "artifact_ratio")] == [4., 3., 2., .5]


def train_config(tmp_path: Path) -> dict:
    cfg = load_config(ROOT / "configs/v4_streaming_nearfield.yaml")
    cfg["model"]["params"].update(emb_dim=8, n_layers=2, n_heads=2, ffn_hidden_dim=16,
        cond_dim=8, spk_dim=8, num_speakers=16, sese_after_block=0, n_fft=64, win_length=40, hop_length=10)
    cfg["data"].update(num_examples=4, segment_sec=.05, rir_backend="numpy_ism",
        scenario_probabilities={"indoor_multi": 0., "indoor_empty": 0., "indoor_single": 1., "outdoor_freefield": 0.})
    cfg["training"].update(epochs=1, num_workers=0, batch_size=2, grad_accum_steps=2,
        warmup_steps=0, val_max_samples=2, precision="fp32", output_dir=str(tmp_path), deterministic=True)
    return cfg


def test_v4_trainer_crc_and_evaluator_smoke(tmp_path: Path) -> None:
    trainer = Trainer(train_config(tmp_path), device="cpu")
    assert isinstance(trainer.loss_fn, StreamingPKDLoss)
    summary = trainer.fit()[0]
    assert summary["skipped_steps"] == 0 and trainer.global_step == 1
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    for prefix in ("train", "val"):
        for key in ("loss", "loss_pkd", "loss_mel", "artifact_ratio", "loss_crc"):
            assert math.isfinite(row[f"{prefix}_{key}"])
    assert {p.name for p in tmp_path.iterdir()} == {"last.pt", "best.pt", "metrics.jsonl"}
    report = TSEBenchmarkEvaluator().evaluate_model(trainer.model, trainer.val_dataset, max_samples=1)
    assert report["num_samples"] == 1
    json.dumps(report, allow_nan=False)


def test_benchmark_cli_multiple_durations_chunks_and_json(tmp_path: Path) -> None:
    cfg = train_config(tmp_path)
    cfg["model"]["params"].update(n_fft=512, win_length=400, hop_length=100)
    cfg_path, output = tmp_path / "tiny.yaml", tmp_path / "benchmark.json"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/benchmark_streaming.py"),
        "--config", str(cfg_path), "--device", "cpu", "--chunk-ms", "6.25", "25", "160",
        "--duration-sec", ".04", ".08", "--warmup-chunks", "1", "--output-json", str(output)],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert completed.returncode == 0, completed.stderr
    assert "| Audio s |" in completed.stdout and "State start/end bytes" in completed.stdout
    report = json.loads(output.read_text())
    assert len(report["results"]) == 6 and report["weights_source"] == "fresh"
    for row in report["results"]:
        assert row["algorithmic_latency_ms"] == 25
        assert row["state_bytes_start"] == row["state_bytes_end"] > 0
        assert row["rtf"] > 0 and row["p95_chunk_ms"] > 0
        assert row["emitted_samples"] == round(row["duration_sec"]*16000)
    json.dumps(report, allow_nan=False)


def test_v4_configs_registry_and_controlled_data() -> None:
    assert isinstance(LOSS_REGISTRY.build("v4_streaming_pkd"), StreamingPKDLoss)
    base = load_config(ROOT / "configs/v4_streaming_nearfield.yaml")
    server = load_config(ROOT / "configs/v4_librispeech_4090d.yaml")
    previous = load_config(ROOT / "configs/v3_librispeech_4090d.yaml")
    assert base["model"]["name"] == "streaming_nearfield_tse" and base["stft"]["causal"]
    assert server["model"]["params"]["num_speakers"] == 251
    assert server["training"]["batch_size"] == 2 and server["training"]["grad_accum_steps"] == 8
    for key in ("data", "validation_data", "test_data"):
        assert server[key] == previous[key]
