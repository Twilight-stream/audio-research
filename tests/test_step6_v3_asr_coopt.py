"""Deterministic CPU tests of differentiable V3 objectives and ASR calibration."""

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F
import yaml

from nearfield_tse.contracts import ModelInput, ModelOutput, validate_model_io
from nearfield_tse.eval import PolarOACalibrator
from nearfield_tse.losses import (DifferentiableLogMelFbankLoss, NearfieldMultiTaskLoss,
    V3ASRCoOptLoss, artifact_bounded_sdr_loss, decompose_estimation_error_torch)
from nearfield_tse.models import NearfieldMossFLA
from nearfield_tse.registry import LOSS_REGISTRY
from nearfield_tse.stft import STFTFrontend
from nearfield_tse.train import Trainer
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.manual_seed(61)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


def finite_gradients(module: torch.nn.Module) -> None:
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


@pytest.mark.parametrize("case", ["independent", "silent_interferer", "collinear", "zero_references", "missing"])
@pytest.mark.parametrize("autocast", [False, True])
def test_projection_reconstruction_orthogonality_and_reference_gradients(case: str, autocast: bool) -> None:
    target = torch.randn(3, 513)*.1
    interferer, noise = torch.randn_like(target)*.1, torch.randn_like(target)*.1
    if case == "silent_interferer":
        interferer.zero_()
    elif case == "collinear":
        interferer, noise = 2*target, -3*target
    elif case == "zero_references":
        target.zero_()
        interferer.zero_()
        noise.zero_()
    elif case == "missing":
        interferer = noise = None
    target.requires_grad_()
    for component in (interferer, noise):
        if component is not None:
            component.requires_grad_()
    est = (target.detach()+torch.randn_like(target)*.1).requires_grad_()
    with torch.amp.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
        linear, artifact = decompose_estimation_error_torch(est, target, interferer, noise)
    assert linear.dtype == artifact.dtype == torch.float32
    torch.testing.assert_close(linear+artifact, est-target, atol=1e-7, rtol=1e-6)
    assert (linear*artifact).sum(-1).abs().max() < 1e-6
    for reference in (target, interferer, noise):
        if reference is not None:
            assert (artifact*reference).sum(-1).abs().max() < 2e-6
    if case == "zero_references":
        assert torch.equal(linear, torch.zeros_like(linear))
    (linear.square().mean()+artifact.square().mean()).backward()
    assert torch.isfinite(est.grad).all() and torch.isfinite(target.grad).all()
    for component in (interferer, noise):
        if component is not None:
            assert torch.isfinite(component.grad).all()


def test_projection_matches_float64_least_squares_and_mixed_batch_ranks() -> None:
    target = torch.randn(4, 701)*.1
    interferer, noise = torch.randn_like(target)*.1, torch.randn_like(target)*.1
    interferer[1].zero_()
    noise[1].zero_()
    interferer[2], noise[2] = 4*target[2], -2*target[2]
    target[3].zero_()
    interferer[3].zero_()
    noise[3].zero_()
    est = torch.randn_like(target)*.1
    linear, artifact = decompose_estimation_error_torch(est, target, interferer, noise)
    for i in range(4):
        basis = torch.stack([target[i], interferer[i], noise[i]], dim=1).double().numpy()
        error = (est[i]-target[i]).double().numpy()
        expected = basis @ np.linalg.lstsq(basis, error, rcond=1e-6)[0]
        np.testing.assert_allclose(linear[i].numpy(), expected, atol=2e-7, rtol=1e-5)
    assert torch.isfinite(artifact).all()
    # Pure reference combinations must have no meaningful artifact.
    combined = 1.3*target+.7*interferer-.4*noise
    assert decompose_estimation_error_torch(combined, target, interferer, noise)[1].abs().max() < 3e-7


@pytest.mark.parametrize("kind", ["shape", "nan", "complex", "eps"])
def test_projection_input_validation(kind: str) -> None:
    x, y = torch.randn(2, 100), torch.randn(2, 100)
    kwargs = {}
    if kind == "shape":
        y = y[:1]
    elif kind == "nan":
        x[0, 0] = float("nan")
    elif kind == "complex":
        x = x.to(torch.complex64)
    else:
        kwargs["eps"] = 0
    with pytest.raises(ValueError):
        decompose_estimation_error_torch(x, y, **kwargs)


def test_ab_sdr_exact_formula_artifact_penalty_and_weight_one_equivalence() -> None:
    basis = torch.linalg.qr(torch.randn(701, 3))[0].T
    target = basis[:1].repeat(2, 1)
    scaling, artifact = .2*target, .2*basis[1:2].repeat(2, 1)
    scale_loss = artifact_bounded_sdr_loss(target+scaling, target)
    artifact_loss = artifact_bounded_sdr_loss(target+artifact, target)
    assert artifact_loss > scale_loss
    weight_one = artifact_bounded_sdr_loss(target+artifact, target, artifact_weight=1.)
    torch.testing.assert_close(weight_one, scale_loss, atol=2e-5, rtol=1e-6)
    estimate = (target+artifact).requires_grad_()
    linear, residual = decompose_estimation_error_torch(estimate, target)
    expected = (-10*torch.log10((target.square().sum(-1)+1e-8)/(
        linear.square().sum(-1)+2.5*residual.square().sum(-1)+.001*target.square().sum(-1)+1e-8))).mean()
    loss = artifact_bounded_sdr_loss(estimate, target)
    torch.testing.assert_close(loss, expected, atol=0, rtol=0)
    loss.backward()
    assert torch.isfinite(estimate.grad).all() and estimate.grad.abs().sum() > 0


@pytest.mark.parametrize("length", [1, 160, 321, 16000, 16123])
@pytest.mark.parametrize("autocast", [False, True])
def test_mel_identical_perturbed_short_sequences_and_amp(length: int, autocast: bool) -> None:
    criterion = DifferentiableLogMelFbankLoss()
    reference = torch.randn(2, length)*.1
    estimate = (reference+torch.randn_like(reference)*.03).requires_grad_()
    with torch.amp.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
        assert criterion(reference, reference) == 0
        loss = criterion(estimate, reference)
    assert loss.dtype == torch.float32 and loss > 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(estimate.grad).all() and estimate.grad.abs().sum() > 0
    assert criterion.log_mel(reference).shape == (2, 80, 1+length//160)
    assert criterion.mel_filterbank.shape == (257, 80)
    assert not list(criterion.parameters())


def test_mel_filterbank_and_static_delta_formula_independent_reference() -> None:
    criterion = DifferentiableLogMelFbankLoss()
    frequencies = np.arange(257)*16000/512
    edges = 700*(10**(np.linspace(2595*np.log10(1+20/700), 2595*np.log10(1+7600/700), 82)/2595)-1)
    expected = np.maximum(0, np.minimum((frequencies[:, None]-edges[:-2])/(edges[1:-1]-edges[:-2]),
        (edges[2:]-frequencies[:, None])/(edges[2:]-edges[1:-1])))
    np.testing.assert_allclose(criterion.mel_filterbank.numpy(), expected, atol=2e-5, rtol=2e-4)
    x, y = torch.randn(2, 1001)*.1, torch.randn(2, 1001)*.1
    def reference(wav):
        power = torch.stft(wav, 512, 160, 400, torch.hann_window(400), center=True,
                           pad_mode="constant", return_complex=True).abs().square()
        return (power.transpose(1, 2) @ criterion.mel_filterbank).transpose(1, 2).clamp_min(1e-6).log()
    a, b = reference(x), reference(y)
    static = F.l1_loss(a, b)
    delta = F.l1_loss(a.diff(dim=-1), b.diff(dim=-1))
    delta2 = F.l1_loss(a.diff(n=2, dim=-1), b.diff(n=2, dim=-1))
    torch.testing.assert_close(criterion(x, y), static+.5*delta+.5*delta2, atol=0, rtol=0)
    no_delta = DifferentiableLogMelFbankLoss(delta_weight=0)
    torch.testing.assert_close(no_delta(x, y), static, atol=0, rtol=0)


def test_mel_silence_forward_backward_is_finite() -> None:
    zero = torch.zeros(2, 1001, requires_grad=True)
    criterion = DifferentiableLogMelFbankLoss()
    loss = criterion(zero, torch.zeros_like(zero))
    loss.backward()
    assert loss == 0 and torch.isfinite(zero.grad).all()


@pytest.mark.parametrize("kwargs", [dict(sample_rate=8000), dict(n_fft=128), dict(n_mels=0),
    dict(f_min=7600), dict(f_max=9000), dict(delta_weight=-1), dict(eps=0), dict(n_mels=1000)])
def test_mel_configuration_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        DifferentiableLogMelFbankLoss(**kwargs)


def loss_example(active: list[bool]) -> tuple[ModelOutput, dict]:
    active = torch.tensor(active)
    target = torch.randn(len(active), 1001)*.1
    target[~active] = 0
    interferer, noise = torch.randn_like(target)*.1, torch.randn_like(target)*.05
    mixture = target+interferer+noise
    estimate = (target+torch.randn_like(target)*.1).requires_grad_()
    stft = STFTFrontend()
    out = ModelOutput(estimate, stft.forward_stft(estimate), stft.forward_stft(mixture), aux={
        "room_pred": torch.randn(len(active), 3, requires_grad=True),
        "presence_logits": torch.randn(len(active), requires_grad=True),
        "spk_logits": torch.randn(len(active), 3, requires_grad=True)})
    batch = {"mixture": mixture, "target": target, "interferer": interferer, "noise": noise,
        "is_target_active": active, "room_params": torch.randn(len(active), 3),
        "room_params_valid": torch.ones(len(active), dtype=torch.bool),
        "target_speaker_idx": torch.arange(len(active)) % 3}
    return out, batch


@pytest.mark.parametrize("active", [[True, True], [False, False], [True, False, True]])
@pytest.mark.parametrize("references", [True, False])
def test_v3_all_activity_subsets_optional_components_and_amp(active: list[bool], references: bool) -> None:
    out, batch = loss_example(active)
    if not references:
        batch.pop("interferer")
        batch.pop("noise")
    criterion = V3ASRCoOptLoss()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = criterion(out, batch)
    assert torch.isfinite(loss) and loss.ndim == 0 and loss.dtype == torch.float32
    assert all(isinstance(v, float) and math.isfinite(v) for v in stats.values())
    assert stats["n_active"] == sum(active) and stats["n_inactive"] == len(active)-sum(active)
    assert 0 <= stats["artifact_ratio"] < 1.00001
    if not any(active):
        assert stats["loss_mel"] == stats["loss_mag"] == stats["loss_active"] == stats["artifact_ratio"] == 0
    else:
        assert stats["loss_mel"] > 0
    loss.backward()
    assert torch.isfinite(out.est_wav.grad).all() and out.est_wav.grad.abs().sum() > 0
    assert torch.isfinite(out.aux["room_pred"].grad).all()
    assert torch.isfinite(out.aux["presence_logits"].grad).all()


def test_v3_exact_total_and_auxiliary_mask_parity_with_v2() -> None:
    out, batch = loss_example([True, False, True])
    batch["target_speaker_idx"] = torch.tensor([1, -1, 1000])
    batch["room_params_valid"] = torch.tensor([True, False, False])
    batch["room_params"][~batch["room_params_valid"]] = float("nan")
    criterion = V3ASRCoOptLoss()
    total, stats = criterion(out, batch)
    _, v2 = NearfieldMultiTaskLoss()(out, batch)
    for key in ("loss_room", "loss_presence", "loss_spk"):
        assert stats[key] == v2[key]
    expected = (2*stats["loss_active"]+.2*stats["loss_inactive"])/3+stats["loss_mag"]+.5*stats["loss_mel"]
    expected += .1*(stats["loss_room"]+stats["loss_presence"]+stats["loss_spk"])
    assert float(total.detach()) == pytest.approx(expected, abs=2e-6)
    batch["room_params_valid"].zero_()
    batch["target_speaker_idx"].fill_(-1)
    _, stats = criterion(out, batch)
    assert stats["loss_room"] == stats["loss_spk"] == 0
    out.aux = {}
    assert all(criterion(out, batch)[1][key] == 0 for key in ("loss_room", "loss_presence", "loss_spk"))


def test_v3_spectral_losses_active_only_and_supplied_target_spec() -> None:
    out, batch = loss_example([True, False])
    criterion = V3ASRCoOptLoss()
    loss, stats = criterion(out, batch)
    batch["target_spec"] = criterion.stft.forward_stft(batch["target"])
    torch.testing.assert_close(criterion(out, batch)[0], loss, atol=0, rtol=0)
    assert stats["loss_mel"] == pytest.approx(float(criterion.mel_loss(out.est_wav[:1], batch["target"][:1]).detach()))
    inactive = {**batch, "is_target_active": torch.zeros(2, dtype=torch.bool)}
    inactive["mixture"] = torch.ones_like(batch["mixture"])
    silence = torch.zeros_like(out.est_wav, requires_grad=True)
    silent_out = ModelOutput(silence, torch.zeros_like(out.est_spec), out.mix_spec)
    value, empty_stats = criterion(silent_out, inactive)
    assert empty_stats["loss_inactive"] == pytest.approx(-20., abs=.001)
    assert float(value.detach()) == pytest.approx(-4., abs=.001)
    value.backward()
    assert torch.isfinite(silence.grad).all()


@pytest.mark.parametrize("kwargs", [dict(artifact_weight=.9), dict(artifact_weight=float("inf")),
    dict(mag_weight=-1), dict(mel_weight=float("nan")), dict(room_weight=-1),
    dict(presence_weight=-1), dict(spk_weight=-1), dict(inactive_weight=-1), dict(active_tau=0)])
def test_v3_loss_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        V3ASRCoOptLoss(**kwargs)


def test_full_v2_backbone_v3_loss_all_parameter_gradients() -> None:
    model = NearfieldMossFLA(emb_dim=16, n_layers=2, ffn_hidden_dim=32,
        cond_dim=16, spk_dim=16, sese_after_block=0, num_speakers=3)
    _, batch = loss_example([True, False])
    inp = ModelInput(batch["mixture"], query_radius=torch.tensor([1.3, 1.7]))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(inp)
        loss, _ = V3ASRCoOptLoss()(out, batch)
    validate_model_io(inp, out)
    loss.backward()
    finite_gradients(model)


def test_calibrator_exact_identity_oa_only_and_pure_mixture() -> None:
    x, y = torch.randn(2, 1001)*.1, torch.randn(2, 1001)*.1
    identity = PolarOACalibrator()
    assert identity.is_identity and identity.calibrate(x, y) is x
    torch.testing.assert_close(PolarOACalibrator(oa_weight=.2)(x, y), .8*x+.2*y, atol=0, rtol=0)
    for alpha, gamma in ((1., 1.), (.8, 0.), (1.5, .5)):
        actual = PolarOACalibrator(oa_weight=1, polar_alpha=alpha, polar_gamma=gamma)(x, y)
        assert torch.equal(actual, y)


@pytest.mark.parametrize("length", [1, 16000, 16123])
@pytest.mark.parametrize("gamma", [0., .4, 1.])
def test_polar_projection_formula_phase_and_finite_waveforms(length: int, gamma: float) -> None:
    calibrator = PolarOACalibrator(polar_alpha=.8, polar_gamma=gamma)
    x, y = torch.randn(1, length)*.1, torch.randn(1, length)*.1
    xs, ys = calibrator.stft.forward_stft(x), calibrator.stft.forward_stft(y)
    estimate, mixture = STFTFrontend.spec_to_complex(xs), STFTFrontend.spec_to_complex(ys)
    ratio = (estimate.abs()/(mixture.abs()+1e-8)).clamp(0, 2.)
    expected = torch.polar(mixture.abs()*ratio.pow(.8), mixture.angle()+gamma*(estimate*mixture.conj()).angle())
    projected = STFTFrontend.spec_to_complex(calibrator.project_spectrum(xs, ys))
    torch.testing.assert_close(projected, expected, atol=3e-6, rtol=2e-6)
    if gamma == 0:
        relative = projected*mixture.conj()
        assert relative.imag.abs().max() < 1e-5 and relative.real.min() >= -1e-7
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        wav = calibrator(x, y)
    assert wav.shape == x.shape and wav.dtype == torch.float32 and torch.isfinite(wav).all()


def test_polar_silence_gain_cap_and_oa_ordering() -> None:
    calibrator = PolarOACalibrator(oa_weight=.1, polar_alpha=2, polar_gamma=0, max_gain=2)
    x, y = torch.randn(1, 1001), torch.randn(1, 1001)*1e-3
    xs, ys = calibrator.stft.forward_stft(x), calibrator.stft.forward_stft(y)
    projected = calibrator.project_spectrum(xs, ys)
    p, m = STFTFrontend.spec_to_complex(projected), STFTFrontend.spec_to_complex(ys)
    assert (p.abs()-4*m.abs()).max() < 1e-7
    projected_wav = calibrator.stft.inverse_stft(projected, length=x.shape[-1])
    torch.testing.assert_close(calibrator(x, y), .9*projected_wav+.1*y, atol=0, rtol=0)
    zero = torch.zeros_like(x)
    assert torch.equal(calibrator(x, zero), zero)
    assert torch.isfinite(calibrator(zero, y)).all()
    assert torch.equal(calibrator(zero, zero), zero)


@pytest.mark.parametrize("kwargs", [dict(oa_weight=-.1), dict(oa_weight=1.1), dict(oa_weight=float("nan")),
    dict(polar_alpha=0), dict(polar_alpha=2.1), dict(polar_gamma=-.1), dict(polar_gamma=1.1),
    dict(max_gain=0), dict(eps=0)])
def test_calibration_argument_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        PolarOACalibrator(**kwargs)


def evaluation_script():
    spec = importlib.util.spec_from_file_location("v3_eval_cli", ROOT / "scripts/eval_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_config(tmp_path: Path) -> dict:
    cfg = load_config(ROOT / "configs/v3_nearfield_asr_coopt.yaml")
    cfg["model"]["params"].update(emb_dim=16, n_layers=2, ffn_hidden_dim=32, cond_dim=16,
        spk_dim=16, num_speakers=16, sese_after_block=0, n_fft=64, win_length=64, hop_length=32)
    cfg["data"].update(num_examples=6, segment_sec=.125, rir_backend="numpy_ism",
        scenario_probabilities={"indoor_multi": 0., "indoor_empty": 0., "indoor_single": 1., "outdoor_freefield": 0.})
    cfg["training"].update(epochs=1, batch_size=2, grad_accum_steps=2, num_workers=0,
        val_max_samples=2, warmup_steps=0, precision="fp32", ema_decay=.95, output_dir=str(tmp_path), deterministic=True)
    return cfg


def test_trainer_v3_crc_smoke_metrics_and_checkpoints(tmp_path: Path) -> None:
    trainer = Trainer(train_config(tmp_path), device="cpu")
    assert isinstance(trainer.loss_fn, V3ASRCoOptLoss)
    summary = trainer.fit()[0]
    assert trainer.global_step == 2 and summary["skipped_steps"] == 0
    assert {p.name for p in tmp_path.iterdir()} == {"last.pt", "best.pt", "metrics.jsonl"}
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    for prefix in ("train", "val"):
        for key in ("loss", "loss_active", "loss_inactive", "loss_mag", "loss_mel", "artifact_ratio",
                    "loss_room", "loss_presence", "loss_spk", "loss_crc"):
            assert math.isfinite(row[f"{prefix}_{key}"])
    assert row["train_loss_mel"] > 0 and 0 < row["train_artifact_ratio"] <= 1.00001
    assert not list(tmp_path.glob("*.tmp"))


def test_eval_default_bypass_and_calibrated_checkpoint_device_contract(tmp_path: Path, monkeypatch) -> None:
    evaluation = evaluation_script()
    cfg = train_config(tmp_path)
    trainer = Trainer(cfg, device="cpu")
    trainer._checkpoint("last.pt")
    def no_identity_calls(*args, **kwargs):
        raise AssertionError("identity evaluation must not call calibrate")
    with monkeypatch.context() as patch:
        patch.setattr(PolarOACalibrator, "calibrate", no_identity_calls)
        report = evaluation.run_evaluation(cfg, passthrough=True, device="cpu", max_samples=1)
        assert report["overall"]["si_sdri_db"] == 0
        assert report["evaluation"]["calibration"] == {"oa_weight": 0., "polar_alpha": 1., "polar_gamma": 1.}
    captured = []
    class Inspector(evaluation.TSEBenchmarkEvaluator):
        def evaluate_model(self, model, *args, **kwargs):
            assert isinstance(model, torch.nn.Module)
            def check(module, inputs, out):
                inp = inputs[0]
                validate_model_io(inp, out)
                spec = model.calibrator.stft.forward_stft(out.est_wav)
                torch.testing.assert_close(out.est_spec, spec, atol=0, rtol=0)
                assert out.est_spec.shape[2] == 33  # Use the checkpoint's actual FFT.
                assert not model.model.training
                captured.append(True)
            hook = model.register_forward_hook(check)
            try:
                return super().evaluate_model(model, *args, **kwargs)
            finally:
                hook.remove()
    monkeypatch.setattr(evaluation, "TSEBenchmarkEvaluator", Inspector)
    report = evaluation.run_evaluation(cfg, checkpoint=tmp_path / "last.pt", max_samples=1,
        device="cpu", oa_weight=.1, polar_alpha=.8, polar_gamma=0.)
    assert captured and report["evaluation"]["weights_source"] == "ema"
    assert report["evaluation"]["calibration"] == {"oa_weight": .1, "polar_alpha": .8, "polar_gamma": 0.}
    json.dumps(report, allow_nan=False)


def test_eval_cli_calibration_flags_and_report(tmp_path: Path) -> None:
    cfg = train_config(tmp_path)
    config_path, report_path = tmp_path / "tiny.yaml", tmp_path / "calibrated.json"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/eval_benchmark.py"),
        "--config", str(config_path), "--passthrough", "--device", "cpu", "--max-samples", "2",
        "--oa-weight", ".1", "--polar-alpha", ".8", "--polar-gamma", "0", "--output-json", str(report_path)],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stderr
    assert "| Scenario |" in result.stdout and "| overall |" in result.stdout
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["evaluation"]["calibration"] == {"oa_weight": .1, "polar_alpha": .8, "polar_gamma": 0.}
    assert report["num_samples"] == 2
    json.dumps(report, allow_nan=False)


def test_v3_configs_exact_v2_architecture_data_and_schedule() -> None:
    assert isinstance(LOSS_REGISTRY.build("v3_asr_coopt"), V3ASRCoOptLoss)
    for old_name, new_name in (("v2_nearfield_moss_fla", "v3_nearfield_asr_coopt"),
                               ("v2_librispeech_4090d", "v3_librispeech_4090d")):
        old, new = [load_config(ROOT / f"configs/{name}.yaml") for name in (old_name, new_name)]
        for key in ("model", "data", "validation_data", "test_data", "stft"):
            assert old.get(key) == new.get(key)
        assert {k: v for k, v in old["training"].items() if k != "output_dir"} == {
            k: v for k, v in new["training"].items() if k != "output_dir"}
        assert new["loss"]["name"] == "v3_asr_coopt"
        assert new["loss"]["params"]["artifact_weight"] == 2.5 and new["loss"]["params"]["mel_weight"] == .5
