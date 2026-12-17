"""Opt-in V3.1 speaker/presence supervision and inference calibration tests."""

from copy import deepcopy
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
from torch import nn
from torch.nn import functional as F
import yaml

from nearfield_tse.contracts import ModelInput, ModelOutput, validate_model_io
from nearfield_tse.eval import PolarOACalibrator, presence_gate_from_aux
from nearfield_tse.losses import NearfieldMultiTaskLoss, V3ASRCoOptLoss
from nearfield_tse.losses import cross_radius_consistency_loss
from nearfield_tse.losses.v2_losses import _auxiliary_losses
from nearfield_tse.models import ConfidenceGatedSESE, NearfieldMossFLA, StreamingNearfieldTSE, TFLocoformer, TFMossFLA
from nearfield_tse.stft import STFTFrontend
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.manual_seed(131)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


def tiny_model(**kwargs) -> NearfieldMossFLA:
    return NearfieldMossFLA(**{**dict(n_fft=64, win_length=64, hop_length=32,
        emb_dim=8, n_layers=4, n_heads=2, ffn_hidden_dim=16, cond_dim=8, spk_dim=8,
        num_speakers=3), **kwargs})


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("scale", [1., 16.])
def test_speaker_logits_formula_gradient_range_and_legacy_bias(amp: bool, scale: float) -> None:
    sese = ConfidenceGatedSESE(8, 8, 3, spk_logit_scale=scale)
    x = torch.randn(2, 8, 13, 7, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        out = sese(x)
        if scale == 1:
            expected = sese.spk_head(out["spk_emb"]).float()
        else:
            with torch.amp.autocast("cpu", enabled=False):
                weights = F.normalize(sese.spk_head.weight.float(), dim=-1, eps=1e-6)
                expected = F.linear(out["spk_emb"], weights, bias=None)*scale
        loss = F.cross_entropy(out["spk_logits"], torch.tensor([0, 2]))
    torch.testing.assert_close(out["spk_logits"], expected, atol=0, rtol=0)
    assert out["spk_logits"].dtype == torch.float32
    if scale != 1:
        assert out["spk_logits"].abs().max() <= scale+1e-5
    loss.backward()
    for parameter in (sese.spk_head.weight, sese.emb_proj.weight, sese.bottleneck[0].weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert (sese.spk_head.bias.grad is None) == (scale != 1)
    assert "spk_head.bias" in sese.state_dict()
    assert "spk_logits" not in sese.eval()(x.detach())


def test_cosine_logits_ignore_weight_norm_and_bias_with_unchanged_state_keys() -> None:
    legacy = ConfidenceGatedSESE(8, 8, 3)
    scaled = ConfidenceGatedSESE(8, 8, 3, spk_logit_scale=16)
    scaled.load_state_dict(legacy.state_dict(), strict=True)
    assert legacy.state_dict().keys() == scaled.state_dict().keys()
    x = torch.randn(2, 8, 13, 7)
    before = scaled(x)["spk_logits"]
    with torch.no_grad():
        scaled.spk_head.weight.mul_(.01)
        scaled.spk_head.bias.fill_(1000)
    torch.testing.assert_close(scaled(x)["spk_logits"], before, atol=4e-6, rtol=1e-6)


@pytest.mark.parametrize("scale", [0., -1., float("nan"), float("inf")])
def test_invalid_speaker_scale_rejected_even_without_sese(scale: float) -> None:
    with pytest.raises(ValueError, match="spk_logit_scale"):
        ConfidenceGatedSESE(8, spk_logit_scale=scale)
    with pytest.raises(ValueError, match="spk_logit_scale"):
        tiny_model(spk_logit_scale=scale, use_sese=False)


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_final_presence_reaches_room_radius_and_all_four_blocks(amp: bool, checkpointing: bool) -> None:
    model = tiny_model(use_final_presence_head=True, spk_logit_scale=16, gradient_checkpointing=checkpointing)
    inp = ModelInput(torch.randn(2, 1001)*.1, query_radius=torch.tensor([.8, 2.3]))
    captured = []
    hook = model.final_presence_head.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        out = model(inp)
        loss = F.binary_cross_entropy_with_logits(out.aux["presence_logits"], torch.tensor([1., 0.]))
    hook.remove()
    validate_model_io(inp, out)
    assert out.aux["presence_logits"].shape == out.aux["mid_presence_logits"].shape == (2,)
    torch.testing.assert_close(out.aux["presence_gate"], out.aux["presence_logits"].sigmoid()[:, None], atol=0, rtol=0)
    assert captured[0].shape == (2, 2*8+2*8)
    loss.backward()
    # The regression head itself is supervised by room_loss, not presence BCE.
    for module in (model.room_encoder.cnn, model.room_encoder.embedding, model.radius_encoder.mlp, model.final_presence_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        assert sum(float(p.grad.abs().sum()) for p in module.parameters()) > 0
    for block in model.blocks:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
        assert sum(float(p.grad.abs().sum()) for p in block.parameters()) > 0


@pytest.mark.parametrize("room,radius,sese", [(True, True, True), (False, False, False), (False, True, True), (True, False, False)])
def test_final_presence_head_branch_combinations(room: bool, radius: bool, sese: bool) -> None:
    model = tiny_model(use_room_branch=room, use_radius_film=radius, use_sese=sese, use_final_presence_head=True)
    out = model(ModelInput(torch.randn(1, 321)*.1))
    assert "presence_logits" in out.aux and ("mid_presence_logits" in out.aux) == sese
    assert model.final_presence_head[0].in_features == 16+8*(int(room)+int(radius))


def test_default_model_strict_checkpoint_and_bitwise_output_compatibility() -> None:
    default = tiny_model()
    explicit_legacy = tiny_model(spk_logit_scale=1., use_final_presence_head=False)
    # This is the legacy key set; opt-in attributes introduce no state tensors.
    assert not any("final_presence_head" in key or "spk_logit_scale" in key for key in default.state_dict())
    explicit_legacy.load_state_dict(deepcopy(default.state_dict()), strict=True)
    inp = ModelInput(torch.randn(2, 321)*.1, query_radius=torch.tensor([1.2, 1.7]))
    with torch.no_grad():
        a, b = default(inp), explicit_legacy(inp)
    assert default.state_dict().keys() == explicit_legacy.state_dict().keys()
    for field in ("est_wav", "est_spec", "mix_spec"):
        assert torch.equal(getattr(a, field), getattr(b, field))
    assert a.aux.keys() == b.aux.keys() and "mid_presence_logits" not in a.aux
    for key in a.aux:
        assert torch.equal(a.aux[key], b.aux[key])


@pytest.mark.parametrize("weight", [1., 3.])
@pytest.mark.parametrize("active", [[True, False, False], [True, True], [False, False]])
def test_balanced_main_and_mid_presence_bce_exact_math_and_gradients(weight: float, active: list[bool]) -> None:
    logits = torch.linspace(-2, 2, len(active)).requires_grad_()
    mid = torch.linspace(1, -1, len(active)).requires_grad_()
    activity = torch.tensor(active)
    out = ModelOutput(torch.zeros(len(active), 321), torch.zeros(len(active), 2, 33, 11),
        torch.zeros(len(active), 2, 33, 11), aux={"presence_logits": logits, "mid_presence_logits": mid})
    batch = {"is_target_active": activity}
    actual = _auxiliary_losses(out, batch, inactive_presence_weight=weight)[1]
    weights = torch.where(activity, 1., weight)
    def expected(values):
        if weight == 1:
            return F.binary_cross_entropy_with_logits(values, activity.float())
        return (F.binary_cross_entropy_with_logits(values, activity.float(), reduction="none")*weights).sum()/weights.sum().clamp_min(1.)
    torch.testing.assert_close(actual, expected(logits)+.5*expected(mid), atol=0, rtol=0)
    actual.backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad.abs() > 0).all()
    assert torch.isfinite(mid.grad).all() and (mid.grad.abs() > 0).all()
    out.aux.pop("mid_presence_logits")
    if weight == 1:
        assert torch.equal(_auxiliary_losses(out, batch)[1], F.binary_cross_entropy_with_logits(logits, activity.float()))


@pytest.mark.parametrize("criterion_type", [NearfieldMultiTaskLoss, V3ASRCoOptLoss])
def test_loss_classes_pass_through_balanced_presence_weight(criterion_type) -> None:
    est = torch.randn(2, 321, requires_grad=True)*.01
    frontend = STFTFrontend(64, 64, 32)
    logits = torch.tensor([-2., 1.], requires_grad=True)
    out = ModelOutput(est, frontend.forward_stft(est), frontend.forward_stft(est), aux={"presence_logits": logits})
    batch = {"mixture": torch.randn(2, 321)*.1, "target": torch.randn(2, 321)*.1,
             "is_target_active": torch.tensor([True, False])}
    kwargs = dict(mag_weight=0., inactive_presence_weight=3., presence_weight=.5)
    if criterion_type is V3ASRCoOptLoss:
        kwargs["mel_weight"] = 0.
    loss, stats = criterion_type(**kwargs)(out, batch)
    assert stats["loss_presence"] == pytest.approx(float(_auxiliary_losses(out, batch, 3.)[1].detach()))
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_stronger_inactive_floor_retains_finite_gradient_near_silence() -> None:
    mixture = torch.ones(2, 321)*.1
    batch = {"mixture": mixture, "target": torch.zeros_like(mixture), "is_target_active": torch.zeros(2, dtype=torch.bool)}
    grads = []
    for tau, weight in ((.01, .2), (.0001, .5)):
        estimate = torch.full_like(mixture, 1e-6, requires_grad=True)
        spec = torch.zeros(2, 2, 33, 11)
        value, stats = V3ASRCoOptLoss(inactive_tau=tau, inactive_weight=weight, mag_weight=0, mel_weight=0)(ModelOutput(estimate, spec, spec), batch)
        value.backward()
        assert torch.isfinite(value) and torch.isfinite(estimate.grad).all() and estimate.grad.abs().sum() > 0
        grads.append(estimate.grad.norm())
        assert stats["loss_inactive"] == pytest.approx(10*math.log10(tau), abs=.001)
    assert grads[1] > 200*grads[0]


@pytest.mark.parametrize("weight", [0., -1., float("nan"), float("inf")])
def test_invalid_inactive_presence_weight(weight: float) -> None:
    for loss_type in (NearfieldMultiTaskLoss, V3ASRCoOptLoss):
        with pytest.raises(ValueError, match="inactive_presence_weight"):
            loss_type(inactive_presence_weight=weight)
    out = ModelOutput(torch.zeros(1, 3), torch.zeros(1, 2, 2, 1), torch.zeros(1, 2, 2, 1))
    with pytest.raises(ValueError):
        _auxiliary_losses(out, {}, weight)


@pytest.mark.parametrize("omega", [.2, 1.])
@pytest.mark.parametrize("polar", [False, True])
def test_presence_gated_oa_exact_per_sample_formula(omega: float, polar: bool) -> None:
    x, mixture = torch.randn(3, 1001)*.1, torch.randn(3, 1001)*.1
    gate = torch.tensor([0., .25, 1.])
    alpha, gamma = (.8, 0.) if polar else (1., 1.)
    calibrator = PolarOACalibrator(omega, alpha, gamma, presence_gate_oa=True)
    projected = PolarOACalibrator(0., alpha, gamma)(x, mixture)
    expected = (1-omega*gate[:, None])*projected+omega*gate[:, None]*mixture
    torch.testing.assert_close(calibrator(x, mixture, gate), expected, atol=0, rtol=0)
    assert torch.equal(calibrator(x, mixture, gate)[0], projected[0])
    ordinary = PolarOACalibrator(omega, alpha, gamma)(x, mixture)
    assert torch.equal(calibrator(x, mixture), ordinary)  # Missing gate falls back cleanly.
    assert torch.equal(PolarOACalibrator(omega, alpha, gamma)(x, mixture, gate), ordinary)


def test_presence_aux_resolution_precedence_fallback_and_frame_gates() -> None:
    device = torch.device("cpu")
    assert presence_gate_from_aux({}, 2, device) is None
    gate = torch.tensor([[.1], [.9]])
    logits = torch.tensor([100., -100.])
    torch.testing.assert_close(presence_gate_from_aux({"presence_gate": gate, "presence_logits": logits}, 2, device), gate[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(presence_gate_from_aux({"presence_logits": logits}, 2, device), logits.sigmoid(), atol=0, rtol=0)
    frames = torch.tensor([[.1, .3], [.9, .7]])
    torch.testing.assert_close(presence_gate_from_aux({"presence_gate": frames}, 2, device), frames.mean(1), atol=0, rtol=0)
    for bad in (torch.tensor([float("nan"), .5]), torch.tensor([-.1, .5]), torch.tensor([1.1, .5]), torch.zeros(1)):
        with pytest.raises(ValueError):
            presence_gate_from_aux({"presence_gate": bad}, 2, device)


def evaluation_script():
    spec = importlib.util.spec_from_file_location("v3_1_eval", ROOT / "scripts/eval_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FixedPresenceModel(nn.Module):
    def __init__(self, gate: torch.Tensor | None, use_logits: bool = False) -> None:
        super().__init__()
        self.gate, self.use_logits = gate, use_logits
        self.stft = STFTFrontend(64, 64, 32)

    def forward(self, inp: ModelInput) -> ModelOutput:
        wave = .25*inp.mixture
        spec = self.stft.forward_stft(inp.mixture)
        aux = {}
        if self.gate is not None:
            aux = {"presence_logits": torch.logit(self.gate)} if self.use_logits else {"presence_gate": self.gate[:, None]}
        return ModelOutput(wave, self.stft.forward_stft(wave), spec, aux=aux)


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("gate_oa", [False, True])
def test_eval_wrapper_mutes_after_oa_and_recomputes_spectrum(logits: bool, gate_oa: bool) -> None:
    evaluation = evaluation_script()
    gate = torch.tensor([.1, .5, .9])
    model = FixedPresenceModel(gate, logits)
    calibrator = PolarOACalibrator(oa_weight=.2, n_fft=64, win_length=64, hop_length=32, presence_gate_oa=gate_oa)
    wrapped = evaluation._CalibratedModel(model, calibrator, presence_mute_threshold=.5)
    inp = ModelInput(torch.randn(3, 321)*.1)
    out = wrapped(inp)
    omega = .2*gate[:, None] if gate_oa else .2
    expected = (1-omega)*(.25*inp.mixture)+omega*inp.mixture
    expected[0] *= 1e-3
    torch.testing.assert_close(out.est_wav, expected, atol=1e-8, rtol=1e-6)
    validate_model_io(inp, out)
    torch.testing.assert_close(out.est_spec, calibrator.stft.forward_stft(out.est_wav), atol=0, rtol=0)
    assert torch.equal(model(inp).est_wav, .25*inp.mixture)


def tiny_eval_config() -> dict:
    cfg = load_config(ROOT / "configs/v3_nearfield_asr_coopt.yaml")
    cfg["model"]["params"].update(n_fft=64, win_length=64, hop_length=32, emb_dim=8,
        n_layers=2, n_heads=2, ffn_hidden_dim=16, cond_dim=8, spk_dim=8, num_speakers=3,
        sese_after_block=0, spk_logit_scale=16., use_final_presence_head=True)
    cfg["data"].update(num_examples=2, segment_sec=.04, rir_backend="numpy_ism",
        scenario_probabilities={"indoor_multi": 0., "indoor_empty": 1., "indoor_single": 0., "outdoor_freefield": 0.})
    return cfg


def test_run_evaluation_final_gate_asr_audio_and_legacy_report(tmp_path: Path) -> None:
    cfg, evaluation = tiny_eval_config(), evaluation_script()
    model = NearfieldMossFLA(**cfg["model"]["params"])
    with torch.no_grad():
        model.final_presence_head[-1].weight.zero_()
        model.final_presence_head[-1].bias.fill_(math.log(.1/.9))
    checkpoint = tmp_path / "v3_1.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    class CaptureASR:
        def __init__(self):
            self.waves = []
        def transcribe(self, wav, sr=16000):
            self.waves.append(wav.copy())
            return "background words" if np.max(np.abs(wav)) > .001 else ""
    mix_asr, raw_asr, gated_asr = CaptureASR(), CaptureASR(), CaptureASR()
    evaluation.run_evaluation(cfg, passthrough=True, device="cpu", max_samples=2, asr_backend=mix_asr)
    baseline = evaluation.run_evaluation(cfg, checkpoint=checkpoint, device="cpu", max_samples=2, asr_backend=raw_asr)
    report = evaluation.run_evaluation(cfg, checkpoint=checkpoint, device="cpu", max_samples=2,
        asr_backend=gated_asr, oa_weight=.2, presence_gate_oa=True, presence_mute_threshold=.5,
        output_json=tmp_path / "report.json")
    assert baseline["evaluation"]["calibration"] == {"oa_weight": 0., "polar_alpha": 1., "polar_gamma": 1.}
    assert report["evaluation"]["calibration"] == {"oa_weight": .2, "polar_alpha": 1., "polar_gamma": 1.,
        "presence_mute_threshold": .5, "presence_gate_oa": True}
    for mixture, raw, gated in zip(mix_asr.waves, raw_asr.waves, gated_asr.waves):
        np.testing.assert_allclose(gated, (.98*raw+.02*mixture)*1e-3, atol=1e-8, rtol=1e-5)
    assert report["asr"]["leaked_utterance_rate"] == 0
    assert baseline["asr"]["leaked_utterance_rate"] > 0
    json.dumps(report, allow_nan=False)


def test_presence_cli_flags_and_missing_gate_fallback(tmp_path: Path) -> None:
    cfg_path, output = tmp_path / "tiny.yaml", tmp_path / "report.json"
    cfg_path.write_text(yaml.safe_dump(tiny_eval_config()), encoding="utf-8")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/eval_benchmark.py"),
        "--config", str(cfg_path), "--passthrough", "--device", "cpu", "--max-samples", "1",
        "--oa-weight", ".2", "--presence-gate-oa", "--presence-mute-threshold", ".5", "--output-json", str(output)],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text())
    assert report["overall"]["num_active"] == 0
    assert report["overall"]["empty_attenuation_db"] == pytest.approx(0., abs=1e-5)
    assert report["evaluation"]["calibration"]["presence_gate_oa"] is True
    assert report["evaluation"]["calibration"]["presence_mute_threshold"] == .5


@pytest.mark.parametrize("threshold", [0., -.5])
def test_nonpositive_mute_threshold_is_disabled(threshold: float) -> None:
    evaluation = evaluation_script()
    model = FixedPresenceModel(torch.tensor([.01]))
    wrapper = evaluation._CalibratedModel(model, PolarOACalibrator(n_fft=64, win_length=64, hop_length=32), threshold)
    inp = ModelInput(torch.randn(1, 321)*.1)
    assert torch.equal(wrapper(inp).est_wav, model(inp).est_wav)


def test_v3_1_full_multitask_loss_and_crc_backward() -> None:
    model = tiny_model(use_final_presence_head=True, spk_logit_scale=16., gradient_checkpointing=True)
    x, target = torch.randn(2, 321)*.1, torch.randn(2, 321)*.1
    target[1] = 0
    batch = {"mixture": x, "target": target, "is_target_active": torch.tensor([True, False]),
        "room_params": torch.randn(2, 3), "room_params_valid": torch.ones(2, dtype=torch.bool),
        "target_speaker_idx": torch.tensor([0, -1]), "interferer": torch.randn_like(x)*.1, "noise": torch.randn_like(x)*.01}
    criterion = V3ASRCoOptLoss(n_fft=64, win_length=64, hop_length=32, inactive_tau=.0001,
        inactive_weight=.5, presence_weight=.5, spk_weight=.25, inactive_presence_weight=3.)
    out = model(ModelInput(x, query_radius=torch.tensor([1.2, 1.7])))
    loss, stats = criterion(out, batch)
    crc = model(ModelInput(x[:1], query_radius=torch.tensor([1.4])))
    total = loss+.1*cross_radius_consistency_loss(out.est_wav[:1], crc.est_wav, target[:1])
    total.backward()
    assert torch.isfinite(total)
    assert stats["loss_room"] > 0 and stats["loss_presence"] > 0 and stats["loss_spk"] > 0
    for name, parameter in model.named_parameters():
        if name == "sese.spk_head.bias":
            assert parameter.grad is None  # Retained legacy state key, unused in cosine mode.
        else:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name


def test_opt_in_presence_wrapper_accepts_causal_v4_spectra() -> None:
    evaluation = evaluation_script()
    model = StreamingNearfieldTSE(n_fft=64, win_length=40, hop_length=10, emb_dim=8,
        n_layers=2, n_heads=2, ffn_hidden_dim=16, cond_dim=8, spk_dim=8, sese_after_block=0).eval()
    calibrator = PolarOACalibrator(oa_weight=.1, n_fft=64, win_length=40, hop_length=10, presence_gate_oa=True)
    wrapper = evaluation._CalibratedModel(model, calibrator, presence_mute_threshold=.5)
    inp = ModelInput(torch.randn(1, 321)*.1)
    with torch.no_grad():
        out = wrapper(inp)
    validate_model_io(inp, out)
    assert out.est_spec.shape == out.mix_spec.shape


def test_v3_1_config_and_unchanged_default_parameter_counts() -> None:
    new = load_config(ROOT / "configs/v3_1_librispeech_4090d.yaml")
    old = load_config(ROOT / "configs/v3_librispeech_4090d.yaml")
    v2 = load_config(ROOT / "configs/v2_librispeech_4090d.yaml")
    assert old["model"] == v2["model"]
    for cfg in (old, v2):
        assert not cfg["model"]["params"].get("use_final_presence_head", False)
        assert cfg["model"]["params"].get("spk_logit_scale", 1.) == 1.
        assert cfg["loss"]["params"]["inactive_tau"] == .01
    for key in ("data", "validation_data", "test_data"):
        assert new[key] == old[key]
    assert new["model"]["params"]["spk_logit_scale"] == 16
    assert new["model"]["params"]["num_speakers"] == 251 and new["model"]["params"]["gradient_checkpointing"]
    assert new["model"]["params"]["use_final_presence_head"]
    assert new["loss"]["params"] == {**old["loss"]["params"], "inactive_tau": .0001,
        "inactive_weight": .5, "presence_weight": .5, "spk_weight": .25, "inactive_presence_weight": 3.}
    assert new["training"]["epochs"] == 60 and new["training"]["batch_size"] == 2 and new["training"]["grad_accum_steps"] == 8
    assert new["training"]["output_dir"] == "checkpoints/v3_1_nearfield_asr_coopt_ls100_e60"
    for model, expected in ((TFLocoformer(), 5032354), (TFMossFLA(), 5593378),
        (NearfieldMossFLA(), 5837415), (NearfieldMossFLA(num_speakers=251), 5853730),
        (StreamingNearfieldTSE(), 2826759), (StreamingNearfieldTSE(temporal_core="causal_gla"), 2793495)):
        assert sum(p.numel() for p in model.parameters()) == expected
    assert sum(p.numel() for p in NearfieldMossFLA(**new["model"]["params"]).parameters()) == 5874339
