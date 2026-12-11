"""CPU building-block, AMP, loss, accumulation, checkpoint and resume tests."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from nearfield_tse.contracts import ModelInput, ModelOutput, validate_model_io
from nearfield_tse.data import NearfieldTSEDataset
from nearfield_tse.losses import ActiveInactiveSDRLoss
from nearfield_tse.models import (ConvSwiGLU, MultiHeadSelfAttention, RMSGroupNorm,
                                  RotaryEmbedding, TFLocoformer)
from nearfield_tse.registry import LOSS_REGISTRY, MODEL_REGISTRY
from nearfield_tse.train import ModelEMA, Trainer, WarmupCosineScheduler
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(43)
    yield
    torch.set_num_threads(previous)


def test_rms_group_norm_and_gradients() -> None:
    norm = RMSGroupNorm(16, 4)
    x = torch.randn(2, 3, 7, 16, requires_grad=True)
    y = norm(x)
    assert y.shape == x.shape and not hasattr(norm, "bias")
    rms = y.reshape(2, 3, 7, 4, 4).square().mean(-1)
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=2e-3, rtol=0)
    torch.testing.assert_close(norm(x * 3), y, atol=2e-3, rtol=1e-3)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(norm.weight.grad).all()
    low_precision = norm(x.detach().bfloat16())
    assert low_precision.dtype == torch.bfloat16 and torch.isfinite(low_precision).all()
    with pytest.raises(ValueError):
        RMSGroupNorm(15, 4)


@pytest.mark.parametrize("kernel", [1, 3, 4, 8])
@pytest.mark.parametrize("length", [1, 2, 7, 16, 65])
def test_conv_swiglu_exact_length(kernel: int, length: int) -> None:
    layer = ConvSwiGLU(16, 32, kernel)
    x = torch.randn(2, length, 16, requires_grad=True)
    out = layer(x)
    assert out.shape == x.shape
    out.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_rope_norm_arbitrary_lengths_and_cache() -> None:
    rope = RotaryEmbedding(8)
    for length in [1, 2, 7, 67, 3, 129]:
        q, k = torch.randn(2, 4, length, 8), torch.randn(2, 4, length, 8)
        q_rot, k_rot = rope(q, k)
        assert (q_rot.norm(dim=-1) - q.norm(dim=-1)).abs().max() < 1e-5
        assert (k_rot.norm(dim=-1) - k.norm(dim=-1)).abs().max() < 1e-5
        torch.testing.assert_close(q_rot[:, :, 0], q[:, :, 0], atol=0, rtol=0)
    assert not rope.state_dict()  # No cached sequence is serialized into checkpoints.
    q = torch.randn(1, 1, 5, 8, dtype=torch.bfloat16)
    assert rope(q, q)[0].dtype == torch.bfloat16
    with pytest.raises(ValueError):
        RotaryEmbedding(7)


def test_attention_matches_manual_sdpa_and_eval_dropout() -> None:
    attn = MultiHeadSelfAttention(16, pos_enc="none", dropout=.4).eval()
    x = torch.randn(2, 7, 16)
    q, k, v = attn.qkv(attn.norm(x)).reshape(2, 7, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
    weights = (q @ k.transpose(-1, -2) / 2).softmax(-1)
    expected = attn.out_proj((weights @ v).transpose(1, 2).reshape(2, 7, 16))
    torch.testing.assert_close(attn(x), expected)
    torch.testing.assert_close(attn(x), attn(x), rtol=0, atol=0)


def test_registry_parameter_counts_and_offline_only() -> None:
    model = MODEL_REGISTRY.build("tf_locoformer")
    count = sum(p.numel() for p in model.parameters())
    assert count == 5_032_354
    assert 4_000_000 < count < 6_500_000
    assert isinstance(LOSS_REGISTRY.build("active_inactive_sdr"), ActiveInactiveSDRLoss)
    with pytest.raises(ValueError, match="offline"):
        TFLocoformer(causal=True)


@pytest.mark.parametrize("pos_enc", ["rope", "none"])
@pytest.mark.parametrize("length", [16000, 16123])
def test_full_model_contract_and_all_parameter_gradients(pos_enc: str, length: int) -> None:
    model = TFLocoformer(emb_dim=16, n_layers=1, ffn_hidden_dim=32, pos_enc=pos_enc)
    inp = ModelInput(torch.randn(1, length) * .1)
    out = model(inp)
    validate_model_io(inp, out)
    out.est_wav.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_model_cpu_autocast_keeps_fft_and_contract_float32() -> None:
    model = TFLocoformer(emb_dim=16, n_layers=1, ffn_hidden_dim=32, macaron=False)
    inp = ModelInput(torch.randn(1, 1001) * .1)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(inp)
    validate_model_io(inp, out)
    assert out.est_spec.dtype == out.mix_spec.dtype == out.est_wav.dtype == torch.float32
    out.est_wav.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def loss_example(active: list[bool], amplitude: float = .3):
    target = torch.randn(len(active), 1001) * .2
    activity = torch.tensor(active)
    target[~activity] = 0
    mixture = target + torch.randn_like(target) * .2
    est = (target + torch.randn_like(target) * amplitude).requires_grad_()
    frontend = TFLocoformer(emb_dim=16, n_layers=1, ffn_hidden_dim=32).stft
    spec = frontend.forward_stft(est)
    out = ModelOutput(est, spec, frontend.forward_stft(mixture))
    return out, {"mixture": mixture, "target": target, "is_target_active": activity}


@pytest.mark.parametrize("active", [[True, False, True], [True, True], [False, False]])
def test_loss_all_activity_subsets_finite_gradients(active: list[bool]) -> None:
    out, batch = loss_example(active)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = ActiveInactiveSDRLoss()(out, batch)
    assert loss.dtype == torch.float32 and loss.ndim == 0 and torch.isfinite(loss)
    assert all(isinstance(value, float) for value in stats.values())
    assert stats["n_active"] == sum(active) and stats["n_inactive"] == len(active) - sum(active)
    loss.backward()
    assert torch.isfinite(out.est_wav.grad).all() and out.est_wav.grad.abs().sum() > 0


def test_loss_exact_formula_improvement_and_zero_floor() -> None:
    out, batch = loss_example([True, False])
    criterion = ActiveInactiveSDRLoss(inactive_weight=2)
    loss, stats = criterion(out, batch)
    target, est, mix = batch["target"], out.est_wav, batch["mixture"]
    a = -10 * torch.log10((target[0].square().sum() + 1e-8) /
        ((target[0] - est[0]).square().sum() + .001 * target[0].square().sum() + 1e-8))
    i = 10 * torch.log10((est[1].square().sum() + 1e-5 * mix[1].square().sum() + 1e-8) /
        (mix[1].square().sum() + 1e-8))
    torch.testing.assert_close(loss, (a + 2*i)/2)
    improved = ModelOutput(est * 0, out.est_spec, out.mix_spec)
    improved.est_wav = batch["target"].clone()
    better_loss, better = criterion(improved, batch)
    assert better_loss < loss and better["loss_active"] < stats["loss_active"]
    assert better["loss_inactive"] < stats["loss_inactive"]
    assert better["loss_active"] == pytest.approx(-30, abs=.001)
    assert better["loss_inactive"] == pytest.approx(-50, abs=.01)
    silent = {**batch, "target": torch.zeros_like(est), "mixture": torch.zeros_like(est),
              "is_target_active": torch.zeros(2, dtype=torch.bool)}
    value, _ = criterion(improved, silent)
    assert torch.isfinite(value)


def test_optional_compressed_magnitude_loss() -> None:
    out, batch = loss_example([True, False])
    criterion = ActiveInactiveSDRLoss(mag_weight=.1)
    loss, _ = criterion(out, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(out.est_wav.grad).all()
    batch["target_spec"] = criterion.stft.forward_stft(batch["target"])
    torch.testing.assert_close(criterion(out, batch)[0], loss)


def config(tmp_path: Path, epochs: int = 2) -> dict:
    cfg = load_config(ROOT / "configs/v0_tf_locoformer.yaml")
    cfg["model"]["params"].update(emb_dim=16, n_layers=1, ffn_hidden_dim=32)
    cfg["data"].update(num_examples=6, segment_sec=.5, rir_backend="numpy_ism")
    cfg["training"].update(epochs=epochs, batch_size=2, grad_accum_steps=2, num_workers=0,
        warmup_steps=1, total_steps=6, val_max_samples=2, precision="fp32", ema_decay=.95,
        output_dir=str(tmp_path), deterministic=True)
    return cfg


def test_two_epoch_training_resume_and_bounded_disk(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    trainer = Trainer(cfg)
    first = trainer.fit()
    assert trainer.epoch == 2 and trainer.global_step == 4
    assert trainer.ema.num_updates == 4
    assert all(row["optimizer_steps"] == 2 and row["train_loss"] is not None for row in first)
    assert {p.name for p in tmp_path.iterdir()} == {"last.pt", "best.pt", "metrics.jsonl"}
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=False)
    assert {"epoch", "global_step", "best_score", "model_state_dict", "ema_state_dict", "optimizer_state_dict",
            "scheduler_state_dict", "scaler_state_dict", "config"} <= checkpoint.keys()
    resumed = Trainer(config(tmp_path, epochs=3))
    resumed.resume(tmp_path / "last.pt")
    assert resumed.scheduler.state_dict() == trainer.scheduler.state_dict()
    assert resumed.best_score == trainer.best_score
    assert resumed.ema.num_updates == 4 and resumed.optimizer.state_dict()["state"]
    resumed.fit()
    assert resumed.epoch == 3 and resumed.global_step == 6 and resumed.ema.num_updates == 6
    assert {p.name for p in tmp_path.iterdir()} == {"last.pt", "best.pt", "metrics.jsonl"}
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [1, 2, 3]
    assert all(torch.isfinite(torch.tensor(row["train_loss"])) for row in rows)
    # Full-state resume must reproduce uninterrupted training, not just counters.
    uninterrupted = Trainer(config(tmp_path / "uninterrupted", epochs=3))
    uninterrupted.fit()
    for name, value in resumed.model.state_dict().items():
        torch.testing.assert_close(value, uninterrupted.model.state_dict()[name], rtol=0, atol=0)


def test_accumulation_matches_large_batch_with_partial_tail(tmp_path: Path) -> None:
    small = config(tmp_path / "accumulated")
    small["training"].update(warmup_steps=0, ema_decay=0)
    small["data"].update(num_examples=5, segment_sec=.125)
    large = deepcopy(small)
    large["training"].update(batch_size=4, grad_accum_steps=1, output_dir=str(tmp_path / "large"))
    accumulated, baseline = Trainer(small, device="cpu"), Trainer(large, device="cpu")
    accumulated.train_epoch(0)
    baseline.train_epoch(0)
    assert accumulated.global_step == baseline.global_step == 2
    for a, b in zip(accumulated.model.parameters(), baseline.model.parameters()):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)


def test_nonfinite_loss_and_gradients_skip_updates(tmp_path: Path, caplog) -> None:
    trainer = Trainer(config(tmp_path))
    calls = 0
    def bad_loss(module, args, result):
        nonlocal calls
        calls += 1
        return (result[0] * float("nan"), result[1]) if calls == 1 else result
    hook = trainer.loss_fn.register_forward_hook(bad_loss)
    summary = trainer.train_epoch(0)
    hook.remove()
    assert summary["skipped_steps"] == 1 and trainer.global_step == 1
    assert "non-finite loss" in caplog.text
    first = next(trainer.model.parameters())
    calls = 0
    def bad_grad(grad):
        nonlocal calls
        calls += 1
        return grad * float("nan") if calls == 1 else grad
    hook = first.register_hook(bad_grad)
    summary = trainer.train_epoch(1)
    hook.remove()
    assert summary["skipped_steps"] == 1 and trainer.global_step == 2
    assert "non-finite gradients" in caplog.text
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())
    assert trainer.ema.num_updates == trainer.global_step == trainer.scheduler.last_epoch


def test_ema_roundtrip_and_restore_after_exception() -> None:
    model = torch.nn.Linear(3, 2)
    ema = ModelEMA(model, decay=.5)
    old = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(2)
    ema.update(model)
    torch.testing.assert_close(ema.shadow["weight"], old + 1)
    restored = ModelEMA(model, .9)
    restored.load_state_dict(ema.state_dict())
    current = model.weight.detach().clone()
    with pytest.raises(RuntimeError):
        with restored.average_parameters(model):
            torch.testing.assert_close(model.weight, old + 1)
            raise RuntimeError("test restore")
    torch.testing.assert_close(model.weight, current)


def test_validation_uses_ema_and_inactive_loss_fallback(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    cfg["data"]["scenario_probabilities"] = {"indoor_multi": 0., "indoor_empty": 1., "indoor_single": 0., "outdoor_freefield": 0.}
    trainer = Trainer(cfg)
    with torch.no_grad():
        next(trainer.model.parameters()).add_(.1)
    original = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    expected = trainer.ema.shadow
    def fake_evaluator(model, *args, **kwargs):
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, expected[key])
        return {"overall": {"si_sdri_db": None}}
    trainer.evaluator.evaluate_model = fake_evaluator
    loss, score = trainer.validate()
    assert score == -loss and trainer.model.training
    for key, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, original[key])


def test_atomic_checkpoint_keeps_previous_file_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = Trainer(config(tmp_path))
    trainer._checkpoint("last.pt")
    before = (tmp_path / "last.pt").read_bytes()
    def failed_replace(*args):
        raise OSError("simulated disk replacement failure")
    monkeypatch.setattr("nearfield_tse.train.os.replace", failed_replace)
    with pytest.raises(OSError):
        trainer._checkpoint("last.pt")
    assert (tmp_path / "last.pt").read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_scheduler_warmup_cosine_and_cpu_precision_fallback(tmp_path: Path, caplog) -> None:
    parameter = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([parameter], lr=.01)
    scheduler = WarmupCosineScheduler(opt, 2, 6, .001)
    rates = []
    for _ in range(6):
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    assert rates[:2] == pytest.approx([.005, .01])
    assert rates[-1] == pytest.approx(.001)
    assert all(a >= b for a, b in zip(rates[2:], rates[3:]))
    cfg = config(tmp_path)
    cfg["training"]["precision"] = "bf16"
    trainer = Trainer(cfg, device="cpu")
    assert trainer.precision == "fp32" and not trainer.scaler.is_enabled()
    assert "CPU trainer uses fp32" in caplog.text


def test_cli_smoke_and_config_overrides(tmp_path: Path) -> None:
    overrides = ["model.params.emb_dim=16", "model.params.n_layers=1", "model.params.ffn_hidden_dim=32",
        "model.params.n_fft=64", "model.params.win_length=64", "model.params.hop_length=32",
        "data.num_examples=2", "data.segment_sec=0.04", "data.rir_backend=numpy_ism", "training.epochs=1",
        "training.batch_size=2", "training.grad_accum_steps=1", "training.num_workers=0",
        "training.val_max_samples=1", "training.warmup_steps=0", "training.precision=fp32"]
    command = [sys.executable, "-B", str(ROOT / "scripts/train.py"), "--device", "cpu", "--output-dir",
               str(tmp_path), "--override", *overrides]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "last.pt").is_file() and (tmp_path / "best.pt").is_file()
    assert load_config(ROOT / "configs/v0_tf_locoformer.yaml", ["training.lr=1e-4"])["training"]["lr"] == 1e-4
