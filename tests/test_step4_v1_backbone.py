"""Deterministic CPU proofs of local/linear attention, ablations and integration."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from nearfield_tse.contracts import ModelInput, validate_model_io
from nearfield_tse.models import (ConvGate, GatedFocusedLinearAttention, MossFLAPath,
    MultiHeadSelfAttention, SlidingWindowLocalMHSA, TFLocoformer, TFLocoformerBlock,
    TFMossFLA, TFMossFLABlock)
from nearfield_tse.registry import MODEL_REGISTRY
from nearfield_tse.train import Trainer
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.manual_seed(104)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


def assert_gradients(module: nn.Module) -> None:
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("window", [1, 3, 7])
@pytest.mark.parametrize("length", [1, 2, 5, 17])
def test_local_matches_dense_banded_reference(window: int, length: int) -> None:
    layer = SlidingWindowLocalMHSA(16, 4, window).eval()
    x = torch.randn(2, length, 16, requires_grad=True)
    q, k, v = layer.qkv(layer.norm(x)).reshape(2, length, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
    scores = (q @ k.transpose(-1, -2)) / 2
    position = torch.arange(length)
    valid = (position[:, None] - position[None, :]).abs() <= window // 2
    weights = scores.masked_fill(~valid, float("-inf")).softmax(-1)
    expected = layer.out_proj((weights @ v).transpose(1, 2).reshape(2, length, 16))
    actual = layer(x)
    assert (actual - expected).abs().max().item() < 1e-5
    # Compare the Jacobian too, including padding boundaries and window=1.
    actual_grad = torch.autograd.grad(actual.square().mean(), x, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.square().mean(), x, retain_graph=True)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-4)
    actual.square().mean().backward()
    assert_gradients(layer)


def test_local_strict_window_support_and_eval_dropout() -> None:
    layer = SlidingWindowLocalMHSA(16, window_size=3, dropout=.4).eval()
    x1 = torch.randn(1, 17, 16)
    x2 = x1.clone()
    x2[:, 10:] += torch.randn_like(x2[:, 10:])
    assert torch.equal(layer(x1)[:, :9], layer(x2)[:, :9])
    assert torch.equal(layer(x1), layer(x1))
    assert not torch.equal(layer(x1)[:, 10:], layer(x2)[:, 10:])


class OperationGuard(TorchDispatchMode):
    """Observe every ATen result, including temporaries not saved for backward."""

    def __init__(self, sequence_length: int | None = None) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.bmm_dtypes = []
        self.sum_dtypes = []
        self.largest_tensor = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        def inspect(value):
            if isinstance(value, torch.Tensor):
                self.largest_tensor = max(self.largest_tensor, value.numel())
                if self.sequence_length is not None:
                    assert sum(d >= self.sequence_length for d in value.shape) < 2, (func, value.shape)
                if str(func) == "aten.bmm.default":
                    self.bmm_dtypes.append(value.dtype)
                if str(func) == "aten.sum.dim_IntList" and args[0].ndim == 4:
                    self.sum_dtypes.append(value.dtype)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    inspect(item)
        inspect(output)
        return output


@pytest.mark.parametrize("kind", ["local", "focused"])
def test_attention_bf16_with_float32_reductions(kind: str) -> None:
    layer = SlidingWindowLocalMHSA(16) if kind == "local" else GatedFocusedLinearAttention(16)
    x = torch.randn(2, 17, 16, requires_grad=True)
    with OperationGuard() as operations, torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    dtypes = operations.sum_dtypes if kind == "local" else operations.bmm_dtypes
    assert dtypes and all(dtype == torch.float32 for dtype in dtypes)
    out.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert_gradients(layer)


@pytest.mark.parametrize("length", [1, 2, 5, 17])
@pytest.mark.parametrize("factor", [1., 3.])
def test_focused_matches_dense_normalized_kernel(length: int, factor: float) -> None:
    layer = GatedFocusedLinearAttention(16, focusing_factor=factor).eval()
    x = torch.randn(2, length, 16)
    h = layer.norm(x)
    q, k, v = layer.qkv(h).reshape(2, length, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
    weights = layer._focus(q) @ layer._focus(k).transpose(-1, -2)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(layer.eps)
    linear = (weights @ v).transpose(1, 2).reshape(2, length, 16)
    dwc = layer.dwc(v.transpose(1, 2).reshape(2, length, 16).transpose(1, 2)).transpose(1, 2)
    expected = layer.out_proj((linear + dwc) * F.silu(layer.gate_proj(h)))
    assert (layer(x) - expected).abs().max().item() < 1e-5


@pytest.mark.parametrize("input_kind", ["zero", "negative_kernel"])
@pytest.mark.parametrize("amp", [False, True])
def test_focused_zero_and_negative_kernel_gradients(input_kind: str, amp: bool) -> None:
    layer = GatedFocusedLinearAttention(16)
    if input_kind == "negative_kernel":
        with torch.no_grad():
            layer.qkv.weight[:32].zero_()
            layer.qkv.bias[:32].fill_(-1)
    x = (torch.zeros(2, 5, 16) if input_kind == "zero" else -torch.ones(2, 5, 16)).requires_grad_()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        out = layer(x)
    assert torch.isfinite(out).all()
    out.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert_gradients(layer)
    # Explicitly force phi's input to zero/negative; no reliance on random bias.
    for fill in [0., -1.]:
        t = torch.full((1, 4, 5, 4), fill, requires_grad=True)
        focused = layer._focus(t)
        assert torch.count_nonzero(focused) == 0
        focused.sum().backward()
        assert torch.isfinite(t.grad).all()


def test_normalization_prevents_sequence_length_amplification() -> None:
    layer = GatedFocusedLinearAttention(16).eval()
    with torch.no_grad():
        layer.qkv.weight[:32].zero_()
        layer.qkv.bias[:32].fill_(1)
        layer.dwc.weight.zero_()
        layer.dwc.bias.zero_()
    token = torch.randn(1, 1, 16)
    reference = layer(token)
    for length in [17, 2000]:
        torch.testing.assert_close(layer(token.expand(1, length, 16)), reference.expand(1, length, 16), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["local", "focused"])
def test_30_second_sequence_and_linear_saved_activation_scaling(kind: str) -> None:
    layer = SlidingWindowLocalMHSA(16, window_size=21) if kind == "local" else GatedFocusedLinearAttention(16)
    saved_totals = []
    for length in [1000, 2000]:
        layer.zero_grad(set_to_none=True)
        x = torch.randn(1, length, 16, requires_grad=True)
        saved = []
        def pack(tensor):
            saved.append(tensor.numel())
            return tensor
        with OperationGuard(length) as operations, torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
            out = layer(x)
            loss = out.square().mean()
        assert out.shape == x.shape and torch.isfinite(out).all()
        loss.backward()
        assert_gradients(layer)
        assert torch.isfinite(x.grad).all()
        assert operations.largest_tensor <= 1 * length * 16 * 21
        saved_totals.append(sum(saved))
    # Doubling T doubles stored activations (plus fixed-size projection weights).
    assert 1.8 < saved_totals[1] / saved_totals[0] < 2.1


def test_conv_gate_and_macaron_topology() -> None:
    layer = ConvGate(16)
    x = torch.randn(2, 7, 16)
    torch.testing.assert_close(layer(x), x * F.silu(layer.conv(x.transpose(1, 2)).transpose(1, 2)))
    path = MossFLAPath(16, hidden_dim=32)
    events = []
    class Scale(nn.Module):
        def __init__(self, name, factor):
            super().__init__()
            self.name, self.factor = name, factor
        def forward(self, value):
            events.append(self.name)
            return value * self.factor
    path.ffn1, path.local_attn, path.conv_gate = Scale("ffn1", 2), Scale("local", 3), Scale("gate", 4)
    path.global_attn, path.ffn2 = Scale("global", 5), Scale("ffn2", 6)
    torch.testing.assert_close(path(x), x * 624, atol=.001, rtol=1e-6)
    assert events == ["ffn1", "local", "gate", "global", "ffn2"]


def test_registry_parameter_counts_and_v0_forward_reuse() -> None:
    small = MODEL_REGISTRY.build("tf_moss_fla")
    count = sum(p.numel() for p in small.parameters())
    assert count == 5_593_378 and 5_200_000 < count < 6_200_000
    medium = TFMossFLA(emb_dim=128, n_layers=6, ffn_hidden_dim=384)
    assert sum(p.numel() for p in medium.parameters()) == 16_470_146
    assert sum(p.numel() for p in TFLocoformer().parameters()) == 5_032_354
    tiny = TFMossFLA(emb_dim=16, n_layers=1, ffn_hidden_dim=32).eval()
    inp = ModelInput(torch.randn(1, 1001)*.1)
    with torch.no_grad():
        expected, actual = TFLocoformer.forward(tiny, inp), tiny(inp)
    for name in ("est_wav", "est_spec", "mix_spec"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), atol=0, rtol=0)
    assert TFMossFLABlock.forward is TFLocoformerBlock.forward


ABLATIONS = [{}, {"use_conv_gate": False}, {"use_local_attn": False}, {"temporal_global_type": "mhsa"}]


@pytest.mark.parametrize("ablation", ABLATIONS, ids=["full", "no_gate", "no_local", "temporal_mhsa"])
@pytest.mark.parametrize("length", [16000, 16123])
def test_model_ablations_contract_and_all_parameter_gradients(ablation: dict, length: int) -> None:
    model = TFMossFLA(emb_dim=16, n_layers=1, ffn_hidden_dim=32, **ablation)
    inp = ModelInput(torch.randn(1, length) * .1)
    out = model(inp)
    validate_model_io(inp, out)
    out.est_wav.square().mean().backward()
    assert_gradients(model)
    freq, time = model.blocks[0].freq_path, model.blocks[0].time_path
    assert isinstance(freq.global_attn, MultiHeadSelfAttention)
    assert isinstance(time.global_attn, MultiHeadSelfAttention if ablation.get("temporal_global_type") == "mhsa" else GatedFocusedLinearAttention)
    for path in [freq, time]:
        assert (path.local_attn is not None) == ablation.get("use_local_attn", True)
        assert (path.conv_gate is not None) == (ablation.get("use_local_attn", True) and ablation.get("use_conv_gate", True))


def test_12_second_model_extrapolation_with_backward() -> None:
    model = TFMossFLA(emb_dim=8, n_heads=2, n_layers=1, ffn_hidden_dim=16)
    inp = ModelInput(torch.randn(1, 16000 * 12) * .1)
    out = model(inp)
    validate_model_io(inp, out)
    out.est_wav.square().mean().backward()
    assert_gradients(model)


def test_model_cpu_bf16_fft_boundary_and_optional_modes() -> None:
    model = TFMossFLA(emb_dim=16, n_layers=1, ffn_hidden_dim=32, macaron=False,
                     pos_enc="rope", freq_global_type="gated_fla")
    inp = ModelInput(torch.randn(1, 1001) * .1)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(inp)
    validate_model_io(inp, out)
    out.est_wav.square().mean().backward()
    assert_gradients(model)


def test_no_local_no_gate_mhsa_is_exactly_v0_nope() -> None:
    args = dict(emb_dim=16, n_layers=1, ffn_hidden_dim=32, pos_enc="none")
    v0 = TFLocoformer(**args).eval()
    v1 = TFMossFLA(**args, use_local_attn=False, use_conv_gate=False, temporal_global_type="mhsa").eval()
    v1.load_state_dict({key.replace(".attn.", ".global_attn."): value for key, value in v0.state_dict().items()})
    inp = ModelInput(torch.randn(1, 1001))
    with torch.no_grad():
        torch.testing.assert_close(v1(inp).est_wav, v0(inp).est_wav, rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [
    {"causal": True}, {"freq_window_size": 2}, {"time_window_size": 0},
    {"temporal_global_type": "unknown"}, {"freq_global_type": "unknown"},
    {"conv_gate_kernel": 4}, {"fla_dwc_kernel_size": 2}, {"pos_enc": "unknown"},
    {"fla_focusing_factor": .5},
])
def test_invalid_model_configuration(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TFMossFLA(emb_dim=16, n_layers=1, ffn_hidden_dim=32, **kwargs)


@pytest.mark.parametrize("window", [0, 2, -1, True])
def test_invalid_standalone_windows(window) -> None:
    with pytest.raises(ValueError):
        SlidingWindowLocalMHSA(16, window_size=window)


def test_controlled_config_and_trainer_smoke(tmp_path: Path) -> None:
    v0 = load_config(ROOT / "configs/v0_tf_locoformer.yaml")
    v1 = load_config(ROOT / "configs/v1_tf_moss_fla.yaml")
    assert v0["loss"] == v1["loss"]
    assert v0["stft"] == v1["stft"] and v0["data"] == v1["data"] and v0["seed"] == v1["seed"]
    assert {k: v for k, v in v0["training"].items() if k != "output_dir"} == {k: v for k, v in v1["training"].items() if k != "output_dir"}
    assert all(v == v1["model"]["params"][k] for k, v in v0["model"]["params"].items() if k != "pos_enc")
    v1["model"]["params"].update(emb_dim=16, n_layers=1, ffn_hidden_dim=32)
    v1["data"].update(num_examples=6, segment_sec=.5, rir_backend="numpy_ism")
    v1["training"].update(epochs=1, batch_size=2, grad_accum_steps=2, num_workers=0,
        precision="fp32", warmup_steps=0, val_max_samples=2, ema_decay=.95,
        output_dir=str(tmp_path), deterministic=True)
    trainer = Trainer(v1, device="cpu")
    summary = trainer.fit()[0]
    assert summary["global_step"] == 2 and summary["skipped_steps"] == 0
    assert torch.isfinite(torch.tensor(summary["train_loss"]))
    assert summary["val_score"] is not None  # Includes Golden evaluator integration.
    assert {path.name for path in tmp_path.iterdir()} == {"last.pt", "best.pt", "metrics.jsonl"}
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert row["epoch"] == 1 and row["global_step"] == 2
