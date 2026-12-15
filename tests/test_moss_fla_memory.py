"""Lossless local attention storage and activation-checkpoint regressions."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from nearfield_tse.contracts import ModelInput, validate_model_io
from nearfield_tse.losses import V3ASRCoOptLoss, cross_radius_consistency_loss
from nearfield_tse.models import NearfieldMossFLA, SlidingWindowLocalMHSA, TFLocoformer, TFMossFLA
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(119)
    yield
    torch.set_num_threads(previous)


def reference_unfold(layer: SlidingWindowLocalMHSA, x: torch.Tensor,
                     legacy_cast_after_unfold: bool = False) -> torch.Tensor:
    """5D float32 reference; legacy cast boundary is only for the memory audit.

    Cast before padding for mathematical/gradient comparison: overlapping
    gradients must accumulate in float32 in both implementations. The legacy
    bf16 unfold accumulates them in bf16 before its cast-backward boundary.
    """
    n, s, d = x.shape
    q, k, v = layer.qkv(layer.norm(x)).reshape(n, s, 3, layer.num_heads, layer.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    if not legacy_cast_after_unfold:
        q, k, v = q.float(), k.float(), v.float()
    radius = layer.window_size//2
    keys = F.pad(k, (0, 0, radius, radius)).unfold(-2, layer.window_size, 1).transpose(-1, -2)
    values = F.pad(v, (0, 0, radius, radius)).unfold(-2, layer.window_size, 1).transpose(-1, -2)
    valid = F.pad(torch.ones(1, 1, s, dtype=torch.bool), (radius, radius), value=False).unfold(-1, layer.window_size, 1)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        scores = (q.float().unsqueeze(-2) @ keys.float().transpose(-1, -2)).squeeze(-2)/layer.head_dim**.5
        weights = layer.attn_drop(scores.masked_fill(~valid, float("-inf")).softmax(-1))
        attended = (weights.unsqueeze(-2) @ values.float()).squeeze(-2).to(x.dtype)
    return layer.out_proj(attended.transpose(1, 2).reshape(n, s, d))


class NoExpandedWindows(TorchDispatchMode):
    """Check every ATen result in forward AND backward, including temporaries."""

    def __init__(self, length: int, window: int, head_dim: int) -> None:
        super().__init__()
        self.window_shape = (length, window, head_dim)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        def inspect(value):
            if isinstance(value, torch.Tensor):
                assert not (value.ndim == 5 and tuple(value.shape[-3:]) == self.window_shape), (func, value.shape)
                if self.window_shape[0] > 21:
                    assert tuple(value.shape[-2:]) != (self.window_shape[0],)*2, (func, value.shape)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    inspect(item)
        inspect(output)
        return output


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("length,window", [(1, 1), (1, 7), (2, 3), (5, 7), (17, 3), (33, 21)])
def test_offset_attention_matches_unfold_outputs_and_all_gradients(amp: bool, length: int, window: int) -> None:
    layer = SlidingWindowLocalMHSA(16, window_size=window)
    reference = deepcopy(layer)
    x = torch.randn(2, length, 16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        with NoExpandedWindows(length, window, 4):
            actual = layer(x)
        expected = reference_unfold(reference, ref_x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    with NoExpandedWindows(length, window, 4):
        actual.float().square().mean().backward()
    expected.float().square().mean().backward()
    torch.testing.assert_close(x.grad, ref_x.grad, atol=1e-5, rtol=0)
    for (name, parameter), (ref_name, ref_parameter) in zip(layer.named_parameters(), reference.named_parameters()):
        assert name == ref_name
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, atol=1e-5, rtol=0, msg=name)


def saved_activation_bytes(module, run):
    parameter_storages = {p.untyped_storage().data_ptr() for p in module.parameters()}
    storages = {}
    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in parameter_storages:
            storages[storage.data_ptr()] = storage.nbytes()
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = run()
    output.float().square().mean().backward()
    return sum(storages.values())


def test_offsets_retain_shared_storage_instead_of_float32_window_copies() -> None:
    layer = SlidingWindowLocalMHSA(16, window_size=21)
    reference = deepcopy(layer)
    x = torch.randn(2, 257, 16, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with NoExpandedWindows(257, 21, 4):
            actual_bytes = saved_activation_bytes(layer, lambda: layer(x))
        old_bytes = saved_activation_bytes(reference, lambda: reference_unfold(reference,
            x.detach().clone().requires_grad_(), legacy_cast_after_unfold=True))
    assert actual_bytes < old_bytes*.5


def tiny_model(model_type, checkpointing: bool, dropout: float = 0.):
    kwargs = dict(n_fft=64, win_length=64, hop_length=32, emb_dim=16, n_layers=2,
                  ffn_hidden_dim=32, dropout=dropout, gradient_checkpointing=checkpointing)
    if model_type is NearfieldMossFLA:
        kwargs.update(cond_dim=16, spk_dim=16, num_speakers=3, sese_after_block=0)
    return model_type(**kwargs)


@pytest.mark.parametrize("model_type", [TFMossFLA, NearfieldMossFLA])
@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("dropout", [0., .2])
def test_checkpoint_output_and_gradients_with_v3_loss_and_crc(model_type, amp: bool, dropout: float) -> None:
    plain = tiny_model(model_type, False, dropout)
    if model_type is NearfieldMossFLA:
        # Ensure conditioning gradients are exercised, not hidden behind zero FiLM.
        with torch.no_grad():
            for film in plain.films:
                film.proj.weight.normal_(0, .02)
    checked = tiny_model(model_type, True, dropout)
    checked.load_state_dict(plain.state_dict(), strict=True)
    assert checked.state_dict().keys() == plain.state_dict().keys()
    assert not any("gradient_checkpointing" in key for key in checked.state_dict())
    mixture = torch.randn(2, 321)*.1
    target = torch.randn_like(mixture)*.1
    target[1] = 0
    batch = {"mixture": mixture, "target": target, "interferer": torch.randn_like(mixture)*.05,
             "noise": torch.randn_like(mixture)*.01, "is_target_active": torch.tensor([True, False]),
             "room_params": torch.randn(2, 3), "room_params_valid": torch.tensor([True, False]),
             "target_speaker_idx": torch.tensor([0, -1])}
    criterion = V3ASRCoOptLoss(n_fft=64, win_length=64, hop_length=32)
    results, rng_states = [], []
    for model in (plain, checked):
        x = mixture.clone().requires_grad_()
        radius = torch.tensor([1.3, 1.7], requires_grad=True)
        inp = ModelInput(x, query_radius=radius)
        torch.manual_seed(1701)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            out = model(inp)
            loss, _ = criterion(out, batch)
            crc_out = model(ModelInput(x[:1], query_radius=torch.tensor([1.5])))
            loss = loss+.1*cross_radius_consistency_loss(out.est_wav[:1], crc_out.est_wav, target[:1])
        validate_model_io(inp, out)
        loss.backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        results.append((out, loss.detach(), x.grad, radius.grad))
        rng_states.append(torch.get_rng_state())
    a, b = results
    for key in ("est_wav", "est_spec", "mix_spec"):
        torch.testing.assert_close(getattr(a[0], key), getattr(b[0], key), atol=1e-5, rtol=0)
    for key in a[0].aux:
        torch.testing.assert_close(a[0].aux[key], b[0].aux[key], atol=1e-5, rtol=0)
    torch.testing.assert_close(a[1], b[1], atol=1e-5, rtol=0)
    torch.testing.assert_close(a[2], b[2], atol=1e-5, rtol=0)
    if model_type is NearfieldMossFLA:
        torch.testing.assert_close(a[3], b[3], atol=1e-5, rtol=0)
        assert a[3].abs().sum() > 0
    for (name, parameter), (_, other) in zip(plain.named_parameters(), checked.named_parameters()):
        torch.testing.assert_close(parameter.grad, other.grad, atol=1e-5, rtol=0, msg=name)
    assert torch.equal(rng_states[0], rng_states[1])  # Recompute must not advance dropout RNG.


@pytest.mark.parametrize("model_type", [TFMossFLA, NearfieldMossFLA])
def test_checkpoint_only_runs_in_training_with_gradients(model_type, monkeypatch) -> None:
    model = tiny_model(model_type, True)
    calls = []
    real_checkpoint = torch.utils.checkpoint.checkpoint
    def capture(function, *args, **kwargs):
        calls.append((function, kwargs))
        return real_checkpoint(function, *args, **kwargs)
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", capture)
    inp = ModelInput(torch.randn(1, 321)*.1)
    model.eval()(inp)
    with torch.no_grad():
        model.train()(inp)
    assert not calls
    model(inp).est_wav.square().mean().backward()
    assert [block for block, _ in calls] == list(model.blocks)
    assert all(kwargs["use_reentrant"] is False for _, kwargs in calls)


@pytest.mark.parametrize("model_type", [TFMossFLA, NearfieldMossFLA])
def test_checkpoint_reduces_saved_activations(model_type) -> None:
    plain = tiny_model(model_type, False)
    checked = tiny_model(model_type, True)
    checked.load_state_dict(plain.state_dict(), strict=True)
    inp = ModelInput(torch.randn(2, 1025)*.1)
    before = saved_activation_bytes(plain, lambda: plain(inp).est_wav)
    after = saved_activation_bytes(checked, lambda: checked(inp).est_wav)
    assert after < before*.5


def test_checkpoint_defaults_server_flags_and_model_parity() -> None:
    for name, model_type in (("v1_tf_moss_fla", TFMossFLA), ("v2_nearfield_moss_fla", NearfieldMossFLA),
                             ("v3_nearfield_asr_coopt", NearfieldMossFLA)):
        cfg = load_config(ROOT / f"configs/{name}.yaml")
        assert not cfg["model"]["params"].get("gradient_checkpointing", False)
        assert not model_type().gradient_checkpointing
    v2, v3 = [load_config(ROOT / f"configs/v{i}_librispeech_4090d.yaml") for i in (2, 3)]
    assert v2["model"] == v3["model"]
    for version in (1, 2, 3):
        cfg = load_config(ROOT / f"configs/v{version}_librispeech_4090d.yaml")
        assert cfg["model"]["params"]["gradient_checkpointing"] is True
