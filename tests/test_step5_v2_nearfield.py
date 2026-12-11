"""Deterministic CPU coverage of V2 conditioning and training hardening."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import AudioMeta, ModelInput, ModelOutput, validate_model_io
from nearfield_tse.data import NearfieldTSEDataset, collate_tse_batch
from nearfield_tse.losses import ActiveInactiveSDRLoss, NearfieldMultiTaskLoss, cross_radius_consistency_loss
from nearfield_tse.models import (BlindRoomEncoder, ConfidenceGatedSESE, ContinuousRadiusEncoder,
                                  FiLMModulator, NearfieldMossFLA, TFLocoformer, TFMossFLA)
from nearfield_tse.registry import LOSS_REGISTRY, MODEL_REGISTRY
from nearfield_tse.stft import STFTFrontend
from nearfield_tse.train import ModelEMA, Trainer, _LossAverages, sample_consistent_radius
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("indoor_multi", "indoor_empty", "indoor_single", "outdoor_freefield")


@pytest.fixture(autouse=True)
def deterministic_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(53)
    yield
    torch.set_num_threads(previous)


def all_finite_gradients(module: nn.Module) -> None:
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def tiny_model(**kwargs) -> NearfieldMossFLA:
    return NearfieldMossFLA(**{**dict(emb_dim=16, n_layers=2, ffn_hidden_dim=32,
        cond_dim=16, spk_dim=16, sese_after_block=0), **kwargs})


def test_film_identity_and_staged_condition_gradients() -> None:
    film = FiLMModulator(12, 8)
    x, cond = torch.randn(2, 8, 5, 7, requires_grad=True), torch.randn(2, 12, requires_grad=True)
    y = film(x, cond)
    assert torch.equal(y, x)
    y.square().mean().backward()
    assert x.grad.abs().sum() > 0 and film.proj.weight.grad.abs().sum() > 0
    # Exact identity through a zero projection mathematically has zero condition
    # derivative. After its first update, gradients reach the encoders normally.
    assert torch.equal(cond.grad, torch.zeros_like(cond))
    torch.optim.SGD(film.parameters(), lr=.1).step()
    film.zero_grad(set_to_none=True)
    cond.grad = None
    film(x, cond).square().mean().backward()
    assert cond.grad.abs().sum() > 0 and torch.isfinite(cond.grad).all()
    all_finite_gradients(film)


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("shape", [(2, 2, 257, 63), (1, 2, 3, 1)])
def test_blind_room_encoder_shapes_amp_and_gradients(autocast: bool, shape: tuple) -> None:
    encoder = BlindRoomEncoder(16)
    spec = torch.randn(shape, requires_grad=True)
    with torch.amp.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
        emb, pred = encoder(spec)
    assert emb.shape == (shape[0], 16) and pred.shape == (shape[0], 3)
    assert emb.dtype == pred.dtype == torch.float32
    assert torch.isfinite(emb).all() and torch.isfinite(pred).all()
    (emb.square().mean() + pred.square().mean()).backward()
    assert torch.isfinite(spec.grad).all()
    all_finite_gradients(encoder)


@pytest.mark.parametrize("autocast", [False, True])
def test_radius_encoder_continuity_and_gradients(autocast: bool) -> None:
    encoder = ContinuousRadiusEncoder(16)
    radius = torch.tensor([.3, 1.5, 2.5], requires_grad=True)
    with torch.amp.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
        emb = encoder(radius)
    assert emb.shape == (3, 16) and emb.dtype == torch.float32
    emb.square().mean().backward()
    assert radius.grad.abs().sum() > 0 and torch.isfinite(radius.grad).all()
    all_finite_gradients(encoder)
    torch.testing.assert_close(encoder(radius.detach()), encoder(radius.detach()+1e-6), atol=2e-4, rtol=1e-3)
    assert torch.isfinite(encoder(torch.tensor([1e-30, 1e30]))).all()


@pytest.mark.parametrize("values", [[0.], [-1.], [float("nan")], [float("inf")], [[1.]]])
def test_radius_encoder_rejects_invalid_input(values) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        ContinuousRadiusEncoder()(torch.tensor(values))


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("num_speakers", [0, 7])
def test_sese_shapes_amp_training_only_classifier_and_gradients(autocast: bool, num_speakers: int) -> None:
    sese = ConfidenceGatedSESE(16, 12, num_speakers)
    x = torch.randn(2, 16, 17, 9, requires_grad=True)
    with torch.amp.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
        aux = sese(x)
    assert aux["frame_logits"].shape == (2, 9)
    assert aux["presence_logits"].shape == (2,) and aux["presence_gate"].shape == (2, 1)
    assert aux["spk_emb"].shape == aux["gated_spk"].shape == (2, 12)
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in aux.values())
    torch.testing.assert_close(aux["spk_emb"].norm(dim=-1), torch.ones(2), atol=1e-5, rtol=0)
    assert ("spk_logits" in aux) == bool(num_speakers)
    sum(v.square().mean() for v in aux.values()).backward()
    all_finite_gradients(sese)
    assert torch.isfinite(x.grad).all()
    assert "spk_logits" not in sese.eval()(x.detach())


def test_sese_empty_target_suppression_and_zero_confidence_safety() -> None:
    sese = ConfidenceGatedSESE(16, 12)
    with torch.no_grad():
        sese.presence_head[-1].weight.zero_()
        sese.presence_head[-1].bias.fill_(-100.)
        sese.conf_head.weight.zero_()
        sese.conf_head.bias.fill_(-100.)
    x = torch.zeros(1, 16, 1, 1, requires_grad=True)
    aux = sese(x)
    assert aux["presence_gate"].max() < 1e-30
    assert aux["gated_spk"].abs().max() < 1e-30
    sum(value.square().mean() for value in aux.values()).backward()
    all_finite_gradients(sese)


def test_registry_exact_parameter_counts_and_legacy_defaults() -> None:
    assert sum(p.numel() for p in TFLocoformer().parameters()) == 5_032_354
    assert sum(p.numel() for p in TFMossFLA().parameters()) == 5_593_378
    model = MODEL_REGISTRY.build("nearfield_moss_fla")
    assert isinstance(model, NearfieldMossFLA)
    assert sum(p.numel() for p in model.parameters()) == 5_837_415
    assert sum(p.numel() for p in NearfieldMossFLA(num_speakers=251).parameters()) == 5_853_730
    assert isinstance(LOSS_REGISTRY.build("v2_nearfield_multitask"), NearfieldMultiTaskLoss)
    old = ActiveInactiveSDRLoss()
    assert old.inactive_tau == 1e-5 and old.inactive_weight == 1 and old.mag_weight == 0


@pytest.mark.parametrize("length", [16000, 16123])
@pytest.mark.parametrize("autocast", [False, True])
def test_full_model_contract_fft_amp_and_all_gradients(length: int, autocast: bool) -> None:
    model = tiny_model(num_speakers=7)
    inp = ModelInput(torch.randn(1, length)*.1, query_radius=torch.tensor([1.4]))
    with torch.amp.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
        out = model(inp)
    validate_model_io(inp, out)
    assert out.est_wav.dtype == out.est_spec.dtype == out.mix_spec.dtype == torch.float32
    assert all(value.dtype == torch.float32 for value in out.aux.values())
    (out.est_wav.square().mean()+sum(v.square().mean() for v in out.aux.values())).backward()
    all_finite_gradients(model)


@pytest.mark.parametrize("room,radius,sese", list(itertools.product([False, True], repeat=3)))
def test_all_conditioning_ablations_and_default_radius(room: bool, radius: bool, sese: bool) -> None:
    model = tiny_model(use_room_branch=room, use_radius_film=radius, use_sese=sese, num_speakers=0)
    inp = ModelInput(torch.randn(1, 1001)*.1)
    out = model(inp)
    validate_model_io(inp, out)
    assert ("room_pred" in out.aux) == room and ("presence_logits" in out.aux) == sese
    assert "spk_logits" not in out.aux
    explicit = model(ModelInput(inp.mixture, query_radius=torch.tensor([1.5])))
    torch.testing.assert_close(out.est_wav, explicit.est_wav, atol=0, rtol=0)
    (out.est_wav.square().mean()+sum(v.square().mean() for v in out.aux.values())).backward()
    all_finite_gradients(model)


def test_initial_film_preserves_v1_backbone_exactly() -> None:
    v1 = TFMossFLA(emb_dim=16, n_layers=2, ffn_hidden_dim=32).eval()
    v2 = tiny_model().eval()
    loaded = v2.load_state_dict(v1.state_dict(), strict=False)
    assert not loaded.unexpected_keys
    x = ModelInput(torch.randn(1, 1001)*.1)
    with torch.no_grad():
        torch.testing.assert_close(v1(x).est_wav, v2(x).est_wav, atol=0, rtol=0)


@pytest.mark.parametrize("kwargs", [dict(causal=True), dict(sese_after_block=-1),
    dict(sese_after_block=2), dict(cond_dim=0), dict(spk_dim=0), dict(num_speakers=-1)])
def test_v2_rejects_invalid_settings(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        tiny_model(**kwargs)


def loss_example(active: list[bool], num_classes: int = 3):
    size, length = len(active), 1001
    target = torch.randn(size, length)*.1
    active = torch.tensor(active)
    target[~active] = 0
    mixture = target + torch.randn_like(target)*.1
    est = (target + torch.randn_like(target)*.1).requires_grad_()
    frontend = STFTFrontend()
    aux = {"room_pred": torch.randn(size, 3, requires_grad=True),
           "presence_logits": torch.randn(size, requires_grad=True),
           "spk_logits": torch.randn(size, num_classes, requires_grad=True)}
    out = ModelOutput(est, frontend.forward_stft(est), frontend.forward_stft(mixture), aux)
    batch = {"target": target, "mixture": mixture, "is_target_active": active,
             "room_params": torch.randn(size, 3), "room_params_valid": torch.ones(size, dtype=torch.bool),
             "target_speaker_idx": torch.arange(size) % num_classes}
    return out, batch


@pytest.mark.parametrize("active", [[True, False, True], [True, True], [False, False]])
@pytest.mark.parametrize("outdoor", [False, True])
def test_multitask_activity_outdoor_masking_and_gradients(active: list[bool], outdoor: bool) -> None:
    out, batch = loss_example(active)
    if outdoor:
        batch["room_params_valid"].zero_()
        batch["room_params"].fill_(float("nan"))  # Never read excluded room targets.
    criterion = NearfieldMultiTaskLoss()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = criterion(out, batch)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert all(isinstance(v, float) and math.isfinite(v) for v in stats.values())
    assert stats["n_active"] == sum(active)
    assert stats["n_inactive"] == len(active)-sum(active)
    assert (stats["loss_room"] == 0) == outdoor
    if not any(active):
        assert stats["loss_spk"] == 0
    loss.backward()
    assert torch.isfinite(out.est_wav.grad).all() and out.est_wav.grad.abs().sum() > 0
    assert torch.isfinite(out.aux["presence_logits"].grad).all()
    if not outdoor:
        assert torch.isfinite(out.aux["room_pred"].grad).all()
    if any(active):
        assert torch.isfinite(out.aux["spk_logits"].grad).all()


def test_multitask_exact_auxiliary_formula_and_unknown_speakers() -> None:
    out, batch = loss_example([True, True, False])
    batch["target_speaker_idx"] = torch.tensor([1, 1000, -1])
    batch["room_params_valid"] = torch.tensor([True, False, True])
    criterion = NearfieldMultiTaskLoss(mag_weight=0, room_weight=.2, presence_weight=.3, spk_weight=.4)
    loss, stats = criterion(out, batch)
    base = criterion.base_loss(out, batch)[0]
    room = F.smooth_l1_loss(out.aux["room_pred"][[0, 2]], batch["room_params"][[0, 2]])
    presence = F.binary_cross_entropy_with_logits(out.aux["presence_logits"], batch["is_target_active"].float())
    spk = F.cross_entropy(out.aux["spk_logits"][:1], torch.tensor([1]))
    torch.testing.assert_close(loss, base+.2*room+.3*presence+.4*spk)
    assert stats["loss_spk"] == pytest.approx(float(spk.detach()))
    batch["target_speaker_idx"] = torch.tensor([-1, 1000, 0])
    assert criterion(out, batch)[1]["loss_spk"] == 0
    out.aux = {}
    value, stats = criterion(out, batch)
    torch.testing.assert_close(value, base)
    assert all(stats[key] == 0 for key in ("loss_room", "loss_presence", "loss_spk"))


def test_crc_exact_formula_and_estimate_gradients() -> None:
    a = torch.randn(3, 101, requires_grad=True)
    b = torch.randn(3, 101, requires_grad=True)
    target = torch.randn(3, 101)*.2
    expected = ((a-b).abs().mean(-1)/target.square().mean(-1).sqrt().clamp_min(1e-6)).mean()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss = cross_radius_consistency_loss(a, b, target)
    torch.testing.assert_close(loss, expected, atol=0, rtol=0)
    loss.backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    assert torch.isfinite(b.grad).all() and b.grad.abs().sum() > 0
    assert cross_radius_consistency_loss(a, a, target) == 0
    assert torch.isfinite(cross_radius_consistency_loss(a, b, torch.zeros_like(target)))
    with pytest.raises(ValueError):
        cross_radius_consistency_loss(a, b[:1], target)


def radius_batch() -> dict:
    return {"is_target_active": torch.tensor([True, True, False, True, True, True, True]),
            "query_radius": torch.tensor([1.1, 1.7, 1., 1., .65, .7, 1.5]),
            "target_distance_m": torch.tensor([.5, 1., -1., .8, .6, .4, 1.]),
            "min_interferer_distance_m": torch.tensor([2., -1., 3., .9, .72, float("nan"), float("inf")])}


def test_crc_radius_boundaries_determinism_and_inactive_exclusion() -> None:
    batch = radius_batch()
    original = batch["query_radius"].clone()
    expected = torch.tensor([True, True, False, False, False, False, True])
    for seed in range(30):
        query, valid = sample_consistent_radius(batch, torch.Generator().manual_seed(seed))
        assert torch.equal(valid, expected)
        assert torch.equal(query[~valid], original[~valid])
        assert (query[valid] != original[valid]).all()
        assert (query[valid] > batch["target_distance_m"][valid]+.05).all()
        nearest = batch["min_interferer_distance_m"]
        finite = valid & torch.isfinite(nearest) & (nearest > 0)
        assert (query[finite] < nearest[finite]-.05).all()
        assert (query[valid] >= .5).all() and (query[valid] <= 2.5).all()
    assert torch.equal(original, batch["query_radius"])
    a = sample_consistent_radius(batch, torch.Generator().manual_seed(99))[0]
    b = sample_consistent_radius(batch, torch.Generator().manual_seed(99))[0]
    assert torch.equal(a, b)


def test_crc_metadata_fallback_and_missing_metadata_disables() -> None:
    batch = {"query_radius": torch.tensor([1.2, 1.4]), "is_target_active": torch.tensor([True, True]),
             "metas": [AudioMeta("a", target_distance_m=.6, interferer_distances_m=(2., 3.)), AudioMeta("b")]}
    query, valid = sample_consistent_radius(batch)
    assert valid.tolist() == [True, False] and query[1] == 1.4
    batch.pop("metas")
    query, valid = sample_consistent_radius(batch)
    assert not valid.any() and torch.equal(query, batch["query_radius"])


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dataset_optional_supervision_fields_and_physical_target_order(scenario: str) -> None:
    ds = NearfieldTSEDataset(split="train", num_examples=2, segment_sec=.125, rir_backend="numpy_ism",
        scenario_probabilities={key: float(key == scenario) for key in SCENARIOS})
    a = ds[0]
    batch = collate_tse_batch([a, ds[1]])
    assert ds.num_speakers == 16
    assert batch["room_params_valid"].dtype == torch.bool
    assert batch["target_distance_m"].dtype == batch["min_interferer_distance_m"].dtype == torch.float32
    assert batch["target_speaker_idx"].dtype == torch.long
    assert batch["room_params_valid"].tolist() == [scenario != "outdoor_freefield"]*2
    if scenario == "indoor_empty":
        assert (batch["target_distance_m"] == -1).all() and (batch["target_speaker_idx"] == -1).all()
    else:
        assert (batch["target_distance_m"] > 0).all()
        assert torch.equal(batch["target_speaker_idx"], batch["target_spk_idx"])
    if scenario == "indoor_single":
        assert (batch["min_interferer_distance_m"] == -1).all()
    meta = a["meta"]
    expected = np.log([max(meta.rt60_s, .05), max(meta.t_mix_s, .015), max(meta.room_volume_m3, 10.)]).astype(np.float32)
    np.testing.assert_array_equal(a["room_params"], expected)
    assert all(torch.isfinite(v).all() for v in batch.values() if isinstance(v, torch.Tensor))
    # Older item dictionaries remain collatable and retain legacy speaker labels.
    legacy = {k: v for k, v in a.items() if k not in {
        "room_params_valid", "target_distance_m", "min_interferer_distance_m", "target_speaker_idx"}}
    legacy_batch = collate_tse_batch([legacy])
    assert legacy_batch["target_speaker_idx"].item() == -1
    assert legacy_batch["target_spk_idx"].item() == a["target_spk_idx"]


def test_validation_speaker_labels_require_training_identity_map() -> None:
    ds = NearfieldTSEDataset(split="val", num_examples=1, segment_sec=.125, rir_backend="numpy_ism",
        scenario_probabilities={key: float(key == "indoor_single") for key in SCENARIOS})
    example = ds[0]
    assert example["target_speaker_idx"] == -1 and example["target_spk_idx"] >= 0
    ds.set_speaker_label_map(ds.speaker_to_idx)
    assert ds[0]["target_speaker_idx"] == example["target_spk_idx"]
    ds.set_speaker_label_map({"unseen_training_speaker": 0})
    assert ds[0]["target_speaker_idx"] == -1
    with pytest.raises(ValueError):
        ds.set_speaker_label_map({"a": 0, "b": 0})


def test_ema_warmup_progression_roundtrip_and_old_checkpoint() -> None:
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    ema = ModelEMA(model, decay=.3, warmup=True)
    expected = torch.zeros_like(model.weight)
    decays = []
    for step in range(6):
        with torch.no_grad():
            model.weight.fill_(step+1.)
        decay = min(.3, (1.+step)/(10.+step))
        decays.append(decay)
        expected.lerp_(model.weight.detach(), 1-decay)
        ema.update(model)
        torch.testing.assert_close(ema.shadow["weight"], expected, atol=0, rtol=0)
    assert decays == sorted(decays) and decays[-1] == .3
    restored = ModelEMA(model, .9)
    restored.load_state_dict(ema.state_dict())
    assert restored.warmup and restored.num_updates == 6 and restored.decay == .3
    torch.testing.assert_close(restored.shadow["weight"], expected, atol=0, rtol=0)
    old = ema.state_dict()
    old.pop("warmup")
    restored.load_state_dict(old)
    assert not restored.warmup


def test_loss_component_aggregation_uses_subset_sample_counts() -> None:
    averages = _LossAverages()
    averages.add({"loss_active": 2., "loss_inactive": -10., "loss_room": 3., "n_active": 1., "n_inactive": 3.}, 4)
    averages.add({"loss_active": 8., "loss_inactive": 0., "loss_room": 6., "n_active": 2., "n_inactive": 0.}, 2)
    summary = averages.summary("train")
    assert summary == {"train_loss_active": 6., "train_loss_inactive": -10., "train_loss_room": 4.,
                       "train_n_active": 3., "train_n_inactive": 3.}


def train_config(tmp_path: Path, crc_weight: float = .1) -> dict:
    cfg = load_config(ROOT / "configs/v2_nearfield_moss_fla.yaml")
    cfg["model"]["params"].update(emb_dim=16, n_layers=2, ffn_hidden_dim=32, cond_dim=16, spk_dim=16,
        sese_after_block=0, num_speakers=16, n_fft=64, win_length=64, hop_length=32)
    cfg["data"].update(num_examples=6, segment_sec=.125, rir_backend="numpy_ism",
        scenario_probabilities={key: float(key == "indoor_single") for key in SCENARIOS})
    cfg["training"].update(epochs=1, batch_size=2, grad_accum_steps=2, num_workers=0,
        warmup_steps=0, val_max_samples=2, precision="fp32", ema_decay=.95, crc_weight=crc_weight,
        output_dir=str(tmp_path), deterministic=True)
    return cfg


def test_v2_trainer_crc_smoke_metrics_and_atomic_checkpoints(tmp_path: Path) -> None:
    trainer = Trainer(train_config(tmp_path), device="cpu")
    assert trainer.ema.warmup
    calls = []
    hook = trainer.model.register_forward_pre_hook(lambda model, args: calls.append((model.training, len(args[0].mixture))))
    summary = trainer.fit()[0]
    hook.remove()
    assert trainer.global_step == 2 and trainer.ema.num_updates == 2
    assert len([call for call in calls if call[0]]) == 6  # 3 primary + 3 CRC passes.
    assert {p.name for p in tmp_path.iterdir()} == {"last.pt", "best.pt", "metrics.jsonl"}
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    for prefix in ("train", "val"):
        for component in ("active", "inactive", "room", "presence", "spk", "crc"):
            assert math.isfinite(row[f"{prefix}_loss_{component}"])
    assert row["train_loss_crc"] > 0  # The first update releases zero-initialized FiLM.
    assert summary["train_loss"] == row["train_loss"]
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=False)
    assert checkpoint["ema_state_dict"]["warmup"] and checkpoint["global_step"] == 2
    # CRC RNG and warmed EMA also resume exactly at epoch boundaries.
    resume_cfg = train_config(tmp_path)
    resume_cfg["training"]["epochs"] = 2
    resumed = Trainer(resume_cfg, device="cpu")
    resumed.resume(tmp_path / "last.pt")
    resumed.fit()
    straight_cfg = train_config(tmp_path / "straight")
    straight_cfg["training"]["epochs"] = 2
    straight_cfg["training"]["total_steps"] = 2  # Preserve the original checkpoint's horizon.
    straight = Trainer(straight_cfg, device="cpu")
    straight.fit()
    assert resumed.global_step == straight.global_step == 4
    for name, value in resumed.model.state_dict().items():
        torch.testing.assert_close(value, straight.model.state_dict()[name], atol=0, rtol=0)


def test_crc_disabled_executes_no_extra_forward_or_radius_sampling(tmp_path: Path, monkeypatch) -> None:
    cfg = train_config(tmp_path, crc_weight=0)
    trainer = Trainer(cfg, device="cpu")
    calls = []
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled CRC must never sample or run a consistency loss")
    monkeypatch.setattr("nearfield_tse.train.sample_consistent_radius", unexpected)
    hook = trainer.model.register_forward_pre_hook(lambda model, args: calls.append(len(args[0].mixture)))
    summary = trainer.train_epoch(0)
    hook.remove()
    assert calls == [2, 2, 2] and summary["train_loss_crc"] == 0


def test_crc_empty_scenes_skip_second_pass(tmp_path: Path) -> None:
    cfg = train_config(tmp_path)
    cfg["data"]["scenario_probabilities"] = {key: float(key == "indoor_empty") for key in SCENARIOS}
    trainer = Trainer(cfg, device="cpu")
    calls = []
    hook = trainer.model.register_forward_pre_hook(lambda model, args: calls.append(1))
    summary = trainer.train_epoch(0)
    hook.remove()
    assert len(calls) == 3 and summary["train_loss_crc"] == 0
    assert summary["train_loss_active"] == 0 and math.isfinite(summary["train_loss_inactive"])


def test_balanced_configs_and_controlled_server_schedule() -> None:
    configs = [load_config(ROOT / f"configs/{name}.yaml") for name in
               ("v0_tf_locoformer", "v1_tf_moss_fla", "v2_nearfield_moss_fla")]
    for cfg in configs:
        assert cfg["loss"]["params"]["inactive_tau"] == .01
        assert cfg["loss"]["params"]["inactive_weight"] == .2
        assert cfg["loss"]["params"]["mag_weight"] == 1.
        assert cfg["training"]["ema_warmup"] is True
    assert configs[0]["loss"] == configs[1]["loss"]
    training = [{k: v for k, v in cfg["training"].items() if k not in ("output_dir", "crc_weight")} for cfg in configs]
    assert training[0] == training[1] == training[2]
    server = [load_config(ROOT / f"configs/v{i}_librispeech_4090d.yaml") for i in range(3)]
    for key in ("data", "validation_data", "test_data"):
        assert server[0][key] == server[1][key] == server[2][key]
    for cfg in server:
        cfg["training"].pop("output_dir")
        cfg["training"].pop("crc_weight", None)
    assert server[0]["training"] == server[1]["training"] == server[2]["training"]
    assert server[2]["model"]["params"]["num_speakers"] == 251
