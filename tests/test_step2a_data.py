"""Deterministic CPU tests: geometry, anti-shortcuts, conservation and loaders."""

import builtins
from dataclasses import asdict
from pathlib import Path
import pickle
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile
import torch
from torch.utils.data import DataLoader

from nearfield_tse.data import (AudioRecord, NearfieldMixtureSynthesizer,
    NearfieldTSEDataset, ShoeboxRIRGenerator, SyntheticSignalSource, collate_tse_batch,
    decompose_rir, estimate_acoustic_params, load_manifest, load_real_rir,
    save_manifest, strip_propagation_delay)
from nearfield_tse.data.mixer import SCENARIO_PROBABILITIES, WAVEFORM_KEYS, random_segment
from nearfield_tse.utils.config import load_config


def forced(scenario: str) -> dict[str, float]:
    return {name: float(name == scenario) for name in SCENARIO_PROBABILITIES}


def synthesizer(scenario: str, mode: str = "early_reverb") -> NearfieldMixtureSynthesizer:
    return NearfieldMixtureSynthesizer(segment_sec=0.25, scenario_probabilities=forced(scenario),
        target_mode=mode, rir_generator=ShoeboxRIRGenerator("numpy_ism"))


def signals() -> tuple[list[np.ndarray], np.ndarray]:
    source, rng = SyntheticSignalSource(), np.random.default_rng(102)
    return [source.speech(f"speaker_{i}", 9000, rng) for i in range(3)], source.noise(9000, rng)


def test_delay_stripping_same_peak_and_no_wrap() -> None:
    aligned = []
    for distance in [0.5, 4.0]:
        delay = round(distance * 16000 / 343)
        rir = np.zeros(2048, dtype=np.float32)
        rir[delay - 2:delay + 3] = [0.05, -0.1, 1, 0.2, 0.1]
        shifted, peak = strip_propagation_delay(rir)
        assert peak == delay and shifted.dtype == np.float32 and len(shifted) == len(rir)
        assert np.argmax(np.abs(shifted)) == 8
        assert shifted[6] == np.float32(0.05)
        aligned.append(shifted)
    np.testing.assert_array_equal(*aligned)
    rir = np.zeros(20, dtype=np.float32)
    rir[2] = 1
    shifted, peak = strip_propagation_delay(rir)
    assert peak == 2 and shifted[8] == 1 and shifted[:6].sum() == 0


@pytest.mark.parametrize("taper", [0.0, 1.0, 4.0])
def test_decomposition_complements_and_cuts(taper: float) -> None:
    rir = np.random.default_rng(2).normal(0, 0.001, 3200).astype(np.float32)
    rir[8] = 1
    parts = decompose_rir(rir, taper_ms=taper)
    summed = parts["rir_direct"] + parts["rir_early"] + parts["rir_late"]
    assert np.max(np.abs(summed - rir)) < 1e-6
    np.testing.assert_array_equal(parts["rir_target_early"], parts["rir_direct"] + parts["rir_early"])
    assert parts["rir_direct"][8] == 1
    assert not parts["rir_target_early"][1000:].any()
    assert all(x.dtype == np.float32 for x in parts.values())


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_shoebox_geometry_physics_and_determinism(seed: int) -> None:
    generator = ShoeboxRIRGenerator("numpy_ism")
    scene = generator.generate([0.5, 3.5], np.random.default_rng(seed))
    again = generator.generate([0.5, 3.5], np.random.default_rng(seed))
    assert scene.drr_db_list[0] > scene.drr_db_list[1]
    assert min(scene.mic_wall_distances_m) >= 0.3
    dims, mic = np.array(scene.room_dims_m), np.array(scene.mic_position_m)
    assert np.all(dims >= [3, 3, 2.4]) and np.all(dims <= [9, 9, 4])
    assert scene.room_volume_m3 == pytest.approx(np.prod(dims))
    for position, distance, rir, repeat in zip(scene.source_positions_m, scene.distances_m, scene.rirs, again.rirs):
        assert np.linalg.norm(position - mic) == pytest.approx(distance, abs=1e-10)
        assert np.all(np.array(position) >= 0.3) and np.all(np.array(position) <= dims - 0.3)
        np.testing.assert_array_equal(rir, repeat)
        assert rir.dtype == np.float32 and np.isfinite(rir).all()
        params = estimate_acoustic_params(rir)
        assert 0.05 <= params["rt60_s"] <= 2.0 and 0.015 <= params["t_mix_s"] <= 0.4
    assert 0.15 <= scene.rt60_s <= 0.9 and 0.015 <= scene.t_mix_s <= 0.4


def test_ism_direct_amplitude_and_first_reflections() -> None:
    generator = ShoeboxRIRGenerator("numpy_ism", max_order=1)
    rir = generator._numpy_rir(np.array([5., 6., 3.]), np.array([2., 2., 1.5]), np.array([2.5, 2., 1.5]), 0.8)
    delay = 0.5 * 16000 / 343
    first = int(delay)
    assert rir[:first].sum() == 0
    assert rir[first:first+2].sum() == pytest.approx(1 / (4*np.pi*0.5), rel=1e-6)
    assert np.count_nonzero(rir) <= 14  # direct plus six first-order wall images


def test_t20_known_decay_and_degenerate_rirs() -> None:
    rng = np.random.default_rng(22)
    expected = 0.6
    rir = (rng.normal(size=24000) * np.exp(-3 * np.log(10) * np.arange(24000) / (16000*expected))).astype(np.float32)
    params = estimate_acoustic_params(rir)
    assert params["rt60_s"] == pytest.approx(expected, abs=0.04)
    assert 0.015 <= params["t_mix_s"] <= 0.04
    for rir in [np.zeros(20, dtype=np.float32), np.array([1], dtype=np.float32)]:
        assert estimate_acoustic_params(rir)["rt60_s"] == 0.05
        assert estimate_acoustic_params(rir)["t_mix_s"] == 0.015


@pytest.mark.parametrize("scenario", list(SCENARIO_PROBABILITIES))
def test_scenarios_conservation_peaks_and_metadata(scenario: str) -> None:
    speech, noise = signals()
    sample = synthesizer(scenario).synthesize(speech, noise, np.random.default_rng(5))
    meta = sample["meta"]
    for key in WAVEFORM_KEYS:
        assert sample[key].shape == (4000,) and sample[key].dtype == np.float32
        assert np.isfinite(sample[key]).all() and np.abs(sample[key]).max() <= 0.95 + 1e-5
    np.testing.assert_array_equal(sample["mixture"], sample["target_full_reverb"] + sample["interferer"] + sample["noise"])
    assert sample["room_params"].shape == (3,) and sample["room_params"].dtype == np.float32
    expected = np.log([max(meta.rt60_s, .05), max(meta.t_mix_s, .015), max(meta.room_volume_m3, 10)])
    np.testing.assert_allclose(sample["room_params"], expected, rtol=1e-6)
    if scenario == "indoor_empty":
        assert not sample["is_target_active"] and not sample["target"].any()
        assert not sample["target_full_reverb"].any() and meta.target_distance_m is None
        assert 0.3 <= sample["query_radius"] < min(meta.interferer_distances_m) - 0.29999
    else:
        assert sample["is_target_active"] and sample["target"].any()
        assert 0.3 <= meta.target_distance_m <= 1.5
        assert sample["query_radius"] > meta.target_distance_m
        if meta.interferer_distances_m:
            assert min(meta.interferer_distances_m) >= meta.target_distance_m + 0.5
            assert sample["query_radius"] < min(meta.interferer_distances_m)
    if scenario == "indoor_single":
        assert not sample["interferer"].any() and not meta.interferer_distances_m


def test_sir_snr_and_loud_far_interferers() -> None:
    speech, noise = signals()
    synth = synthesizer("indoor_multi")
    ratios = []
    rms = lambda x: np.sqrt(np.mean(x.astype(np.float64)**2))
    for seed in range(12):
        sample = synth.synthesize(speech, noise, np.random.default_rng(seed))
        sir = 20 * np.log10(rms(sample["target_full_reverb"]) / rms(sample["interferer"]))
        snr = 20 * np.log10(rms(sample["target_full_reverb"] + sample["interferer"]) / rms(sample["noise"]))
        assert sir == pytest.approx(sample["sir_db"], abs=1e-5)
        assert snr == pytest.approx(sample["snr_db"], abs=1e-5)
        ratios.append(sir)
    assert min(ratios) < -3 and max(ratios) > 3


def test_target_modes_share_physical_mixture() -> None:
    speech, noise = signals()
    samples = {mode: synthesizer("indoor_single", mode).synthesize(speech, noise, np.random.default_rng(20))
               for mode in ("early_reverb", "direct", "full_reverb")}
    # Global scale can depend on supervision peak; compare after undoing that scale.
    reference = samples["full_reverb"]
    np.testing.assert_array_equal(reference["target"], reference["target_full_reverb"])
    for sample in samples.values():
        np.testing.assert_allclose(sample["mixture"] / sample["scale"], reference["mixture"] / reference["scale"], atol=2e-6)
    assert not np.allclose(samples["direct"]["target"], reference["target"])
    assert not np.allclose(samples["early_reverb"]["target"], reference["target"])


def test_random_offsets_and_synthetic_identity() -> None:
    source = SyntheticSignalSource()
    a = source.speech("a", 8000, np.random.default_rng(3))
    np.testing.assert_array_equal(a, source.speech("a", 8000, np.random.default_rng(3)))
    assert not np.array_equal(a, source.speech("b", 8000, np.random.default_rng(3)))
    assert np.count_nonzero(a == 0) > 100 and np.isfinite(a).all()
    short = np.ones(20, dtype=np.float32)
    positions = [np.flatnonzero(random_segment(short, 200, np.random.default_rng(s)))[0] for s in range(8)]
    assert len(set(positions)) > 1
    noise = source.noise(16000, np.random.default_rng(8))
    power = np.abs(np.fft.rfft(noise))**2
    assert power[50:1000].mean() > power[5000:7000].mean()


def test_manifest_roundtrip_and_invalid_line(tmp_path: Path) -> None:
    records = [AudioRecord("u1", "speech/测试.wav", "s1", 2.5, "你好", "zh"),
               AudioRecord("u2", "/lab/existing.flac", "s2", 1.0)]
    path = tmp_path / "manifest.jsonl"
    save_manifest(records, path)
    assert load_manifest(path) == records
    assert not (tmp_path / "speech").exists()
    path.write_text('{"bad": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_manifest(path)


@pytest.mark.parametrize("split", ["val", "test"])
def test_dataset_batch_and_repeated_access(split: str) -> None:
    dataset = NearfieldTSEDataset(split=split, segment_sec=0.25, num_examples=4, rir_backend="numpy_ism")
    first = dataset[0]
    dataset[1]
    again = dataset[0]
    for key in (*WAVEFORM_KEYS, "room_params", "query_radius"):
        np.testing.assert_array_equal(first[key], again[key])
    assert asdict(first["meta"]) == asdict(again["meta"])
    batch = next(iter(DataLoader(dataset, batch_size=4, collate_fn=collate_tse_batch)))
    for key in WAVEFORM_KEYS:
        assert batch[key].shape == (4, 4000) and batch[key].dtype == torch.float32
    assert batch["room_params"].shape == (4, 3)
    for key, dtype in [("is_target_active", torch.bool), ("query_radius", torch.float32), ("target_spk_idx", torch.long)]:
        assert batch[key].shape == (4,) and batch[key].dtype == dtype
    assert len(batch["metas"]) == 4
    assert all(torch.isfinite(x).all() for x in batch.values() if isinstance(x, torch.Tensor))


def test_dataset_train_epoch_worker_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = NearfieldTSEDataset(split="train", segment_sec=.25, num_examples=2,
                                 synthesizer=synthesizer("indoor_single"))
    first, second = dataset[0], dataset[0]
    assert not np.array_equal(first["mixture"], second["mixture"])
    dataset.set_epoch(0)
    np.testing.assert_array_equal(first["mixture"], dataset[0]["mixture"])
    dataset.set_epoch(1)
    assert not np.array_equal(first["mixture"], dataset[0]["mixture"])
    monkeypatch.setattr("nearfield_tse.data.dataset.get_worker_info", lambda: SimpleNamespace(id=1))
    dataset.set_epoch(0)
    assert not np.array_equal(first["mixture"], dataset[0]["mixture"])


def test_default_four_second_batch() -> None:
    dataset = NearfieldTSEDataset(split="val", num_examples=4, rir_backend="numpy_ism")
    batch = next(iter(DataLoader(dataset, batch_size=4, collate_fn=collate_tse_batch)))
    assert batch["mixture"].shape == (4, 64000)
    assert batch["target"].shape == (4, 64000)
    assert torch.isfinite(batch["mixture"]).all()


def test_empty_target_index() -> None:
    dataset = NearfieldTSEDataset(split="val", num_examples=1, synthesizer=synthesizer("indoor_empty"))
    sample = dataset[0]
    assert sample["target_spk_idx"] == -1 and not sample["target"].any()
    active = NearfieldTSEDataset(split="val", num_examples=1, synthesizer=synthesizer("indoor_single"))[0]
    assert active["target_spk_idx"] >= 0


def test_real_audio_resampling_manifest_and_wav_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = []
    for i, length in enumerate([1000, 12000, 8000]):
        time = np.arange(length) / 8000
        audio = (10000 * np.sin(2*np.pi*(130 + i*100)*time)).astype(np.int16)
        path = tmp_path / f"s{i}.wav"
        wavfile.write(path, 8000, np.stack([audio, audio], axis=1))
        records.append(AudioRecord(f"u{i}", path.name, f"s{i}", length/8000, f"text {i}"))
    manifest = tmp_path / "speech.jsonl"
    save_manifest(records, manifest)
    audio = load_real_rir(tmp_path / "s0.wav")
    assert audio.shape == (2000,) and audio.dtype == np.float32 and np.isfinite(audio).all()
    dataset = NearfieldTSEDataset(manifest, manifest, split="val", segment_sec=.25,
                                 num_examples=1, rir_backend="numpy_ism")
    assert dataset[0]["mixture"].shape == (4000,)
    original_import = builtins.__import__
    def no_soundfile(name, *args, **kwargs):
        if name == "soundfile":
            raise ImportError("test fallback")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_soundfile)
    fallback = load_real_rir(tmp_path / "s0.wav")
    np.testing.assert_allclose(fallback, audio, atol=1e-6)


def test_backend_auto_fallback_and_optional_pra(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__
    auto = ShoeboxRIRGenerator("auto", max_order=2)
    if auto.backend == "pra":
        scene = ShoeboxRIRGenerator("pra", max_order=2).generate([0.5], np.random.default_rng(8))
        assert scene.backend == "pra" and scene.rirs[0].dtype == np.float32
    else:
        assert auto.backend_note
    def no_pra(name, *args, **kwargs):
        if name == "pyroomacoustics":
            raise ImportError("test fallback")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_pra)
    assert ShoeboxRIRGenerator("auto").backend == "numpy_ism"
    assert ShoeboxRIRGenerator("pra").backend == "numpy_ism"


def test_spawn_workers_reproduce_validation_batches() -> None:
    dataset = NearfieldTSEDataset(split="val", num_examples=4,
                                 synthesizer=synthesizer("indoor_single"))
    baseline = next(iter(DataLoader(dataset, batch_size=4, collate_fn=collate_tse_batch)))
    worker_batch = next(iter(DataLoader(dataset, batch_size=4, num_workers=2,
                                       collate_fn=collate_tse_batch, multiprocessing_context="spawn")))
    for key in (*WAVEFORM_KEYS, "room_params", "query_radius", "target_spk_idx", "is_target_active"):
        assert torch.equal(baseline[key], worker_batch[key])


def test_optional_backend_generator_is_pickleable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nearfield_tse.data.rir_utils._pra_import_check", lambda: (True, ""))
    monkeypatch.setitem(sys.modules, "pyroomacoustics", ModuleType("pyroomacoustics"))
    generator = ShoeboxRIRGenerator("pra")
    assert generator.backend == "pra"
    assert pickle.loads(pickle.dumps(generator)).backend == "pra"


def test_base_data_config_and_invalid_inputs() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs/base.yaml")
    dataset = NearfieldTSEDataset(**{**config["data"], "rir_backend": "numpy_ism", "num_examples": 1})
    assert dataset.length == 64000
    for rir in [np.array([]), np.array([np.nan]), np.zeros((2, 10))]:
        with pytest.raises(ValueError):
            strip_propagation_delay(rir)
    for kwargs in [{"backend": "invalid"}, {"max_order": 0}, {"backend": "numpy_ism", "max_order": 9}]:
        with pytest.raises(ValueError):
            ShoeboxRIRGenerator(**kwargs)
    with pytest.raises(ValueError):
        ShoeboxRIRGenerator("numpy_ism").generate([100], np.random.default_rng(0))
    with pytest.raises(ValueError):
        NearfieldMixtureSynthesizer(scenario_probabilities={})
    with pytest.raises(ValueError):
        collate_tse_batch([])
    with pytest.raises(IndexError):
        dataset[1]


def test_nearly_equal_interferer_distances() -> None:
    scene = ShoeboxRIRGenerator("numpy_ism").generate([0.6, 3.00, 3.01], np.random.default_rng(15))
    assert scene.drr_db_list[0] > max(scene.drr_db_list[1:])
    assert len(scene.rirs) == 3
    assert ShoeboxRIRGenerator("numpy_ism", max_order=None).max_order == 8


def test_drr_checks_nonadjacent_separated_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    values = iter([0., 100., 1.])
    monkeypatch.setattr("nearfield_tse.data.rir_utils.estimate_acoustic_params",
        lambda rir: {"rt60_s": .2, "t_mix_s": .02, "drr_db": next(values)})
    with pytest.raises(RuntimeError, match="monotone"):
        ShoeboxRIRGenerator("numpy_ism", max_attempts=1).generate([.6, .8, 1.0], np.random.default_rng(8))


@pytest.mark.parametrize("inferred,expected", [(1, 4), (20, 20), (100, 32)])
def test_pra_automatic_order_and_absorption(monkeypatch: pytest.MonkeyPatch, inferred: int, expected: int) -> None:
    calls = []
    class FakeRoom:
        def __init__(self, dims, **kwargs):
            calls.append(kwargs)
            self.rir = [[np.array([0., 1., 0.], dtype=np.float32)]]
        def add_microphone_array(self, mic):
            pass
        def add_source(self, source):
            pass
        def compute_rir(self):
            pass
    fake = ModuleType("pyroomacoustics")
    fake.ShoeBox, fake.Material = FakeRoom, lambda absorption: absorption
    fake.inverse_sabine = lambda rt60, dims: (.42, inferred)
    monkeypatch.setitem(sys.modules, "pyroomacoustics", fake)
    monkeypatch.setattr("nearfield_tse.data.rir_utils._pra_import_check", lambda: (True, ""))
    ShoeboxRIRGenerator("pra", max_order=None).generate([.6], np.random.default_rng(8))
    assert calls[0]["max_order"] == expected and calls[0]["materials"] == .42
    assert ShoeboxRIRGenerator("pra", max_order=32).max_order == 32
