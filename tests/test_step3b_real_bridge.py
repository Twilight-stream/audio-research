"""Temporary real WAV pools, manifest CLIs, EMA loading and evaluation provenance."""

import builtins
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile
import torch
from torch.utils.data import DataLoader
import yaml

from nearfield_tse.data import NearfieldTSEDataset, collate_tse_batch, load_manifest
from nearfield_tse.data.manifests import scan_librispeech_split, scan_noise_dir
from nearfield_tse.train import Trainer
from nearfield_tse.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.manual_seed(75)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


def script(name: str):
    spec = importlib.util.spec_from_file_location(f"bridge_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_wav(path: Path, seconds: float = 1., sr: int = 16000, silent: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    time = np.arange(round(seconds * sr)) / sr
    audio = np.zeros(len(time), np.float32) if silent else (.2 * np.sin(2*np.pi*173*time)).astype(np.float32)
    wavfile.write(path, sr, audio)


def run_cli(name: str, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / f"{name}.py"), *args],
        cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)


def mini_speech(root: Path) -> None:
    for speaker in (10, 20, 30):
        chapter = root / str(speaker) / "100"
        utt = f"{speaker}-100-0001"
        write_wav(chapter / f"{utt}.wav")
        (chapter / f"{speaker}-100.trans.txt").write_text(f"{utt} SPEAKER {speaker} SAYS HELLO\n", encoding="utf-8")


@pytest.fixture
def staged(tmp_path: Path):
    ls, wham, esc = tmp_path / "LibriSpeech", tmp_path / "wham", tmp_path / "esc/audio"
    for name in ("train-clean-100", "dev-clean", "test-clean"):
        mini_speech(ls / name)
    for name in ("tr", "cv", "tt"):
        write_wav(wham / name / "noise.wav", .75)
    for fold in range(1, 6):
        write_wav(esc / f"{fold}-{fold*100}-A-0.wav", .75)
    return ls, wham, esc


def test_librispeech_filters_transcripts_identities_and_exact_stats(tmp_path: Path) -> None:
    root, chapter = tmp_path / "dev-clean", tmp_path / "dev-clean/10/100"
    paths = [chapter / f"10-100-000{i}.wav" for i in range(1, 7)]
    for i, path in enumerate(paths, 1):
        if i == 5:
            path.write_bytes(b"corrupt WAV data")
        else:
            write_wav(path, .2 if i == 2 else 1.5 if i == 4 else 2., sr=8000 if i == 6 else 16000, silent=i == 4)
    second = root / "20/200/20-200-0001.wav"
    write_wav(second, 1.25)
    (chapter / "10-100.trans.txt").write_text("\n".join(f"10-100-000{i} TEXT {i}" for i in range(1, 7) if i != 3), encoding="utf-8")
    (second.parent / "20-200.trans.txt").write_text("20-200-0001 SECOND TEXT\n", encoding="utf-8")
    records, stats = scan_librispeech_split(root, check_non_silent=True)
    assert [r.utt_id for r in records] == ["10-100-0001", "20-200-0001"]
    assert [r.speaker_id for r in records] == ["ls_10", "ls_20"]
    assert [r.transcript for r in records] == ["TEXT 1", "SECOND TEXT"]
    assert all(r.language == "en" and Path(r.wav_path).is_absolute() for r in records)
    assert stats == {"kept": 2, "total_speakers": 2, "total_hours": 3.25/3600,
        "scanned": 7, "skipped_short": 1, "missing_transcript": 1, "corrupt": 1,
        "silent_skipped": 1, "wrong_sample_rate": 1, "fold_skipped": 0, "transcript_errors": 0}
    unfiltered, other = scan_librispeech_split(root, language="en-US", check_non_silent=False)
    assert len(unfiltered) == 3 and other["silent_skipped"] == 0
    assert all(r.language == "en-US" for r in unfiltered)


def test_wav_fallback_without_soundfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "split"
    mini_speech(root)
    chapter = root / "10/100"
    write_wav(chapter / "10-100-0002.wav", silent=True)
    with (chapter / "10-100.trans.txt").open("a", encoding="utf-8") as stream:
        stream.write("10-100-0002 SILENT\n")
    original = builtins.__import__
    def no_soundfile(name, *args, **kwargs):
        if name == "soundfile":
            raise ImportError("test optional absence")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_soundfile)
    records, stats = scan_librispeech_split(root, check_non_silent=True)
    assert len(records) == 3 and stats["silent_skipped"] == 1
    noise, stats = scan_noise_dir(root, "wav", min_duration_s=.5)
    assert len(noise) == 4 and stats["corrupt"] == 0


def test_optional_flac_header_support(tmp_path: Path) -> None:
    try:
        import soundfile as sf
    except ImportError:
        return  # WAV fallback is tested independently; FLAC is optional.
    path = tmp_path / "1-100-A-0.flac"
    sf.write(path, np.random.default_rng(0).normal(0, .1, 16000).astype(np.float32), 16000)
    records, stats = scan_noise_dir(tmp_path, "esc50", fold_filter={1})
    assert records[0].duration_s == 1.0 and stats["kept"] == 1


def test_esc50_official_folds_are_strictly_disjoint(staged) -> None:
    _, _, esc = staged
    write_wav(esc / "unlabeled.wav", .75)
    pools = [scan_noise_dir(esc, "esc50", fold_filter=folds) for folds in ({1, 2, 3}, {4}, {5})]
    paths = [{r.wav_path for r in records} for records, _ in pools]
    assert [len(p) for p in paths] == [3, 1, 1]
    assert not paths[0] & paths[1] and not paths[0] & paths[2] and not paths[1] & paths[2]
    assert len(set.union(*paths)) == 5
    assert pools[0][1]["fold_skipped"] == 3
    for records, stats in pools:
        assert stats["total_speakers"] == 1
        assert all(r.transcript is None and r.language is None and r.speaker_id == "esc50" for r in records)
    unrelated = esc.parent / "unrelated"
    write_wav(unrelated / "unlabeled.wav", .75)
    with pytest.raises(ValueError, match="no ESC-50 files match"):
        scan_noise_dir(unrelated, "esc50", fold_filter={1})


def test_noise_filters_missing_folds_nested_ids_and_validation(tmp_path: Path) -> None:
    write_wav(tmp_path / "nested/1-good.wav", .75)
    write_wav(tmp_path / "1-short.wav", .1)
    write_wav(tmp_path / "1-rate.wav", .75, sr=8000)
    (tmp_path / "1-corrupt.wav").write_bytes(b"not audio")
    records, stats = scan_noise_dir(tmp_path, "pool", fold_filter={1})
    assert records[0].utt_id == "pool_nested/1-good" and records[0].duration_s == .75
    assert stats["kept"] == stats["corrupt"] == stats["skipped_short"] == stats["wrong_sample_rate"] == 1
    with pytest.raises(ValueError, match="no ESC-50 files match"):
        scan_noise_dir(tmp_path, "pool", fold_filter={2})
    for folds in [set(), {0}, {6}, {True}]:
        with pytest.raises(ValueError):
            scan_noise_dir(tmp_path, "pool", fold_filter=folds)
    with pytest.raises(ValueError):
        scan_librispeech_split(tmp_path, min_duration_s=-1)
    with pytest.raises(ValueError):
        scan_noise_dir(tmp_path, "", min_duration_s=.5)


def test_transcripts_are_chapter_local_and_conflicts_fail(tmp_path: Path) -> None:
    mini_speech(tmp_path)
    chapter = tmp_path / "10/100"
    utt = "10-100-0001"
    (chapter / "extra.trans.txt").write_text(f"{utt} CONFLICT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting"):
        scan_librispeech_split(tmp_path)
    (chapter / "extra.trans.txt").unlink()
    (chapter / "10-100.trans.txt").rename(tmp_path / "20/100/wrong.trans.txt")
    records, stats = scan_librispeech_split(tmp_path)
    assert stats["missing_transcript"] == 1 and all(r.speaker_id != "ls_10" for r in records)


def test_build_cli_all_manifests_feed_real_dataset_without_audio_copy(staged, tmp_path: Path) -> None:
    ls, wham, esc = staged
    before = {p.resolve(): hashlib.sha256(p.read_bytes()).hexdigest() for root in staged for p in root.rglob("*.wav")}
    output = tmp_path / "manifests"
    result = run_cli("build_manifests", ["--librispeech-dir", str(ls), "--wham-noise-dir", str(wham),
        "--esc50-dir", str(esc), "--output-dir", str(output), "--min-speech-sec", ".5",
        "--min-noise-sec", ".2", "--check-non-silent"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Speakers" in result.stdout and "speech" in result.stdout
    assert {p.name for p in output.iterdir()} == {"manifest_summary.json", *(
        f"{kind}_{split}.jsonl" for kind in ("speech", "noise") for split in ("train", "val", "test"))}
    summary = json.loads((output / "manifest_summary.json").read_text())
    assert summary["sources"]["librispeech"] == str(ls.resolve())
    noise_paths = []
    for split, expected_noise in [("train", 4), ("val", 2), ("test", 2)]:
        assert len(load_manifest(output / f"speech_{split}.jsonl")) == 3
        noise = load_manifest(output / f"noise_{split}.jsonl")
        assert len(noise) == expected_noise
        noise_paths.append({r.wav_path for r in noise})
        dataset = NearfieldTSEDataset(output / f"speech_{split}.jsonl", output / f"noise_{split}.jsonl",
            split=split, num_examples=4, segment_sec=.125, rir_backend="numpy_ism")
        batch = next(iter(DataLoader(dataset, batch_size=4, collate_fn=collate_tse_batch)))
        assert batch["mixture"].shape == (4, 2000) and batch["mixture"].dtype == torch.float32
        assert torch.isfinite(batch["mixture"]).all()
        assert summary["splits"][split]["speech"]["stats"]["total_speakers"] == 3
    assert not noise_paths[0] & noise_paths[1] and not noise_paths[1] & noise_paths[2] and not noise_paths[0] & noise_paths[2]
    after = {p.resolve(): hashlib.sha256(p.read_bytes()).hexdigest() for root in staged for p in root.rglob("*.wav")}
    assert before == after and not list(output.rglob("*.wav"))


def test_build_missing_optional_splits_and_invalid_roots(tmp_path: Path, caplog) -> None:
    mini_speech(tmp_path / "ls/train-clean-100")
    builder = script("build_manifests")
    output = tmp_path / "out"
    summary = builder.build_manifests(tmp_path / "ls", output)
    assert summary["splits"]["val"]["speech"]["stats"]["kept"] == 0
    assert len(list(output.glob("*.jsonl"))) == 6 and "Missing optional" in caplog.text
    with pytest.raises(FileNotFoundError):
        builder.build_manifests(tmp_path / "missing", output)


def tiny_config(tmp_path: Path) -> dict:
    cfg = load_config(ROOT / "configs/v0_tf_locoformer.yaml")
    cfg["model"]["params"].update(emb_dim=16, n_layers=1, ffn_hidden_dim=32, n_fft=64, win_length=64, hop_length=32)
    cfg["data"].update(num_examples=4, segment_sec=.125, rir_backend="numpy_ism",
        scenario_probabilities={"indoor_multi": 0., "indoor_empty": 0., "indoor_single": 1., "outdoor_freefield": 0.})
    cfg["validation_data"] = {"num_examples": 4, "base_seed": 1234}
    cfg["test_data"] = {"num_examples": 2, "base_seed": 5678}
    cfg["training"].update(epochs=1, batch_size=2, grad_accum_steps=1, num_workers=0,
        precision="fp32", ema_decay=.8, warmup_steps=0, val_max_samples=2,
        output_dir=str(tmp_path / "trained"), deterministic=True)
    return cfg


def test_eval_passthrough_cli_and_test_split(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path)
    config_path, report_path = tmp_path / "tiny.yaml", tmp_path / "passthrough.json"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = run_cli("eval_benchmark", ["--config", str(config_path), "--passthrough", "--split", "test",
        "--device", "cpu", "--max-samples", "2", "--output-json", str(report_path),
        "--override", "test_data.base_seed=777"])
    assert result.returncode == 0, result.stderr
    assert "| Scenario |" in result.stdout and "| overall |" in result.stdout
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["num_samples"] == 2 and report["evaluation"]["weights_source"] == "passthrough"
    assert report["evaluation"]["split"] == "test" and report["evaluation"]["base_seed"] == 777
    assert report["overall"]["si_sdri_db"] == 0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("source_args", [[], ["--passthrough", "--checkpoint", "unused.pt"]])
def test_eval_cli_requires_exactly_one_source(tmp_path: Path, source_args: list[str]) -> None:
    result = run_cli("eval_benchmark", ["--config", str(tmp_path / "absent.yaml"), *source_args])
    assert result.returncode == 2 and "usage:" in result.stderr


def test_eval_checkpoint_ema_and_raw_actually_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tiny_config(tmp_path)
    trainer = Trainer(cfg, device="cpu")
    trainer.fit()
    checkpoint = tmp_path / "trained/best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert any(not torch.equal(value, state["ema_state_dict"]["shadow"][name]) for name, value in state["model_state_dict"].items())
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    evaluation = script("eval_benchmark")
    real_evaluator = evaluation.TSEBenchmarkEvaluator
    expected = None
    inspected = []
    class WeightInspector(real_evaluator):
        def evaluate_model(self, model, *args, **kwargs):
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
            inspected.append(True)
            return super().evaluate_model(model, *args, **kwargs)
    monkeypatch.setattr(evaluation, "TSEBenchmarkEvaluator", WeightInspector)
    for raw in (False, True):
        expected = state["model_state_dict"] if raw else state["ema_state_dict"]["shadow"]
        report = evaluation.run_evaluation(cfg, checkpoint=checkpoint, no_ema=raw, max_samples=1, device="cpu")
        assert report["evaluation"]["weights_source"] == ("raw" if raw else "ema")
        path = tmp_path / f"{'raw' if raw else 'ema'}.json"
        result = run_cli("eval_benchmark", ["--config", str(config_path), "--checkpoint", str(checkpoint),
            "--device", "cpu", "--max-samples", "1", "--output-json", str(path), *(["--no-ema"] if raw else [])])
        assert result.returncode == 0, result.stderr
        assert json.loads(path.read_text())["evaluation"]["weights_source"] == ("raw" if raw else "ema")
    assert len(inspected) == 2


def test_eval_raw_fallback_and_malformed_ema(tmp_path: Path) -> None:
    cfg, evaluation = tiny_config(tmp_path), script("eval_benchmark")
    trainer = Trainer(cfg, device="cpu")
    path = tmp_path / "raw.pt"
    state = {"model_state_dict": trainer.model.state_dict()}
    torch.save(state, path)
    report = evaluation.run_evaluation(cfg, checkpoint=path, max_samples=0, device="cpu")
    assert report["evaluation"]["weights_source"] == "raw"
    torch.save({**state, "ema_state_dict": {"bad": "schema"}}, path)
    with pytest.raises(ValueError, match="shadow"):
        evaluation.run_evaluation(cfg, checkpoint=path, max_samples=0, device="cpu")
    for kwargs in [{}, {"passthrough": True, "checkpoint": path}]:
        with pytest.raises(ValueError, match="exactly one"):
            evaluation.run_evaluation(cfg, **kwargs)


@pytest.mark.parametrize("mode", ["streaming", "offline_full"])
def test_eval_xasr_wiring_without_optional_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    evaluation, calls = script("eval_benchmark"), []
    class FakeXASR:
        def __init__(self, root, **kwargs):
            assert root == tmp_path and kwargs == {"mode": mode, "provider": "cpu", "num_threads": 2}
        def transcribe(self, wav, sr=16000):
            assert wav.dtype == np.float32 and sr == 16000
            calls.append(len(wav))
            return "hello"
    monkeypatch.setattr(evaluation, "XASRTranscriber", FakeXASR)
    report = evaluation.run_evaluation(tiny_config(tmp_path), passthrough=True, device="cpu", max_samples=2,
        xasr_dir=tmp_path, xasr_mode=mode, xasr_threads=2)
    assert len(calls) == 2 and report["asr"] is not None
    assert report["evaluation"]["asr"]["mode"] == mode


def test_eval_reference_crop_note_preserves_dataset_api(staged, tmp_path: Path, caplog) -> None:
    builder, evaluation = script("build_manifests"), script("eval_benchmark")
    builder.build_manifests(staged[0], tmp_path / "manifests", min_speech_sec=.5)
    cfg = tiny_config(tmp_path)
    cfg["validation_data"].update(speech_manifest=str(tmp_path / "manifests/speech_val.jsonl"))
    class ASR:
        def transcribe(self, wav, sr=16000):
            return "hello"
    report = evaluation.run_evaluation(cfg, passthrough=True, device="cpu", max_samples=1, asr_backend=ASR())
    assert report["evaluation"]["reference_notes"] and "crop-aligned" in caplog.text


def test_server_configs_load_and_controlled_schedules() -> None:
    v0 = load_config(ROOT / "configs/v0_librispeech_4090d.yaml")
    v1 = load_config(ROOT / "configs/v1_librispeech_4090d.yaml")
    assert v0["model"]["name"] == "tf_locoformer" and v1["model"]["name"] == "tf_moss_fla"
    for key in ("data", "validation_data", "test_data", "loss", "stft"):
        assert v0[key] == v1[key]
    assert {k: v for k, v in v0["training"].items() if k != "output_dir"} == {k: v for k, v in v1["training"].items() if k != "output_dir"}
    assert v0["data"]["num_examples"] == 8000 and v0["data"]["rir_backend"] == "pra"
    assert v0["validation_data"]["num_examples"] == 200 and v0["test_data"]["num_examples"] == 400
    assert v0["training"]["num_workers"] == 6 and v0["training"]["precision"] == "bf16"
