"""V0-V2 training: sample-correct accumulation, EMA and bounded checkpoints."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
import logging
import math
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

import nearfield_tse.losses  # Populate registries without relying on CLI imports.
import nearfield_tse.models
from nearfield_tse.contracts import ModelInput
from nearfield_tse.data import NearfieldTSEDataset, collate_tse_batch
from nearfield_tse.eval import TSEBenchmarkEvaluator
from nearfield_tse.losses import cross_radius_consistency_loss
from nearfield_tse.registry import LOSS_REGISTRY, MODEL_REGISTRY
from nearfield_tse.utils.seed import seed_everything

LOGGER = logging.getLogger(__name__)


def sample_consistent_radius(batch: dict[str, Any], rng: torch.Generator | None = None,
                             min_radius: float = .5, max_radius: float = 2.5,
                             margin: float = .05) -> tuple[torch.Tensor, torch.Tensor]:
    """Perturb active queries strictly within the same source-selection interval.

    Prefer tensor distance fields; older batches may use AudioMeta objects.
    Missing target/distance metadata disables CRC for that item. A nearest
    interferer of -1 (or +inf) explicitly means no interferers. Inactive items
    and unsafe original queries are unchanged. Sampling never mutates batch.
    """
    if not all(math.isfinite(v) for v in (min_radius, max_radius, margin)) or not 0 < min_radius < max_radius or margin < 0:
        raise ValueError("invalid radius interval or margin")
    query = batch["query_radius"]
    if query.ndim != 1 or not torch.isfinite(query).all() or (query <= 0).any():
        raise ValueError("query_radius must be finite positive meters [B]")
    radii = query.float().clone()
    active = batch["is_target_active"].to(device=query.device, dtype=torch.bool)
    if active.shape != query.shape:
        raise ValueError("activity and radius must have matching [B] shapes")
    metas = batch.get("metas", [])
    def distances(key: str) -> torch.Tensor:
        if key in batch:
            result = torch.as_tensor(batch[key], device=query.device, dtype=torch.float32)
        elif len(metas) == len(query):
            values = [meta.target_distance_m if key == "target_distance_m" else
                      min(meta.interferer_distances_m, default=-1.) for meta in metas]
            result = torch.tensor([float("nan") if v is None else v for v in values], device=query.device)
        else:
            result = torch.full_like(radii, float("nan"))
        if result.shape != query.shape:
            raise ValueError(f"{key} must have shape [B]")
        return result
    target, nearest = distances("target_distance_m"), distances("min_interferer_distance_m")
    nearest = torch.where(nearest == -1, float("inf"), nearest)
    low = (target + margin).clamp_min(min_radius)
    high = (nearest - margin).clamp_max(max_radius)
    valid = (active & torch.isfinite(target) & (target > 0) & (nearest > 0)
             & (high-low > 2*margin) & (radii > target+margin) & (radii < nearest-margin))
    if valid.any():
        # nextafter keeps endpoints strict even when a random draw is zero.
        lower = torch.nextafter(low[valid], torch.full_like(low[valid], float("inf")))
        upper = torch.nextafter(high[valid], torch.full_like(high[valid], float("-inf")))
        sample_device = rng.device if rng is not None else query.device
        draw = torch.rand(int(valid.sum()), generator=rng, device=sample_device).to(query.device)
        sampled = lower + draw*(upper-lower)
        alternative = torch.where(radii[valid] < (lower+upper)/2, lower*.25+upper*.75, lower*.75+upper*.25)
        radii[valid] = torch.where(sampled == radii[valid], alternative, sampled)
    return radii, valid


class _LossAverages:
    """Subset loss means use subset counts; other metrics use batch samples."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.weights: dict[str, float] = {}

    def add(self, stats: dict[str, float], size: int) -> None:
        for key, value in stats.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            weight = stats.get("n_active", size) if key in ("loss_active", "loss_mag", "loss_mel", "artifact_ratio") else stats.get("n_inactive", size) if key == "loss_inactive" else size
            if key.startswith("n_"):
                self.sums[key] = self.sums.get(key, 0.) + value
                self.weights[key] = 1.
            else:
                self.sums[key] = self.sums.get(key, 0.) + value*weight
                self.weights[key] = self.weights.get(key, 0.) + weight

    def summary(self, prefix: str) -> dict[str, float]:
        return {f"{prefix}_{key}": value/self.weights[key] if self.weights[key] else 0.
                for key, value in self.sums.items() if key != "loss"}


class ModelEMA:
    """EMA of persistent model state; non-floating buffers are copied exactly."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = False) -> None:
        if not math.isfinite(decay) or not 0 < decay < 1:
            raise ValueError("EMA decay must lie in (0,1)")
        self.decay, self.num_updates = decay, 0
        self.warmup = warmup
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = min(self.decay, (1.0+self.num_updates)/(10.0+self.num_updates)) if self.warmup else self.decay
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[key].lerp_(value.detach(), 1 - decay)
            else:
                self.shadow[key].copy_(value)
        self.num_updates += 1

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "num_updates": self.num_updates, "warmup": self.warmup,
                "shadow": {k: v.clone() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not 0 < state["decay"] < 1 or state["shadow"].keys() != self.shadow.keys():
            raise ValueError("EMA state does not match model or decay is invalid")
        for key, value in state["shadow"].items():
            if value.shape != self.shadow[key].shape:
                raise ValueError(f"EMA shape mismatch: {key}")
            self.shadow[key].copy_(value.to(self.shadow[key]))
        self.decay, self.num_updates = state["decay"], state["num_updates"]
        self.warmup = bool(state.get("warmup", False))

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        try:
            model.load_state_dict(self.shadow)
            yield
        finally:
            model.load_state_dict(backup)


class WarmupCosineScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Per-update schedule; checkpointed horizon is preserved when resuming.

    Update zero starts at base_lr/warmup_steps (or base_lr with no warmup).
    The final planned update uses min_lr; extending training holds that floor.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int,
                 total_steps: int, min_lr: float) -> None:
        if warmup_steps < 0 or total_steps < 1 or not 0 <= min_lr <= min(g["lr"] for g in optimizer.param_groups):
            raise ValueError("invalid warmup, total_steps or min_lr")
        self.warmup_steps, self.total_steps, self.min_lr = warmup_steps, total_steps, min_lr
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        if self.warmup_steps and self.last_epoch < self.warmup_steps:
            return [base * (self.last_epoch + 1) / self.warmup_steps for base in self.base_lrs]
        progress = min(1.0, max(0.0, (self.last_epoch - self.warmup_steps) /
                                max(1, self.total_steps - self.warmup_steps - 1)))
        return [self.min_lr + (base - self.min_lr) * .5 * (1 + math.cos(math.pi * progress))
                for base in self.base_lrs]


class Trainer:
    """Train epoch-boundary-resumable runs, storing only last.pt and best.pt.

    Validation uses EMA for both loss and Golden Evaluation metrics. Validation
    manifests can be overridden through validation_data; otherwise the data
    configuration is reused with deterministic val mixing and a different seed.
    Callers own corpus/speaker-disjoint manifest selection. Workers are recreated
    after set_epoch, so dynamic dataset epoch state propagates on Windows too.
    """

    def __init__(self, cfg: dict[str, Any], train_dataset: Dataset | None = None,
                 val_dataset: Dataset | None = None, device: str | None = None,
                 output_dir: str | Path | None = None) -> None:
        self.cfg = deepcopy(cfg)
        settings = self.cfg["training"]
        if self.cfg.get("sample_rate", 16000) != 16000:
            raise ValueError("V0 training requires sample_rate=16000")
        self.seed = int(self.cfg.get("seed", 42))
        seed_everything(self.seed, deterministic=bool(settings.get("deterministic", False)))
        requested = device or settings.get("device", "auto")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
        if self.device.type not in ("cpu", "cuda") or (self.device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"unsupported/unavailable device: {self.device}")
        self.precision = settings.get("precision", "fp32")
        if self.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("precision must be fp32, bf16 or fp16")
        if self.device.type == "cpu" and self.precision != "fp32":
            LOGGER.warning("CPU trainer uses fp32; requested precision=%s", self.precision)
            self.precision = "fp32"
        if self.device.type == "cuda" and self.precision == "bf16" and not torch.cuda.is_bf16_supported():
            LOGGER.warning("CUDA bf16 unsupported; falling back to fp32")
            self.precision = "fp32"
        self.epochs = self._integer(settings, "epochs", 100, minimum=1)
        self.batch_size = self._integer(settings, "batch_size", 4, minimum=1)
        self.grad_accum_steps = self._integer(settings, "grad_accum_steps", 1, minimum=1)
        self.num_workers = self._integer(settings, "num_workers", 0, minimum=0)
        self.val_every_epochs = self._integer(settings, "val_every_epochs", 1, minimum=1)
        self.val_max_samples = self._integer(settings, "val_max_samples", 64, minimum=1)
        self.max_grad_norm = float(settings.get("max_grad_norm", 5.0))
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        self.crc_weight = float(settings.get("crc_weight", 0.))
        if not math.isfinite(self.crc_weight) or self.crc_weight < 0:
            raise ValueError("crc_weight must be finite and nonnegative")
        self.model = MODEL_REGISTRY.build(self.cfg["model"]["name"], **self.cfg["model"]["params"]).to(self.device)
        loss_params = dict(self.cfg["loss"]["params"])
        if loss_params.get("mag_weight", 0) > 0 and hasattr(self.model, "stft"):
            for key in ("n_fft", "win_length", "hop_length"):
                loss_params.setdefault(key, getattr(self.model.stft, key))
        self.loss_fn = LOSS_REGISTRY.build(self.cfg["loss"]["name"], **loss_params).to(self.device)
        data_cfg = dict(self.cfg.get("data", {}))
        self.train_dataset = train_dataset if train_dataset is not None else NearfieldTSEDataset(**{**data_cfg, "split": "train"})
        val_cfg = {**data_cfg, "base_seed": int(data_cfg.get("base_seed", self.seed)) + 1000003,
                   "num_examples": self.val_max_samples, **self.cfg.get("validation_data", {}), "split": "val"}
        self.val_dataset = val_dataset if val_dataset is not None else NearfieldTSEDataset(**val_cfg)
        if hasattr(self.val_dataset, "set_speaker_label_map") and hasattr(self.train_dataset, "speaker_to_idx"):
            self.val_dataset.set_speaker_label_map(self.train_dataset.speaker_to_idx)
        if len(self.train_dataset) == 0 or len(self.val_dataset) == 0:
            raise ValueError("training and validation datasets must be nonempty")
        lr, weight_decay = float(settings.get("lr", 1e-3)), float(settings.get("weight_decay", 1e-2))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay,
                                           betas=tuple(settings.get("betas", (0.9, 0.999))))
        batches = math.ceil(len(self.train_dataset) / self.batch_size)
        total_steps = self._integer(settings, "total_steps", math.ceil(batches / self.grad_accum_steps) * self.epochs, minimum=1)
        warmup = self._integer(settings, "warmup_steps", 500, minimum=0)
        self.scheduler = WarmupCosineScheduler(self.optimizer, warmup, total_steps, float(settings.get("min_lr", 1e-5)))
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda" and self.precision == "fp16")
        ema_decay = float(settings.get("ema_decay", 0))
        if not math.isfinite(ema_decay) or not 0 <= ema_decay < 1:
            raise ValueError("ema_decay must lie in [0,1)")
        self.ema = ModelEMA(self.model, ema_decay, warmup=bool(settings.get("ema_warmup", False))) if ema_decay > 0 else None
        self._last_val_stats: dict[str, float] = {}
        self.evaluator = TSEBenchmarkEvaluator()
        self.output_dir = Path(output_dir or settings.get("output_dir", "checkpoints/v0_tf_locoformer"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.epoch: int = 0
        self.global_step: int = 0
        self.best_score: float | None = None

    @staticmethod
    def _integer(settings: dict[str, Any], key: str, default: int, minimum: int) -> int:
        value = settings.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
        return value

    def _autocast(self) -> torch.amp.autocast:
        return torch.amp.autocast(device_type=self.device.type, enabled=self.precision != "fp32",
                                  dtype=torch.bfloat16 if self.precision == "bf16" else torch.float16)

    def _batch(self, batch: dict[str, Any]) -> tuple[ModelInput, dict[str, Any]]:
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        mixture = batch["mixture"]
        inp = ModelInput(mixture=mixture, query_radius=batch["query_radius"],
            lengths=torch.full((mixture.shape[0],), mixture.shape[1], dtype=torch.long, device=self.device))
        return inp, batch

    def _optimizer_step(self, samples: int) -> bool:
        self.scaler.unscale_(self.optimizer)
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(samples)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        if not torch.isfinite(norm):
            LOGGER.warning("Skipping optimizer update at step %d: non-finite gradients", self.global_step)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            return False
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.global_step += 1
        if self.ema is not None:
            self.ema.update(self.model)
        self.optimizer.zero_grad(set_to_none=True)
        return True

    def train_epoch(self, epoch: int) -> dict[str, Any]:
        if hasattr(self.train_dataset, "set_epoch"):
            self.train_dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(self.seed + epoch)
        loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, persistent_workers=False, collate_fn=collate_tse_batch,
            generator=generator, pin_memory=self.device.type == "cuda")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        window_samples, window_bad, skipped, loss_sum, count = 0, False, 0, 0.0, 0
        starting_step = self.global_step
        averages = _LossAverages()
        for index, batch in enumerate(loader):
            if not window_bad:
                inp, batch = self._batch(batch)
                with self._autocast():
                    out = self.model(inp)
                    loss, stats = self.loss_fn(out, batch)
                    if self.crc_weight > 0:
                        radii, valid = sample_consistent_radius(batch)
                        loss_crc = loss.new_zeros(())
                        if valid.any():
                            crc_input = ModelInput(inp.mixture[valid],
                                lengths=inp.lengths[valid] if inp.lengths is not None else None,
                                query_radius=radii[valid])
                            out_crc = self.model(crc_input)
                            loss_crc = cross_radius_consistency_loss(out.est_wav[valid], out_crc.est_wav, batch["target"][valid])
                            loss = loss + self.crc_weight*loss_crc
                        stats = {**stats, "loss_crc": float(loss_crc.detach())}
                if not torch.isfinite(loss):
                    LOGGER.warning("Skipping accumulation window at step %d: non-finite loss", self.global_step)
                    self.optimizer.zero_grad(set_to_none=True)
                    window_bad = True
                else:
                    size = len(inp.mixture)
                    self.scaler.scale(loss * size).backward()
                    window_samples += size
                    loss_sum += float(loss.detach()) * size
                    count += size
                    averages.add(stats, size)
            if (index + 1) % self.grad_accum_steps == 0 or index + 1 == len(loader):
                if window_bad:
                    skipped += 1
                elif window_samples and not self._optimizer_step(window_samples):
                    skipped += 1
                window_samples, window_bad = 0, False
        return {"train_loss": loss_sum / count if count else None,
                "optimizer_steps": self.global_step - starting_step, "skipped_steps": skipped,
                **averages.summary("train")}

    @torch.no_grad()
    def validate(self) -> tuple[float | None, float | None]:
        self._last_val_stats = {}
        averages = _LossAverages()
        was_training = self.model.training
        context = self.ema.average_parameters(self.model) if self.ema is not None else nullcontext()
        try:
            with context:
                self.model.eval()
                report = self.evaluator.evaluate_model(self.model, self.val_dataset,
                    max_samples=self.val_max_samples, batch_size=self.batch_size, device=str(self.device))
                count = min(len(self.val_dataset), self.val_max_samples)
                loader = DataLoader(Subset(self.val_dataset, range(count)), batch_size=self.batch_size,
                                    collate_fn=collate_tse_batch, generator=torch.Generator().manual_seed(self.seed))
                loss_sum, samples = 0.0, 0
                for batch in loader:
                    inp, batch = self._batch(batch)
                    with self._autocast():
                        loss, stats = self.loss_fn(self.model(inp), batch)
                    if torch.isfinite(loss):
                        loss_sum += float(loss) * len(inp.mixture)
                        samples += len(inp.mixture)
                        averages.add(stats, len(inp.mixture))
                val_loss = loss_sum / samples if samples else None
                self._last_val_stats = averages.summary("val")
                score = report["overall"]["si_sdri_db"]
                if score is None and val_loss is not None:
                    score = -val_loss
                return val_loss, score
        finally:
            self.model.train(was_training)

    def _checkpoint(self, name: str) -> None:
        if name not in ("last.pt", "best.pt"):
            raise ValueError("only last.pt and best.pt are permitted")
        payload = {"epoch": self.epoch, "global_step": self.global_step, "best_score": self.best_score,
            "model_state_dict": self.model.state_dict(), "ema_state_dict": self.ema.state_dict() if self.ema else None,
            "optimizer_state_dict": self.optimizer.state_dict(), "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(), "config": self.cfg,
            "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                          "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        path, temporary = self.output_dir / name, self.output_dir / (name + ".tmp")
        try:
            with temporary.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def resume(self, checkpoint_path: str | Path) -> None:
        """Restore trusted local checkpoints at completed epoch boundaries."""
        state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.scaler.load_state_dict(state["scaler_state_dict"])
        if (self.ema is None) != (state["ema_state_dict"] is None):
            raise ValueError("resume EMA setting must match checkpoint")
        if self.ema is not None:
            self.ema.load_state_dict(state["ema_state_dict"])
        self.epoch, self.global_step, self.best_score = state["epoch"], state["global_step"], state["best_score"]
        rng = state["rng_state"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([value.cpu() for value in rng["cuda"]])

    def fit(self) -> list[dict[str, Any]]:
        summaries = []
        for epoch in range(self.epoch, self.epochs):
            summary = self.train_epoch(epoch)
            val_loss, val_score = self.validate() if (epoch + 1) % self.val_every_epochs == 0 else (None, None)
            if (epoch + 1) % self.val_every_epochs == 0:
                summary.update(self._last_val_stats)
            improved = val_score is not None and (self.best_score is None or val_score > self.best_score)
            if improved:
                self.best_score = val_score
            self.epoch = epoch + 1
            summary.update(epoch=self.epoch, global_step=self.global_step, val_loss=val_loss,
                           val_score=val_score, best_score=self.best_score, lr=self.optimizer.param_groups[0]["lr"])
            if improved:
                self._checkpoint("best.pt")
            self._checkpoint("last.pt")
            with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(summary, allow_nan=False) + "\n")
            LOGGER.info("epoch summary: %s", summary)
            summaries.append(summary)
        return summaries
