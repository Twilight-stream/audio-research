"""Scale-sensitive active SDR and mixture-relative inactive attenuation loss."""

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelOutput
from nearfield_tse.registry import LOSS_REGISTRY
from nearfield_tse.stft import STFTFrontend


@LOSS_REGISTRY.register("active_inactive_sdr")
class ActiveInactiveSDRLoss(nn.Module):
    """Per-example dB loss, averaged over batch size after inactive weighting.

    Optional magnitude L1 uses batch['target_spec'] when supplied; otherwise the
    loss STFT must match the model frontend (defaults 512/512/256, offline).
    """

    def __init__(self, active_tau: float = 1e-3, inactive_tau: float = 1e-5,
                 inactive_weight: float = 1.0, mag_weight: float = 0.0,
                 eps: float = 1e-8, n_fft: int = 512, win_length: int = 512,
                 hop_length: int = 256) -> None:
        super().__init__()
        if any(not math.isfinite(x) or x <= 0 for x in (active_tau, inactive_tau, eps)):
            raise ValueError("tau values and eps must be finite and positive")
        if any(not math.isfinite(x) or x < 0 for x in (inactive_weight, mag_weight)):
            raise ValueError("loss weights must be finite and nonnegative")
        self.active_tau, self.inactive_tau = active_tau, inactive_tau
        self.inactive_weight, self.mag_weight, self.eps = inactive_weight, mag_weight, eps
        self.stft = STFTFrontend(n_fft, win_length, hop_length) if mag_weight else None

    def forward(self, out: ModelOutput, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.amp.autocast(device_type=out.est_wav.device.type, enabled=False):
            est, target, mixture = out.est_wav.float(), batch["target"].float(), batch["mixture"].float()
            active = batch["is_target_active"].bool()
            if est.ndim != 2 or min(est.shape) < 1 or est.shape != target.shape or est.shape != mixture.shape:
                raise ValueError("estimate, target and mixture must have matching nonempty [B,L] shapes")
            if active.shape != (est.shape[0],):
                raise ValueError("is_target_active must have shape [B]")
            tgt_e, err_e = target.square().sum(-1), (target - est).square().sum(-1)
            mix_e, est_e = mixture.square().sum(-1), est.square().sum(-1)
            loss_active = -10 * torch.log10((tgt_e + self.eps) / (err_e + self.active_tau * tgt_e + self.eps))
            loss_inactive = 10 * torch.log10((est_e + self.inactive_tau * mix_e + self.eps) / (mix_e + self.eps))
            loss = torch.where(active, loss_active, self.inactive_weight * loss_inactive).mean()
            if self.stft is not None:
                target_spec = batch.get("target_spec")
                if target_spec is None:
                    target_spec = self.stft.forward_stft(target)
                target_spec = target_spec.float()
                if target_spec.shape != out.est_spec.shape:
                    raise ValueError("target and estimate spectrogram shapes must match for magnitude loss")
                # Smooth the zero-magnitude derivative, including silent targets.
                est_mag = (out.est_spec.float().square().sum(1) + self.eps).pow(0.15)
                tgt_mag = (target_spec.square().sum(1) + self.eps).pow(0.15)
                loss = loss + self.mag_weight * F.l1_loss(est_mag, tgt_mag)
        n_active = int(active.sum().item())
        return loss, {"loss": float(loss.detach()),
            "loss_active": float(loss_active[active].detach().mean()) if n_active else 0.0,
            "loss_inactive": float(loss_inactive[~active].detach().mean()) if n_active < len(active) else 0.0,
            "n_active": float(n_active), "n_inactive": float(len(active) - n_active)}
