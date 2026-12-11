"""V2 balanced waveform loss, blind acoustics and gated speaker supervision.

Room targets retain the mixer order: [log(max(rt60_s,.05)),
log(max(t_mix_s,.015)), log(max(room_volume_m3,10))]. They are log physical
quantities, without an additional dataset-specific normalization.
"""

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelOutput
from nearfield_tse.registry import LOSS_REGISTRY
from .baseline_losses import ActiveInactiveSDRLoss


def _auxiliary_losses(out: ModelOutput, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared V2/V3 masks; room order is [log RT60, log t_mix, log volume]."""
    with torch.amp.autocast(device_type=out.est_wav.device.type, enabled=False):
        zero = out.est_wav.new_zeros((), dtype=torch.float32)
        room_loss, presence_loss, spk_loss = zero, zero, zero
        aux = out.aux
        if "room_pred" in aux and "room_params" in batch and "room_params_valid" in batch:
            valid = batch["room_params_valid"].bool()
            if valid.any():
                room_loss = F.smooth_l1_loss(aux["room_pred"][valid].float(), batch["room_params"][valid].float())
        if "presence_logits" in aux:
            presence_loss = F.binary_cross_entropy_with_logits(aux["presence_logits"].float(),
                                                               batch["is_target_active"].float())
        if "spk_logits" in aux and "target_speaker_idx" in batch:
            labels = batch["target_speaker_idx"].long()
            logits = aux["spk_logits"].float()
            valid = batch["is_target_active"].bool() & (labels >= 0) & (labels < logits.shape[-1])
            if valid.any():
                spk_loss = F.cross_entropy(logits[valid], labels[valid])
        return room_loss, presence_loss, spk_loss


def cross_radius_consistency_loss(est_a: torch.Tensor, est_b: torch.Tensor,
                                  target_a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Target-RMS-normalized L1 for two radii selecting the same active source."""
    if est_a.ndim != 2 or min(est_a.shape) < 1 or est_a.shape != est_b.shape or est_a.shape != target_a.shape:
        raise ValueError("CRC waveforms must have matching nonempty [B,L] shapes")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    with torch.amp.autocast(device_type=est_a.device.type, enabled=False):
        rms = target_a.float().square().mean(-1).sqrt().clamp_min(eps)
        l1 = (est_a.float() - est_b.float()).abs().mean(-1)
        return (l1 / rms).mean()


@LOSS_REGISTRY.register("v2_nearfield_multitask")
class NearfieldMultiTaskLoss(nn.Module):
    """Balanced SDR/magnitude objective with optional, masked V2 auxiliary terms."""

    def __init__(self, active_tau: float = .001, inactive_tau: float = .01,
                 inactive_weight: float = .2, mag_weight: float = 1.,
                 room_weight: float = .1, presence_weight: float = .1,
                 spk_weight: float = .1, eps: float = 1e-8,
                 n_fft: int = 512, win_length: int = 512, hop_length: int = 256) -> None:
        super().__init__()
        if any(not math.isfinite(w) or w < 0 for w in (room_weight, presence_weight, spk_weight)):
            raise ValueError("auxiliary weights must be finite and nonnegative")
        self.base_loss = ActiveInactiveSDRLoss(active_tau, inactive_tau, inactive_weight,
                                               mag_weight, eps, n_fft, win_length, hop_length)
        self.room_weight, self.presence_weight, self.spk_weight = room_weight, presence_weight, spk_weight

    def forward(self, out: ModelOutput, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        loss, stats = self.base_loss(out, batch)
        with torch.amp.autocast(device_type=out.est_wav.device.type, enabled=False):
            room_loss, presence_loss, spk_loss = _auxiliary_losses(out, batch)
            loss = loss + self.room_weight*room_loss + self.presence_weight*presence_loss + self.spk_weight*spk_loss
        stats.update(loss=float(loss.detach()), loss_room=float(room_loss.detach()),
                     loss_presence=float(presence_loss.detach()), loss_spk=float(spk_loss.detach()), loss_crc=0.)
        return loss, stats
