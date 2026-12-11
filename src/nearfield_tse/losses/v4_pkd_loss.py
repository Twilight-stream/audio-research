"""Progressive offline-teacher distillation for aligned causal student audio."""

from dataclasses import replace
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelOutput
from nearfield_tse.registry import LOSS_REGISTRY
from nearfield_tse.stft import STFTFrontend
from .v3_asr_losses import V3ASRCoOptLoss, _wave_pair


@LOSS_REGISTRY.register("v4_streaming_pkd")
class StreamingPKDLoss(nn.Module):
    """V3 supervision plus optional frozen-teacher waveform/complex/magnitude L1.

    Student audio is delay-compensated by the model. Magnitude supervision is
    reanalyzed from that audio with the base loss's offline frontend, avoiding
    a frame-count mismatch with the causal model's extra flush frames. Teacher
    and student spectra are also reanalyzed on one shared 512/512/256 frontend;
    original teacher/model STFT hops never have to match.

    batch['teacher_wav'] is optional, and batch['pkd_progress'] is a scalar in
    [0,1] (default 1). This class does not instantiate or train a teacher.
    """

    def __init__(self, pkd_weight: float = .5, pkd_warmup_ratio: float = .1,
                 waveform_weight: float = 1., complex_weight: float = 1.,
                 magnitude_weight: float = 1., **base_params: Any) -> None:
        super().__init__()
        if any(not math.isfinite(w) or w < 0 for w in (pkd_weight, waveform_weight, complex_weight, magnitude_weight)):
            raise ValueError("PKD weights must be finite and nonnegative")
        if not math.isfinite(pkd_warmup_ratio) or not 0 <= pkd_warmup_ratio <= 1:
            raise ValueError("pkd_warmup_ratio must lie in [0,1]")
        self.pkd_weight, self.pkd_warmup_ratio = pkd_weight, pkd_warmup_ratio
        self.waveform_weight, self.complex_weight, self.magnitude_weight = waveform_weight, complex_weight, magnitude_weight
        self.base_loss = V3ASRCoOptLoss(**base_params)
        self.distill_stft = STFTFrontend()

    def progressive_weight(self, progress: float) -> float:
        if not math.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError("PKD progress must lie in [0,1]")
        return self.pkd_weight*(min(1., progress/self.pkd_warmup_ratio) if self.pkd_warmup_ratio else 1.)

    def _distill_waveforms(self, student: torch.Tensor, teacher: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        _wave_pair(student, teacher)
        with torch.amp.autocast(device_type=student.device.type, enabled=False):
            student, teacher = student.float(), teacher.detach().float()
            student_spec = self.distill_stft.forward_stft(student)
            teacher_spec = self.distill_stft.forward_stft(teacher)
            wave = F.l1_loss(student, teacher)
            complex_loss = F.l1_loss(student_spec, teacher_spec)
            eps = self.base_loss.eps
            mag = F.l1_loss((student_spec.square().sum(1)+eps).pow(.15),
                            (teacher_spec.square().sum(1)+eps).pow(.15))
            total = self.waveform_weight*wave+self.complex_weight*complex_loss+self.magnitude_weight*mag
        return total, {"loss_pkd_wav": float(wave.detach()), "loss_pkd_complex": float(complex_loss.detach()),
                       "loss_pkd_mag": float(mag.detach())}

    def distill_loss(self, student_out: ModelOutput, teacher_out: ModelOutput) -> tuple[torch.Tensor, dict[str, float]]:
        return self._distill_waveforms(student_out.est_wav, teacher_out.est_wav)

    def distill_terms(self, student_out: ModelOutput, teacher_out: ModelOutput) -> tuple[torch.Tensor, dict[str, float]]:
        return self.distill_loss(student_out, teacher_out)

    def forward(self, out: ModelOutput, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        supervised = out
        if self.base_loss.stft is not None:
            with torch.amp.autocast(device_type=out.est_wav.device.type, enabled=False):
                supervised = replace(out, est_spec=self.base_loss.stft.forward_stft(out.est_wav.float()))
        loss, stats = self.base_loss(supervised, batch)
        raw, weight = loss.new_zeros(()), 0.
        details = {"loss_pkd_wav": 0., "loss_pkd_complex": 0., "loss_pkd_mag": 0.}
        if batch.get("teacher_wav") is not None:
            weight = self.progressive_weight(float(batch.get("pkd_progress", 1.)))
            if weight > 0:
                raw, details = self._distill_waveforms(out.est_wav, batch["teacher_wav"])
                loss = loss+weight*raw
        stats.update(loss=float(loss.detach()), loss_pkd=float(raw.detach()), pkd_weight=weight, **details)
        return loss, stats
