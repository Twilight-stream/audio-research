"""Optional offline polar-mask projection and waveform observation addition."""

import math

import torch
from torch import nn

from nearfield_tse.stft import STFTFrontend


def presence_gate_from_aux(aux: dict[str, torch.Tensor], batch_size: int,
                           device: torch.device | str) -> torch.Tensor | None:
    """Resolve probability gates (preferred) or sigmoid logits to float32 [B].

    [B,1] gates are squeezed; frame-wise [B,T] probabilities are averaged for
    utterance-level evaluation. Missing presence predictions disable gating.
    """
    value = aux.get("presence_gate")
    logits = value is None
    if logits:
        value = aux.get("presence_logits")
    if value is None:
        return None
    if (not isinstance(value, torch.Tensor) or value.ndim not in (1, 2)
            or value.shape[0] != batch_size or value.numel() == 0):
        raise ValueError("presence prediction must have shape [B], [B,1] or [B,T]")
    gate = value.to(device=device, dtype=torch.float32)
    if not torch.isfinite(gate).all():
        raise ValueError("presence prediction must be finite")
    gate = gate.sigmoid() if logits else gate
    if ((gate < 0) | (gate > 1)).any():
        raise ValueError("presence probabilities must lie in [0,1]")
    return gate.mean(dim=1) if gate.ndim == 2 else gate


class PolarOACalibrator(nn.Module):
    """Project a relative polar mask, then mix back a fixed observation fraction.

    Identity settings bypass analysis, clipping and synthesis exactly. max_gain
    caps the magnitude ratio before its alpha power, only during nonidentity
    polar projection. gamma=0 uses the mixture phase in the projected spectrum;
    waveform synthesis/reanalysis need not retain that phase exactly because an
    arbitrary modified STFT is not necessarily a consistent spectrogram.
    presence_gate_oa optionally scales observation addition per utterance;
    absent gates retain the ordinary OA rule. Hard muting is applied afterwards
    by the evaluation wrapper so OA cannot reintroduce an attenuated clip.
    """

    def __init__(self, oa_weight: float = 0., polar_alpha: float = 1., polar_gamma: float = 1.,
                 n_fft: int = 512, win_length: int = 512, hop_length: int = 256,
                 max_gain: float = 2., eps: float = 1e-8, presence_gate_oa: bool = False) -> None:
        super().__init__()
        if not math.isfinite(oa_weight) or not 0 <= oa_weight <= 1:
            raise ValueError("oa_weight must lie in [0,1]")
        if not math.isfinite(polar_alpha) or not 0 < polar_alpha <= 2:
            raise ValueError("polar_alpha must lie in (0,2]")
        if not math.isfinite(polar_gamma) or not 0 <= polar_gamma <= 1:
            raise ValueError("polar_gamma must lie in [0,1]")
        if any(not math.isfinite(v) or v <= 0 for v in (max_gain, eps)):
            raise ValueError("max_gain and eps must be finite and positive")
        self.oa_weight, self.polar_alpha, self.polar_gamma = oa_weight, polar_alpha, polar_gamma
        self.max_gain, self.eps = max_gain, eps
        self.presence_gate_oa = bool(presence_gate_oa)
        self.stft = STFTFrontend(n_fft, win_length, hop_length)

    @property
    def is_identity(self) -> bool:
        return self.oa_weight == 0 and self.polar_alpha == 1 and self.polar_gamma == 1

    def project_spectrum(self, est_spec: torch.Tensor, mixture_spec: torch.Tensor) -> torch.Tensor:
        """Project matched real/imag [B,2,F,T] spectra, before STFT consistency."""
        if est_spec.shape != mixture_spec.shape or est_spec.device != mixture_spec.device:
            raise ValueError("estimated and mixture spectra must have matching shapes and device")
        with torch.amp.autocast(device_type=est_spec.device.type, enabled=False):
            estimate = self.stft.spec_to_complex(est_spec.float())
            mixture = self.stft.spec_to_complex(mixture_spec.float())
            if self.polar_alpha == 1 and self.polar_gamma == 1:
                return est_spec.float()
            ratio = (estimate.abs()/(mixture.abs()+self.eps)).clamp(0, self.max_gain)
            gain = ratio.pow(self.polar_alpha)
            if self.polar_gamma == 0:
                projected = mixture*gain  # Exact mixture-phase construction.
            else:
                delta = torch.angle(estimate*mixture.conj())
                phase = torch.angle(mixture)+self.polar_gamma*delta
                projected = torch.polar(mixture.abs()*gain, phase)
            return self.stft.complex_to_spec(projected)

    def calibrate(self, est_wav: torch.Tensor, mixture_wav: torch.Tensor,
                  presence_gate: torch.Tensor | None = None) -> torch.Tensor:
        """Calibrate matching nonempty mono [B,L] tensors; return float32 audio."""
        if (est_wav.ndim != 2 or min(est_wav.shape) < 1 or est_wav.shape != mixture_wav.shape
                or est_wav.device != mixture_wav.device or not est_wav.is_floating_point()
                or not mixture_wav.is_floating_point()):
            raise ValueError("waveforms must have matching nonempty floating [B,L] shapes and device")
        if not torch.isfinite(est_wav).all() or not torch.isfinite(mixture_wav).all():
            raise ValueError("calibration waveforms must be finite")
        if self.is_identity:
            return est_wav
        with torch.amp.autocast(device_type=est_wav.device.type, enabled=False):
            mixture, projected = mixture_wav.float(), est_wav.float()
            gate = (presence_gate_from_aux({"presence_gate": presence_gate}, len(est_wav), est_wav.device)
                    if self.presence_gate_oa and presence_gate is not None and self.oa_weight > 0 else None)
            if self.oa_weight == 1 and gate is None:
                return mixture
            if self.polar_alpha != 1 or self.polar_gamma != 1:
                spectrum = self.project_spectrum(self.stft.forward_stft(projected), self.stft.forward_stft(mixture))
                projected = self.stft.inverse_stft(spectrum, length=mixture.shape[-1])
            if self.oa_weight == 0:
                return projected
            if gate is not None:
                weight = self.oa_weight*gate[:, None]
                return (1-weight)*projected+weight*mixture
            return (1-self.oa_weight)*projected+self.oa_weight*mixture

    def forward(self, est_wav: torch.Tensor, mixture_wav: torch.Tensor,
                presence_gate: torch.Tensor | None = None) -> torch.Tensor:
        return self.calibrate(est_wav, mixture_wav, presence_gate)
