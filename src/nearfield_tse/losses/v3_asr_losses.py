"""Differentiable artifact-bounded SDR and 80-bin log-Mel ASR alignment.

The Mel objective uses HTK frequency spacing, natural log power, a periodic
Hann window and centered zero padding at 16kHz (25ms/10ms). It is a training
surrogate, not a bitwise Kaldi Fbank replica: no dither, pre-emphasis, waveform
rescaling, DC removal, Povey window or Kaldi snip-edges preprocessing is added.
No ASR runtime or optional audio library is used during differentiation.
"""

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelOutput
from nearfield_tse.registry import LOSS_REGISTRY
from nearfield_tse.stft import STFTFrontend
from .v2_losses import _auxiliary_losses


def _positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _wave_pair(est: torch.Tensor, ref: torch.Tensor) -> None:
    if (not isinstance(est, torch.Tensor) or not isinstance(ref, torch.Tensor)
            or est.ndim != 2 or min(est.shape) < 1 or est.shape != ref.shape
            or est.device != ref.device or not est.is_floating_point() or not ref.is_floating_point()):
        raise ValueError("waveforms must be real floating tensors with matching nonempty [B,L] shapes and device")
    if not torch.isfinite(est).all() or not torch.isfinite(ref).all():
        raise ValueError("waveforms must be finite")


def decompose_estimation_error_torch(est_wav: torch.Tensor, target_wav: torch.Tensor,
        interferer_wav: torch.Tensor | None = None, noise_wav: torch.Tensor | None = None,
        eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Project est-target into the reference span and its orthogonal complement.

    Batched modified Gram-Schmidt uses two reorthogonalization passes and at
    most three [B,L] basis vectors. Norms below eps are skipped; normalized
    residuals below float32 resolution are also skipped to reject numerical
    copies of collinear references. No matrix inverse, detach or time-shift
    filtering is used. Linear error includes target gain error and leakage.
    """
    _positive_finite("eps", eps)
    _wave_pair(est_wav, target_wav)
    references = [target_wav]
    for component in (interferer_wav, noise_wav):
        if component is not None:
            _wave_pair(est_wav, component)
            references.append(component)
    with torch.amp.autocast(device_type=est_wav.device.type, enabled=False):
        basis: list[torch.Tensor] = []
        rank_tol = max(eps, 8*torch.finfo(torch.float32).eps)
        for component in references:
            vector = component.float()
            original_norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
            vector = vector / original_norm.clamp_min(eps)
            for _ in range(2):
                for q in basis:
                    vector = vector - (vector*q).sum(-1, keepdim=True)*q
            norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
            valid = (original_norm >= eps) & (norm > rank_tol)
            basis.append(torch.where(valid, vector/norm.clamp_min(rank_tol), torch.zeros_like(vector)))
        error = est_wav.float() - target_wav.float()
        linear = torch.zeros_like(error)
        # Reproject the residual once to reduce float32 projection roundoff.
        for _ in range(2):
            residual = error-linear
            for q in basis:
                linear = linear + (residual*q).sum(-1, keepdim=True)*q
        return linear, error-linear


def _ab_sdr_terms(est: torch.Tensor, target: torch.Tensor, interferer: torch.Tensor | None,
                  noise: torch.Tensor | None, active_tau: float, artifact_weight: float,
                  eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    linear, artifact = decompose_estimation_error_torch(est, target, interferer, noise, eps)
    energy = target.float().square().sum(-1)
    artifact_energy = artifact.square().sum(-1)
    denominator = linear.square().sum(-1) + artifact_weight*artifact_energy + active_tau*energy
    losses = -10*torch.log10((energy+eps)/(denominator+eps))
    ratios = artifact_energy / ((est.float()-target.float()).square().sum(-1)+eps)
    return losses, ratios


def artifact_bounded_sdr_loss(est_wav: torch.Tensor, target_wav: torch.Tensor,
        interferer_wav: torch.Tensor | None = None, noise_wav: torch.Tensor | None = None,
        active_tau: float = .001, artifact_weight: float = 2.5, eps: float = 1e-8) -> torch.Tensor:
    """Mean active AB-SDR, with extra penalty on error outside the reference span."""
    _positive_finite("active_tau", active_tau)
    _positive_finite("eps", eps)
    if not math.isfinite(artifact_weight) or artifact_weight < 1:
        raise ValueError("artifact_weight must be finite and >= 1")
    with torch.amp.autocast(device_type=est_wav.device.type, enabled=False):
        return _ab_sdr_terms(est_wav, target_wav, interferer_wav, noise_wav,
                             active_tau, artifact_weight, eps)[0].mean()


class DifferentiableLogMelFbankLoss(nn.Module):
    """Static, delta and delta-delta log-Mel L1; all reductions stay float32."""

    def __init__(self, sample_rate: int = 16000, n_fft: int = 512, win_length: int = 400,
                 hop_length: int = 160, n_mels: int = 80, f_min: float = 20.,
                 f_max: float = 7600., delta_weight: float = .5, eps: float = 1e-6) -> None:
        super().__init__()
        if sample_rate != 16000:
            raise ValueError("log-Mel loss requires sample_rate=16000")
        for name, value in (("n_fft", n_fft), ("win_length", win_length), ("hop_length", hop_length), ("n_mels", n_mels)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if win_length > n_fft or not all(math.isfinite(v) for v in (f_min, f_max)) or not 0 <= f_min < f_max <= sample_rate/2:
            raise ValueError("require win_length <= n_fft and 0 <= f_min < f_max <= Nyquist")
        if not math.isfinite(delta_weight) or delta_weight < 0:
            raise ValueError("delta_weight must be finite and nonnegative")
        _positive_finite("eps", eps)
        self.sample_rate, self.n_fft, self.win_length, self.hop_length = sample_rate, n_fft, win_length, hop_length
        self.n_mels, self.delta_weight, self.eps = n_mels, delta_weight, eps
        # Continuous triangular weights avoid integer FFT-bin boundary rounding.
        mel_min, mel_max = 2595*math.log10(1+f_min/700), 2595*math.log10(1+f_max/700)
        edges = 700*(torch.pow(10., torch.linspace(mel_min, mel_max, n_mels+2)/2595)-1)
        frequencies = torch.arange(n_fft//2+1, dtype=torch.float32)*sample_rate/n_fft
        rising = (frequencies[:, None]-edges[:-2])/(edges[1:-1]-edges[:-2])
        falling = (edges[2:]-frequencies[:, None])/(edges[2:]-edges[1:-1])
        filters = torch.minimum(rising, falling).clamp_min(0)
        if (filters.sum(0) == 0).any():
            raise ValueError("Mel filters have empty FFT support; increase n_fft or reduce n_mels")
        self.register_buffer("mel_filterbank", filters)
        self.register_buffer("window", torch.hann_window(win_length, periodic=True))

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """Extract float32 [B,n_mels,T], including very short input segments."""
        _wave_pair(wav, wav)
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            spectrum = torch.stft(wav.float(), self.n_fft, self.hop_length, self.win_length,
                self.window, center=True, pad_mode="constant", return_complex=True)
            power = spectrum.abs().square()
            mel = torch.matmul(power.transpose(1, 2), self.mel_filterbank).transpose(1, 2)
            return mel.clamp_min(self.eps).log()

    def forward(self, est_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        _wave_pair(est_wav, target_wav)
        with torch.amp.autocast(device_type=est_wav.device.type, enabled=False):
            estimate, reference = self.log_mel(est_wav), self.log_mel(target_wav)
            loss = F.l1_loss(estimate, reference)
            if estimate.shape[-1] >= 2 and self.delta_weight > 0:
                delta_est = estimate[..., 1:]-estimate[..., :-1]
                delta_ref = reference[..., 1:]-reference[..., :-1]
                loss = loss + self.delta_weight*F.l1_loss(delta_est, delta_ref)
                if estimate.shape[-1] >= 3:
                    loss = loss + self.delta_weight*F.l1_loss(delta_est[..., 1:]-delta_est[..., :-1],
                                                             delta_ref[..., 1:]-delta_ref[..., :-1])
            return loss


@LOSS_REGISTRY.register("v3_asr_coopt")
class V3ASRCoOptLoss(nn.Module):
    """Active AB-SDR + active spectral alignment, balanced inactive loss + V2 aux.

    dB losses are combined per example over the full batch; magnitude and Mel
    terms are means over active examples only. No spectral target is imposed on
    inactive clips. Mel uses its own fixed 512/400/160 frontend independently
    of the model STFT. Room target order stays [log RT60, log t_mix, log volume].
    """

    def __init__(self, active_tau: float = .001, inactive_tau: float = .01,
                 inactive_weight: float = .2, artifact_weight: float = 2.5,
                 mag_weight: float = 1., mel_weight: float = .5, room_weight: float = .1,
                 presence_weight: float = .1, spk_weight: float = .1, eps: float = 1e-8,
                 n_fft: int = 512, win_length: int = 512, hop_length: int = 256,
                 inactive_presence_weight: float = 1.) -> None:
        super().__init__()
        for name, value in (("active_tau", active_tau), ("inactive_tau", inactive_tau), ("eps", eps)):
            _positive_finite(name, value)
        if not math.isfinite(artifact_weight) or artifact_weight < 1:
            raise ValueError("artifact_weight must be finite and >= 1")
        if any(not math.isfinite(w) or w < 0 for w in (inactive_weight, mag_weight, mel_weight, room_weight, presence_weight, spk_weight)):
            raise ValueError("loss weights must be finite and nonnegative")
        _positive_finite("inactive_presence_weight", inactive_presence_weight)
        self.inactive_presence_weight = inactive_presence_weight
        self.active_tau, self.inactive_tau, self.inactive_weight = active_tau, inactive_tau, inactive_weight
        self.artifact_weight, self.mag_weight, self.mel_weight, self.eps = artifact_weight, mag_weight, mel_weight, eps
        self.room_weight, self.presence_weight, self.spk_weight = room_weight, presence_weight, spk_weight
        self.stft = STFTFrontend(n_fft, win_length, hop_length) if mag_weight > 0 else None
        self.mel_loss = DifferentiableLogMelFbankLoss() if mel_weight > 0 else None

    def forward(self, out: ModelOutput, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        _wave_pair(out.est_wav, batch["target"])
        _wave_pair(out.est_wav, batch["mixture"])
        with torch.amp.autocast(device_type=out.est_wav.device.type, enabled=False):
            est, target, mixture = out.est_wav.float(), batch["target"].float(), batch["mixture"].float()
            active = batch["is_target_active"].bool()
            if active.shape != (len(est),):
                raise ValueError("is_target_active must have shape [B]")
            n_active = int(active.sum())
            zero = est.new_zeros(())
            loss_active, loss_inactive, loss_mag, loss_mel, artifact_ratio = zero, zero, zero, zero, zero
            total = est.sum()*0  # Keep a gradient path even for empty auxiliary subsets.
            if n_active:
                def subset(key: str) -> torch.Tensor | None:
                    return batch[key][active] if batch.get(key) is not None else None
                values, ratios = _ab_sdr_terms(est[active], target[active], subset("interferer"), subset("noise"),
                    self.active_tau, self.artifact_weight, self.eps)
                loss_active, artifact_ratio = values.mean(), ratios.mean()
                total = total + values.sum()/len(est)
                if self.stft is not None:
                    target_spec = batch.get("target_spec")
                    target_spec = self.stft.forward_stft(target[active]) if target_spec is None else target_spec[active].float()
                    estimate_spec = out.est_spec[active].float()
                    if estimate_spec.shape != target_spec.shape:
                        raise ValueError("target and estimate spectrogram shapes must match for magnitude loss")
                    est_mag = (estimate_spec.square().sum(1)+self.eps).pow(.15)
                    target_mag = (target_spec.square().sum(1)+self.eps).pow(.15)
                    loss_mag = F.l1_loss(est_mag, target_mag)
                if self.mel_loss is not None:
                    loss_mel = self.mel_loss(est[active], target[active])
            if n_active < len(est):
                mix_energy, est_energy = mixture[~active].square().sum(-1), est[~active].square().sum(-1)
                values = 10*torch.log10((est_energy+self.inactive_tau*mix_energy+self.eps)/(mix_energy+self.eps))
                loss_inactive = values.mean()
                total = total + self.inactive_weight*values.sum()/len(est)
            room_loss, presence_loss, spk_loss = _auxiliary_losses(out, batch, self.inactive_presence_weight)
            total = (total+self.mag_weight*loss_mag+self.mel_weight*loss_mel
                     + self.room_weight*room_loss+self.presence_weight*presence_loss+self.spk_weight*spk_loss)
        return total, {"loss": float(total.detach()), "loss_active": float(loss_active.detach()),
            "loss_inactive": float(loss_inactive.detach()), "loss_mag": float(loss_mag.detach()),
            "loss_mel": float(loss_mel.detach()), "artifact_ratio": float(artifact_ratio.detach()),
            "loss_room": float(room_loss.detach()), "loss_presence": float(presence_loss.detach()),
            "loss_spk": float(spk_loss.detach()), "loss_crc": 0.,
            "n_active": float(n_active), "n_inactive": float(len(est)-n_active)}
