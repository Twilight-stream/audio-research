"""V2: blind acoustics, continuous radius FiLM and confidence-gated self-enrollment.

Room regression exactly matches mixer.py: [log(max(rt60_s,.05)),
log(max(t_mix_s,.015)), log(max(room_volume_m3,10))]. No DRR substitution or
coordinate reordering. Ground-truth room labels never enter the model inputs.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelInput, ModelOutput
from nearfield_tse.registry import MODEL_REGISTRY
from .tf_locoformer import _positive
from .tf_moss_fla import TFMossFLA


class BlindRoomEncoder(nn.Module):
    """[B,2,F,T] -> room embedding [B,C] and float32 log-parameter prediction."""

    def __init__(self, cond_dim: int = 64) -> None:
        super().__init__()
        _positive("cond_dim", cond_dim)
        layers = []
        for source, target in ((1, 32), (32, 64), (64, 64)):
            layers.extend([nn.Conv2d(source, target, 3, stride=2, padding=1),
                           nn.GroupNorm(4, target), nn.SiLU()])
        self.cnn = nn.Sequential(*layers)
        self.embedding = nn.Sequential(nn.Linear(128, cond_dim), nn.SiLU())
        self.param_head = nn.Linear(cond_dim, 3)

    def forward(self, mix_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=mix_spec.device.type, enabled=False):
            magnitude = torch.log1p(mix_spec.float().square().sum(1, keepdim=True).clamp_min(1e-8).sqrt())
        h = self.cnn(magnitude)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            mean = h.mean((2, 3))
            std = (h.var((2, 3), unbiased=False) + 1e-6).sqrt()
        embedding = self.embedding(torch.cat((mean, std), dim=-1))
        return embedding.float(), self.param_head(embedding).float()


class ContinuousRadiusEncoder(nn.Module):
    """Positive meter radii -> [B,C], using linear/log and Fourier features.

    Encoding is bounded to [1mm,20m] after rejecting invalid radii, to keep all
    Fourier phases finite. Normal project queries (.3-3m) are unaltered.
    """

    def __init__(self, cond_dim: int = 64, num_freqs: int = 16) -> None:
        super().__init__()
        _positive("cond_dim", cond_dim)
        _positive("num_freqs", num_freqs)
        self.register_buffer("frequencies", torch.logspace(-1, 1, num_freqs, dtype=torch.float32))
        self.mlp = nn.Sequential(nn.Linear(2 + 2*num_freqs, cond_dim), nn.SiLU(),
                                 nn.Linear(cond_dim, cond_dim), nn.SiLU())

    def forward(self, radius: torch.Tensor) -> torch.Tensor:
        if radius.ndim != 1 or not torch.isfinite(radius).all() or (radius <= 0).any():
            raise ValueError("query_radius must be finite positive meters [B]")
        with torch.amp.autocast(device_type=radius.device.type, enabled=False):
            radius = radius.float().clamp(1e-3, 20.)
            phase = 2 * math.pi * radius[:, None] * self.frequencies.float()
            features = torch.cat((radius[:, None]/3, radius.log()[:, None], phase.sin(), phase.cos()), dim=-1)
        return self.mlp(features).float()


class FiLMModulator(nn.Module):
    """Zero-initialized residual FiLM; the initial feature map is bitwise identical.

    Condition gradients start at zero because the projection is zero. Its weight
    gradients train immediately; condition gradients start after the first update.
    """

    def __init__(self, in_dim: int, channels: int) -> None:
        super().__init__()
        _positive("in_dim", in_dim)
        _positive("channels", channels)
        self.proj = nn.Linear(in_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(cond).to(x.dtype).chunk(2, dim=-1)
        if cond.ndim == 3:
            if cond.shape[:2] != (x.shape[0], x.shape[-1]):
                raise ValueError("per-frame FiLM condition must have shape [B,T,in_dim]")
            return x*(1+gamma.transpose(1, 2)[:, :, None, :])+beta.transpose(1, 2)[:, :, None, :]
        return x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class ConfidenceGatedSESE(nn.Module):
    """[B,C,F,T] -> float32 confidence, normalized speaker embedding and gate.

    spk_logits exist only during training when num_speakers>0. The un-gated
    embedding trains the classifier; only presence-gated embeddings enter FiLM.
    Scale 1 preserves legacy linear logits; other positive scales enable a
    normalized cosine classifier while retaining all legacy state keys.
    """

    def __init__(self, emb_dim: int, spk_dim: int = 64, num_speakers: int = 0,
                 spk_logit_scale: float = 1.) -> None:
        super().__init__()
        _positive("emb_dim", emb_dim)
        _positive("spk_dim", spk_dim)
        if isinstance(num_speakers, bool) or not isinstance(num_speakers, int) or num_speakers < 0:
            raise ValueError("num_speakers must be a nonnegative integer")
        if not math.isfinite(spk_logit_scale) or spk_logit_scale <= 0:
            raise ValueError("spk_logit_scale must be finite and positive")
        self.spk_logit_scale = spk_logit_scale
        self.bottleneck = nn.Sequential(nn.Conv1d(2*emb_dim, spk_dim, 3, padding=1), nn.SiLU())
        self.conf_head = nn.Linear(spk_dim, 1)
        self.presence_head = nn.Sequential(nn.Linear(2*spk_dim, spk_dim), nn.SiLU(), nn.Linear(spk_dim, 1))
        self.emb_proj = nn.Linear(spk_dim, spk_dim)
        self.spk_head = nn.Linear(spk_dim, num_speakers) if num_speakers else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        stats = torch.cat((x.mean(2), x.amax(2)), dim=1)
        h = self.bottleneck(stats).transpose(1, 2)
        frame_logits = self.conf_head(h).squeeze(-1).float()
        pooled = torch.cat((h.mean(1), h.amax(1)), dim=-1)
        presence = self.presence_head(pooled).squeeze(-1).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            conf = frame_logits.sigmoid()
            weights = conf / conf.sum(-1, keepdim=True).clamp_min(1e-6)
            raw = torch.einsum("bt,btd->bd", weights, h.float())
        projected = self.emb_proj(raw).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            embedding = F.normalize(projected, p=2, dim=-1, eps=1e-6)
            gate = presence.sigmoid()[:, None]
        result = {"frame_logits": frame_logits, "presence_logits": presence,
                  "presence_gate": gate, "spk_emb": embedding, "gated_spk": embedding * gate}
        if self.spk_head is not None and self.training:
            if self.spk_logit_scale == 1.:
                result["spk_logits"] = self.spk_head(embedding).float()
            else:
                # Keep the legacy bias parameter/state key, but cosine logits
                # intentionally use only normalized weights and embeddings.
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    weight = F.normalize(self.spk_head.weight.float(), p=2, dim=-1, eps=1e-6)
                    result["spk_logits"] = F.linear(embedding.float(), weight, bias=None)*self.spk_logit_scale
        return result


@MODEL_REGISTRY.register("nearfield_moss_fla")
class NearfieldMossFLA(TFMossFLA):
    """Offline V1 backbone with blind room/radius and late self-enrollment FiLM."""

    def __init__(self, n_fft: int = 512, win_length: int = 512, hop_length: int = 256,
                 causal: bool = False, emb_dim: int = 96, n_layers: int = 4, n_heads: int = 4,
                 ffn_hidden_dim: int = 256, kernel_size: int = 4, norm_groups: int = 4,
                 pos_enc: str = "none", macaron: bool = True, dropout: float = 0.,
                 use_local_attn: bool = True, use_conv_gate: bool = True, conv_gate_kernel: int = 3,
                 freq_window_size: int = 7, time_window_size: int = 21, freq_global_type: str = "mhsa",
                 temporal_global_type: str = "gated_fla", fla_focusing_factor: float = 3., fla_dwc_kernel_size: int = 7,
                 use_room_branch: bool = True, use_radius_film: bool = True, use_sese: bool = True,
                 sese_after_block: int = 1, cond_dim: int = 64, spk_dim: int = 64, num_speakers: int = 0,
                 gradient_checkpointing: bool = False, spk_logit_scale: float = 1.,
                 use_final_presence_head: bool = False) -> None:
        if causal:
            raise ValueError("V2 NearfieldMossFLA is offline; causal=True is unsupported")
        if not math.isfinite(spk_logit_scale) or spk_logit_scale <= 0:
            raise ValueError("spk_logit_scale must be finite and positive")
        if use_sese and (isinstance(sese_after_block, bool) or not isinstance(sese_after_block, int)
                         or not 0 <= sese_after_block < n_layers):
            raise ValueError("sese_after_block must index an existing block")
        super().__init__(n_fft, win_length, hop_length, False, emb_dim, n_layers, n_heads,
            ffn_hidden_dim, kernel_size, norm_groups, pos_enc, macaron, dropout, use_local_attn,
            use_conv_gate, conv_gate_kernel, freq_window_size, time_window_size, freq_global_type,
            temporal_global_type, fla_focusing_factor, fla_dwc_kernel_size, gradient_checkpointing)
        self.num_speakers, self.sese_after_block = num_speakers, sese_after_block
        self.room_encoder = BlindRoomEncoder(cond_dim) if use_room_branch else None
        self.radius_encoder = ContinuousRadiusEncoder(cond_dim) if use_radius_film else None
        self.sese = ConfidenceGatedSESE(emb_dim, spk_dim, num_speakers, spk_logit_scale) if use_sese else None
        base_dim = cond_dim * (int(use_room_branch) + int(use_radius_film))
        self.films = nn.ModuleList()
        for i in range(n_layers):
            size = base_dim + (spk_dim if use_sese and i > sese_after_block else 0)
            self.films.append(FiLMModulator(size, emb_dim) if size else nn.Identity())
        self.final_presence_head = (nn.Sequential(nn.Linear(2*emb_dim+base_dim, cond_dim), nn.SiLU(),
                                                  nn.Linear(cond_dim, 1)) if use_final_presence_head else None)

    def forward(self, inp: ModelInput) -> ModelOutput:
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            mix_spec = self.stft.forward_stft(inp.mixture.float())
        aux, conditions = {}, []
        if self.room_encoder is not None:
            room, prediction = self.room_encoder(mix_spec)
            aux["room_pred"] = prediction
            conditions.append(room)
        if self.radius_encoder is not None:
            radius = inp.query_radius
            if radius is None:
                radius = torch.full((len(inp.mixture),), 1.5, device=inp.mixture.device, dtype=torch.float32)
            if radius.shape != (len(inp.mixture),):
                raise ValueError("query_radius must have shape [B]")
            conditions.append(self.radius_encoder(radius))
        base = torch.cat(conditions, dim=-1) if conditions else None
        x, gated = self.in_conv(mix_spec), None
        for i, block in enumerate(self.blocks):
            cond = base
            if gated is not None:
                cond = torch.cat((base, gated), dim=-1) if base is not None else gated
            x = self.films[i](x, cond) if isinstance(self.films[i], FiLMModulator) else self.films[i](x)
            x = self._run_block(block, x)
            if self.sese is not None and i == self.sese_after_block:
                enrolled = self.sese(x)
                aux.update(enrolled)
                gated = enrolled["gated_spk"]
        if self.final_presence_head is not None:
            pooled = torch.cat((x.float().mean((2, 3)), x.float().amax((2, 3))), dim=-1)
            features = torch.cat((pooled, base.float()), dim=-1) if base is not None else pooled
            final_logits = self.final_presence_head(features).squeeze(-1).float()
            if "presence_logits" in aux:
                aux["mid_presence_logits"] = aux["presence_logits"]
            aux["presence_logits"] = final_logits
            aux["presence_gate"] = final_logits.sigmoid()[:, None]
        # Keep the final transposed convolution and synthesis explicitly float32.
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            est_spec = self.out_conv(x.float()).float()
            est_wav = self.stft.inverse_stft(est_spec, length=inp.mixture.shape[-1])
        return ModelOutput(est_wav, est_spec, mix_spec, aux={k: v.float() for k, v in aux.items()})
