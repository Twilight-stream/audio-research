"""Offline TF-Locoformer: dual-axis attention and Macaron ConvSwiGLU paths.

Saijo et al., IWAENC 2024, https://github.com/merlresearch/tf-locoformer.
Uses this project's requested weight-only RMSGroupNorm and single-target head.
The approved 96/4/256/kernel-4 small preset has 5,032,354 parameters.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelInput, ModelOutput
from nearfield_tse.registry import MODEL_REGISTRY
from nearfield_tse.stft import STFTFrontend


def _positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class RMSGroupNorm(nn.Module):
    """Per-position, per-channel-group RMS normalization of [..., emb_dim]."""

    def __init__(self, emb_dim: int, num_groups: int = 4, eps: float = 1e-5) -> None:
        super().__init__()
        _positive("emb_dim", emb_dim)
        _positive("num_groups", num_groups)
        if emb_dim % num_groups or not math.isfinite(eps) or eps <= 0:
            raise ValueError("require emb_dim divisible by num_groups and finite eps > 0")
        self.emb_dim, self.num_groups, self.eps = emb_dim, num_groups, eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.emb_dim:
            raise ValueError("last dimension must match emb_dim")
        grouped = x.float().reshape(*x.shape[:-1], self.num_groups, self.emb_dim // self.num_groups)
        normalized = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized.reshape_as(x) * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Adjacent-pair RoPE on [N,H,S,D], with one bounded, nonpersistent cache.

    Trig is float32 even under autocast; the cache is rebuilt for device, dtype
    or increased sequence length, and is excluded from model checkpoints/EMA.
    """

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        _positive("head_dim", head_dim)
        if head_dim % 2 or not math.isfinite(base) or base <= 1:
            raise ValueError("RoPE requires even head_dim and finite base > 1")
        self.head_dim, self.base = head_dim, base
        self._cache_key: tuple[torch.device, torch.dtype] | None = None
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if q.shape != k.shape or q.ndim != 4 or q.shape[-1] != self.head_dim or q.shape[-2] < 1:
            raise ValueError("q,k must have matching nonempty [N,H,S,head_dim] shapes")
        if q.device != k.device or q.dtype != k.dtype or not q.is_floating_point():
            raise ValueError("q,k must share floating dtype and device")
        length, key = q.shape[-2], (q.device, q.dtype)
        if self._cache_key != key or self._cos is None or self._cos.shape[0] < length:
            with torch.amp.autocast(device_type=q.device.type, enabled=False):
                inv = self.base ** (-torch.arange(0, self.head_dim, 2, device=q.device, dtype=torch.float32) / self.head_dim)
                angles = torch.arange(length, device=q.device, dtype=torch.float32)[:, None] * inv[None, :]
                self._cos, self._sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
                self._cache_key = key
        cos, sin = self._cos[:length], self._sin[:length]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            even, odd = x[..., 0::2], x[..., 1::2]
            return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

        return rotate(q), rotate(k)


class ConvSwiGLU(nn.Module):
    """Pre-norm [N,S,D] -> conv expansion -> SwiGLU -> deconv, exact S."""

    def __init__(self, emb_dim: int, hidden_dim: int, kernel_size: int = 4,
                 norm_groups: int = 4, dropout: float = 0.0, eps: float = 1e-5) -> None:
        super().__init__()
        _positive("hidden_dim", hidden_dim)
        _positive("kernel_size", kernel_size)
        self.norm = RMSGroupNorm(emb_dim, norm_groups, eps)
        self.conv_in = nn.Conv1d(emb_dim, 2 * hidden_dim, kernel_size, padding=kernel_size - 1)
        self.deconv_out = nn.ConvTranspose1d(hidden_dim, emb_dim, kernel_size, padding=kernel_size - 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.conv_in(self.norm(x).transpose(1, 2)).chunk(2, dim=1)
        return self.deconv_out(self.drop(F.silu(u) * v)).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """Pre-norm fused QKV self-attention using PyTorch SDPA."""

    def __init__(self, emb_dim: int, num_heads: int = 4, pos_enc: str = "rope",
                 dropout: float = 0.0, norm_groups: int = 4, eps: float = 1e-5) -> None:
        super().__init__()
        _positive("num_heads", num_heads)
        if emb_dim % num_heads or pos_enc not in ("rope", "none") or not 0 <= dropout < 1:
            raise ValueError("invalid heads, pos_enc or dropout")
        self.num_heads, self.head_dim, self.dropout = num_heads, emb_dim // num_heads, dropout
        self.norm = RMSGroupNorm(emb_dim, norm_groups, eps)
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.rope = RotaryEmbedding(self.head_dim) if pos_enc == "rope" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dimension = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, length, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        if self.rope is not None:
            q, k = self.rope(q, k)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(attended.transpose(1, 2).reshape(batch, length, dimension))


class LocoformerPath(nn.Module):
    """Single-axis Macaron path with independent pre/post ConvSwiGLUs."""

    def __init__(self, emb_dim: int, num_heads: int = 4, hidden_dim: int = 256,
                 kernel_size: int = 4, norm_groups: int = 4, pos_enc: str = "rope",
                 macaron: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        self.macaron = macaron
        self.ffn1 = ConvSwiGLU(emb_dim, hidden_dim, kernel_size, norm_groups, dropout) if macaron else None
        self.attn = MultiHeadSelfAttention(emb_dim, num_heads, pos_enc, dropout, norm_groups)
        self.ffn2 = ConvSwiGLU(emb_dim, hidden_dim, kernel_size, norm_groups, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn1 is not None:
            x = x + 0.5 * self.drop(self.ffn1(x))
        x = x + self.drop(self.attn(x))
        return x + (0.5 if self.macaron else 1.0) * self.drop(self.ffn2(x))


class TFLocoformerBlock(nn.Module):
    """Frequency then time paths, each attending over its full axis."""

    def __init__(self, emb_dim: int, num_heads: int = 4, hidden_dim: int = 256,
                 kernel_size: int = 4, norm_groups: int = 4, pos_enc: str = "rope",
                 macaron: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        args = (emb_dim, num_heads, hidden_dim, kernel_size, norm_groups, pos_enc, macaron, dropout)
        self.freq_path, self.time_path = LocoformerPath(*args), LocoformerPath(*args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, dimension, frequency, time = x.shape
        x = self.freq_path(x.permute(0, 3, 2, 1).reshape(batch * time, frequency, dimension))
        x = x.reshape(batch, time, frequency, dimension).permute(0, 3, 2, 1)
        x = self.time_path(x.permute(0, 2, 3, 1).reshape(batch * frequency, time, dimension))
        return x.reshape(batch, frequency, time, dimension).permute(0, 3, 1, 2)


@MODEL_REGISTRY.register("tf_locoformer")
class TFLocoformer(nn.Module):
    """16 kHz offline single-target complex spectral mapping baseline.

    V0 does not condition on query radius or use streaming state. STFT, iSTFT
    and returned contracts stay float32 even when the neural core uses AMP.
    """

    def __init__(self, n_fft: int = 512, win_length: int = 512, hop_length: int = 256,
                 causal: bool = False, emb_dim: int = 96, n_layers: int = 4,
                 n_heads: int = 4, ffn_hidden_dim: int = 256, kernel_size: int = 4,
                 norm_groups: int = 4, pos_enc: str = "rope", macaron: bool = True,
                 dropout: float = 0.0) -> None:
        super().__init__()
        if causal:
            raise ValueError("V0 TF-Locoformer is strictly offline; causal=True is unsupported")
        _positive("n_layers", n_layers)
        self.stft = STFTFrontend(n_fft, win_length, hop_length, causal=False)
        self.in_conv = nn.Sequential(nn.Conv2d(2, emb_dim, 3, padding=1), nn.GroupNorm(1, emb_dim))
        self.blocks = nn.ModuleList([TFLocoformerBlock(emb_dim, n_heads, ffn_hidden_dim, kernel_size,
            norm_groups, pos_enc, macaron, dropout) for _ in range(n_layers)])
        self.out_conv = nn.ConvTranspose2d(emb_dim, 2, 3, padding=1)

    def forward(self, inp: ModelInput) -> ModelOutput:
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            mix_spec = self.stft.forward_stft(inp.mixture.float())
        x = self.in_conv(mix_spec)
        for block in self.blocks:
            x = block(x)
        est_spec = self.out_conv(x).float()
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            est_wav = self.stft.inverse_stft(est_spec, length=inp.mixture.shape[-1])
        return ModelOutput(est_wav=est_wav, est_spec=est_spec, mix_spec=mix_spec)
