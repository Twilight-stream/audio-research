"""V1: sliding-window local attention, convolution gates and temporal Gated FLA.

Topology follows TF-MossFormer (arXiv:2607.21128); temporal focused attention
follows Wang et al., Interspeech 2025 (arXiv:2508.19528), with the requested
smoothed norms and exact denominator. V0 owns all FFT and axis-reshape logic.
The default is linear in utterance duration at fixed FFT size; the explicit
temporal-MHSA ablation restores quadratic temporal attention.
"""

import math

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelInput, ModelOutput
from nearfield_tse.registry import MODEL_REGISTRY
from .tf_locoformer import (ConvSwiGLU, MultiHeadSelfAttention, RMSGroupNorm,
                            TFLocoformer, TFLocoformerBlock, _positive)


def _odd(name: str, value: int) -> None:
    _positive(name, value)
    if value % 2 == 0:
        raise ValueError(f"{name} must be odd")


def _heads(emb_dim: int, num_heads: int, dropout: float) -> None:
    _positive("emb_dim", emb_dim)
    _positive("num_heads", num_heads)
    if emb_dim % num_heads or not 0 <= dropout < 1:
        raise ValueError("emb_dim must be divisible by num_heads and dropout must lie in [0,1)")


class SlidingWindowLocalMHSA(nn.Module):
    """Banded attention on [N,S,D], with bounded short-sequence CUDA SDPA.

    CUDA S<=512 uses a matching-dtype additive band mask and native SDPA.
    CPU and S>512 retain float32 offset slices, O(N*S*W*D) work and
    O(N*S*(D+H*W)) activation storage without expanded [N,H,S,W,d] tensors.
    Every softmax row retains its valid center position.
    """

    def __init__(self, emb_dim: int, num_heads: int = 4, window_size: int = 7,
                 dropout: float = 0.0, norm_groups: int = 4, eps: float = 1e-5) -> None:
        super().__init__()
        _heads(emb_dim, num_heads, dropout)
        _odd("window_size", window_size)
        self.emb_dim, self.num_heads = emb_dim, num_heads
        self.head_dim, self.window_size = emb_dim // num_heads, window_size
        self.norm = RMSGroupNorm(emb_dim, norm_groups, eps)
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.attn_drop = nn.Dropout(dropout)
        self._band_mask_cache: tuple[int, torch.device, torch.dtype, torch.Tensor] | None = None

    @torch.no_grad()
    def _get_band_mask(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Cache one nonpersistent additive mask, keyed by length/device/dtype."""
        _positive("length", length)
        device = torch.device(device)
        cached = self._band_mask_cache
        if cached is None or cached[:3] != (length, device, dtype):
            # An inference-created cache must also be safe in a later backward.
            with torch.inference_mode(False), torch.no_grad():
                position = torch.arange(length, device=device)
                valid = (position[:, None]-position[None, :]).abs() <= self.window_size//2
                mask = torch.zeros(length, length, device=device, dtype=dtype).masked_fill(~valid, float("-inf"))
            self._band_mask_cache = (length, device, dtype, mask)
        return self._band_mask_cache[3]

    def _sdpa_banded_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Preserve projection dtype so CUDA can select fused SDPA kernels."""
        mask = self._get_band_mask(q.shape[-2], q.device, q.dtype)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            dropout_p=self.attn_drop.p if self.training else 0.)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] < 1 or x.shape[2] != self.emb_dim:
            raise ValueError("local attention requires nonempty [N,S,emb_dim]")
        batch, length, dimension = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, length, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        if x.is_cuda and length <= 512:
            out = self._sdpa_banded_attention(q, k, v)
            return self.out_proj(out.transpose(1, 2).reshape(batch, length, dimension))
        radius = self.window_size // 2
        valid = torch.ones((1, 1, length), dtype=torch.bool, device=x.device)
        valid_win = F.pad(valid, (radius, radius), value=False).unfold(-1, self.window_size, 1)
        # Cast before padding so all offsets share one K/V allocation. Keeping
        # contractions disabled under autocast also preserves float32 math.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            qf, kf, vf = q.float(), k.float(), v.float()
            k_pad = F.pad(kf, (0, 0, radius, radius))
            v_pad = F.pad(vf, (0, 0, radius, radius))
            offset_scores = []
            for j in range(self.window_size):
                k_slice = k_pad[:, :, j:j+length, :]
                offset_scores.append((qf*k_slice).sum(dim=-1))
            scores = torch.stack(offset_scores, dim=-1)
            scores = (scores / math.sqrt(self.head_dim)).masked_fill(~valid_win, float("-inf"))
            attn = self.attn_drop(F.softmax(scores, dim=-1))
            out = torch.zeros_like(qf)
            for j in range(self.window_size):
                out = out+attn[..., j:j+1]*v_pad[:, :, j:j+length, :]
            out = out.to(x.dtype)
        return self.out_proj(out.transpose(1, 2).reshape(batch, length, dimension))


class ConvGate(nn.Module):
    """Dense same-length convolutional SiLU gate: x * silu(conv(x))."""

    def __init__(self, emb_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        _positive("emb_dim", emb_dim)
        _odd("kernel_size", kernel_size)
        self.conv = nn.Conv1d(emb_dim, emb_dim, kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.conv(x.transpose(1, 2)).transpose(1, 2))
        return x * gate


class GatedFocusedLinearAttention(nn.Module):
    """Normalized focused attention plus depthwise value compensation and gate.

    For head width d, KV has shape [N,H,d,d], never [N,H,T,T]. Float32 focus
    and contractions cost O(N*T*D*d), independent of any chunk partition.
    Focusing factors >=1 keep the derivative finite at the ReLU origin.
    """

    def __init__(self, emb_dim: int, num_heads: int = 4, focusing_factor: float = 3.0,
                 dwc_kernel_size: int = 7, dropout: float = 0.0,
                 norm_groups: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        _heads(emb_dim, num_heads, dropout)
        _odd("dwc_kernel_size", dwc_kernel_size)
        if not math.isfinite(focusing_factor) or focusing_factor < 1:
            raise ValueError("focusing_factor must be finite and >=1")
        self.emb_dim, self.num_heads, self.head_dim = emb_dim, num_heads, emb_dim // num_heads
        self.focusing_factor, self.eps = focusing_factor, eps
        self.norm = RMSGroupNorm(emb_dim, norm_groups, eps)
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.gate_proj = nn.Linear(emb_dim, emb_dim)
        self.dwc = nn.Conv1d(emb_dim, emb_dim, dwc_kernel_size,
                             padding=dwc_kernel_size // 2, groups=emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.drop = nn.Dropout(dropout)

    def _focus(self, t: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=t.device.type, enabled=False):
            t_pos = F.relu(t.float())
            orig_norm = torch.sqrt(t_pos.square().sum(dim=-1, keepdim=True) + self.eps)
            t_pow = t_pos.pow(self.focusing_factor)
            pow_norm = torch.sqrt(t_pow.square().sum(dim=-1, keepdim=True) + self.eps)
            return t_pow * (orig_norm / pow_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] < 1 or x.shape[2] != self.emb_dim:
            raise ValueError("focused attention requires nonempty [N,T,emb_dim]")
        batch, length, dimension = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).reshape(batch, length, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        gate = F.silu(self.gate_proj(h))
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            qf, kf, vf = self._focus(q), self._focus(k), v.float()
            kv = torch.einsum("nhtd,nhte->nhde", kf, vf)
            k_sum = kf.sum(dim=-2)
            numerator = torch.einsum("nhtd,nhde->nhte", qf, kv)
            denominator = torch.einsum("nhtd,nhd->nht", qf, k_sum).unsqueeze(-1).clamp_min(self.eps)
            lin_out = (numerator / denominator).transpose(1, 2).reshape(batch, length, dimension)
        v_flat = v.transpose(1, 2).reshape(batch, length, dimension)
        dwc_out = self.dwc(v_flat.transpose(1, 2)).transpose(1, 2)
        combined = self.drop(lin_out.to(x.dtype) + dwc_out) * gate
        return self.out_proj(combined)


class MossFLAPath(nn.Module):
    """Macaron FFN -> Local -> optional ConvGate -> Global -> FFN residual flow."""

    def __init__(self, emb_dim: int, num_heads: int = 4, hidden_dim: int = 256,
                 kernel_size: int = 4, norm_groups: int = 4, pos_enc: str = "none",
                 macaron: bool = True, dropout: float = 0.0, use_local_attn: bool = True,
                 use_conv_gate: bool = True, conv_gate_kernel: int = 3,
                 local_window_size: int = 7, global_type: str = "gated_fla",
                 fla_focusing_factor: float = 3.0, fla_dwc_kernel_size: int = 7) -> None:
        super().__init__()
        if global_type not in ("mhsa", "gated_fla") or pos_enc not in ("none", "rope"):
            raise ValueError("global_type must be mhsa/gated_fla and pos_enc must be none/rope")
        _odd("local_window_size", local_window_size)
        _odd("conv_gate_kernel", conv_gate_kernel)
        _odd("fla_dwc_kernel_size", fla_dwc_kernel_size)
        self.macaron = macaron
        self.ffn1 = ConvSwiGLU(emb_dim, hidden_dim, kernel_size, norm_groups, dropout) if macaron else None
        self.local_attn = SlidingWindowLocalMHSA(emb_dim, num_heads, local_window_size, dropout, norm_groups) if use_local_attn else None
        self.conv_gate = ConvGate(emb_dim, conv_gate_kernel) if use_local_attn and use_conv_gate else None
        self.global_attn = (MultiHeadSelfAttention(emb_dim, num_heads, pos_enc, dropout, norm_groups)
            if global_type == "mhsa" else GatedFocusedLinearAttention(emb_dim, num_heads, fla_focusing_factor,
                fla_dwc_kernel_size, dropout, norm_groups))
        self.ffn2 = ConvSwiGLU(emb_dim, hidden_dim, kernel_size, norm_groups, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn1 is not None:
            x = x + .5 * self.drop(self.ffn1(x))
        if self.local_attn is not None:
            local_out = self.local_attn(x)
            if self.conv_gate is not None:
                local_out = self.conv_gate(local_out)
            x = x + self.drop(local_out)
        x = x + self.drop(self.global_attn(x))
        return x + (.5 if self.macaron else 1.) * self.drop(self.ffn2(x))


class TFMossFLABlock(TFLocoformerBlock):
    """Reuse V0's frequency/time axis reshape; replace its two path modules."""

    def __init__(self, emb_dim: int, num_heads: int = 4, hidden_dim: int = 256,
                 kernel_size: int = 4, norm_groups: int = 4, pos_enc: str = "none",
                 macaron: bool = True, dropout: float = 0.0, use_local_attn: bool = True,
                 use_conv_gate: bool = True, conv_gate_kernel: int = 3,
                 freq_window_size: int = 7, time_window_size: int = 21,
                 freq_global_type: str = "mhsa", temporal_global_type: str = "gated_fla",
                 fla_focusing_factor: float = 3.0, fla_dwc_kernel_size: int = 7) -> None:
        nn.Module.__init__(self)
        common = dict(emb_dim=emb_dim, num_heads=num_heads, hidden_dim=hidden_dim,
            kernel_size=kernel_size, norm_groups=norm_groups, pos_enc=pos_enc, macaron=macaron,
            dropout=dropout, use_local_attn=use_local_attn, use_conv_gate=use_conv_gate,
            conv_gate_kernel=conv_gate_kernel, fla_focusing_factor=fla_focusing_factor,
            fla_dwc_kernel_size=fla_dwc_kernel_size)
        self.freq_path = MossFLAPath(**common, local_window_size=freq_window_size, global_type=freq_global_type)
        self.time_path = MossFLAPath(**common, local_window_size=time_window_size, global_type=temporal_global_type)


@MODEL_REGISTRY.register("tf_moss_fla")
class TFMossFLA(TFLocoformer):
    """Offline V1, with V0's I/O layers, float32 STFT/iSTFT and forward contract.

    V0's FFT/I/O operations are preserved; optional non-reentrant checkpointing
    only changes activation retention in the block loop. State keys are stable.
    """

    def __init__(self, n_fft: int = 512, win_length: int = 512, hop_length: int = 256,
                 causal: bool = False, emb_dim: int = 96, n_layers: int = 4,
                 n_heads: int = 4, ffn_hidden_dim: int = 256, kernel_size: int = 4,
                 norm_groups: int = 4, pos_enc: str = "none", macaron: bool = True,
                 dropout: float = 0.0, use_local_attn: bool = True, use_conv_gate: bool = True,
                 conv_gate_kernel: int = 3, freq_window_size: int = 7, time_window_size: int = 21,
                 freq_global_type: str = "mhsa", temporal_global_type: str = "gated_fla",
                 fla_focusing_factor: float = 3.0, fla_dwc_kernel_size: int = 7,
                 gradient_checkpointing: bool = False) -> None:
        if causal:
            raise ValueError("V1 TF-MossFLA is strictly offline; causal=True belongs to V4")
        super().__init__(n_fft, win_length, hop_length, False, emb_dim, n_layers, n_heads,
                         ffn_hidden_dim, kernel_size, norm_groups, pos_enc, macaron, dropout)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.blocks = nn.ModuleList([TFMossFLABlock(emb_dim, n_heads, ffn_hidden_dim,
            kernel_size, norm_groups, pos_enc, macaron, dropout, use_local_attn, use_conv_gate,
            conv_gate_kernel, freq_window_size, time_window_size, freq_global_type, temporal_global_type,
            fla_focusing_factor, fla_dwc_kernel_size) for _ in range(n_layers)])

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, inp: ModelInput) -> ModelOutput:
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            mix_spec = self.stft.forward_stft(inp.mixture.float())
        x = self.in_conv(mix_spec)
        for block in self.blocks:
            x = self._run_block(block, x)
        est_spec = self.out_conv(x).float()
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            est_wav = self.stft.inverse_stft(est_spec, length=inp.mixture.shape[-1])
        return ModelOutput(est_wav=est_wav, est_spec=est_spec, mix_spec=mix_spec)
