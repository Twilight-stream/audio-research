"""Pure-PyTorch causal TF extraction with bounded, explicit streaming state.

Analysis frame t covers [t*H-(W-H),(t+1)*H). Matched OLA finalizes samples
only after all overlapping frames arrive: aligned output block [jH,(j+1)H)
is available at (j+W/H)*H input samples. Thus its worst-case acquisition
latency is W samples, not zero. No time-global normalization is used.
"""

from dataclasses import dataclass, fields, is_dataclass, replace
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from nearfield_tse.contracts import ModelInput, ModelOutput
from nearfield_tse.registry import MODEL_REGISTRY
from nearfield_tse.stft import STFTFrontend
from .tf_locoformer import RMSGroupNorm, _positive
from .tf_moss_fla import MossFLAPath, _heads
from .v2_nearfield_moss_fla import ContinuousRadiusEncoder, FiLMModulator


def state_tensor_bytes(state: Any) -> int:
    """Count tensor payload bytes recursively, without counting aliases twice."""
    seen: set[int] = set()
    def size(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            return value.numel()*value.element_size()
        if is_dataclass(value):
            return sum(size(getattr(value, field.name)) for field in fields(value))
        if isinstance(value, dict):
            return sum(size(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return sum(size(v) for v in value)
        return 0
    return size(state)


@dataclass
class STFTStreamState:
    history: torch.Tensor
    remainder: torch.Tensor  # Fixed capacity H; only [:remainder_count] is valid.
    ola: torch.Tensor
    envelope: torch.Tensor
    remainder_count: int = 0
    received: int = 0
    emitted: int = 0
    skip: int = 0
    finished: bool = False


class StreamingSTFTAdapter(nn.Module):
    """Exact Step-1 analysis and normalized OLA with a bounded remainder FIFO.

    analysis_chunk/synthesis_chunk allow a model between FFT and iFFT. The
    convenience forward_chunk/flush perform identity spectral processing.
    Chunks may have any positive length, including fewer than one hop.
    """

    def __init__(self, n_fft: int = 512, win_length: int = 400, hop_length: int = 100) -> None:
        super().__init__()
        _positive("win_length", win_length)
        _positive("hop_length", hop_length)
        if (win_length-hop_length) % hop_length != 0:
            raise ValueError("streaming OLA left padding must contain a whole number of hops")
        self.stft = STFTFrontend(n_fft, win_length, hop_length, causal=True)

    def init_state(self, batch_size: int, device: torch.device | str = "cpu",
                   dtype: torch.dtype = torch.float32) -> STFTStreamState:
        _positive("batch_size", batch_size)
        if dtype != torch.float32:
            raise ValueError("FFT/OLA streaming state requires float32")
        w, h = self.stft.win_length, self.stft.hop_length
        return STFTStreamState(torch.zeros(batch_size, w-h, device=device, dtype=dtype),
            torch.zeros(batch_size, h, device=device, dtype=dtype), torch.zeros(batch_size, w, device=device, dtype=dtype),
            torch.zeros(1, w, device=device, dtype=dtype), skip=w-h)

    def analysis_chunk(self, wav: torch.Tensor, state: STFTStreamState,
                       *, flush_padding: bool = False) -> tuple[torch.Tensor, STFTStreamState]:
        if state.finished:
            raise ValueError("stream has already been flushed")
        if (wav.ndim != 2 or wav.shape[0] != state.history.shape[0] or wav.shape[1] < 1
                or wav.dtype != torch.float32 or wav.device != state.history.device):
            raise ValueError("chunk must be matching nonempty float32 [B,L] on the state device")
        h, w = self.stft.hop_length, self.stft.win_length
        joined = torch.cat((state.remainder[:, :state.remainder_count], wav), dim=-1)
        available = joined.shape[-1]//h*h
        count = joined.shape[-1]-available
        remainder = F.pad(joined[:, available:], (0, h-count)).clone()
        state = replace(state, remainder=remainder, remainder_count=count,
                        received=state.received+(0 if flush_padding else wav.shape[-1]))
        if available == 0:
            return wav.new_empty(wav.shape[0], 2, self.stft.n_fft//2+1, 0), state
        padded = torch.cat((state.history, joined[:, :available]), dim=-1)
        frames = padded.unfold(-1, w, h)*self.stft.window[None, None, :]
        left = (self.stft.n_fft-w)//2
        frames = F.pad(frames, (left, self.stft.n_fft-w-left))
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            spectrum = torch.fft.rfft(frames, n=self.stft.n_fft, dim=-1).transpose(1, 2)
        return self.stft.complex_to_spec(spectrum), replace(state, history=padded[:, -(w-h):].clone())

    def flush_analysis(self, state: STFTStreamState) -> tuple[torch.Tensor, STFTStreamState]:
        if state.received == 0 or state.finished:
            raise ValueError("cannot flush an empty or finished stream")
        h, w = self.stft.hop_length, self.stft.win_length
        padding = (-state.received) % h + w-h
        return self.analysis_chunk(state.history.new_zeros(state.history.shape[0], padding), state, flush_padding=True)

    def synthesis_chunk(self, spec: torch.Tensor, state: STFTStreamState) -> tuple[torch.Tensor, STFTStreamState]:
        if spec.shape[-1] == 0:
            return state.history.new_empty(state.history.shape[0], 0), state
        w, h = self.stft.win_length, self.stft.hop_length
        with torch.amp.autocast(device_type=spec.device.type, enabled=False):
            frames = torch.fft.irfft(self.stft.spec_to_complex(spec), n=self.stft.n_fft, dim=1)
            left = (self.stft.n_fft-w)//2
            frames = frames[:, left:left+w]*self.stft.window[None, :, None]
            ola, envelope, skip = state.ola, state.envelope, state.skip
            pieces = []
            for index in range(frames.shape[-1]):
                ola = ola+frames[:, :, index]
                envelope = envelope+self.stft.window.square()[None]
                if skip:
                    skip -= h
                else:
                    pieces.append(ola[:, :h]/envelope[:, :h].clamp_min(torch.finfo(torch.float32).tiny))
                ola, envelope = F.pad(ola[:, h:], (0, h)), F.pad(envelope[:, h:], (0, h))
            audio = torch.cat(pieces, dim=-1) if pieces else state.history.new_empty(state.history.shape[0], 0)
            audio = audio[:, :max(0, state.received-state.emitted)]
            return audio, replace(state, ola=ola, envelope=envelope, skip=skip, emitted=state.emitted+audio.shape[-1])

    def forward_chunk(self, wav: torch.Tensor, state: STFTStreamState) -> tuple[torch.Tensor, STFTStreamState]:
        spec, state = self.analysis_chunk(wav, state)
        return self.synthesis_chunk(spec, state)

    def flush(self, state: STFTStreamState) -> tuple[torch.Tensor, STFTStreamState]:
        spec, state = self.flush_analysis(state)
        audio, state = self.synthesis_chunk(spec, state)
        return audio, replace(state, finished=True)


class CausalConv1d(nn.Module):
    """Left-only dilated Conv1d; state caches raw inputs, not hidden outputs."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 dilation: int = 1, groups: int = 1) -> None:
        super().__init__()
        _positive("kernel_size", kernel_size)
        _positive("dilation", dilation)
        self.pad = (kernel_size-1)*dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, groups=groups)

    def init_state(self, batch_size: int, device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(batch_size, self.conv.in_channels, self.pad, device=device, dtype=dtype)

    def forward_chunk(self, x: torch.Tensor, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat((cache.to(x.dtype), x), dim=-1)
        output = self.conv(combined)
        updated = combined[:, :, -self.pad:].float().clone() if self.pad else combined[:, :, :0].float().clone()
        return output, updated

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x, self.init_state(len(x), x.device, x.dtype))[0]


class CausalConv2d(nn.Module):
    """Symmetric frequency padding and left-only time padding; frequency stride only."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int] = (3, 3),
                 stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (*kernel_size, *stride)) or kernel_size[0] % 2 == 0 or stride[1] != 1:
            raise ValueError("require positive kernels/strides, odd frequency kernel and time stride=1")
        self.pad = kernel_size[1]-1
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=(kernel_size[0]//2, 0))

    def init_state(self, batch_size: int, frequency_bins: int, device: torch.device | str,
                   dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(batch_size, self.conv.in_channels, frequency_bins, self.pad, device=device, dtype=dtype)

    def forward_chunk(self, x: torch.Tensor, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat((cache.to(x.dtype), x), dim=-1)
        updated = combined[..., -self.pad:].float().clone() if self.pad else combined[..., :0].float().clone()
        return self.conv(combined), updated

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x, self.init_state(len(x), x.shape[2], x.device, x.dtype))[0]


def _frame_norm(x: torch.Tensor, norm: nn.GroupNorm) -> torch.Tensor:
    b, c, f, t = x.shape
    return norm(x.permute(0, 3, 1, 2).reshape(b*t, c, f)).reshape(b, t, c, f).permute(0, 2, 3, 1)


@dataclass
class SwiGLUState:
    first: torch.Tensor
    second: torch.Tensor


class CausalConvSwiGLU(nn.Module):
    """Per-frame RMS group norm followed by two strictly causal convolutions."""

    def __init__(self, emb_dim: int, hidden_dim: int, kernel_size: int = 4,
                 norm_groups: int = 4, dropout: float = 0.) -> None:
        super().__init__()
        self.norm = RMSGroupNorm(emb_dim, norm_groups)
        self.conv_in = CausalConv1d(emb_dim, 2*hidden_dim, kernel_size)
        self.conv_out = CausalConv1d(hidden_dim, emb_dim, kernel_size)
        self.drop = nn.Dropout(dropout)

    def init_state(self, batch_size: int, device: torch.device | str) -> SwiGLUState:
        return SwiGLUState(self.conv_in.init_state(batch_size, device), self.conv_out.init_state(batch_size, device))

    def forward_chunk(self, x: torch.Tensor, state: SwiGLUState) -> tuple[torch.Tensor, SwiGLUState]:
        h, first = self.conv_in.forward_chunk(self.norm(x).transpose(1, 2), state.first)
        u, v = h.chunk(2, dim=1)
        y, second = self.conv_out.forward_chunk(self.drop(F.silu(u)*v), state.second)
        return y.transpose(1, 2), SwiGLUState(first, second)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x, self.init_state(len(x), x.device))[0]


@dataclass
class TemporalState:
    conv: torch.Tensor
    hidden: torch.Tensor | None = None
    kv: torch.Tensor | None = None
    ks: torch.Tensor | None = None


class CausalTemporalCore(nn.Module):
    """Unidirectional native GRU or decayed focused linear attention, O(1) state."""

    def __init__(self, emb_dim: int, num_heads: int = 4, mode: str = "causal_gru",
                 norm_groups: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        _heads(emb_dim, num_heads, 0.)
        if mode not in ("causal_gru", "causal_gla"):
            raise ValueError("temporal_core must be causal_gru or causal_gla")
        self.emb_dim, self.num_heads, self.head_dim = emb_dim, num_heads, emb_dim//num_heads
        self.mode, self.eps = mode, eps
        self.norm = RMSGroupNorm(emb_dim, norm_groups)
        self.dwc = CausalConv1d(emb_dim, emb_dim, 5, groups=emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        if mode == "causal_gru":
            self.gru = nn.GRU(emb_dim, emb_dim, batch_first=True)
        else:
            self.qkv = nn.Linear(emb_dim, 3*emb_dim)
            self.gate_proj = nn.Linear(emb_dim, emb_dim)
            self.decay_logit = nn.Parameter(torch.full((num_heads,), math.log(.98/.02)))

    def init_state(self, batch_size: int, device: torch.device | str) -> TemporalState:
        state = TemporalState(self.dwc.init_state(batch_size, device))
        if self.mode == "causal_gru":
            state.hidden = torch.zeros(1, batch_size, self.emb_dim, device=device, dtype=torch.float32)
        else:
            state.kv = torch.zeros(batch_size, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32)
            state.ks = torch.zeros(batch_size, self.num_heads, self.head_dim, device=device, dtype=torch.float32)
        return state

    def _focus(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(x.float())
        powered = x.pow(3)
        return powered*((x.square().sum(-1, keepdim=True)+self.eps)/(powered.square().sum(-1, keepdim=True)+self.eps)).sqrt()

    def forward_chunk(self, x: torch.Tensor, state: TemporalState) -> tuple[torch.Tensor, TemporalState]:
        h = self.norm(x)
        if self.mode == "causal_gru":
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                recurrent, hidden = self.gru(h.float(), state.hidden.float())
            local, cache = self.dwc.forward_chunk(h.transpose(1, 2), state.conv)
            y = recurrent.to(x.dtype)+h*F.silu(local.transpose(1, 2))
            return self.out_proj(y), TemporalState(cache, hidden=hidden)
        n, t, d = x.shape
        q, k, v = self.qkv(h).reshape(n, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q, k, vf = self._focus(q), self._focus(k), v.float()
            kv, ks = state.kv, state.ks
            decay = self.decay_logit.float().sigmoid().clamp(1e-4, 1-1e-4)[None, :, None]
            outputs = []
            for index in range(t):
                kt, vt, qt = k[:, :, index], vf[:, :, index], q[:, :, index]
                kv = decay[..., None]*kv+kt[..., :, None]*vt[..., None, :]
                ks = decay*ks+kt
                numerator = torch.matmul(qt.unsqueeze(-2), kv).squeeze(-2)
                denominator = (qt*ks).sum(-1, keepdim=True).clamp_min(self.eps)
                outputs.append(numerator/denominator)
            linear = torch.stack(outputs, dim=2).transpose(1, 2).reshape(n, t, d)
        value = v.transpose(1, 2).reshape(n, t, d)
        local, cache = self.dwc.forward_chunk(value.transpose(1, 2), state.conv)
        combined = (linear.to(x.dtype)+local.transpose(1, 2))*F.silu(self.gate_proj(h))
        return self.out_proj(combined), TemporalState(cache, kv=kv, ks=ks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x, self.init_state(len(x), x.device))[0]
@dataclass
class BlockState:
    first: SwiGLUState
    temporal: TemporalState
    second: SwiGLUState


class CausalTFStreamBlock(nn.Module):
    """Independent bidirectional frequency frames, then causal Macaron time path."""

    def __init__(self, emb_dim: int, num_heads: int = 4, hidden_dim: int = 192,
                 kernel_size: int = 4, norm_groups: int = 4, temporal_core: str = "causal_gru",
                 freq_window_size: int = 7, freq_global_type: str = "mhsa", dropout: float = 0.) -> None:
        super().__init__()
        self.freq_path = MossFLAPath(emb_dim, num_heads, hidden_dim, kernel_size, norm_groups,
            pos_enc="none", local_window_size=freq_window_size, global_type=freq_global_type, dropout=dropout)
        self.ffn1 = CausalConvSwiGLU(emb_dim, hidden_dim, kernel_size, norm_groups, dropout)
        self.core = CausalTemporalCore(emb_dim, num_heads, temporal_core, norm_groups)
        self.ffn2 = CausalConvSwiGLU(emb_dim, hidden_dim, kernel_size, norm_groups, dropout)
        self.drop = nn.Dropout(dropout)

    def init_state(self, batch_size: int, frequency_bins: int, device: torch.device | str) -> BlockState:
        size = batch_size*frequency_bins
        return BlockState(self.ffn1.init_state(size, device), self.core.init_state(size, device), self.ffn2.init_state(size, device))

    def forward_chunk(self, x: torch.Tensor, state: BlockState) -> tuple[torch.Tensor, BlockState]:
        b, d, f, t = x.shape
        frequency = self.freq_path(x.permute(0, 3, 2, 1).reshape(b*t, f, d))
        time = frequency.reshape(b, t, f, d).permute(0, 2, 1, 3).reshape(b*f, t, d)
        h, first = self.ffn1.forward_chunk(time, state.first)
        time = time+.5*self.drop(h)
        h, temporal = self.core.forward_chunk(time, state.temporal)
        time = time+self.drop(h)
        h, second = self.ffn2.forward_chunk(time, state.second)
        time = time+.5*self.drop(h)
        return time.reshape(b, f, t, d).permute(0, 3, 1, 2), BlockState(first, temporal, second)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x, self.init_state(len(x), x.shape[2], x.device))[0]


@dataclass
class RoomState:
    convs: list[torch.Tensor]
    count: torch.Tensor
    sum: torch.Tensor
    sum_sq: torch.Tensor


class CausalBlindRoomEncoder(nn.Module):
    """Frequency-only striding and per-frame normalization, with decayed moments.

    State stores EMA-weighted (count,sum,sum_sq) of frequency-pooled features.
    The three regression labels remain [log RT60, log t_mix, log room volume].
    """

    def __init__(self, cond_dim: int = 48, room_ema_decay: float = .98) -> None:
        super().__init__()
        _positive("cond_dim", cond_dim)
        if not math.isfinite(room_ema_decay) or not 0 <= room_ema_decay < 1:
            raise ValueError("room_ema_decay must lie in [0,1)")
        self.decay = room_ema_decay
        self.convs = nn.ModuleList([CausalConv2d(a, b, stride=(2, 1)) for a, b in ((1, 32), (32, 64), (64, 64))])
        self.norms = nn.ModuleList([nn.GroupNorm(4, c) for c in (32, 64, 64)])
        self.embedding = nn.Sequential(nn.Linear(256, cond_dim), nn.SiLU())
        self.param_head = nn.Linear(cond_dim, 3)

    def init_state(self, batch_size: int, frequency_bins: int, device: torch.device | str) -> RoomState:
        caches = []
        for conv in self.convs:
            caches.append(conv.init_state(batch_size, frequency_bins, device))
            frequency_bins = (frequency_bins+1)//2
        return RoomState(caches, torch.zeros(batch_size, 1, device=device, dtype=torch.float32),
            torch.zeros(batch_size, 128, device=device, dtype=torch.float32), torch.zeros(batch_size, 128, device=device, dtype=torch.float32))

    def forward_chunk(self, spec: torch.Tensor, state: RoomState) -> tuple[torch.Tensor, torch.Tensor, RoomState]:
        with torch.amp.autocast(device_type=spec.device.type, enabled=False):
            x = torch.log1p(spec.float().square().sum(1, keepdim=True).clamp_min(1e-8).sqrt())
        caches = []
        for conv, norm, cache in zip(self.convs, self.norms, state.convs):
            x, cache = conv.forward_chunk(x, cache)
            x = F.silu(_frame_norm(x, norm))
            caches.append(cache)
        with torch.amp.autocast(device_type=spec.device.type, enabled=False):
            x = x.float()
            stats = torch.cat((x.mean(2), (x.var(2, unbiased=False)+1e-6).sqrt()), dim=1).transpose(1, 2)
            count, total, squared = state.count, state.sum, state.sum_sq
            summaries = []
            for frame in stats.unbind(1):
                count, total, squared = self.decay*count+1, self.decay*total+frame, self.decay*squared+frame.square()
                mean = total/count
                std = (squared/count-mean.square()).clamp_min(0).add(1e-6).sqrt()
                summaries.append(torch.cat((mean, std), dim=-1))
            pooled = torch.stack(summaries, dim=1)
        embedding = self.embedding(pooled)
        return embedding.float(), self.param_head(embedding).float(), RoomState(caches, count, total, squared)

    def forward(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, pred, _ = self.forward_chunk(spec, self.init_state(len(spec), spec.shape[2], spec.device))
        return embedding, pred


@dataclass
class SESEState:
    conv: torch.Tensor
    numerator: torch.Tensor
    denominator: torch.Tensor


class CausalConfidenceGatedSESE(nn.Module):
    """Frame-wise causal confidence EMA; never waits for enrollment audio."""

    def __init__(self, emb_dim: int, spk_dim: int = 48, num_speakers: int = 0,
                 decay: float = .98) -> None:
        super().__init__()
        _positive("spk_dim", spk_dim)
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("speaker EMA decay must lie in [0,1)")
        if isinstance(num_speakers, bool) or not isinstance(num_speakers, int) or num_speakers < 0:
            raise ValueError("num_speakers must be a nonnegative integer")
        self.decay, self.spk_dim = decay, spk_dim
        self.bottleneck = CausalConv1d(2*emb_dim, spk_dim, 3)
        self.conf_head, self.presence_head = nn.Linear(spk_dim, 1), nn.Linear(spk_dim, 1)
        self.emb_proj = nn.Linear(spk_dim, spk_dim)
        self.spk_head = nn.Linear(spk_dim, num_speakers) if num_speakers else None

    def init_state(self, batch_size: int, device: torch.device | str) -> SESEState:
        return SESEState(self.bottleneck.init_state(batch_size, device),
            torch.zeros(batch_size, self.spk_dim, device=device, dtype=torch.float32), torch.zeros(batch_size, 1, device=device, dtype=torch.float32))

    def forward_chunk(self, x: torch.Tensor, state: SESEState) -> tuple[dict[str, torch.Tensor], SESEState]:
        h, cache = self.bottleneck.forward_chunk(torch.cat((x.mean(2), x.amax(2)), dim=1), state.conv)
        h = F.silu(h.transpose(1, 2))
        confidence, presence = self.conf_head(h).squeeze(-1).float(), self.presence_head(h).squeeze(-1).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            num, den = state.numerator, state.denominator
            raw = []
            for frame, conf in zip(h.float().unbind(1), confidence.sigmoid().unbind(1)):
                num, den = self.decay*num+conf[:, None]*frame, self.decay*den+conf[:, None]
                raw.append(num/den.clamp_min(1e-6))
            raw = torch.stack(raw, dim=1)
        embedding = F.normalize(self.emb_proj(raw).float(), p=2, dim=-1, eps=1e-6)
        gate = presence.sigmoid()
        result = {"frame_logits": confidence, "presence_logits_frames": presence,
            "presence_logits": presence.mean(dim=1), "presence_gate": gate,
            "spk_emb": embedding, "gated_spk": embedding*gate[..., None]}
        if self.spk_head is not None and self.training:
            result["spk_logits"] = self.spk_head(embedding[:, -1]).float()
        return result, SESEState(cache, num, den)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.forward_chunk(x, self.init_state(len(x), x.device))[0]


@dataclass
class StreamingState:
    audio: STFTStreamState
    input_conv: torch.Tensor
    output_conv: torch.Tensor
    room: RoomState
    sese: SESEState
    blocks: list[BlockState]
    radius: torch.Tensor


@MODEL_REGISTRY.register("streaming_nearfield_tse")
class StreamingNearfieldTSE(nn.Module):
    """Delay-compensated full forward and exact bounded-state chunk inference.

    forward_chunk emits finalized aligned samples only (possibly empty for
    startup/small chunks); concatenate these with flush output to recover the
    original length. It never inserts a passthrough/enrollment gap. Radius may
    change between chunks and is held through any analysis remainder/flush.
    All recurrent/cache states are float32, including under autocast.
    """

    def __init__(self, n_fft: int = 512, win_length: int = 400, hop_length: int = 100,
                 causal: bool = True, emb_dim: int = 64, n_layers: int = 4, n_heads: int = 4,
                 ffn_hidden_dim: int = 192, kernel_size: int = 4, cond_dim: int = 48,
                 spk_dim: int = 48, num_speakers: int = 0, temporal_core: str = "causal_gru",
                 norm_groups: int = 4, freq_window_size: int = 7, freq_global_type: str = "mhsa",
                 sese_after_block: int = 1, room_ema_decay: float = .98,
                 sese_decay: float = .98, dropout: float = 0.) -> None:
        super().__init__()
        if not causal:
            raise ValueError("StreamingNearfieldTSE requires causal=True")
        _positive("n_layers", n_layers)
        if isinstance(sese_after_block, bool) or not isinstance(sese_after_block, int) or not 0 <= sese_after_block < n_layers:
            raise ValueError("sese_after_block must index an existing block")
        self.frontend = StreamingSTFTAdapter(n_fft, win_length, hop_length)
        self.in_conv, self.out_conv = CausalConv2d(2, emb_dim), CausalConv2d(emb_dim, 2)
        self.in_norm = nn.GroupNorm(1, emb_dim)
        self.room_encoder = CausalBlindRoomEncoder(cond_dim, room_ema_decay)
        self.radius_encoder = ContinuousRadiusEncoder(cond_dim)
        self.sese = CausalConfidenceGatedSESE(emb_dim, spk_dim, num_speakers, sese_decay)
        self.sese_after_block, self.num_speakers = sese_after_block, num_speakers
        self.blocks = nn.ModuleList([CausalTFStreamBlock(emb_dim, n_heads, ffn_hidden_dim,
            kernel_size, norm_groups, temporal_core, freq_window_size, freq_global_type, dropout) for _ in range(n_layers)])
        self.films = nn.ModuleList([FiLMModulator(2*cond_dim+(spk_dim if i > sese_after_block else 0), emb_dim)
                                   for i in range(n_layers)])

    @property
    def stft(self) -> STFTFrontend:
        return self.frontend.stft

    @property
    def algorithmic_latency_ms(self) -> float:
        return self.stft.win_length/16000*1000.

    @property
    def ola_lookahead_samples(self) -> int:
        """Maximum future sample-index offset; acquisition also includes sample 0."""
        return self.stft.win_length-1

    def init_state(self, batch_size: int, device: torch.device | str = "cpu",
                   dtype: torch.dtype = torch.float32) -> StreamingState:
        f = self.stft.n_fft//2+1
        return StreamingState(self.frontend.init_state(batch_size, device, dtype),
            self.in_conv.init_state(batch_size, f, device), self.out_conv.init_state(batch_size, f, device),
            self.room_encoder.init_state(batch_size, f, device), self.sese.init_state(batch_size, device),
            [block.init_state(batch_size, f, device) for block in self.blocks],
            torch.full((batch_size,), 1.5, device=device, dtype=torch.float32))

    def _frames(self, spec: torch.Tensor, state: StreamingState,
                radius: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor], StreamingState]:
        room, predictions, room_state = self.room_encoder.forward_chunk(spec, state.room)
        radius_emb = self.radius_encoder(radius)[:, None, :].expand(-1, spec.shape[-1], -1)
        base = torch.cat((room, radius_emb), dim=-1)
        x, input_cache = self.in_conv.forward_chunk(spec, state.input_conv)
        x, gated, aux, block_states = _frame_norm(x, self.in_norm), None, {}, []
        for index, (block, film, cache) in enumerate(zip(self.blocks, self.films, state.blocks)):
            condition = torch.cat((base, gated), dim=-1) if gated is not None else base
            x, cache = block.forward_chunk(film(x, condition), cache)
            block_states.append(cache)
            if index == self.sese_after_block:
                aux, sese_state = self.sese.forward_chunk(x, state.sese)
                gated = aux["gated_spk"]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            estimate, output_cache = self.out_conv.forward_chunk(x.float(), state.output_conv)
        aux.update(room_pred=predictions[:, -1], room_pred_frames=predictions)
        return estimate.float(), {k: v.float() for k, v in aux.items()}, replace(state,
            input_conv=input_cache, output_conv=output_cache, room=room_state, sese=sese_state,
            blocks=block_states, radius=radius.float().clone())

    def forward(self, inp: ModelInput) -> ModelOutput:
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            spec = self.stft.forward_stft(inp.mixture.float())
        state = self.init_state(len(inp.mixture), inp.mixture.device)
        radius = state.radius if inp.query_radius is None else inp.query_radius
        estimate, aux, _ = self._frames(spec, state, radius)
        with torch.amp.autocast(device_type=inp.mixture.device.type, enabled=False):
            waveform = self.stft.inverse_stft(estimate, length=inp.mixture.shape[-1])
        return ModelOutput(waveform, estimate, spec, aux=aux)

    def forward_chunk(self, wav_chunk: torch.Tensor, state: StreamingState,
                      query_radius: torch.Tensor | None = None) -> tuple[torch.Tensor, StreamingState]:
        radius = state.radius if query_radius is None else query_radius
        if radius.shape != (len(wav_chunk),) or not torch.isfinite(radius).all() or (radius <= 0).any():
            raise ValueError("query_radius must be finite positive meters [B]")
        spec, audio = self.frontend.analysis_chunk(wav_chunk, state.audio)
        state = replace(state, audio=audio, radius=radius.float().clone())
        if spec.shape[-1] == 0:
            return wav_chunk.new_empty(len(wav_chunk), 0), state
        estimate, _, state = self._frames(spec, state, radius)
        waveform, audio = self.frontend.synthesis_chunk(estimate, state.audio)
        return waveform, replace(state, audio=audio)

    def flush(self, state: StreamingState) -> tuple[torch.Tensor, StreamingState]:
        spec, audio = self.frontend.flush_analysis(state.audio)
        estimate, _, state = self._frames(spec, replace(state, audio=audio), state.radius)
        waveform, audio = self.frontend.synthesis_chunk(estimate, state.audio)
        return waveform, replace(state, audio=replace(audio, finished=True))


