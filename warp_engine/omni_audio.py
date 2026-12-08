"""Native Audio-to-Latent Omni Tower (Qwen3-Omni `AuT`-Style `12.5 Hz` Acoustic-to-Concept Projection).

Projects raw `16 kHz` audio DIRECTLY into `Qwen3.5-4B`'s `2560`-dim latent & NCM concept space
with ZERO text-transcription shortcut:
  1. Pure-Python/PyTorch `decode_audio_bytes_to_16k` (handles raw `16 kHz PCM16` from Binary QUIC
     `CHUNK_AUDIO`, `.wav` via stdlib `wave`, and `.mp3`/`.flac`/`.ogg`/`.m4a` via `ffmpeg`).
  2. Pretrained `microsoft/wavlm-base-plus` (`94.4M` params, `188 MB` BF16, 94,000h speech + acoustic
     scenes + paralinguistics) -> `50 Hz` `[T, 768]` continuous acoustic-phonetic features.
  3. **Qwen3-Omni `AuT`-Style `4x` Temporal Conv Downsampler (`2x Conv1d(stride=2, GELU)`)** ->
     exact **`12.5 Hz`** Qwen3-Omni audio token rate (`12.5` tokens/sec, `125` tokens for 10s audio!).
  4. **Qwen3-Omni 2-Layer SwiGLU Omni Projector (`768 -> 2560 -> 2560`)** + learned `<audio_start>` /
     `<audio_end>` embeddings + RMS norm matching `Qwen3.5-4B` token scale -> natively interleaved
     alongside `Qwen3_5VisionModel` patches and text embeddings inside `Prelude [0..7]` and the
     `T=3` Looped Core + Multiscale NCM Concept Pyramid!
"""

from __future__ import annotations

import glob
import hashlib
import io
import math
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import WavLMConfig, WavLMModel


def decode_audio_bytes_to_16k(
    raw_bytes: bytes,
    sample_rate: int = 16000,
    max_seconds: float = 30.0,
    normalize_std: bool = True,
) -> torch.Tensor:
    """Decode raw PCM16, WAV, or ffmpeg-supported audio bytes into a normalized `16 kHz` FP32 1D tensor."""
    if not raw_bytes:
        return torch.zeros(1600, dtype=torch.float32)

    # 1. Standard RIFF/WAV header
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        wav = torch.from_numpy(arr.copy())
        if sr != 16000 and wav.numel() > 1:
            new_len = max(1, int(round(wav.numel() * 16000.0 / float(sr))))
            wav = F.interpolate(wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False).view(-1)
    # 2. Compressed format (MP3, FLAC, OGG, M4A, WebM) -> decode via ffmpeg pipe to 16kHz mono s16le
    elif raw_bytes[:4] in (b"fLaC", b"OggS", b"ID3\x03", b"ID3\x04") or raw_bytes[:2] in (b"\xff\xfb", b"\xff\xf3") or b"ftyp" in raw_bytes[:16]:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
            input=raw_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        arr = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        wav = torch.from_numpy(arr.copy())
    else:
        # 3. Raw PCM16 little-endian stream (Binary QUIC `CHUNK_AUDIO` native wire format!)
        n_even = (len(raw_bytes) // 2) * 2
        arr = np.frombuffer(raw_bytes[:n_even], dtype=np.int16).astype(np.float32) / 32768.0
        wav = torch.from_numpy(arr.copy())
        if sample_rate != 16000 and wav.numel() > 1:
            new_len = max(1, int(round(wav.numel() * 16000.0 / float(sample_rate))))
            wav = F.interpolate(wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False).view(-1)

    max_samples = int(max_seconds * 16000)
    if wav.numel() > max_samples:
        wav = wav[:max_samples]
    if wav.numel() < 1600:
        wav = F.pad(wav, (0, 1600 - wav.numel()))
    # WavLM expects zero-mean unit-variance conditioning; Qwen3-Omni AuT expects raw peak-bounded [-1, 1] audio
    if normalize_std:
        wav = (wav - wav.mean()) / wav.std().clamp(min=1e-4)
    else:
        peak = wav.abs().max()
        if peak > 1.0:
            wav = wav / peak
    return wav


class AuTOmniAudioProjector(nn.Module):
    """Qwen3-Omni `AuT`-style `4x` temporal Conv downsampler (`50 Hz -> 12.5 Hz`) + SwiGLU projector (`768 -> 2560`)."""

    def __init__(self, in_dim: int = 768, hidden_size: int = 2560, mid_dim: int = 2048) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_size = hidden_size
        # Two stride-2 temporal Conv1d blocks = exact 4x downsampling (WavLM 50 Hz -> Qwen3-Omni 12.5 Hz!)
        self.conv1 = nn.Conv1d(in_dim, in_dim, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(in_dim, in_dim, kernel_size=3, stride=2, padding=1)
        self.norm = nn.LayerNorm(in_dim)
        # SwiGLU 2-layer MLP projector straight into Qwen3.5-4B latent/concept space
        self.gate_proj = nn.Linear(in_dim, mid_dim)
        self.up_proj = nn.Linear(in_dim, mid_dim)
        self.down_proj = nn.Linear(mid_dim, hidden_size)
        # Learned audio boundary markers (`<audio_start>`, `<audio_end>`) in 2560-dim LLM space
        self.audio_bos = nn.Parameter(torch.randn(1, hidden_size) * 0.02)
        self.audio_eos = nn.Parameter(torch.randn(1, hidden_size) * 0.02)
        self.out_scale = nn.Parameter(torch.tensor(0.85))

    def forward(self, wavlm_feats: torch.Tensor) -> torch.Tensor:
        """Map `[T_50hz, 768]` -> `[T_12.5hz + 2, 2560]` BF16 omni embeddings ready for Prelude [0..7]!"""
        x = wavlm_feats.float().transpose(0, 1).unsqueeze(0)  # [1, 768, T]
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x[0].transpose(0, 1)  # [T_down, 768]
        x = self.norm(x)
        h = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))  # [T_down, 2560]
        # Match Qwen3.5 token embedding RMS scale cleanly
        rms = h.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        h = h * (self.out_scale.abs().clamp(0.2, 2.0) / rms)
        out = torch.cat([self.audio_bos, h, self.audio_eos], dim=0)
        return out.to(torch.bfloat16).contiguous()


class Qwen3OmniAuTBridge(nn.Module):
    """SwiGLU Omni Bridge projecting Qwen3-Omni `AuT` `13 Hz` (`2048`-dim) acoustic embeddings -> `Hua-4B` (`2560`-dim)."""

    def __init__(self, in_dim: int = 2048, hidden_size: int = 2560, mid_dim: int = 3072) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_size = hidden_size
        self.norm = nn.LayerNorm(in_dim)
        self.gate_proj = nn.Linear(in_dim, mid_dim)
        self.up_proj = nn.Linear(in_dim, mid_dim)
        self.down_proj = nn.Linear(mid_dim, hidden_size)
        self.audio_bos = nn.Parameter(torch.randn(1, hidden_size) * 0.02)
        self.audio_eos = nn.Parameter(torch.randn(1, hidden_size) * 0.02)
        self.out_scale = nn.Parameter(torch.tensor(0.85))

    def forward(self, aut_feats: torch.Tensor) -> torch.Tensor:
        """Map `[T_13hz, 2048]` -> `[T_13hz + 2, 2560]` BF16 omni embeddings ready for Prelude [0..7]!"""
        x = self.norm(aut_feats.float())
        h = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        rms = h.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        h = h * (self.out_scale.abs().clamp(0.2, 2.5) / rms)
        out = torch.cat([self.audio_bos, h, self.audio_eos], dim=0)
        return out.to(torch.bfloat16).contiguous()


class Qwen3OmniAuTTower(nn.Module):
    """Native Qwen3-Omni `AuT` (`648M` BF16, 20M-hour pretrained music/speech/SFX encoder at `13 Hz`) + SwiGLU Bridge."""

    def __init__(
        self,
        encoder: nn.Module,
        bridge: Qwen3OmniAuTBridge,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.encoder = encoder.to(device=device, dtype=torch.bfloat16).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.projector = bridge.to(device=device).eval()
        self.device = device
        self._cache: Dict[str, Tuple[torch.Tensor, int]] = {}
        from transformers import WhisperFeatureExtractor

        self._fe = WhisperFeatureExtractor(
            feature_size=128,
            sampling_rate=16000,
            hop_length=160,
            n_fft=400,
            chunk_length=30,
            padding_value=0.0,
        )

    @staticmethod
    def _default_aut_config():
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoderConfig,
        )

        return Qwen3OmniMoeAudioEncoderConfig(
            d_model=1280,
            encoder_layers=32,
            encoder_attention_heads=20,
            encoder_ffn_dim=5120,
            downsample_hidden_size=480,
            num_mel_bins=128,
            output_dim=2048,
            n_window=50,
            n_window_infer=800,
            conv_chunksize=500,
            max_source_positions=1500,
            activation_function="gelu",
        )

    @torch.no_grad()
    def extract_aut_features(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """Compute exact Qwen3-Omni `AuT` `[T_13hz, 2048]` BF16 features from raw `16 kHz` FP32 1D waveform."""
        wav_np = wav_16k.detach().cpu().float().numpy()
        # WhisperFeatureExtractor handles up to 30s per chunk natively; process >30s in 30s chunks cleanly
        max_chunk = 30 * 16000
        outs = []
        for s in range(0, max(1, len(wav_np)), max_chunk):
            seg = wav_np[s : s + max_chunk]
            if len(seg) < 1600:
                seg = np.pad(seg, (0, 1600 - len(seg)))
            feats = self._fe(seg, sampling_rate=16000, return_tensors="pt", padding=False)["input_features"][0]
            flens = torch.tensor([feats.shape[1]], dtype=torch.long, device=self.device)
            o = self.encoder(
                input_features=feats.to(device=self.device, dtype=torch.bfloat16),
                feature_lens=flens,
            ).last_hidden_state
            outs.append(o.to(torch.bfloat16))
        return torch.cat(outs, dim=0).contiguous()

    @torch.no_grad()
    def encode_waveform(self, wav_16k: torch.Tensor) -> torch.Tensor:
        aut_h = self.extract_aut_features(wav_16k)
        return self.projector(aut_h)

    @torch.no_grad()
    def encode_audio_bytes(self, raw_bytes: bytes, sample_rate: int = 16000, max_seconds: float = 30.0) -> Tuple[torch.Tensor, int, str]:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        hit = self._cache.get(digest)
        if hit is not None:
            return hit[0], hit[1], digest
        # Note: Qwen3-Omni AuT expects raw peak-normalized [-1, 1] audio (NOT zero-mean/unit-var WavLM norm!)
        wav = decode_audio_bytes_to_16k(raw_bytes, sample_rate=sample_rate, max_seconds=max_seconds, normalize_std=False)
        emb = self.encode_waveform(wav)
        n_toks = int(emb.shape[0])
        if len(self._cache) >= 16:
            self._cache.pop(next(iter(self._cache)))
        self._cache[digest] = (emb, n_toks)
        return emb, n_toks, digest

    def save_safetensors(self, path: str | Path) -> None:
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.encoder.state_dict().items():
            sd[f"aut_encoder.{k}"] = v.detach().cpu().to(torch.bfloat16).contiguous()
        for k, v in self.projector.state_dict().items():
            sd[f"aut_bridge.{k}"] = v.detach().cpu().to(torch.bfloat16).contiguous()
        save_file(sd, str(path))

    @classmethod
    def from_aut_safetensors(
        cls,
        aut_path: str | Path,
        device: torch.device,
        hidden_size: int = 2560,
    ) -> "Qwen3OmniAuTTower":
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

        cfg = cls._default_aut_config()
        enc = Qwen3OmniMoeAudioEncoder(cfg)
        bridge = Qwen3OmniAuTBridge(in_dim=2048, hidden_size=hidden_size)
        e_sd, b_sd = {}, {}
        with safe_open(str(aut_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("aut_encoder."):
                    e_sd[k[len("aut_encoder."):]] = f.get_tensor(k)
                elif k.startswith("aut_bridge."):
                    b_sd[k[len("aut_bridge."):]] = f.get_tensor(k).float()
                else:
                    e_sd[k] = f.get_tensor(k)
        enc.load_state_dict(e_sd, strict=True)
        if b_sd:
            bridge.load_state_dict(b_sd, strict=True)
        return cls(enc, bridge, device)


class NativeOmniAudioTower(nn.Module):
    """End-to-end Native Audio-to-Latent Tower (`WavLM-Base-Plus` + `AuTOmniAudioProjector` + LRU cache)."""

    def __init__(
        self,
        encoder: WavLMModel,
        projector: AuTOmniAudioProjector,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.encoder = encoder.to(device=device, dtype=torch.bfloat16).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.projector = projector.to(device=device).eval()
        self.device = device
        self._cache: Dict[str, Tuple[torch.Tensor, int]] = {}

    @torch.no_grad()
    def encode_waveform(self, wav_16k: torch.Tensor) -> torch.Tensor:
        x = wav_16k.to(device=self.device, dtype=torch.bfloat16)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        feats = self.encoder(x).last_hidden_state[0]  # [T_50hz, 768]
        return self.projector(feats)  # [T_12.5hz + 2, 2560] BF16

    @torch.no_grad()
    def encode_audio_bytes(self, raw_bytes: bytes, sample_rate: int = 16000) -> Tuple[torch.Tensor, int, str]:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        hit = self._cache.get(digest)
        if hit is not None:
            return hit[0], hit[1], digest
        wav = decode_audio_bytes_to_16k(raw_bytes, sample_rate=sample_rate)
        emb = self.encode_waveform(wav)
        n_toks = int(emb.shape[0])
        if len(self._cache) >= 16:
            self._cache.pop(next(iter(self._cache)))
        self._cache[digest] = (emb, n_toks)
        return emb, n_toks, digest

    def save_safetensors(self, path: str | Path) -> None:
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.encoder.state_dict().items():
            sd[f"encoder.{k}"] = v.detach().cpu().to(torch.bfloat16).contiguous()
        for k, v in self.projector.state_dict().items():
            sd[f"projector.{k}"] = v.detach().cpu().to(torch.bfloat16).contiguous()
        save_file(sd, str(path))

    @classmethod
    def from_local_wavlm(cls, device: torch.device, hidden_size: int = 2560) -> "NativeOmniAudioTower":
        snaps = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--microsoft--wavlm-base-plus/snapshots/*")))
        if not snaps:
            raise FileNotFoundError("Cached microsoft/wavlm-base-plus snapshot not found in HF hub cache!")
        enc = WavLMModel.from_pretrained(snaps[-1], local_files_only=True)
        proj = AuTOmniAudioProjector(in_dim=enc.config.hidden_size, hidden_size=hidden_size)
        return cls(enc, proj, device)

    @classmethod
    def load_safetensors(cls, path: str | Path, device: torch.device, hidden_size: int = 2560) -> nn.Module:
        # Auto-detect Qwen3-Omni 648M AuT (`aut_encoder.*`) vs legacy WavLM (`encoder.*`)!
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
        if any(k.startswith("aut_encoder.") for k in keys):
            return Qwen3OmniAuTTower.from_aut_safetensors(path, device=device, hidden_size=hidden_size)

        # Reconstruct WavLM-Base-Plus architecture directly (0 internet required, works on laptop too!)
        cfg = WavLMConfig(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            num_buckets=320,
            max_bucket_distance=800,
            feat_extract_norm="group",
            do_stable_layer_norm=False,
        )
        enc = WavLMModel(cfg)
        proj = AuTOmniAudioProjector(in_dim=768, hidden_size=hidden_size)
        e_sd, p_sd = {}, {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("encoder."):
                    e_sd[k[8:]] = f.get_tensor(k)
                elif k.startswith("projector."):
                    p_sd[k[10:]] = f.get_tensor(k).float()
        enc.load_state_dict(e_sd, strict=True)
        proj.load_state_dict(p_sd, strict=True)
        return cls(enc, proj, device)


__all__ = [
    "decode_audio_bytes_to_16k",
    "AuTOmniAudioProjector",
    "Qwen3OmniAuTBridge",
    "Qwen3OmniAuTTower",
    "NativeOmniAudioTower",
]
