"""WarpProto v1: Zero-Base64 Binary Multimodal Framing Schema (Text + Vision + Audio + Actions).

Designed for low-latency QUIC transport over Tailscale (and compatible with Unix sockets / TCP):
  Header (16 bytes, network byte order / big-endian):
    - magic       : 4s  = b"WRP1"
    - frame_type  : B   (FrameType enum)
    - flags       : B   (bit 0 = END_OF_STREAM, bit 1 = URGENT/BARGE_IN)
    - stream_seq  : H   (uint16 sequence number within stream)
    - meta_len    : I   (uint32 length of msgpack-encoded metadata dict)
    - payload_len : I   (uint32 length of raw binary payload bytes)
  Body:
    - meta_bytes    (meta_len bytes, msgpack dict)
    - payload_bytes (payload_len bytes, raw binary: UTF-8, PNG/WebP/RGB24, PCM16/F32LE/Opus)

Eliminates the +33% base64 inflation & JSON parse stall for real-time 60 FPS computer-use
screenshots and streaming audio frames while carrying rich Run 7 telemetry (loop_depth,
ebt_energy, mean_accepted, action events, and instant barge-in cancellation).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import msgpack
import torch
import torch.nn as nn


MAGIC = b"WRP1"
HEADER_FMT = "!4sBBHII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 16 bytes


class FrameType(IntEnum):
    REQ_START = 0x01      # Request params: model, num_loops, max_tokens, temp, use_mmflash, tools
    CHUNK_TEXT = 0x02     # UTF-8 text turn (meta: role="user"|"system"|"tool")
    CHUNK_VISION = 0x03   # Raw binary image/video frame (meta: format, width, height, ts_us, roi)
    CHUNK_AUDIO = 0x04    # Raw binary audio chunk (meta: codec, sample_rate, channels, ts_us, is_final)
    REQ_END = 0x05        # End of multimodal turn -> begin generation
    DELTA_TOKEN = 0x10    # Streamed token (meta: token_id, loop_depth, ebt_energy; payload: utf8 bytes)
    DELTA_ACTION = 0x11   # Structured GUI/tool action event (meta: action_type, args, requires_confirm)
    STREAM_DONE = 0x12    # Completion usage & speed telemetry
    CONTROL_CANCEL = 0x13 # Instant barge-in / abort active generation
    PING = 0x14           # RTT latency probe
    PONG = 0x15           # RTT latency reply
    ERROR = 0x7F          # Error frame (meta: code, message)


class FrameFlags(IntEnum):
    NONE = 0x00
    END_OF_STREAM = 0x01
    URGENT_BARGE_IN = 0x02


@dataclass
class WarpFrame:
    frame_type: FrameType
    meta: Dict[str, Any] = field(default_factory=dict)
    payload: bytes = b""
    flags: int = 0
    stream_seq: int = 0

    def encode(self) -> bytes:
        meta_bytes = msgpack.packb(self.meta, use_bin_type=True) if self.meta else b""
        hdr = struct.pack(
            HEADER_FMT,
            MAGIC,
            int(self.frame_type),
            int(self.flags),
            int(self.stream_seq) & 0xFFFF,
            len(meta_bytes),
            len(self.payload),
        )
        return hdr + meta_bytes + self.payload

    @classmethod
    def decode_from_buffer(cls, buf: bytearray) -> Optional["WarpFrame"]:
        """Try to decode one complete WarpFrame from `buf` in-place; returns None if incomplete."""
        if len(buf) < HEADER_SIZE:
            return None
        magic, ftype, flags, seq, meta_len, payload_len = struct.unpack_from(HEADER_FMT, buf, 0)
        if magic != MAGIC:
            raise ValueError(f"Invalid WarpProto magic: {magic!r}")
        total = HEADER_SIZE + meta_len + payload_len
        if len(buf) < total:
            return None
        meta_raw = bytes(buf[HEADER_SIZE : HEADER_SIZE + meta_len])
        payload = bytes(buf[HEADER_SIZE + meta_len : total])
        del buf[:total]
        meta = msgpack.unpackb(meta_raw, raw=False) if meta_len > 0 else {}
        return cls(
            frame_type=FrameType(ftype),
            meta=meta,
            payload=payload,
            flags=flags,
            stream_seq=seq,
        )


# ---------------------------------------------------------------------------
# Pluggable Audio Modality Front-End Interface (Ready for Run 8 Audio Fusion!)
# ---------------------------------------------------------------------------


@dataclass
class AudioChunkSpec:
    codec: str = "pcm16"      # "pcm16", "f32le", "opus"
    sample_rate: int = 16000
    channels: int = 1
    timestamp_us: int = 0


class AudioFrontEndAdapter(nn.Module):
    """Pluggable audio encoder + linear projector targeting Qwen3.5-4B Prelude hidden space (D=2560).

    Converts raw binary PCM16/F32LE audio chunks delivered over QUIC `CHUNK_AUDIO` frames
    into `[N_audio_tokens, 2560]` BF16 embeddings ready to splice directly into Prelude [0..7]
    alongside vision & text embeddings (zero protocol changes when audio weights are trained!).
    """

    def __init__(self, hidden_size: int = 2560, n_mels: int = 80, frame_stride_ms: int = 40) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_mels = n_mels
        self.frame_stride_ms = frame_stride_ms
        # Lightweight 2-layer strided conv + projector stub (swappable with Whisper/WavLM/Qwen-Omni encoder)
        self.conv1 = nn.Conv1d(n_mels, 512, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(512, 1024, kernel_size=3, stride=2, padding=1)
        self.proj = nn.Linear(1024, hidden_size, bias=False)
        self.trained = False

    @staticmethod
    def decode_pcm_bytes(payload: bytes, spec: AudioChunkSpec) -> torch.Tensor:
        """Zero-copy binary audio payload -> mono float32 waveform tensor in [-1, 1]."""
        if spec.codec == "pcm16":
            wav = torch.frombuffer(bytearray(payload), dtype=torch.int16).float() / 32768.0
        elif spec.codec == "f32le":
            wav = torch.frombuffer(bytearray(payload), dtype=torch.float32).clone()
        else:
            raise ValueError(f"Unsupported raw audio codec for direct decode: {spec.codec}")
        if spec.channels > 1 and wav.numel() >= spec.channels:
            wav = wav.view(-1, spec.channels).mean(dim=-1)
        return wav

    @torch.no_grad()
    def encode_audio_chunks(
        self,
        chunks: List[Tuple[bytes, AudioChunkSpec]],
        device: torch.device,
    ) -> torch.Tensor:
        """Convert binary audio chunks into `[N_tokens, D]` BF16 Prelude embeddings."""
        if not chunks:
            return torch.empty((0, self.hidden_size), device=device, dtype=torch.bfloat16)
        wavs = [self.decode_pcm_bytes(p, s) for p, s in chunks]
        wav = torch.cat(wavs, dim=0).to(device)
        # Fast GPU STFT -> log-mel-like energy bands (no librosa/CPU dependency!)
        n_fft = 400
        hop = 160
        if wav.numel() < n_fft:
            wav = torch.nn.functional.pad(wav, (0, n_fft - wav.numel()))
        win = torch.hann_window(n_fft, device=device)
        spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()  # [201, T]
        # Downsample 201 freq bins -> n_mels log-energy bins
        mel = torch.nn.functional.adaptive_avg_pool1d(spec.t().unsqueeze(1), self.n_mels).squeeze(1).t()  # [80, T]
        mel = torch.log(mel.clamp(min=1e-5)).unsqueeze(0)  # [1, 80, T]
        x = torch.nn.functional.gelu(self.conv1(mel))
        x = torch.nn.functional.gelu(self.conv2(x))
        x = self.proj(x.transpose(1, 2))[0]  # [T', D]
        return x.to(torch.bfloat16)
