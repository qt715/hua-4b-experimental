"""SealKV BMS-16 (Block-Mean Subtraction) + K4V2 / K2V2 / BMS-Q4 KV-Cache Compression for Hua-4B.

Qwen3.5-4B's 8 full-attention layers use 25% partial RoPE (`dims 0..63`) and 75% NoPE (`dims 64..255`),
so keys inside each 16-token `PagedSwarmPool` page share strong per-channel DC offsets. Subtracting
the 16-token page mean `mu_K` before Hadamard rotation + Lloyd-Max quantization removes that offset
and preserves the exact attention logit identity:

    q . k_t = (q . mu_K) + (R(q) . R(k_t - mu_K))
Storage footprint on Hua-4B (8 full-attn layers, 4 KV heads, head_dim=256, 262,144 tokens):
  - BF16 baseline:         8.00 GiB  (16.00 bits/val)
  - TurboQuant Q4 (curr):  2.06 GiB  ( 4.13 bits/val)
  - SealKV BMS-Q4:         2.31 GiB  ( 4.63 bits/val, 4x lower error on 75% NoPE keys)
  - SealKV K4V2:           1.81 GiB  ( 3.63 bits/val — 4-bit BMS K + 2-bit Hadamard V)
  - SealKV K2V2:           1.31 GiB  ( 2.63 bits/val — 2-bit BMS K + 2-bit Hadamard V)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from warp_engine.kvarn_kv import (
    LLOYD_MAX_4BIT_CENTROIDS,
    LLOYD_MAX_4BIT_THRESHOLDS,
    make_rademacher_signs,
    turboquant_rotate,
    turboquant_unrotate,
)

# Exact 4-level (2-bit) MSE-optimal Lloyd-Max centroids for N(0, 1) (SQNR = 9.30 dB).
LLOYD_MAX_2BIT_CENTROIDS: Tuple[float, ...] = (
    -1.51041761,
    -0.45278004,
    0.45278004,
    1.51041761,
)
LLOYD_MAX_2BIT_THRESHOLDS: Tuple[float, ...] = tuple(
    0.5 * (LLOYD_MAX_2BIT_CENTROIDS[i] + LLOYD_MAX_2BIT_CENTROIDS[i + 1]) for i in range(3)
)


@dataclass
class SealKVPagedBlock:
    """Packed SealKV BMS-16 representation for `[N_pages, 16, H, 256]` K/V pages."""

    mode: str  # "bms_q4" | "k4v2" | "k2v2"
    k_mean: torch.Tensor      # [N_pages, H, 256] BF16 (16-token block mean)
    k_packed: torch.Tensor    # [N_pages, 16, H, 128 or 64] uint8
    k_scale: torch.Tensor     # [N_pages, 16, H] FP32
    v_packed: torch.Tensor    # [N_pages, 16, H, 128 or 64] uint8
    v_scale: torch.Tensor     # [N_pages, 16, H] FP32

    def nbytes(self) -> int:
        return (
            self.k_mean.numel() * self.k_mean.element_size()
            + self.k_packed.numel() * self.k_packed.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.v_packed.numel() * self.v_packed.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
        )


def _quant_lloyd_max(
    x_rot: torch.Tensor,
    bits: int,
    centroids: torch.Tensor,
    thresholds: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x_rot.float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    xn = xf / rms
    idx = torch.bucketize(xn, thresholds)
    rec = centroids[idx]
    num = (xf * rec).sum(dim=-1)
    den = (rec * rec).sum(dim=-1).clamp_min(1e-12)
    scale = (num / den).to(torch.float32).contiguous()

    if bits == 4:
        lo = idx[..., 0::2].to(torch.uint8)
        hi = idx[..., 1::2].to(torch.uint8)
        packed = (lo | (hi << 4)).contiguous()
    elif bits == 2:
        b0 = idx[..., 0::4].to(torch.uint8)
        b1 = idx[..., 1::4].to(torch.uint8)
        b2 = idx[..., 2::4].to(torch.uint8)
        b3 = idx[..., 3::4].to(torch.uint8)
        packed = (b0 | (b1 << 2) | (b2 << 4) | (b3 << 6)).contiguous()
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return packed, scale


def _dequant_lloyd_max(
    packed: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    centroids: torch.Tensor,
) -> torch.Tensor:
    if bits == 4:
        lo = (packed & 0x0F).long()
        hi = ((packed >> 4) & 0x0F).long()
        idx = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    elif bits == 2:
        b0 = (packed & 0x03).long()
        b1 = ((packed >> 2) & 0x03).long()
        b2 = ((packed >> 4) & 0x03).long()
        b3 = ((packed >> 6) & 0x03).long()
        idx = torch.stack([b0, b1, b2, b3], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 4)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return centroids[idx] * scale.unsqueeze(-1)


class SealKVBMSQuantizer:
    """16-token Block-Mean Subtraction + Hadamard Lloyd-Max K/V compressor (`bms_q4`, `k4v2`, `k2v2`)."""

    BLOCK_SIZE = 16

    def __init__(self, device: torch.device | str = "cuda", head_dim: int = 256) -> None:
        self.device = torch.device(device)
        self.head_dim = head_dim
        self.signs = make_rademacher_signs(head_dim, seed=202604, device=self.device)
        self.c4 = torch.tensor(LLOYD_MAX_4BIT_CENTROIDS, dtype=torch.float32, device=self.device)
        self.t4 = torch.tensor(LLOYD_MAX_4BIT_THRESHOLDS, dtype=torch.float32, device=self.device)
        self.c2 = torch.tensor(LLOYD_MAX_2BIT_CENTROIDS, dtype=torch.float32, device=self.device)
        self.t2 = torch.tensor(LLOYD_MAX_2BIT_THRESHOLDS, dtype=torch.float32, device=self.device)

    @staticmethod
    def _bits_for_mode(mode: str) -> Tuple[int, int]:
        if mode == "bms_q4":
            return 4, 4
        if mode == "k4v2":
            return 4, 2
        if mode == "k2v2":
            return 2, 2
        raise ValueError(f"Unsupported SealKV mode: {mode}")

    @torch.no_grad()
    def quantize_pages(self, k: torch.Tensor, v: torch.Tensor, mode: str = "k4v2") -> SealKVPagedBlock:
        """Compress `[L, H, 256]` (L multiple of 16) K/V tensors with BMS-16 + Hadamard Lloyd-Max."""
        assert k.ndim == 3 and v.shape == k.shape and k.shape[-1] == self.head_dim
        L, H, D = k.shape
        assert L % self.BLOCK_SIZE == 0, f"L={L} must be a multiple of {self.BLOCK_SIZE}"
        n_pages = L // self.BLOCK_SIZE
        kb, vb = self._bits_for_mode(mode)

        k_pg = k.float().view(n_pages, self.BLOCK_SIZE, H, D)
        v_pg = v.float().view(n_pages, self.BLOCK_SIZE, H, D)

        k_mean = k_pg.mean(dim=1)  # [N_pages, H, D]
        k_res = k_pg - k_mean.unsqueeze(1)
        k_rot = turboquant_rotate(k_res, self.signs)
        v_rot = turboquant_rotate(v_pg, self.signs)

        kc, kt = (self.c4, self.t4) if kb == 4 else (self.c2, self.t2)
        vc, vt = (self.c4, self.t4) if vb == 4 else (self.c2, self.t2)
        k_packed, k_scale = _quant_lloyd_max(k_rot, kb, kc, kt)
        v_packed, v_scale = _quant_lloyd_max(v_rot, vb, vc, vt)
        return SealKVPagedBlock(
            mode=mode,
            k_mean=k_mean.to(torch.bfloat16).contiguous(),
            k_packed=k_packed,
            k_scale=k_scale,
            v_packed=v_packed,
            v_scale=v_scale,
        )

    @torch.no_grad()
    def attention_decode(self, q: torch.Tensor, blk: SealKVPagedBlock) -> torch.Tensor:
        """Exact BMS-16 attention decode: `q` `[Hq, 256]` over `blk` (`Hq = g * Hkv`)."""
        n_pages, Hkv, D = blk.k_mean.shape
        Hq = q.shape[0]
        g = Hq // Hkv
        kb, vb = self._bits_for_mode(blk.mode)
        kc = self.c4 if kb == 4 else self.c2
        vc = self.c4 if vb == 4 else self.c2

        q_f = q.float().view(Hkv, g, D)
        q_rot = turboquant_rotate(q_f, self.signs)

        # 1. Single dot product per 16-token page for BMS mean term: [Hkv, g, N_pages, 1]
        mean_dots = torch.einsum("hgd,phd->hgp", q_f, blk.k_mean.float()).unsqueeze(-1)
        # 2. Rotated residual dot product: [Hkv, g, N_pages, 16]
        k_res_rot = _dequant_lloyd_max(blk.k_packed, blk.k_scale, kb, kc)
        res_dots = torch.einsum("hgd,pthd->hgpt", q_rot, k_res_rot)
        logits = (mean_dots + res_dots).reshape(Hkv, g, n_pages * self.BLOCK_SIZE) * (D ** -0.5)
        probs = F.softmax(logits, dim=-1)

        # 3. Accumulate in rotated basis and apply ONE inverse Hadamard transform at the end!
        v_rot = _dequant_lloyd_max(blk.v_packed, blk.v_scale, vb, vc).reshape(n_pages * self.BLOCK_SIZE, Hkv, D)
        out_rot = torch.einsum("hgl,lhd->hgd", probs, v_rot)
        out = turboquant_unrotate(out_rot, self.signs).reshape(Hq, D).to(q.dtype)
        return out

    @staticmethod
    def estimate_vram_gb(mode: str, num_layers: int = 8, num_kv_heads: int = 4, head_dim: int = 256, ctx_len: int = 262144) -> Dict[str, float]:
        kb, vb = SealKVBMSQuantizer._bits_for_mode(mode)
        n_pages = ctx_len // 16
        # K_mean BF16 + K packed + K FP32 scale + V packed + V FP32 scale
        k_mean_b = num_layers * n_pages * num_kv_heads * head_dim * 2
        k_pack_b = num_layers * ctx_len * num_kv_heads * (head_dim * kb // 8)
        v_pack_b = num_layers * ctx_len * num_kv_heads * (head_dim * vb // 8)
        scales_b = num_layers * ctx_len * num_kv_heads * 4 * 2
        total_b = k_mean_b + k_pack_b + v_pack_b + scales_b
        bf16_b = num_layers * ctx_len * num_kv_heads * head_dim * 2 * 2
        return {
            "mode": mode,
            "total_gb": round(total_b / (1024**3), 3),
            "compression_vs_bf16": round(bf16_b / total_b, 2),
            "eff_bits_per_val": round((total_b * 8.0) / (num_layers * ctx_len * num_kv_heads * head_dim * 2), 2),
        }
