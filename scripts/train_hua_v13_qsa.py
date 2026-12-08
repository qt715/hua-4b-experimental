#!/usr/bin/env python3
"""Hua-4B-v13: Pure GQA + Qwen4 Micro-Block QSA + MFlashKV Learned 4x Softmax Pool (17.7 MB BF16).

Designed specifically for small 4B looped hybrids (24 Gated-DeltaNet + 8 native 4-head GQA layers):
  - Keeps native 4-head GQA (`qkv_w`) 100% untouched (ZERO MLA low-rank distortion, ZERO extra decode GEMMs!).
  - Bolts Qwen4 Micro-Block QSA (`B=4`, 4 Q-heads x 64, 1 MQA K-head x 64 = `16 B/tok/layer` FP8) upgraded with
    MFlashKV's Learned 4x Softmax Pool (`q_pool`) onto all 8 full-attention layers `[3, 7, 11, 15, 19, 23, 27, 31]`.
  - Pairs cleanly with `SealKV` (`BMS` + `K4V2`/`K2V2`) in `warp_engine` for 4.7x-6.6x per-byte KV compression AND
    ~32x less decode attention HBM read bandwidth at 128K-262K T=3!
  - Ultra-low VRAM (`< 13 GiB` on RTX 5090 at L=6,144):
      Stage 1: Exact DeepSeek-V3.2 Indexer Warm-Up (trains ONLY 6.64M QSA indexers on detached hidden states —
               NO full-model backward needed! Lightning fast ~2.5s/step!)
      Stage 2: Hard Top-K QSA Sparse Adaptation (trains 2.23M Q/O sparse LoRA + 6.64M QSA indexers with
               gradient-checkpointed hard sparse attention + Forward KL to frozen dense Hua-4B-v12 + Real-OMP CE).
  - 0% edits to dense MLPs, Gated-DeltaNet, K/V projections, Vision Tower, or Qwen3-Omni Audio Tower!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_hua_v9_tpu import (
    HuaV9FullBF16Model,
    _rmsnorm_zero,
    chunked_lm_head_ce_and_logp,
)
from scripts.train_hua_omp_lora import chunked_forward_kl, encode_omp_trajectory

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _apply_rope_64(x: torch.Tensor, cos_r: torch.Tensor, sin_r: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., :32], x[..., 32:64]
    return torch.cat([x1 * cos_r - x2 * sin_r, x2 * cos_r + x1 * sin_r], dim=-1)


def slice_sink_and_tail(ids: List[int], labs: List[int], max_len: int, sink_keep: int = 256) -> Tuple[List[int], List[int]]:
    if len(ids) <= max_len:
        return ids, labs
    tail_n = max_len - sink_keep
    return ids[:sink_keep] + ids[-tail_n:], labs[:sink_keep] + labs[-tail_n:]


class QSAFullLayerAdapter(nn.Module):
    """Pure GQA + Qwen4 Micro-Block QSA (B=4, Learned 4x Softmax Pool) + tiny r=16 Q/O sparse adaptation LoRA."""

    def __init__(
        self,
        hidden_size: int = 2560,
        block_size: int = 4,
        idx_heads: int = 4,
        idx_dim: int = 64,
        qo_lora_r: int = 16,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.idx_heads = idx_heads
        self.idx_dim = idx_dim

        # 1. Qwen4 Micro-Block QSA + MFlashKV Learned 4x Softmax Pool Indexer (~0.83M/layer = 6.64M total)
        self.w_q_idx = nn.Parameter(torch.empty(idx_heads * idx_dim, hidden_size, dtype=torch.bfloat16, device=device))
        self.w_k_idx = nn.Parameter(torch.empty(idx_dim, hidden_size, dtype=torch.bfloat16, device=device))
        self.w_head_w = nn.Parameter(torch.zeros(idx_heads, hidden_size, dtype=torch.bfloat16, device=device))
        self.b_head_w = nn.Parameter(torch.zeros(idx_heads, dtype=torch.float32, device=device))
        self.q_idx_norm = nn.Parameter(torch.zeros(idx_dim, dtype=torch.bfloat16, device=device))
        self.k_idx_norm = nn.Parameter(torch.zeros(idx_dim, dtype=torch.bfloat16, device=device))
        self.q_pool = nn.Parameter(torch.zeros(idx_dim, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.w_q_idx, a=math.sqrt(5.0))
        nn.init.kaiming_uniform_(self.w_k_idx, a=math.sqrt(5.0))

        # 2. Tiny r=16 Q/O LoRA (zero-init, 0.28M/layer = 2.23M total) for hard-sparse adaptation
        self.q_lora_A = nn.Parameter(torch.empty(qo_lora_r, hidden_size, dtype=torch.bfloat16, device=device))
        self.q_lora_B = nn.Parameter(torch.zeros(8192, qo_lora_r, dtype=torch.bfloat16, device=device))
        self.o_lora_A = nn.Parameter(torch.empty(qo_lora_r, 4096, dtype=torch.bfloat16, device=device))
        self.o_lora_B = nn.Parameter(torch.zeros(hidden_size, qo_lora_r, dtype=torch.bfloat16, device=device))
        nn.init.kaiming_uniform_(self.q_lora_A, a=math.sqrt(5.0))
        nn.init.kaiming_uniform_(self.o_lora_A, a=math.sqrt(5.0))
        self.qo_scale = 1.0

    def compute_indexer_scores(
        self,
        norm_h: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
        query_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        L = norm_h.shape[0]
        B = self.block_size
        n_blk = (L + B - 1) // B
        pad = n_blk * B - L

        k_tok = _rmsnorm_zero(F.linear(norm_h, self.w_k_idx), self.k_idx_norm, 1e-6)
        if pad > 0:
            k_pad = F.pad(k_tok, (0, 0, 0, pad))
            valid_m = torch.cat([torch.ones(L, device=norm_h.device), torch.zeros(pad, device=norm_h.device)]).view(n_blk, B)
        else:
            k_pad = k_tok
            valid_m = torch.ones((n_blk, B), device=norm_h.device)

        k_blk = k_pad.view(n_blk, B, self.idx_dim)
        pool_logits = torch.einsum("nbd,d->nb", k_blk.float(), self.q_pool) * (self.idx_dim ** -0.5)
        pool_logits = pool_logits.masked_fill(valid_m < 0.5, -1e9)
        pool_w = F.softmax(pool_logits, dim=-1)
        k_pooled = torch.einsum("nb,nbd->nd", pool_w, k_blk.float()).to(torch.bfloat16)

        blk_pos = torch.arange(n_blk, device=norm_h.device) * B
        k_pooled = _apply_rope_64(k_pooled, cos_r[blk_pos, 0], sin_r[blk_pos, 0])

        nh_q = norm_h[query_indices]
        q_idx = _rmsnorm_zero(F.linear(nh_q, self.w_q_idx).view(-1, self.idx_heads, self.idx_dim), self.q_idx_norm, 1e-6)
        q_idx = _apply_rope_64(q_idx, cos_r[query_indices], sin_r[query_indices])
        hw = F.softplus(F.linear(nh_q, self.w_head_w).float() + self.b_head_w)

        dots = torch.einsum("qhd,nd->qhn", q_idx.float(), k_pooled.float()) * (self.idx_dim ** -0.5)
        scores = torch.einsum("qh,qhn->qn", hw, F.relu(dots))
        causal_ok = blk_pos.unsqueeze(0) <= query_indices.unsqueeze(1)
        scores = scores.masked_fill(~causal_ok, -1e9)
        return scores, n_blk


class HuaV13QSAModel(nn.Module):
    """Frozen Hua-4B-v12 (native 4-head GQA untouched!) + 8 Qwen4 Micro-Block QSA Adapters."""

    def __init__(
        self,
        bundle_dir: Path,
        block_size: int = 4,
        sink_tokens: int = 64,
        local_tokens: int = 128,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.bundle_dir = Path(bundle_dir)
        self.block_size = block_size
        self.sink_tokens = sink_tokens
        self.local_tokens = local_tokens

        self.base = HuaV9FullBF16Model(self.bundle_dir).to(device)
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.full_layers = [i for i, ly in enumerate(self.base.layers) if ly.layer_type == "full_attention"]
        self.adapters = nn.ModuleDict({
            str(i): QSAFullLayerAdapter(hidden_size=2560, block_size=block_size, device=device)
            for i in self.full_layers
        })

        n_idx = sum(p.numel() for ad in self.adapters.values() for n, p in ad.named_parameters() if "lora" not in n)
        n_qo = sum(p.numel() for ad in self.adapters.values() for n, p in ad.named_parameters() if "lora" in n)
        print(
            f"[Hua-v13 GQA+QSA] Attached to 8 full-attn layers {self.full_layers} | "
            f"QSA Indexers={n_idx/1e6:.2f}M + QO-LoRA={n_qo/1e6:.2f}M (Total={(n_idx+n_qo)/1e6:.2f}M, {(n_idx+n_qo)*2/1e6:.1f} MB BF16) | "
            f"Native 4-Head GQA K/V, MLPs, DeltaNet, Vision & Audio 100% FROZEN!",
            flush=True,
        )

    @torch.no_grad()
    def extract_teacher_targets(
        self,
        input_ids: torch.Tensor,
        q_pos: torch.Tensor,
        num_loops: int = 3,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Single no_grad dense teacher pass returning (h_teacher, {layer: norm_h_lp0}, {layer: blk_probs}, cos_r, sin_r)."""
        L = input_ids.shape[0]
        dev = input_ids.device
        ones = torch.ones(L, 1, dtype=torch.bfloat16, device=dev)
        doc_ids = torch.zeros(L, dtype=torch.long, device=dev)
        freqs = torch.outer(torch.arange(L, dtype=torch.float32, device=dev), self.base.inv_freq)
        cos_r = freqs.cos().to(torch.bfloat16).unsqueeze(1)
        sin_r = freqs.sin().to(torch.bfloat16).unsqueeze(1)
        kv_gates = torch.sigmoid(self.base.shared_kv_gates_raw)
        zero_g = kv_gates[0] * 0.0

        norm_h_lp0: Dict[int, torch.Tensor] = {}
        blk_probs: Dict[int, torch.Tensor] = {}

        def run_teacher_full(idx: int, cur_h: torch.Tensor, ks: Optional[torch.Tensor], vs: Optional[torch.Tensor], mg: torch.Tensor, lp_i: int):
            ly = self.base.layers[idx]
            nh = _rmsnorm_zero(cur_h, ly.in_norm, ly.eps)
            qkv = F.linear(nh, ly.qkv_w)
            qg = qkv[:, :8192].view(L, 16, 2, 256)
            q, gate = qg[:, :, 0, :].contiguous(), qg[:, :, 1, :].contiguous()
            k = qkv[:, 8192:9216].view(L, 4, 256).contiguous()
            v = qkv[:, 9216:10240].view(L, 4, 256).contiguous()
            qn, kn = _rmsnorm_zero(q, ly.q_norm, ly.eps), _rmsnorm_zero(k, ly.k_norm, ly.eps)
            q = torch.cat([_apply_rope_64(qn[..., :64], cos_r, sin_r), qn[..., 64:]], dim=-1)
            k = torch.cat([_apply_rope_64(kn[..., :64], cos_r, sin_r), kn[..., 64:]], dim=-1)
            ku = k if ks is None else ((1.0 - mg) * ks.float() + mg * k.float()).to(torch.bfloat16)
            vu = v if vs is None else ((1.0 - mg) * vs.float() + mg * v.float()).to(torch.bfloat16)

            if lp_i == 0:
                norm_h_lp0[idx] = nh
                B = self.block_size
                n_blk = (L + B - 1) // B
                pad = n_blk * B - L
                q_sub = q[q_pos]
                k_rep = ku.repeat_interleave(4, dim=1)
                logits_t = torch.einsum("qhd,lhd->qhl", q_sub.float(), k_rep.float()) * (256.0 ** -0.5)
                causal_tok = torch.arange(L, device=dev).unsqueeze(0) <= q_pos.unsqueeze(1)
                logits_t = logits_t.masked_fill(~causal_tok.unsqueeze(1), -1e9)
                probs_t = F.softmax(logits_t, dim=-1).mean(dim=1)
                if pad > 0:
                    probs_t = F.pad(probs_t, (0, pad))
                blk_probs[idx] = probs_t.view(q_pos.shape[0], n_blk, B).sum(dim=-1)

            ao = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                ku.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0),
                vu.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0),
                is_causal=True,
            )
            ao = (ao[0].transpose(0, 1).contiguous().float() * torch.sigmoid(gate.float())).to(torch.bfloat16).view(L, 4096)
            h2 = cur_h + F.linear(ao, ly.o_proj_w)
            n2 = _rmsnorm_zero(h2, ly.post_norm, ly.eps)
            gu = F.linear(n2, ly.gate_up_w)
            h2 = h2 + F.linear((F.silu(gu[:, : ly.inter_size].float()) * gu[:, ly.inter_size :].float()).to(torch.bfloat16), ly.down_w)
            if ly.overrefusal_dir is not None:
                hf = h2.float()
                h2 = (hf - ((hf @ ly.overrefusal_dir) * ly.overrefusal_strength).unsqueeze(-1) * ly.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
            return h2, k, v

        h = F.embedding(input_ids, self.base.embed_weight)
        for i in range(self.base.core_start):
            ly = self.base.layers[i]
            h = ly.forward_linear(h, ones, ones, ones, doc_ids) if ly.layer_type == "linear_attention" else run_teacher_full(i, h, None, None, zero_g, 0)[0]
        history, shared_kv = [h], {}
        for lp in range(num_loops):
            mg = kv_gates[min(lp, kv_gates.numel() - 1)]
            if lp > 0:
                h = self.base._loop_attn_res_mix(history, lp)
            h = h + self.base.loop_step_embed[lp].unsqueeze(0)
            for i in range(self.base.core_start, self.base.core_end):
                ly = self.base.layers[i]
                if ly.layer_type == "linear_attention":
                    h = ly.forward_linear(h, ones, ones, ones, doc_ids)
                else:
                    ks, vs = shared_kv.get(i, (None, None))
                    h, kn, vn = run_teacher_full(i, h, ks, vs, mg, lp)
                    if lp == 0:
                        shared_kv[i] = (kn, vn)
            history.append(h)
        for i in range(self.base.core_end, len(self.base.layers)):
            ly = self.base.layers[i]
            h = ly.forward_linear(h, ones, ones, ones, doc_ids) if ly.layer_type == "linear_attention" else run_teacher_full(i, h, None, None, zero_g, 0)[0]
        return _rmsnorm_zero(h, self.base.final_norm_w, self.base.eps), norm_h_lp0, blk_probs, cos_r, sin_r

    def indexer_kl_loss(
        self,
        norm_h_lp0: Dict[int, torch.Tensor],
        blk_probs: Dict[int, torch.Tensor],
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
        q_pos: torch.Tensor,
        top_k_blocks: int = 256,
    ) -> Tuple[torch.Tensor, float, float]:
        """Compute exact DeepSeek-V3.2 Forward KL across all 8 QSA indexers + Recall@128 and Recall@top_k."""
        kls = []
        r128_vals, rk_vals = [], []
        B = self.block_size
        sink_b = (self.sink_tokens + B - 1) // B
        loc_b = (self.local_tokens + B - 1) // B
        q_b = q_pos // B

        for idx in self.full_layers:
            ad: QSAFullLayerAdapter = self.adapters[str(idx)]  # type: ignore
            sc, n_blk = ad.compute_indexer_scores(norm_h_lp0[idx], cos_r, sin_r, q_pos)
            t_p = blk_probs[idx]
            log_q = F.log_softmax(sc, dim=-1)
            kl_t = torch.where(t_p > 1e-7, t_p * (t_p.clamp(min=1e-9).log() - log_q), torch.zeros_like(t_p))
            kls.append(kl_t.sum(dim=-1).mean())

            with torch.no_grad():
                blk_arange = torch.arange(n_blk, device=sc.device).unsqueeze(0)
                base_sel = torch.zeros_like(t_p, dtype=torch.bool)
                base_sel[:, :sink_b] = True
                base_sel |= (blk_arange <= q_b.unsqueeze(1)) & (blk_arange >= (q_b - loc_b).unsqueeze(1))
                for k_lim, dst in ((128, r128_vals), (top_k_blocks, rk_vals)):
                    _, top_i = torch.topk(sc, k=min(k_lim, n_blk), dim=-1)
                    sel = base_sel.clone()
                    sel.scatter_(1, top_i, True)
                    dst.append(float((t_p * sel.float()).sum(dim=-1).mean().item()))

        return sum(kls) / len(kls), sum(r128_vals) / len(r128_vals), sum(rk_vals) / len(rk_vals)

    def _build_sparse_mask(self, idx: int, nh: torch.Tensor, cos_r: torch.Tensor, sin_r: torch.Tensor, top_k_blocks: int) -> torch.Tensor:
        """Build exact causal Hard Top-K QSA block mask [L, L] in chunks (zero OOM!)."""
        ad: QSAFullLayerAdapter = self.adapters[str(idx)]  # type: ignore
        L = nh.shape[0]
        B = self.block_size
        n_blk = (L + B - 1) // B
        all_q = torch.arange(L, device=nh.device)
        tok_mask = torch.zeros((L, L), dtype=torch.bool, device=nh.device)
        k_use = min(top_k_blocks, n_blk)
        sink_end = min(L, self.sink_tokens)
        with torch.no_grad():
            for qs in range(0, L, 512):
                qe = min(L, qs + 512)
                qp = all_q[qs:qe]
                sc, _ = ad.compute_indexer_scores(nh, cos_r, sin_r, qp)
                _, top_b = torch.topk(sc, k=k_use, dim=-1)
                b_m = torch.zeros((qe - qs, n_blk), dtype=torch.bool, device=nh.device)
                b_m.scatter_(1, top_b, True)
                t_m = b_m.repeat_interleave(B, dim=1)[:, :L]
                t_m[:, :sink_end] = True
                pos_k = all_q.unsqueeze(0)
                q_col = qp.unsqueeze(1)
                t_m |= (pos_k <= q_col) & (pos_k >= (q_col - self.local_tokens))
                t_m &= (pos_k <= q_col)
                tok_mask[qs:qe] = t_m
        return tok_mask

    def _run_sparse_full(
        self,
        idx: int,
        cur_h: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
        ks: Optional[torch.Tensor],
        vs: Optional[torch.Tensor],
        mg: torch.Tensor,
        tok_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ly = self.base.layers[idx]
        ad: QSAFullLayerAdapter = self.adapters[str(idx)]  # type: ignore
        L = cur_h.shape[0]
        nh = _rmsnorm_zero(cur_h, ly.in_norm, ly.eps)
        qkv = F.linear(nh, ly.qkv_w)
        q_raw = qkv[:, :8192] + F.linear(F.linear(nh, ad.q_lora_A), ad.q_lora_B) * ad.qo_scale
        qg = q_raw.view(L, 16, 2, 256)
        q, gate = qg[:, :, 0, :].contiguous(), qg[:, :, 1, :].contiguous()
        k = qkv[:, 8192:9216].view(L, 4, 256).contiguous()
        v = qkv[:, 9216:10240].view(L, 4, 256).contiguous()
        qn, kn = _rmsnorm_zero(q, ly.q_norm, ly.eps), _rmsnorm_zero(k, ly.k_norm, ly.eps)
        q = torch.cat([_apply_rope_64(qn[..., :64], cos_r, sin_r), qn[..., 64:]], dim=-1)
        k = torch.cat([_apply_rope_64(kn[..., :64], cos_r, sin_r), kn[..., 64:]], dim=-1)
        ku = k if ks is None else ((1.0 - mg) * ks.float() + mg * k.float()).to(torch.bfloat16)
        vu = v if vs is None else ((1.0 - mg) * vs.float() + mg * v.float()).to(torch.bfloat16)

        q_s = q.transpose(0, 1).unsqueeze(0)
        k_s = ku.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        v_s = vu.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        if tok_mask is not None:
            ao = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=tok_mask.unsqueeze(0).unsqueeze(0), is_causal=False)
        else:
            ao = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True)

        ao = (ao[0].transpose(0, 1).contiguous().float() * torch.sigmoid(gate.float())).to(torch.bfloat16).view(L, 4096)
        out_p = F.linear(ao, ly.o_proj_w) + F.linear(F.linear(ao, ad.o_lora_A), ad.o_lora_B) * ad.qo_scale
        h2 = cur_h + out_p
        n2 = _rmsnorm_zero(h2, ly.post_norm, ly.eps)
        gu = F.linear(n2, ly.gate_up_w)
        h2 = h2 + F.linear((F.silu(gu[:, : ly.inter_size].float()) * gu[:, ly.inter_size :].float()).to(torch.bfloat16), ly.down_w)
        if ly.overrefusal_dir is not None:
            hf = h2.float()
            h2 = (hf - ((hf @ ly.overrefusal_dir) * ly.overrefusal_strength).unsqueeze(-1) * ly.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
        return h2, k, v

    def forward_hard_sparse(
        self,
        input_ids: torch.Tensor,
        top_k_blocks: int = 256,
        num_loops: int = 3,
        bptt_depth: int = 1,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        """Full Hard-Sparse GQA+QSA forward (native 4-head GQA + QSA top-K mask, shared across core loops!)."""
        L = input_ids.shape[0]
        dev = input_ids.device
        ones = torch.ones(L, 1, dtype=torch.bfloat16, device=dev)
        doc_ids = torch.zeros(L, dtype=torch.long, device=dev)
        freqs = torch.outer(torch.arange(L, dtype=torch.float32, device=dev), self.base.inv_freq)
        cos_r = freqs.cos().to(torch.bfloat16).unsqueeze(1)
        sin_r = freqs.sin().to(torch.bfloat16).unsqueeze(1)
        kv_gates = torch.sigmoid(self.base.shared_kv_gates_raw)
        zero_g = kv_gates[0] * 0.0
        do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())
        detach_before = max(0, num_loops - bptt_depth) if torch.is_grad_enabled() else num_loops
        use_sparse = L > (self.sink_tokens + self.local_tokens + top_k_blocks * self.block_size)
        shared_masks: Dict[int, torch.Tensor] = {}

        def run_ly(idx: int, x: torch.Tensor, ks: Optional[torch.Tensor], vs: Optional[torch.Tensor], mg: torch.Tensor, lp_i: int):
            ly = self.base.layers[idx]
            if ly.layer_type == "linear_attention":
                if do_ckpt and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(lambda z, _ly=ly: _ly.forward_linear(z, ones, ones, ones, doc_ids), x, use_reentrant=False), None, None
                return ly.forward_linear(x, ones, ones, ones, doc_ids), None, None
            tm = None
            if use_sparse:
                if idx in shared_masks and lp_i > 0:
                    tm = shared_masks[idx]
                else:
                    nh_m = _rmsnorm_zero(x.detach(), ly.in_norm, ly.eps)
                    tm = self._build_sparse_mask(idx, nh_m, cos_r, sin_r, top_k_blocks)
                    if lp_i == 0:
                        shared_masks[idx] = tm
            if do_ckpt and torch.is_grad_enabled():
                if ks is None:
                    return torch.utils.checkpoint.checkpoint(lambda z, _i=idx, _m=tm: self._run_sparse_full(_i, z, cos_r, sin_r, None, None, mg, _m), x, use_reentrant=False)
                return torch.utils.checkpoint.checkpoint(lambda z, a, b, _i=idx, _m=tm: self._run_sparse_full(_i, z, cos_r, sin_r, a, b, mg, _m), x, ks, vs, use_reentrant=False)
            return self._run_sparse_full(idx, x, cos_r, sin_r, ks, vs, mg, tm)

        # Prelude
        if detach_before > 0:
            with torch.no_grad():
                h = F.embedding(input_ids, self.base.embed_weight)
                for i in range(self.base.core_start):
                    h, _, _ = run_ly(i, h, None, None, zero_g, 0)
        else:
            h = F.embedding(input_ids, self.base.embed_weight)
            for i in range(self.base.core_start):
                h, _, _ = run_ly(i, h, None, None, zero_g, 0)

        # Looped Core
        history, shared_kv = [h], {}
        for lp in range(num_loops):
            mg = kv_gates[min(lp, kv_gates.numel() - 1)]
            if lp < detach_before:
                with torch.no_grad():
                    if lp > 0:
                        h = self.base._loop_attn_res_mix(history, lp)
                    h = h + self.base.loop_step_embed[lp].unsqueeze(0)
                    for i in range(self.base.core_start, self.base.core_end):
                        ks, vs = shared_kv.get(i, (None, None))
                        h, kn, vn = run_ly(i, h, ks, vs, mg, lp)
                        if lp == 0 and kn is not None:
                            shared_kv[i] = (kn, vn)
                    history.append(h)
            else:
                if lp > 0:
                    h = self.base._loop_attn_res_mix(history, lp)
                h = h + self.base.loop_step_embed[lp].unsqueeze(0)
                for i in range(self.base.core_start, self.base.core_end):
                    ks, vs = shared_kv.get(i, (None, None))
                    h, kn, vn = run_ly(i, h, ks, vs, mg, lp)
                    if lp == 0 and kn is not None:
                        shared_kv[i] = (kn, vn)
                history.append(h)

        # Coda
        for i in range(self.base.core_end, len(self.base.layers)):
            h, _, _ = run_ly(i, h, None, None, zero_g, 0)
        return _rmsnorm_zero(h, self.base.final_norm_w, self.base.eps)

    def save_qsa_bundle(self, out_dir: Path, report: Dict[str, Any]) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.adapters.state_dict().items()}
        save_file(
            sd,
            str(out_dir / "warp_qsa.safetensors"),
            metadata={
                "architecture": "Hua-GQA-QSA-v13",
                "block_size": str(self.block_size),
                "sink_tokens": str(self.sink_tokens),
                "local_tokens": str(self.local_tokens),
                "full_layers": json.dumps(self.full_layers),
                "base_bundle": str(self.bundle_dir.name),
            },
        )
        (out_dir / "v13_qsa_report.json").write_text(json.dumps(report, indent=2))
        print(f"[Hua-v13] Saved warp_qsa.safetensors ({(out_dir / 'warp_qsa.safetensors').stat().st_size/1e6:.1f} MB) -> {out_dir}", flush=True)


@torch.no_grad()
def evaluate_qsa(
    model: HuaV13QSAModel,
    tok: AutoTokenizer,
    val_recs: List[Dict[str, Any]],
    tag: str,
    max_len: int = 6144,
    top_k_blocks: int = 256,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model.eval()
    t_nlls, s_nlls, kls, top1s, r128s, rks = [], [], [], [], [], []
    for rec in val_recs:
        ids_f, labs_f = encode_omp_trajectory(rec, tok, max_len=16000)
        ids, labs = slice_sink_and_tail(ids_f, labs_f, max_len=max_len)
        if not any(x != -100 for x in labs) or len(ids) < 512:
            continue
        ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
        labs_t = torch.tensor(labs, dtype=torch.long, device="cuda")
        L = ids_t.shape[0]
        q_pos = torch.linspace(L // 2, L - 1, steps=min(128, L // 2), dtype=torch.long, device="cuda")

        h_t, nh_lp0, blk_p, cos_r, sin_r = model.extract_teacher_targets(ids_t, q_pos, num_loops=3)
        _, r128, rk = model.indexer_kl_loss(nh_lp0, blk_p, cos_r, sin_r, q_pos, top_k_blocks=top_k_blocks)
        r128s.append(r128); rks.append(rk)

        nll_t, _ = chunked_lm_head_ce_and_logp(h_t, model.base.embed_weight, labs_t, chunk_size=256, use_checkpoint=False, z_loss_weight=0.0)
        t_nlls.append(float(nll_t.item()))

        h_s = model.forward_hard_sparse(ids_t, top_k_blocks=top_k_blocks, num_loops=3, use_checkpoint=False)
        nll_s, _ = chunked_lm_head_ce_and_logp(h_s, model.base.embed_weight, labs_t, chunk_size=256, use_checkpoint=False, z_loss_weight=0.0)
        s_nlls.append(float(nll_s.item()))

        mask = labs_t != -100
        if mask.sum().item() < 16:
            mask = torch.zeros_like(ids_t, dtype=torch.bool); mask[-256:] = True
        kls.append(float(chunked_forward_kl(h_s, h_t, model.base.embed_weight, mask).item()))
        v_idx = torch.nonzero(mask[1:], as_tuple=False).squeeze(-1)[-256:]
        if v_idx.numel() > 0:
            lt = F.linear(h_t[:-1][v_idx], model.base.embed_weight).argmax(-1)
            ls = F.linear(h_s[:-1][v_idx], model.base.embed_weight).argmax(-1)
            top1s.append(float((lt == ls).float().mean().item()) * 100.0)

    avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4)
    res = {
        "n_eval": len(t_nlls),
        "teacher_dense_nll": avg(t_nlls),
        "qsa_sparse_nll": avg(s_nlls),
        "sparse_kl_vs_v12": avg(kls),
        "sparse_top1_pct": round(avg(top1s), 2),
        "idx_recall_at_128_pct": round(avg(r128s) * 100.0, 2),
        "idx_recall_at_topk_pct": round(avg(rks) * 100.0, 2),
        "top_k_blocks": top_k_blocks,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"=== EVAL GQA+QSA [{tag}] ({res['elapsed_s']}s) === {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=Path, default=ROOT / "warp_bundle_run12_omp_lora_bf16")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "omp_harness_lora")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "warp_bundle_run13_qsa_bf16")
    ap.add_argument("--block-size", type=int, default=4)
    ap.add_argument("--train-max-len", type=int, default=6144)
    ap.add_argument("--top-k-blocks", type=int, default=256)
    ap.add_argument("--s1-steps", type=int, default=200)
    ap.add_argument("--s2-steps", type=int, default=160)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--s1-lr", type=float, default=1.5e-3)
    ap.add_argument("--s2-lr", type=float, default=1.5e-4)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.bundle_dir / "tokenizer"))
    train_recs = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text().splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (args.data_dir / "val.jsonl").read_text().splitlines() if l.strip()]
    kl_anchors = [json.loads(l) for l in (args.data_dir / "anchors_kl.jsonl").read_text().splitlines() if l.strip()]

    if args.smoke_test:
        args.s1_steps = 4; args.s2_steps = 4; val_recs = val_recs[:2]; args.train_max_len = 4096

    model = HuaV13QSAModel(args.bundle_dir, block_size=args.block_size, device="cuda")
    eval_recs = val_recs[: (2 if args.smoke_test else 12)]
    report: Dict[str, Any] = {
        "architecture": "Hua-GQA-QSA-v13 (Native 4-Head GQA + Qwen4 Micro-Block QSA + MFlashKV 4x Softmax Pool)",
        "block_size": args.block_size,
        "top_k_blocks_eval": args.top_k_blocks,
        "train_max_len": args.train_max_len,
    }
    report["before_untrained_qsa"] = evaluate_qsa(model, tok, eval_recs, "BEFORE_UNTRAINED_QSA", max_len=args.train_max_len, top_k_blocks=args.top_k_blocks)

    rng = random.Random(2026)
    def sample_seq(i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if i % 5 == 0 and kl_anchors:
            anc = kl_anchors[rng.randrange(len(kl_anchors))]
            ids = tok.apply_chat_template(anc["messages"], tokenize=True, add_generation_prompt=False)
            if not isinstance(ids, list): ids = list(ids["input_ids"])
            t = torch.tensor(ids[:2048], dtype=torch.long, device="cuda")
            return t, t.clone()
        rec = train_recs[rng.randrange(len(train_recs))]
        ids_f, labs_f = encode_omp_trajectory(rec, tok, max_len=16000)
        ids, labs = slice_sink_and_tail(ids_f, labs_f, max_len=args.train_max_len)
        return torch.tensor(ids, dtype=torch.long, device="cuda"), torch.tensor(labs, dtype=torch.long, device="cuda")

    idx_params = [p for ad in model.adapters.values() for n, p in ad.named_parameters() if "lora" not in n]
    qo_params = [p for ad in model.adapters.values() for n, p in ad.named_parameters() if "lora" in n]

    # -----------------------------------------------------------------------
    # STAGE 1: Lightning-Fast DeepSeek-V3.2 Indexer Warm-Up (Detached Hidden States, < 10 GiB VRAM!)
    # -----------------------------------------------------------------------
    opt1 = torch.optim.AdamW(idx_params, lr=args.s1_lr, weight_decay=0.01)
    t_s1 = time.perf_counter()
    print(f"\n=== STAGE 1: QSA MICRO-BLOCK INDEXER WARM-UP ({args.s1_steps} opt steps x ga={args.grad_accum}, L<={args.train_max_len}, lr={args.s1_lr}) ===", flush=True)
    model.train()
    opt1.zero_grad(set_to_none=True)
    acc_kl, acc_r128, acc_rk, acc_n = 0.0, 0.0, 0.0, 0

    for st in range(1, args.s1_steps + 1):
        prog = st / float(max(1, args.s1_steps))
        mult = (st / max(1, int(0.08 * args.s1_steps))) if st <= int(0.08 * args.s1_steps) else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt1.param_groups[0]["lr"] = args.s1_lr * mult
        for ga in range(args.grad_accum):
            ids_t, _ = sample_seq(st * args.grad_accum + ga)
            L = ids_t.shape[0]
            q_pos = torch.linspace(L // 4, L - 1, steps=min(256, max(16, L // 2)), dtype=torch.long, device="cuda")
            _, nh_lp0, blk_p, cos_r, sin_r = model.extract_teacher_targets(ids_t, q_pos, num_loops=1)
            idx_kl, r128, rk = model.indexer_kl_loss(nh_lp0, blk_p, cos_r, sin_r, q_pos, top_k_blocks=args.top_k_blocks)
            (idx_kl / float(args.grad_accum)).backward()
            acc_kl += float(idx_kl.item()); acc_r128 += r128; acc_rk += rk; acc_n += 1
        torch.nn.utils.clip_grad_norm_(idx_params, 1.0)
        opt1.step(); opt1.zero_grad(set_to_none=True)
        if st == 1 or st % 20 == 0 or st == args.s1_steps:
            pk = torch.cuda.max_memory_allocated() / 1e9
            print(f"[S1 step={st}/{args.s1_steps}] idx_kl={acc_kl/acc_n:.4f} R@128={acc_r128/acc_n*100:.1f}% R@{args.top_k_blocks}={acc_rk/acc_n*100:.1f}% lr={opt1.param_groups[0]['lr']:.2e} peak={pk:.1f}GB dt={time.perf_counter()-t_s1:.1f}s", flush=True)
            acc_kl, acc_r128, acc_rk, acc_n = 0.0, 0.0, 0.0, 0

    report["after_stage1_indexer_warmup"] = evaluate_qsa(model, tok, eval_recs, "AFTER_STAGE1_INDEXER", max_len=args.train_max_len, top_k_blocks=args.top_k_blocks)

    # -----------------------------------------------------------------------
    # STAGE 2: Hard Top-K Sparse Adaptation (QO-LoRA + QSA Indexers, Gradient-Checkpointed < 13 GiB VRAM!)
    # -----------------------------------------------------------------------
    opt2 = torch.optim.AdamW([{"params": idx_params, "lr": args.s2_lr * 2.0}, {"params": qo_params, "lr": args.s2_lr}], weight_decay=0.01)
    t_s2 = time.perf_counter()
    print(f"\n=== STAGE 2: HARD-SPARSE QSA ADAPTATION ({args.s2_steps} opt steps x ga={args.grad_accum}, top_k in [128,{args.top_k_blocks}], lr={args.s2_lr}) ===", flush=True)
    model.train()
    opt2.zero_grad(set_to_none=True)
    acc_skl, acc_ikl, acc_ce, acc_n = 0.0, 0.0, 0.0, 0

    for st in range(1, args.s2_steps + 1):
        prog = st / float(max(1, args.s2_steps))
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt2.param_groups[0]["lr"] = args.s2_lr * 2.0 * mult
        opt2.param_groups[1]["lr"] = args.s2_lr * mult

        for ga in range(args.grad_accum):
            ids_t, labs_t = sample_seq(10000 + st * args.grad_accum + ga)
            L = ids_t.shape[0]
            q_pos = torch.linspace(L // 4, L - 1, steps=min(192, max(16, L // 2)), dtype=torch.long, device="cuda")
            use_loops = 1 if ((st + ga) % 3 == 0) else 3
            h_t, nh_lp0, blk_p, cos_r, sin_r = model.extract_teacher_targets(ids_t, q_pos, num_loops=use_loops)
            idx_kl, _, _ = model.indexer_kl_loss(nh_lp0, blk_p, cos_r, sin_r, q_pos, top_k_blocks=args.top_k_blocks)

            train_k = rng.choice([128, args.top_k_blocks])
            h_s = model.forward_hard_sparse(ids_t, top_k_blocks=train_k, num_loops=use_loops, bptt_depth=1, use_checkpoint=True)
            out_kl = chunked_forward_kl(h_s, h_t, model.base.embed_weight, torch.ones_like(ids_t, dtype=torch.bool))
            ce = out_kl * 0.0
            if (labs_t != -100).sum().item() >= 8:
                ce, _ = chunked_lm_head_ce_and_logp(h_s, model.base.embed_weight, labs_t, chunk_size=256, use_checkpoint=True, z_loss_weight=1e-4)
            loss = out_kl + 0.3 * idx_kl + 0.1 * ce
            (loss / float(args.grad_accum)).backward()
            acc_skl += float(out_kl.item()); acc_ikl += float(idx_kl.item()); acc_ce += float(ce.item()); acc_n += 1

        torch.nn.utils.clip_grad_norm_(model.adapters.parameters(), 1.0)
        opt2.step(); opt2.zero_grad(set_to_none=True)

        if st == 1 or st % 20 == 0 or st == args.s2_steps:
            pk = torch.cuda.max_memory_allocated() / 1e9
            print(f"[S2 step={st}/{args.s2_steps}] sparse_kl={acc_skl/acc_n:.4f} idx_kl={acc_ikl/acc_n:.4f} ce={acc_ce/acc_n:.4f} lr={opt2.param_groups[1]['lr']:.2e} peak={pk:.1f}GB dt={time.perf_counter()-t_s2:.1f}s", flush=True)
            acc_skl, acc_ikl, acc_ce, acc_n = 0.0, 0.0, 0.0, 0

    report["after_stage2_hard_sparse"] = evaluate_qsa(model, tok, eval_recs, "AFTER_STAGE2_HARD_SPARSE", max_len=args.train_max_len, top_k_blocks=args.top_k_blocks)
    report["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    if not args.smoke_test:
        model.save_qsa_bundle(args.out_dir, report)
        for fn in ("warp_bf16.safetensors", "warp_w4a16.safetensors", "warp_vision.safetensors", "warp_audio_omni.safetensors", "warp_meta.json", "warp_ncm_pyramid.safetensors", "warp_mmflash_ncm.safetensors", "t2l_hypernet.safetensors", "tokenizer"):
            src = args.bundle_dir / fn
            dst = args.out_dir / fn
            if src.exists() and not dst.exists():
                os.symlink(src.resolve(), dst)
    print(f"\n=== HUA-4B-v13 GQA+QSA COMPLETE in {report['elapsed_min']} min ===\n", flush=True)


if __name__ == "__main__":
    main()
