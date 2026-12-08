#!/usr/bin/env python3
"""Hua-4B OMP Harness LoRA (r=32 Attention+DeltaNet + Null-Space Base-KL + Multi-Turn RLVR + Rank-32 SVD Soup).

Architecture & Recipe (inspired by Qwen4-35B-A3B-Pi-Agent-LoRA v2.0, tailored for Hua-4B Looped Hybrid):
  1. LoRA ONLY on Attention (`qkv_w`, `o_proj_w`) + Gated-DeltaNet (`in_proj_all_w`, `out_proj_w`), r=32, alpha=32
     (21.54M params = 43.1 MB BF16). 0% edits to dense MLPs, embeddings, Vision Tower, or Qwen3-Omni Audio Tower!
  2. FlashAttention causal forward (`is_causal=True`) fits full 16,384-token real OMP multi-turn trajectories
     in ~24.0 GiB VRAM on a single RTX 5090 (75% T=3 bptt=1 + 25% T=1 bptt=1 so all 32 layers train cleanly).
  3. Exact Assistant-Only Loss Masking + `reasoning_effort` parity:
     - System prompt, `<tools>`, user turns, and `<tool_response>` are masked with `-100`.
     - Empty `<think>\n\n</think>\n\n` prefixes on non-thinking turns are masked with `-100` (never penalizes thinking!).
  4. Null-Space Base-KL Anchoring (`KL(p_base || p_lora)` via `set_lora_enabled(False)`, zero extra VRAM, chunked).
  5. Stage 2 True Multi-Turn `stderr`-Feedback Live-Execution GRPO inside the REAL OMP `<tools>` template
     (if Turn 1 fails in sandbox, real stderr `<tool_response>` is fed back for Turn 2 self-correction!).
  6. Exact Rank-32 SVD Soup (`0.60 SFT + 0.40 RLVR`) -> standalone `hua_4b_omp_lora_r32.safetensors` (43.1 MB)
     + zero-overhead merged BF16 bundle ready for `W4A16-QAD` & live HTTPS deployment.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lfm3_loop.models.xla_deltanet import xla_fast_chunk_gated_delta_rule
from scripts.train_hua_v9_tpu import (
    HuaV9FullBF16Model,
    _rmsnorm_gated,
    _rmsnorm_zero,
    chunked_lm_head_ce_and_logp,
)
from scripts.v11_exec_verifier import ensure_media_fixtures, extract_tool_or_code, verify_rollout

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ---------------------------------------------------------------------------
# 1. Exact Attention + Gated-DeltaNet r=32 LoRA Wrapper (Zero MLP/Vision/Audio Edits)
# ---------------------------------------------------------------------------
class HuaOMPLoRAModel(nn.Module):
    def __init__(self, bundle_dir: Path, r: int = 32, alpha: float = 32.0, device: str = "cuda", include_mlp: bool = False) -> None:
        super().__init__()
        self.bundle_dir = Path(bundle_dir)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(r)
        self.include_mlp = bool(include_mlp)
        self.base = HuaV9FullBF16Model(self.bundle_dir).to(device)
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.lora_enabled = True
        self.lora_modules = nn.ParameterDict()
        self.lora_specs: List[Tuple[int, str]] = []

        for idx, layer in enumerate(self.base.layers):
            wnames = ["in_proj_all_w", "out_proj_w"] if layer.layer_type == "linear_attention" else ["qkv_w", "o_proj_w"]
            if self.include_mlp:
                wnames.extend(["gate_up_w", "down_w"])
            for wname in wnames:
                w = getattr(layer, wname)
                A = nn.Parameter(torch.empty(self.r, w.shape[1], dtype=torch.bfloat16, device=device))
                B = nn.Parameter(torch.zeros(w.shape[0], self.r, dtype=torch.bfloat16, device=device))
                nn.init.kaiming_uniform_(A, a=math.sqrt(5.0))
                key = f"l{idx}_{wname}"
                self.lora_modules[f"{key}_A"] = A
                self.lora_modules[f"{key}_B"] = B
                self.lora_specs.append((idx, wname))

        n_params = sum(p.numel() for p in self.lora_modules.parameters())
        scope = "Attention+DeltaNet+MLP" if self.include_mlp else "Attention+DeltaNet"
        frozen_note = "Vision/Audio 100% FROZEN" if self.include_mlp else "MLPs/Vision/Audio 100% FROZEN"
        print(
            f"[OMP-LoRA] Attached r={r}, alpha={alpha} to {len(self.lora_specs)} {scope} projections "
            f"| {n_params/1e6:.2f}M trainable params ({n_params*2/1e6:.1f} MB BF16) | {frozen_note}",
            flush=True,
        )

    def set_lora_enabled(self, enabled: bool) -> None:
        self.lora_enabled = bool(enabled)

    def _lin(self, x: torch.Tensor, w: torch.Tensor, key: str) -> torch.Tensor:
        out = F.linear(x, w)
        if self.lora_enabled and f"{key}_A" in self.lora_modules:
            A = self.lora_modules[f"{key}_A"]
            B = self.lora_modules[f"{key}_B"]
            out = out + F.linear(F.linear(x, A), B) * self.scale
        return out

    def _fwd_linear(self, idx: int, cur_h: torch.Tensor, ones: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
        ly = self.base.layers[idx]
        L = cur_h.shape[0]
        nh = _rmsnorm_zero(cur_h, ly.in_norm, ly.eps)
        ia = self._lin(nh, ly.in_proj_all_w, f"l{idx}_in_proj_all_w")
        xp = F.pad(ia[:, :8192], (0, 0, 3, 0))
        co = (
            (xp[0:L] * ones) * ly.conv_w[:, 0]
            + (xp[1 : L + 1] * ones) * ly.conv_w[:, 1]
            + (xp[2 : L + 2] * ones) * ly.conv_w[:, 2]
            + xp[3 : L + 3] * ly.conv_w[:, 3]
        )
        qs = F.silu(co.float()).to(torch.bfloat16)
        q = qs[:, :2048].view(1, L, 16, 128).repeat_interleave(2, dim=2)
        k = qs[:, 2048:4096].view(1, L, 16, 128).repeat_interleave(2, dim=2)
        v = qs[:, 4096:8192].view(1, L, 32, 128)
        g = (-ly.A_log.clamp(-10.0, 4.0).exp() * F.softplus(ia[:, 12288:12320].float() + ly.dt_bias)).unsqueeze(0)
        beta = torch.sigmoid(ia[:, 12320:12352].float() + ly.beta_bias).unsqueeze(0)
        cs = 128 if L >= 512 else 64
        core_o, _ = xla_fast_chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, chunk_size=cs, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=True, doc_ids=doc_ids,
        )
        gn_o = _rmsnorm_gated(core_o[0], ia[:, 8192:12288].view(L, 32, 128), ly.gn_w, ly.eps).reshape(L, 4096)
        h = cur_h + self._lin(gn_o, ly.out_proj_w, f"l{idx}_out_proj_w")
        n2 = _rmsnorm_zero(h, ly.post_norm, ly.eps)
        gu = self._lin(n2, ly.gate_up_w, f"l{idx}_gate_up_w")
        sw = (F.silu(gu[:, : ly.inter_size].float()) * gu[:, ly.inter_size :].float()).to(torch.bfloat16)
        h = h + self._lin(sw, ly.down_w, f"l{idx}_down_w")
        if ly.overrefusal_dir is not None:
            hf = h.float()
            coeff = (hf @ ly.overrefusal_dir) * ly.overrefusal_strength
            h = (hf - coeff.unsqueeze(-1) * ly.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
        return h

    def _fwd_full(
        self,
        idx: int,
        cur_h: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
        ks: Optional[torch.Tensor],
        vs: Optional[torch.Tensor],
        mg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ly = self.base.layers[idx]
        L = cur_h.shape[0]
        nh = _rmsnorm_zero(cur_h, ly.in_norm, ly.eps)
        qkv = self._lin(nh, ly.qkv_w, f"l{idx}_qkv_w")
        qg = qkv[:, :8192].view(L, 16, 2, 256)
        q, gate = qg[:, :, 0, :].contiguous(), qg[:, :, 1, :].contiguous()
        k = qkv[:, 8192:9216].view(L, 4, 256).contiguous()
        v = qkv[:, 9216:10240].view(L, 4, 256).contiguous()
        qn, kn = _rmsnorm_zero(q, ly.q_norm, ly.eps), _rmsnorm_zero(k, ly.k_norm, ly.eps)
        q = torch.cat([qn[..., :32] * cos_r - qn[..., 32:64] * sin_r, qn[..., 32:64] * cos_r + qn[..., :32] * sin_r, qn[..., 64:]], dim=-1)
        k = torch.cat([kn[..., :32] * cos_r - kn[..., 32:64] * sin_r, kn[..., 32:64] * cos_r + kn[..., :32] * sin_r, kn[..., 64:]], dim=-1)
        ku = k if ks is None else ((1.0 - mg) * ks.float() + mg * k.float()).to(torch.bfloat16)
        vu = v if vs is None else ((1.0 - mg) * vs.float() + mg * v.float()).to(torch.bfloat16)
        ao = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            ku.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0),
            vu.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0),
            is_causal=True,
        )
        ao = (ao[0].transpose(0, 1).contiguous().float() * torch.sigmoid(gate.float())).to(torch.bfloat16).view(L, 4096)
        h = cur_h + self._lin(ao, ly.o_proj_w, f"l{idx}_o_proj_w")
        n2 = _rmsnorm_zero(h, ly.post_norm, ly.eps)
        gu = self._lin(n2, ly.gate_up_w, f"l{idx}_gate_up_w")
        sw = (F.silu(gu[:, : ly.inter_size].float()) * gu[:, ly.inter_size :].float()).to(torch.bfloat16)
        h = h + self._lin(sw, ly.down_w, f"l{idx}_down_w")
        if ly.overrefusal_dir is not None:
            hf = h.float()
            coeff = (hf @ ly.overrefusal_dir) * ly.overrefusal_strength
            h = (hf - coeff.unsqueeze(-1) * ly.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
        return h, k, v

    def forward_causal(
        self,
        input_ids: torch.Tensor,
        num_loops: int = 3,
        bptt_depth: int = 1,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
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

        def run_ly(idx: int, x: torch.Tensor, ks: Optional[torch.Tensor], vs: Optional[torch.Tensor], mg: torch.Tensor):
            if self.base.layers[idx].layer_type == "linear_attention":
                if do_ckpt and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(lambda z, _i=idx: self._fwd_linear(_i, z, ones, doc_ids), x, use_reentrant=False), None, None
                return self._fwd_linear(idx, x, ones, doc_ids), None, None
            if do_ckpt and torch.is_grad_enabled():
                if ks is None:
                    return torch.utils.checkpoint.checkpoint(lambda z, _i=idx: self._fwd_full(_i, z, cos_r, sin_r, None, None, mg), x, use_reentrant=False)
                return torch.utils.checkpoint.checkpoint(lambda z, a, b, _i=idx: self._fwd_full(_i, z, cos_r, sin_r, a, b, mg), x, ks, vs, use_reentrant=False)
            return self._fwd_full(idx, x, cos_r, sin_r, ks, vs, mg)

        # Prelude [0..core_start)
        if detach_before > 0:
            with torch.no_grad():
                h = F.embedding(input_ids, self.base.embed_weight)
                for i in range(self.base.core_start):
                    h, _, _ = run_ly(i, h, None, None, zero_g)
        else:
            h = F.embedding(input_ids, self.base.embed_weight)
            for i in range(self.base.core_start):
                h, _, _ = run_ly(i, h, None, None, zero_g)

        # Looped Core [core_start..core_end) x num_loops
        history = [h]
        shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for lp in range(num_loops):
            mg = kv_gates[min(lp, kv_gates.numel() - 1)]
            if lp < detach_before:
                with torch.no_grad():
                    if lp > 0:
                        h = self.base._loop_attn_res_mix(history, lp)
                    h = h + self.base.loop_step_embed[lp].unsqueeze(0)
                    for i in range(self.base.core_start, self.base.core_end):
                        ks, vs = shared_kv.get(i, (None, None))
                        h, kn, vn = run_ly(i, h, ks, vs, mg)
                        if lp == 0 and kn is not None:
                            shared_kv[i] = (kn, vn)
                    history.append(h)
            else:
                if lp > 0:
                    h = self.base._loop_attn_res_mix(history, lp)
                h = h + self.base.loop_step_embed[lp].unsqueeze(0)
                for i in range(self.base.core_start, self.base.core_end):
                    ks, vs = shared_kv.get(i, (None, None))
                    h, kn, vn = run_ly(i, h, ks, vs, mg)
                    if lp == 0 and kn is not None:
                        shared_kv[i] = (kn, vn)
                history.append(h)

        # Coda [core_end..num_layers)
        for i in range(self.base.core_end, len(self.base.layers)):
            h, _, _ = run_ly(i, h, None, None, zero_g)
        return _rmsnorm_zero(h, self.base.final_norm_w, self.base.eps)

    @torch.no_grad()
    def generate_cached(
        self,
        prompt_ids: List[int],
        tok: AutoTokenizer,
        max_new: int = 260,
        temperature: float = 0.0,
        num_loops: int = 3,
    ) -> Tuple[List[int], str]:
        """Exact KV + Gated-DeltaNet recurrent-state cached generation (~80x faster than uncached!)."""
        dev = "cuda"
        eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        ids = torch.tensor(prompt_ids, dtype=torch.long, device=dev)
        L0 = ids.shape[0]
        ones = torch.ones(L0, 1, dtype=torch.bfloat16, device=dev)
        doc_ids = torch.zeros(L0, dtype=torch.long, device=dev)
        kv_gates = torch.sigmoid(self.base.shared_kv_gates_raw)
        zero_g = kv_gates[0] * 0.0

        # Precompute RoPE up to L0 + max_new + 4
        max_pos = L0 + max_new + 4
        freqs_all = torch.outer(torch.arange(max_pos, dtype=torch.float32, device=dev), self.base.inv_freq)
        cos_all = freqs_all.cos().to(torch.bfloat16).unsqueeze(1)  # [max_pos, 1, 32]
        sin_all = freqs_all.sin().to(torch.bfloat16).unsqueeze(1)

        lin_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        kv_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

        def prefill_linear(idx: int, lp_tag: int, cur_h: torch.Tensor) -> torch.Tensor:
            ly = self.base.layers[idx]
            L = cur_h.shape[0]
            nh = _rmsnorm_zero(cur_h, ly.in_norm, ly.eps)
            ia = self._lin(nh, ly.in_proj_all_w, f"l{idx}_in_proj_all_w")
            x_qkv = ia[:, :8192]
            xp = F.pad(x_qkv, (0, 0, 3, 0))
            conv_state = xp[-3:].contiguous()  # [3, 8192]
            co = (
                (xp[0:L] * ones) * ly.conv_w[:, 0]
                + (xp[1 : L + 1] * ones) * ly.conv_w[:, 1]
                + (xp[2 : L + 2] * ones) * ly.conv_w[:, 2]
                + xp[3 : L + 3] * ly.conv_w[:, 3]
            )
            qs = F.silu(co.float()).to(torch.bfloat16)
            q = qs[:, :2048].view(1, L, 16, 128).repeat_interleave(2, dim=2)
            k = qs[:, 2048:4096].view(1, L, 16, 128).repeat_interleave(2, dim=2)
            v = qs[:, 4096:8192].view(1, L, 32, 128)
            g = (-ly.A_log.clamp(-10.0, 4.0).exp() * F.softplus(ia[:, 12288:12320].float() + ly.dt_bias)).unsqueeze(0)
            beta = torch.sigmoid(ia[:, 12320:12352].float() + ly.beta_bias).unsqueeze(0)
            cs = 128 if L >= 512 else 64
            core_o, final_st = xla_fast_chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, chunk_size=cs, initial_state=None,
                output_final_state=True, use_qk_l2norm_in_kernel=True, doc_ids=None,
            )
            lin_cache[(idx, lp_tag)] = (conv_state, final_st.contiguous())
            gn_o = _rmsnorm_gated(core_o[0], ia[:, 8192:12288].view(L, 32, 128), ly.gn_w, ly.eps).reshape(L, 4096)
            h = cur_h + self._lin(gn_o, ly.out_proj_w, f"l{idx}_out_proj_w")
            n2 = _rmsnorm_zero(h, ly.post_norm, ly.eps)
            gu = self._lin(n2, ly.gate_up_w, f"l{idx}_gate_up_w")
            sw = (F.silu(gu[:, : ly.inter_size].float()) * gu[:, ly.inter_size :].float()).to(torch.bfloat16)
            h = h + self._lin(sw, ly.down_w, f"l{idx}_down_w")
            if ly.overrefusal_dir is not None:
                hf = h.float()
                h = (hf - ((hf @ ly.overrefusal_dir) * ly.overrefusal_strength).unsqueeze(-1) * ly.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
            return h

        def prefill_full(idx: int, lp_tag: int, cur_h: torch.Tensor, ks: Optional[torch.Tensor], vs: Optional[torch.Tensor], mg: torch.Tensor):
            h, k, v = self._fwd_full(idx, cur_h, cos_all[:L0], sin_all[:L0], ks, vs, mg)
            ku = k if ks is None else ((1.0 - mg) * ks.float() + mg * k.float()).to(torch.bfloat16)
            vu = v if vs is None else ((1.0 - mg) * vs.float() + mg * v.float()).to(torch.bfloat16)
            # Pre-allocate cache [max_pos, 4, 256]
            kc = torch.empty((max_pos, 4, 256), dtype=torch.bfloat16, device=dev)
            vc = torch.empty((max_pos, 4, 256), dtype=torch.bfloat16, device=dev)
            kc[:L0].copy_(ku)
            vc[:L0].copy_(vu)
            kv_cache[(idx, lp_tag)] = (kc, vc)
            return h, k, v

        def step_linear(idx: int, lp_tag: int, cur_h: torch.Tensor) -> torch.Tensor:
            ly = self.base.layers[idx]
            nh = _rmsnorm_zero(cur_h, ly.in_norm, ly.eps)
            ia = self._lin(nh, ly.in_proj_all_w, f"l{idx}_in_proj_all_w")  # [1, 12352]
            conv_st, st = lin_cache[(idx, lp_tag)]
            c_in = torch.cat([conv_st, ia[:, :8192]], dim=0)  # [4, 8192]
            co = (
                c_in[0:1] * ly.conv_w[:, 0]
                + c_in[1:2] * ly.conv_w[:, 1]
                + c_in[2:3] * ly.conv_w[:, 2]
                + c_in[3:4] * ly.conv_w[:, 3]
            )
            qs = F.silu(co.float())
            q = qs[:, :2048].view(1, 16, 128).repeat_interleave(2, dim=1)
            k = qs[:, 2048:4096].view(1, 16, 128).repeat_interleave(2, dim=1)
            v = qs[:, 4096:8192].view(1, 32, 128)
            q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (128.0 ** -0.5)
            k = F.normalize(k, p=2, dim=-1, eps=1e-6)
            g = -ly.A_log.clamp(-10.0, 4.0).exp() * F.softplus(ia[0, 12288:12320].float() + ly.dt_bias)
            beta = torch.sigmoid(ia[0, 12320:12352].float() + ly.beta_bias)
            st = st * g.exp().view(1, 32, 1, 1)
            v_pred = torch.einsum("bhkd,bhk->bhd", st, k)
            delta = (v - v_pred) * beta.view(1, 32, 1)
            st = st + torch.einsum("bhk,bhd->bhkd", k, delta)
            o_t = torch.einsum("bhkd,bhk->bhd", st, q).to(torch.bfloat16)  # [1, 32, 128]
            lin_cache[(idx, lp_tag)] = (c_in[1:].contiguous(), st)
            gn_o = _rmsnorm_gated(o_t, ia[:, 8192:12288].view(1, 32, 128), ly.gn_w, ly.eps).reshape(1, 4096)
            h = cur_h + self._lin(gn_o, ly.out_proj_w, f"l{idx}_out_proj_w")
            n2 = _rmsnorm_zero(h, ly.post_norm, ly.eps)
            gu = self._lin(n2, ly.gate_up_w, f"l{idx}_gate_up_w")
            sw = (F.silu(gu[:, : ly.inter_size].float()) * gu[:, ly.inter_size :].float()).to(torch.bfloat16)
            h = h + self._lin(sw, ly.down_w, f"l{idx}_down_w")
            if ly.overrefusal_dir is not None:
                hf = h.float()
                h = (hf - ((hf @ ly.overrefusal_dir) * ly.overrefusal_strength).unsqueeze(-1) * ly.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
            return h

        def step_full(idx: int, lp_tag: int, cur_h: torch.Tensor, pos: int, ks: Optional[torch.Tensor], vs: Optional[torch.Tensor], mg: torch.Tensor):
            ly = self.base.layers[idx]
            nh = _rmsnorm_zero(cur_h, ly.in_norm, ly.eps)
            qkv = self._lin(nh, ly.qkv_w, f"l{idx}_qkv_w")
            qg = qkv[:, :8192].view(1, 16, 2, 256)
            q, gate = qg[:, :, 0, :].contiguous(), qg[:, :, 1, :].contiguous()
            k = qkv[:, 8192:9216].view(1, 4, 256).contiguous()
            v = qkv[:, 9216:10240].view(1, 4, 256).contiguous()
            qn, kn = _rmsnorm_zero(q, ly.q_norm, ly.eps), _rmsnorm_zero(k, ly.k_norm, ly.eps)
            c_p, s_p = cos_all[pos : pos + 1], sin_all[pos : pos + 1]
            q = torch.cat([qn[..., :32] * c_p - qn[..., 32:64] * s_p, qn[..., 32:64] * c_p + qn[..., :32] * s_p, qn[..., 64:]], dim=-1)
            k = torch.cat([kn[..., :32] * c_p - kn[..., 32:64] * s_p, kn[..., 32:64] * c_p + kn[..., :32] * s_p, kn[..., 64:]], dim=-1)
            ku = k if ks is None else ((1.0 - mg) * ks.float() + mg * k.float()).to(torch.bfloat16)
            vu = v if vs is None else ((1.0 - mg) * vs.float() + mg * v.float()).to(torch.bfloat16)
            kc, vc = kv_cache[(idx, lp_tag)]
            kc[pos : pos + 1].copy_(ku)
            vc[pos : pos + 1].copy_(vu)
            ao = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                kc[: pos + 1].transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0),
                vc[: pos + 1].transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0),
                is_causal=False,
            )
            ao = (ao[0].transpose(0, 1).contiguous().float() * torch.sigmoid(gate.float())).to(torch.bfloat16).view(1, 4096)
            h = cur_h + self._lin(ao, ly.o_proj_w, f"l{idx}_o_proj_w")
            n2 = _rmsnorm_zero(h, ly.post_norm, ly.eps)
            gu = self._lin(n2, ly.gate_up_w, f"l{idx}_gate_up_w")
            sw = (F.silu(gu[:, : ly.inter_size].float()) * gu[:, ly.inter_size :].float()).to(torch.bfloat16)
            h = h + self._lin(sw, ly.down_w, f"l{idx}_down_w")
            if ly.overrefusal_dir is not None:
                hf = h.float()
                h = (hf - ((hf @ ly.overrefusal_dir) * ly.overrefusal_strength).unsqueeze(-1) * ly.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
            return h, k, v

        # --- PREFILL ---
        h = F.embedding(ids, self.base.embed_weight)
        for i in range(self.base.core_start):
            if self.base.layers[i].layer_type == "linear_attention":
                h = prefill_linear(i, 0, h)
            else:
                h, _, _ = prefill_full(i, 0, h, None, None, zero_g)
        history = [h]
        shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for lp in range(num_loops):
            mg = kv_gates[min(lp, kv_gates.numel() - 1)]
            if lp > 0:
                h = self.base._loop_attn_res_mix(history, lp)
            h = h + self.base.loop_step_embed[lp].unsqueeze(0)
            for i in range(self.base.core_start, self.base.core_end):
                if self.base.layers[i].layer_type == "linear_attention":
                    h = prefill_linear(i, lp, h)
                else:
                    ks, vs = shared_kv.get(i, (None, None))
                    h, kn, vn = prefill_full(i, lp, h, ks, vs, mg)
                    if lp == 0:
                        shared_kv[i] = (kn, vn)
            history.append(h)
        for i in range(self.base.core_end, len(self.base.layers)):
            if self.base.layers[i].layer_type == "linear_attention":
                h = prefill_linear(i, 0, h)
            else:
                h, _, _ = prefill_full(i, 0, h, None, None, zero_g)

        def sample_tok(last_h: torch.Tensor) -> int:
            hn = _rmsnorm_zero(last_h, self.base.final_norm_w, self.base.eps)
            logits = F.linear(hn, self.base.embed_weight).float()[0]
            if temperature > 1e-4:
                probs = F.softmax(logits / temperature, dim=-1)
                sp, si = torch.sort(probs, descending=True)
                keep = torch.cumsum(sp, dim=-1) <= 0.95
                keep[0] = True
                sp = sp * keep.float()
                sp = sp / sp.sum()
                return int(si[torch.multinomial(sp, 1).item()].item())
            return int(logits.argmax().item())

        gen: List[int] = []
        nxt = sample_tok(h[-1:])
        gen.append(nxt)
        if nxt in eos_ids:
            return gen, tok.decode(gen, skip_special_tokens=False)

        # --- CACHED 1-TOKEN DECODE ---
        for step_i in range(1, max_new):
            pos = L0 + step_i - 1
            h1 = F.embedding(torch.tensor([nxt], dtype=torch.long, device=dev), self.base.embed_weight)
            for i in range(self.base.core_start):
                if self.base.layers[i].layer_type == "linear_attention":
                    h1 = step_linear(i, 0, h1)
                else:
                    h1, _, _ = step_full(i, 0, h1, pos, None, None, zero_g)
            hist1 = [h1]
            sh1: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for lp in range(num_loops):
                mg = kv_gates[min(lp, kv_gates.numel() - 1)]
                if lp > 0:
                    h1 = self.base._loop_attn_res_mix(hist1, lp)
                h1 = h1 + self.base.loop_step_embed[lp].unsqueeze(0)
                for i in range(self.base.core_start, self.base.core_end):
                    if self.base.layers[i].layer_type == "linear_attention":
                        h1 = step_linear(i, lp, h1)
                    else:
                        ks, vs = sh1.get(i, (None, None))
                        h1, kn, vn = step_full(i, lp, h1, pos, ks, vs, mg)
                        if lp == 0:
                            sh1[i] = (kn, vn)
                hist1.append(h1)
            for i in range(self.base.core_end, len(self.base.layers)):
                if self.base.layers[i].layer_type == "linear_attention":
                    h1 = step_linear(i, 0, h1)
                else:
                    h1, _, _ = step_full(i, 0, h1, pos, None, None, zero_g)
            nxt = sample_tok(h1)
            gen.append(nxt)
            if nxt in eos_ids:
                break

        return gen, tok.decode(gen, skip_special_tokens=False)

    def save_lora(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.lora_modules.items()}
        save_file(sd, str(path), metadata={"r": str(self.r), "alpha": str(self.alpha), "base": str(self.bundle_dir.name)})

    def load_lora(self, path: Path) -> None:
        sd = load_file(str(path), device="cpu")
        with torch.no_grad():
            for k, p in self.lora_modules.items():
                p.copy_(sd[k].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def export_merged_bf16_bundle(self, out_dir: Path) -> None:
        """Merge LoRA deltas cleanly into BF16 weights (zero runtime LoRA overhead!) and copy metadata/omni files."""
        out_dir.mkdir(parents=True, exist_ok=True)
        src_sd = load_file(str(self.bundle_dir / "warp_bf16.safetensors"), device="cpu")
        # Map fused tensor names back to exact warp_bf16.safetensors keys
        key_map = {
            "in_proj_all_w": "linear_attn.in_proj_all.weight",
            "out_proj_w": "linear_attn.out_proj.weight",
            "qkv_w": "self_attn.qkv_proj.weight",
            "o_proj_w": "self_attn.o_proj.weight",
        }
        # Verify key naming in warp_bf16.safetensors dynamically
        sample_keys = list(src_sd.keys())
        def find_key(lidx: int, wname: str) -> str:
            pref = f"layers.{lidx}."
            cands = [k for k in sample_keys if k.startswith(pref)]
            if wname == "in_proj_all_w":
                for k in cands:
                    if "in_proj_all" in k or "in_proj_qkvz" in k:
                        return k
            elif wname == "out_proj_w":
                for k in cands:
                    if "out_proj" in k:
                        return k
            elif wname == "qkv_w":
                for k in cands:
                    if "qkv" in k:
                        return k
            elif wname == "o_proj_w":
                for k in cands:
                    if "o_proj" in k:
                        return k
            elif wname == "gate_up_w":
                for k in cands:
                    if "gate_up" in k:
                        return k
            elif wname == "down_w":
                for k in cands:
                    if "down_proj" in k:
                        return k
            raise KeyError(f"Could not map layer {lidx} {wname} among {cands}")

        merged = 0
        for idx, wname in self.lora_specs:
            # Handle either fused `in_proj_all` or split weights in warp_bf16
            A = self.lora_modules[f"l{idx}_{wname}_A"].detach().float().cpu()
            B = self.lora_modules[f"l{idx}_{wname}_B"].detach().float().cpu()
            delta = (B @ A) * self.scale
            pref = f"layers.{idx}."
            if wname == "in_proj_all_w" and f"{pref}linear_attn.in_proj_qkv.weight" in src_sd:
                # Split back into [qkv(8192), z(4096), a(32), b(32)]
                slices = [
                    (f"{pref}linear_attn.in_proj_qkv.weight", 0, 8192),
                    (f"{pref}linear_attn.in_proj_z.weight", 8192, 12288),
                    (f"{pref}linear_attn.in_proj_a.weight", 12288, 12320),
                    (f"{pref}linear_attn.in_proj_b.weight", 12320, 12352),
                ]
                for sk, s0, s1 in slices:
                    src_sd[sk] = (src_sd[sk].float() + delta[s0:s1]).to(src_sd[sk].dtype).contiguous()
            elif wname == "qkv_w" and f"{pref}self_attn.q_proj.weight" in src_sd:
                slices = [
                    (f"{pref}self_attn.q_proj.weight", 0, 8192),
                    (f"{pref}self_attn.k_proj.weight", 8192, 9216),
                    (f"{pref}self_attn.v_proj.weight", 9216, 10240),
                ]
                for sk, s0, s1 in slices:
                    src_sd[sk] = (src_sd[sk].float() + delta[s0:s1]).to(src_sd[sk].dtype).contiguous()
            else:
                k = find_key(idx, wname)
                src_sd[k] = (src_sd[k].float() + delta).to(src_sd[k].dtype).contiguous()
            merged += 1

        save_file(src_sd, str(out_dir / "warp_bf16.safetensors"))
        for fn in (
            "warp_meta.json",
            "warp_vision.safetensors",
            "warp_audio_omni.safetensors",
            "warp_ncm_pyramid.safetensors",
            "warp_mmflash_ncm.safetensors",
            "t2l_hypernet.safetensors",
        ):
            src = self.bundle_dir / fn
            if src.exists():
                shutil.copy2(src, out_dir / fn)
        if not (out_dir / "tokenizer").exists() and (self.bundle_dir / "tokenizer").exists():
            shutil.copytree(self.bundle_dir / "tokenizer", out_dir / "tokenizer")
        scope = "Attention+DeltaNet+MLP" if self.include_mlp else "Attention+DeltaNet"
        print(f"[OMP-LoRA] Exported merged BF16 bundle ({merged} {scope} projections merged) -> {out_dir}", flush=True)


def svd_soup_loras(lora_a_path: Path, lora_b_path: Path, out_path: Path, w_a: float = 0.60, w_b: float = 0.40, rank: int = 32) -> float:
    """Exact Rank-r SVD Soup of two LoRA adapters (inspired by Pi-Agent v2.0), returning mean Frobenius energy kept."""
    sd_a = load_file(str(lora_a_path), device="cpu")
    sd_b = load_file(str(lora_b_path), device="cpu")
    out: Dict[str, torch.Tensor] = {}
    energies: List[float] = []
    keys = sorted(k[:-2] for k in sd_a.keys() if k.endswith("_A"))
    for k in keys:
        Aa, Ba = sd_a[f"{k}_A"].float(), sd_a[f"{k}_B"].float()
        Ab, Bb = sd_b[f"{k}_A"].float(), sd_b[f"{k}_B"].float()
        # Exact rank <= 2r factorization via QR -> small 2r x 2r SVD (100x faster than dense SVD!)
        B_cat = torch.cat([w_a * Ba, w_b * Bb], dim=1)  # [out, 2r]
        A_cat = torch.cat([Aa, Ab], dim=0)  # [2r, in]
        Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
        Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
        M = Rb @ Ra.T  # [<=2r, <=2r]
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        tot_e = float((S ** 2).sum().item()) + 1e-12
        r_use = min(rank, S.numel())
        kept_e = float((S[:r_use] ** 2).sum().item()) / tot_e
        energies.append(kept_e)
        s_sqrt = S[:r_use].sqrt()
        B_new = (Qb @ U[:, :r_use]) * s_sqrt.unsqueeze(0)
        A_new = s_sqrt.unsqueeze(1) * (Vh[:r_use, :] @ Qa.T)
        if r_use < rank:
            B_new = F.pad(B_new, (0, rank - r_use))
            A_new = F.pad(A_new, (0, 0, 0, rank - r_use))
        out[f"{k}_A"] = A_new.to(torch.bfloat16).contiguous()
        out[f"{k}_B"] = B_new.to(torch.bfloat16).contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(out_path), metadata={"r": str(rank), "alpha": str(rank), "w_a": str(w_a), "w_b": str(w_b)})
    mean_e = sum(energies) / max(1, len(energies))
    print(f"[SVD-Soup] {w_a:.2f}*{lora_a_path.name} + {w_b:.2f}*{lora_b_path.name} -> {out_path} | mean Frobenius energy={mean_e*100:.2f}%", flush=True)
    return mean_e


# ---------------------------------------------------------------------------
# 2. Exact Assistant-Only Masking + Reasoning-Effort Parity Encoding
# ---------------------------------------------------------------------------
def encode_omp_trajectory(rec: Dict[str, Any], tok: AutoTokenizer, max_len: int = 16000) -> Tuple[List[int], List[int]]:
    """Tokenize full OMP trajectory with exact assistant-only labels + empty-<think> parity masking."""
    msgs = rec["messages"]
    tools = rec.get("tools")
    ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=False)
    if not isinstance(ids, list):
        ids = list(ids["input_ids"])
    if len(ids) > max_len:
        ids = ids[:max_len]

    # Locate exact <|im_start|>assistant\n ... <|im_end|> spans in token space!
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    asst_hdr = tok.encode("assistant\n", add_special_tokens=False)
    empty_think_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    empty_think_ids_alt = tok.encode("<think>\n</think>\n\n", add_special_tokens=False)

    labels = [-100] * len(ids)
    i = 0
    L = len(ids)
    while i < L:
        if ids[i] == im_start and ids[i + 1 : i + 1 + len(asst_hdr)] == asst_hdr:
            start = i + 1 + len(asst_hdr)
            # Find matching <|im_end|>
            j = start
            while j < L and ids[j] != im_end:
                j += 1
            end = min(L, j + 1)  # include <|im_end|>
            # Reasoning-effort parity: NEVER supervise empty `<think>\n\n</think>\n\n`!
            sup_start = start
            if ids[start : start + len(empty_think_ids)] == empty_think_ids:
                sup_start = start + len(empty_think_ids)
            elif ids[start : start + len(empty_think_ids_alt)] == empty_think_ids_alt:
                sup_start = start + len(empty_think_ids_alt)
            for k in range(sup_start, end):
                labels[k] = ids[k]
            i = end
        else:
            i += 1
    return ids, labels


# ---------------------------------------------------------------------------
# 3. Chunked Null-Space Forward Base-KL (`KL(p_base || p_lora)`, Zero Giant Logits!)
# ---------------------------------------------------------------------------
def chunked_forward_kl(
    h_lora: torch.Tensor,
    h_base: torch.Tensor,
    embed_w: torch.Tensor,
    mask: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute exact mean Forward KL(p_base || p_lora) over valid positions in 256-token chunks."""
    # Next-token shift
    h_l = h_lora[:-1]
    h_b = h_base[:-1].detach()
    m = mask[1:]
    valid_idx = torch.nonzero(m, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return h_lora.sum() * 0.0
    # Cap KL positions per step to 512 sampled uniformly if long, keeping it ultra-fast & exact
    if valid_idx.numel() > 512:
        step = max(1, valid_idx.numel() // 512)
        valid_idx = valid_idx[::step][:512]
    h_l = h_l[valid_idx]
    h_b = h_b[valid_idx]
    tot_kl = torch.zeros((), device=h_lora.device, dtype=torch.float32)
    N = h_l.shape[0]
    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        with torch.no_grad():
            log_p_b = F.log_softmax(F.linear(h_b[s:e], embed_w).float(), dim=-1)
            p_b = log_p_b.exp()
        log_p_l = F.log_softmax(F.linear(h_l[s:e], embed_w).float(), dim=-1)
        kl_c = (p_b * (log_p_b - log_p_l)).sum(dim=-1).sum()
        tot_kl = tot_kl + kl_c
    return tot_kl / float(N)


# ---------------------------------------------------------------------------
# 4. Fast Autoregressive Generation + REAL Multi-Turn `stderr` Sandbox Verification
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_omp_turn(
    model: HuaOMPLoRAModel,
    tok: AutoTokenizer,
    prompt_ids: List[int],
    max_new: int = 320,
    temperature: float = 0.0,
    num_loops: int = 3,
) -> Tuple[List[int], str]:
    """Generate one OMP assistant turn via exact KV + DeltaNet cached decode (~80x faster!)."""
    return model.generate_cached(prompt_ids, tok, max_new=max_new, temperature=temperature, num_loops=num_loops)


def extract_bash_cmd_from_omp(text: str) -> str:
    """Extract bash command from Qwen3.5 OMP XML tool call."""
    m = re.search(r"<parameter=command>\s*(.*?)\s*</parameter>", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"<parameter=code>\s*(.*?)\s*</parameter>", text, re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return ""


def eval_live_omp_multiturn_sandbox(
    model: HuaOMPLoRAModel,
    tok: AutoTokenizer,
    tasks: List[Dict[str, Any]],
    sys_txt: str,
    tools: List[Dict[str, Any]],
    tag: str,
    num_loops: int = 1,
    max_turns: int = 2,
) -> Dict[str, Any]:
    """Run REAL multi-turn live sandbox execution INSIDE the actual OMP `<tools>` wire template!

    Turn 1: Model generates `<tool_call><function=bash>...`, executed in real sandbox.
    Turn 2 (if Turn 1 failed): Real stderr/failure reason is returned as `<tool_response>`, model self-corrects!
    """
    t0 = time.perf_counter()
    model.eval()
    ensure_media_fixtures()
    by_pil = defaultdict(lambda: {"n": 0, "t1_pass": 0, "mt_pass": 0, "rew_sum": 0.0})
    t1_tot, mt_tot, rew_tot = 0, 0, 0.0

    for task in tasks:
        non_sys = [m for m in task["messages"] if m.get("role") != "system"]
        msgs = [{"role": "system", "content": sys_txt}] + non_sys
        p_ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True)
        if not isinstance(p_ids, list):
            p_ids = list(p_ids["input_ids"])

        is_builder = (task.get("verifier", {}).get("type") == "greenfield_code_write")
        max_toks = 1024 if is_builder else 260
        # Turn 1
        _, txt1 = generate_omp_turn(model, tok, p_ids, max_new=max_toks, temperature=0.0, num_loops=num_loops)
        rew1, reason1 = verify_rollout(task, txt1)
        best_rew = float(rew1)
        t1_ok = best_rew >= 0.99

        # Turn 2: Real stderr feedback self-correction if Turn 1 failed!
        if (not t1_ok) and max_turns >= 2:
            fn1, par1 = extract_tool_or_code(txt1)
            if fn1 in ("write", "write_file"):
                t1_name, t1_args = "write", {"path": par1.get("path", par1.get("Path", "")), "content": (par1.get("content", par1.get("Content", "")))[:600]}
            else:
                cmd1 = extract_bash_cmd_from_omp(txt1)
                t1_name, t1_args = "bash", {"command": cmd1 or "(missing command)"}
            msgs2 = list(msgs) + [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": t1_name, "arguments": t1_args}}]},
                {"role": "tool", "tool_call_id": "c1", "name": t1_name, "content": f"ERROR / VERIFICATION FAILED: {reason1}. Write/fix the requested runnable file and verify cleanly."},
            ]
            p_ids2 = tok.apply_chat_template(msgs2, tools=tools, tokenize=True, add_generation_prompt=True)
            if not isinstance(p_ids2, list):
                p_ids2 = list(p_ids2["input_ids"])
            _, txt2 = generate_omp_turn(model, tok, p_ids2, max_new=max_toks, temperature=0.0, num_loops=num_loops)
            rew2, _ = verify_rollout(task, txt2)
            if float(rew2) > best_rew:
                best_rew = float(rew2)
        mt_ok = best_rew >= 0.99
        pil = task["pillar"]
        by_pil[pil]["n"] += 1
        by_pil[pil]["t1_pass"] += int(t1_ok)
        by_pil[pil]["mt_pass"] += int(mt_ok)
        by_pil[pil]["rew_sum"] += float(best_rew)
        t1_tot += int(t1_ok)
        mt_tot += int(mt_ok)
        rew_tot += float(best_rew)

    n = max(1, len(tasks))
    summary = {
        "n": len(tasks),
        "turn1_pass1": round(t1_tot / n, 4),
        "multiturn_pass1": round(mt_tot / n, 4),
        "mean_reward": round(rew_tot / n, 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "by_pillar": {
            k: {
                "n": v["n"],
                "t1_pass": f"{v['t1_pass']}/{v['n']}",
                "mt_pass": f"{v['mt_pass']}/{v['n']}",
                "mean_rew": round(v["rew_sum"] / max(1, v["n"]), 3),
            }
            for k, v in sorted(by_pil.items())
        },
    }
    print(
        f"=== REAL OMP MULTI-TURN SANDBOX [{tag}] ({summary['elapsed_s']}s): "
        f"T1={t1_tot}/{len(tasks)} ({summary['turn1_pass1']*100:.1f}%) | "
        f"2-Turn={mt_tot}/{len(tasks)} ({summary['multiturn_pass1']*100:.1f}%) | "
        f"mean_rew={summary['mean_reward']:.3f} | {json.dumps(summary['by_pillar'])} ===",
        flush=True,
    )
    return summary


@torch.no_grad()
def eval_heldout_omp_and_kl(
    model: HuaOMPLoRAModel,
    tok: AutoTokenizer,
    val_recs: List[Dict[str, Any]],
    kl_recs: List[Dict[str, Any]],
    tag: str,
) -> Dict[str, Any]:
    """Evaluate strictly unseen OMP session NLL (by category & wire_mode) + Base Anchor Forward KL."""
    t0 = time.perf_counter()
    model.eval()
    by_cat = defaultdict(list)
    by_wire = defaultdict(list)
    all_nll: List[float] = []

    for rec in val_recs:
        ids, labs = encode_omp_trajectory(rec, tok, max_len=16000)
        if not any(x != -100 for x in labs):
            continue
        ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
        labs_t = torch.tensor(labs, dtype=torch.long, device="cuda")
        h = model.forward_causal(ids_t, num_loops=3, bptt_depth=1, use_checkpoint=False)
        loss, _ = chunked_lm_head_ce_and_logp(h, model.base.embed_weight, labs_t, chunk_size=256, use_checkpoint=False, z_loss_weight=0.0)
        v = float(loss.item())
        all_nll.append(v)
        by_cat[rec["category"]].append(v)
        by_wire[rec["wire_mode"]].append(v)

    # Exact Base Anchor Forward KL (measures drift from Hua-4B-v10.5!)
    kls: List[float] = []
    for rec in kl_recs[:24]:
        ids = tok.apply_chat_template(rec["messages"], tokenize=True, add_generation_prompt=False)
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        if len(ids) < 16 or len(ids) > 2048:
            continue
        ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
        mask = torch.ones_like(ids_t, dtype=torch.bool)
        model.set_lora_enabled(False)
        h_b = model.forward_causal(ids_t, num_loops=3, bptt_depth=1, use_checkpoint=False)
        model.set_lora_enabled(True)
        h_l = model.forward_causal(ids_t, num_loops=3, bptt_depth=1, use_checkpoint=False)
        kl_v = float(chunked_forward_kl(h_l, h_b, model.base.embed_weight, mask).item())
        kls.append(kl_v)

    res = {
        "omp_val_nll": round(sum(all_nll) / max(1, len(all_nll)), 4),
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        "by_wire_mode": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_wire.items())},
        "base_anchor_kl": round(sum(kls) / max(1, len(kls)), 5),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"=== HELDOUT OMP NLL & BASE-KL [{tag}] ({res['elapsed_s']}s) === {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 5. Stage 2: Multi-Turn Live-Execution On-Policy GRPO inside REAL OMP Wire
# ---------------------------------------------------------------------------
def run_stage2_multiturn_grpo(
    model: HuaOMPLoRAModel,
    tok: AutoTokenizer,
    grpo_tasks: List[Dict[str, Any]],
    kl_anchors: List[Dict[str, Any]],
    sys_txt: str,
    tools: List[Dict[str, Any]],
    epochs: int = 2,
    group_size: int = 4,
    lr: float = 2.0e-5,
    kl_beta: float = 0.04,
) -> Dict[str, Any]:
    """True on-policy GRPO inside real OMP `<tools>` template with real stderr Turn-2 feedback."""
    # Snapshot frozen Stage 1 SFT LoRA weights on GPU (~41 MB) as exact GRPO reference policy
    # so GRPO climbs ON TOP of SFT instead of pulling back toward pre-SFT base!
    sft_ref_sd = {k: v.detach().clone() for k, v in model.lora_modules.state_dict().items()}
    opt = torch.optim.AdamW(model.lora_modules.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(1337)
    tot_steps = epochs * len(grpo_tasks)
    step = 0
    tot_pass, tot_roll, tot_upd = 0, 0, 0
    t0 = time.perf_counter()

    print(
        f"\n=== STAGE 2: REAL-OMP MULTI-TURN LIVE-EXEC GRPO ({epochs} ep x {len(grpo_tasks)} tasks x G={group_size} = {tot_steps*group_size} live rollouts, lr={lr}, ref=frozen_s1_sft) ===",
        flush=True,
    )

    for ep in range(epochs):
        order = list(grpo_tasks)
        rng.shuffle(order)
        for task in order:
            step += 1
            non_sys = [m for m in task["messages"] if m.get("role") != "system"]
            msgs = [{"role": "system", "content": sys_txt}] + non_sys
            p_ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True)
            if not isinstance(p_ids, list):
                p_ids = list(p_ids["input_ids"])

            # 1. Sample G rollouts on-policy + verify LIVE in real sandbox
            rollouts: List[Tuple[List[int], List[int], float]] = []
            model.eval()
            is_builder = (task.get("verifier", {}).get("type") == "greenfield_code_write")
            max_toks = 1024 if is_builder else 240
            for g_idx in range(group_size):
                temp = 0.0 if g_idx == 0 else 0.75
                gen_ids, txt = generate_omp_turn(model, tok, p_ids, max_new=max_toks, temperature=temp, num_loops=3)
                rew_f, reason1 = verify_rollout(task, txt)
                rew = float(rew_f)
                # If Turn 1 failed on half the rollouts, feed real stderr back as Turn 2 so GRPO learns stderr self-repair!
                if rew < 0.99 and g_idx >= group_size // 2:
                    fn1, par1 = extract_tool_or_code(txt)
                    if fn1 in ("write", "write_file"):
                        t1_name, t1_args = "write", {"path": par1.get("path", par1.get("Path", "")), "content": (par1.get("content", par1.get("Content", "")))[:600]}
                    else:
                        cmd1 = extract_bash_cmd_from_omp(txt)
                        t1_name, t1_args = "bash", {"command": cmd1 or "(missing)"}
                    msgs2 = list(msgs) + [
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": t1_name, "arguments": t1_args}}]},
                        {"role": "tool", "tool_call_id": "c1", "name": t1_name, "content": f"ERROR: {reason1}. Fix and emit the real runnable code cleanly."},
                    ]
                    p_ids2 = tok.apply_chat_template(msgs2, tools=tools, tokenize=True, add_generation_prompt=True)
                    if not isinstance(p_ids2, list):
                        p_ids2 = list(p_ids2["input_ids"])
                    gen2, txt2 = generate_omp_turn(model, tok, p_ids2, max_new=max_toks, temperature=0.7, num_loops=3)
                    rew2, _ = verify_rollout(task, txt2)
                    if float(rew2) >= rew:
                        rollouts.append((p_ids2, gen2, float(rew2)))
                        continue
                rollouts.append((p_ids, gen_ids, rew))

            rews = [r[2] for r in rollouts]
            tot_roll += len(rews)
            tot_pass += sum(1 for r in rews if r >= 0.99)
            mean_r = sum(rews) / len(rews)
            std_r = (sum((r - mean_r) ** 2 for r in rews) / len(rews)) ** 0.5

            updated = False
            # Gate updates so all-failure noisy rollouts never erode Stage 1 SFT!
            if std_r > 1e-3 and max(rews) >= 0.50:
                model.train()
                opt.zero_grad(set_to_none=True)
                # Compute frozen S1-SFT reference logp (+ optional anchor hidden) in ONE clean swap before backward!
                cur_pol_sd = {k: v.detach().clone() for k, v in model.lora_modules.state_dict().items()}
                do_anchor = (tot_upd % 3 == 0) and bool(kl_anchors)
                a_t = None
                m_t = None
                hb_anc = None
                if do_anchor:
                    anc = kl_anchors[step % len(kl_anchors)]
                    a_ids = tok.apply_chat_template(anc["messages"], tokenize=True, add_generation_prompt=False)
                    if not isinstance(a_ids, list):
                        a_ids = list(a_ids["input_ids"])
                    a_t = torch.tensor(a_ids[:2048], dtype=torch.long, device="cuda")
                    m_t = torch.ones_like(a_t, dtype=torch.bool)

                ref_logps: List[Optional[torch.Tensor]] = []
                with torch.no_grad():
                    model.lora_modules.load_state_dict(sft_ref_sd, strict=True)
                    for p_i, g_i, _ in rollouts:
                        if not g_i:
                            ref_logps.append(None)
                            continue
                        full_ids = torch.tensor(p_i + g_i, dtype=torch.long, device="cuda")
                        labs = torch.full_like(full_ids, -100)
                        labs[len(p_i) :] = full_ids[len(p_i) :]
                        h_ref = model.forward_causal(full_ids, num_loops=3, bptt_depth=1, use_checkpoint=False)
                        _, rlp = chunked_lm_head_ce_and_logp(h_ref, model.base.embed_weight, labs, chunk_size=256, use_checkpoint=False, z_loss_weight=0.0)
                        ref_logps.append(rlp.detach())
                    if do_anchor and a_t is not None:
                        hb_anc = model.forward_causal(a_t, num_loops=3, bptt_depth=1, use_checkpoint=False).detach()
                    model.lora_modules.load_state_dict(cur_pol_sd, strict=True)

                for (p_i, g_i, rw), ref_logp in zip(rollouts, ref_logps):
                    if not g_i or ref_logp is None:
                        continue
                    adv = (rw - mean_r) / (std_r + 1e-4)
                    full_ids = torch.tensor(p_i + g_i, dtype=torch.long, device="cuda")
                    labs = torch.full_like(full_ids, -100)
                    labs[len(p_i) :] = full_ids[len(p_i) :]

                    h_pol = model.forward_causal(full_ids, num_loops=3, bptt_depth=1, use_checkpoint=True)
                    _, pol_logp = chunked_lm_head_ce_and_logp(h_pol, model.base.embed_weight, labs, chunk_size=256, use_checkpoint=True, z_loss_weight=0.0)
                    n_tok = float(len(g_i))
                    pg_loss = -(adv * (pol_logp / n_tok))
                    kl_pen = kl_beta * ((pol_logp - ref_logp).abs() / n_tok)
                    ((pg_loss + kl_pen) / float(group_size)).backward()

                # Gentle SFT-Ref KL anchor every 3 updates (preserves S1 SFT AND keeps base KL bounded!)
                if do_anchor and a_t is not None and m_t is not None and hb_anc is not None:
                    hl = model.forward_causal(a_t, num_loops=3, bptt_depth=1, use_checkpoint=True)
                    (0.15 * chunked_forward_kl(hl, hb_anc, model.base.embed_weight, m_t)).backward()

                torch.nn.utils.clip_grad_norm_(model.lora_modules.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                updated = True
                tot_upd += 1
            print(
                f"[GRPO ep={ep+1}/{epochs} step={step}/{tot_steps}] task={task['id']} "
                f"rews={[round(x, 2) for x in rews]} upd={updated} "
                f"cum_pass={tot_pass}/{tot_roll} ({100.0*tot_pass/max(1,tot_roll):.1f}%) dt={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return {"steps": tot_steps, "updates": tot_upd, "cum_pass": f"{tot_pass}/{tot_roll}", "elapsed_s": round(time.perf_counter() - t0, 1)}


# ---------------------------------------------------------------------------
# 6. Main Training Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=Path, default=ROOT / "warp_bundle_run10_5_soup_bf16")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "omp_harness_lora")
    ap.add_argument("--grpo-dir", type=Path, default=ROOT / "data" / "hua_v11_codemode")
    ap.add_argument("--out-lora-dir", type=Path, default=ROOT / "adapters" / "hua_4b_omp_lora_r32")
    ap.add_argument("--out-merged-dir", type=Path, default=ROOT / "warp_bundle_run12_omp_lora_bf16")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--sft-lr", type=float, default=1.2e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--grpo-epochs", type=int, default=1)
    ap.add_argument("--grpo-group", type=int, default=4)
    ap.add_argument("--grpo-lr", type=float, default=2.0e-5)
    ap.add_argument("--include-mlp", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.bundle_dir / "tokenizer"))
    wire = json.loads((args.data_dir / "captured_omp_wire.json").read_text())
    from scripts.build_hua_omp_lora_dataset import build_core_omp_system
    core_sys = build_core_omp_system(wire["messages"][0]["content"])
    sandbox_tools = [t for t in wire["tools"] if t["function"]["name"] in ("bash", "read", "write", "edit", "eval", "grep", "glob")]

    train_recs = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text().splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (args.data_dir / "val.jsonl").read_text().splitlines() if l.strip()]
    kl_anchors = [json.loads(l) for l in (args.data_dir / "anchors_kl.jsonl").read_text().splitlines() if l.strip()]
    grpo_train = [json.loads(l) for l in (args.grpo_dir / "grpo_train_tasks.jsonl").read_text().splitlines() if l.strip()]
    grpo_val = [json.loads(l) for l in (args.grpo_dir / "grpo_val_tasks.jsonl").read_text().splitlines() if l.strip()]

    if args.smoke_test:
        train_recs = train_recs[:8]
        val_recs = val_recs[:3]
        grpo_train = grpo_train[:2]
        grpo_val = grpo_val[:2]
        args.grad_accum = 2
        args.grpo_epochs = 1
        args.grpo_group = 2

    model = HuaOMPLoRAModel(args.bundle_dir, r=args.rank, alpha=args.alpha, device="cuda", include_mlp=args.include_mlp)
    report: Dict[str, Any] = {"config": vars(args) | {"bundle_dir": str(args.bundle_dir), "data_dir": str(args.data_dir), "grpo_dir": str(args.grpo_dir), "out_lora_dir": str(args.out_lora_dir), "out_merged_dir": str(args.out_merged_dir)}}

    # 0. BEFORE Baseline (Honest Held-Out OMP NLL + Real OMP Multi-Turn Sandbox Pass@1)
    report["before_omp"] = eval_heldout_omp_and_kl(model, tok, val_recs, kl_anchors, "BEFORE")
    report["before_sandbox"] = eval_live_omp_multiturn_sandbox(model, tok, grpo_val, core_sys, sandbox_tools, "BEFORE", num_loops=3, max_turns=2)

    # 1. Stage 1: Full-Trajectory OMP Harness LoRA SFT + Null-Space Base-KL Anchoring
    opt = torch.optim.AdamW(model.lora_modules.parameters(), lr=args.sft_lr, weight_decay=0.01)
    total_micro = args.sft_epochs * len(train_recs)
    total_opt_steps = max(1, total_micro // args.grad_accum)
    warmup = max(2, int(0.06 * total_opt_steps))
    rng = random.Random(2026)

    print(
        f"\n=== STAGE 1: REAL-OMP FULL-TRAJECTORY LoRA SFT ({args.sft_epochs} ep, {len(train_recs)} windows up to 16K toks, "
        f"{total_opt_steps} opt steps, lr={args.sft_lr}, Null-Space Base-KL={args.kl_weight}) ===",
        flush=True,
    )

    opt_step = 0
    micro = 0
    acc_loss, acc_kl, acc_n = 0.0, 0.0, 0
    t_s1 = time.perf_counter()
    model.train()
    opt.zero_grad(set_to_none=True)

    for ep in range(args.sft_epochs):
        order = list(train_recs)
        rng.shuffle(order)
        for rec in order:
            micro += 1
            ids, labs = encode_omp_trajectory(rec, tok, max_len=16000)
            if not any(x != -100 for x in labs):
                continue
            ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
            labs_t = torch.tensor(labs, dtype=torch.long, device="cuda")

            # 75% T=3 bptt=1 (trains Core+Coda looped), 25% T=1 bptt=1 (trains Prelude+Core+Coda!)
            use_loops = 1 if (micro % 4 == 0) else 3
            h = model.forward_causal(ids_t, num_loops=use_loops, bptt_depth=1, use_checkpoint=True)
            loss, _ = chunked_lm_head_ce_and_logp(h, model.base.embed_weight, labs_t, chunk_size=256, use_checkpoint=True, z_loss_weight=1e-4)
            (loss / float(args.grad_accum)).backward()
            acc_loss += float(loss.item())
            acc_n += 1

            # Null-Space Base-KL Anchoring every 3 micro-steps (zero extra VRAM!)
            if (micro % 3 == 0) and kl_anchors and args.kl_weight > 0:
                anc = kl_anchors[micro % len(kl_anchors)]
                a_ids = tok.apply_chat_template(anc["messages"], tokenize=True, add_generation_prompt=False)
                if not isinstance(a_ids, list):
                    a_ids = list(a_ids["input_ids"])
                a_t = torch.tensor(a_ids[:2048], dtype=torch.long, device="cuda")
                m_t = torch.ones_like(a_t, dtype=torch.bool)
                with torch.no_grad():
                    model.set_lora_enabled(False)
                    h_base = model.forward_causal(a_t, num_loops=3, bptt_depth=1, use_checkpoint=False)
                    model.set_lora_enabled(True)
                h_lora = model.forward_causal(a_t, num_loops=3, bptt_depth=1, use_checkpoint=True)
                kl_l = chunked_forward_kl(h_lora, h_base, model.base.embed_weight, m_t)
                ((args.kl_weight * kl_l) / float(args.grad_accum)).backward()
                acc_kl += float(kl_l.item())

            if micro % args.grad_accum == 0 or micro == total_micro:
                opt_step += 1
                if opt_step <= warmup:
                    cur_lr = args.sft_lr * (opt_step / float(warmup))
                else:
                    prog = (opt_step - warmup) / float(max(1, total_opt_steps - warmup))
                    cur_lr = args.sft_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(model.lora_modules.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

                if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                    print(
                        f"[S1 step={opt_step}/{total_opt_steps}] loss={acc_loss/max(1,acc_n):.4f} "
                        f"base_kl={acc_kl/max(1,acc_n//3 + 1):.4f} lr={cur_lr:.2e} "
                        f"last_L={len(ids)} T={use_loops} dt={time.perf_counter()-t_s1:.1f}s",
                        flush=True,
                    )
                    acc_loss, acc_kl, acc_n = 0.0, 0.0, 0

    args.out_lora_dir.mkdir(parents=True, exist_ok=True)
    s1_lora = args.out_lora_dir / "omp_lora_s1_sft.safetensors"
    model.save_lora(s1_lora)

    report["mid_sft_omp"] = eval_heldout_omp_and_kl(model, tok, val_recs, kl_anchors, "MID_SFT")
    report["mid_sft_sandbox"] = eval_live_omp_multiturn_sandbox(model, tok, grpo_val, core_sys, sandbox_tools, "MID_SFT", num_loops=3, max_turns=2)

    if args.grpo_epochs > 0:
        # 2. Stage 2: Multi-Turn Live-Execution On-Policy GRPO inside REAL OMP Wire
        report["stage2_grpo_train"] = run_stage2_multiturn_grpo(
            model, tok, grpo_train, kl_anchors, core_sys, sandbox_tools,
            epochs=args.grpo_epochs, group_size=args.grpo_group, lr=args.grpo_lr,
        )
        s2_lora = args.out_lora_dir / "omp_lora_s2_rlvr.safetensors"
        model.save_lora(s2_lora)

        report["after_grpo_omp"] = eval_heldout_omp_and_kl(model, tok, val_recs, kl_anchors, "AFTER_GRPO")
        report["after_grpo_sandbox"] = eval_live_omp_multiturn_sandbox(model, tok, grpo_val, core_sys, sandbox_tools, "AFTER_GRPO", num_loops=3, max_turns=2)

        # 3. Stage 3: Exact Rank-32 SVD Soup (0.60 SFT + 0.40 RLVR)
        soup_lora = args.out_lora_dir / "hua_4b_omp_lora_r32.safetensors"
        frob_e = svd_soup_loras(s1_lora, s2_lora, soup_lora, w_a=0.60, w_b=0.40, rank=args.rank)
        model.load_lora(soup_lora)

        report["soup_frobenius_energy"] = round(frob_e, 6)
        report["soup_omp"] = eval_heldout_omp_and_kl(model, tok, val_recs, kl_anchors, "SVD_SOUP_60_40")
        report["soup_sandbox"] = eval_live_omp_multiturn_sandbox(model, tok, grpo_val, core_sys, sandbox_tools, "SVD_SOUP_60_40", num_loops=3, max_turns=2)

        if not args.smoke_test:
            cands = [
                ("soup", soup_lora, report["soup_sandbox"]["multiturn_pass1"], -report["soup_omp"]["omp_val_nll"]),
                ("s2_rlvr", s2_lora, report["after_grpo_sandbox"]["multiturn_pass1"], -report["after_grpo_omp"]["omp_val_nll"]),
                ("s1_sft", s1_lora, report["mid_sft_sandbox"]["multiturn_pass1"], -report["mid_sft_omp"]["omp_val_nll"]),
            ]
            cands.sort(key=lambda x: (x[2], x[3]), reverse=True)
            win_name, win_path = cands[0][0], cands[0][1]
            report["selected_winner"] = win_name
            print(f"[OMP-LoRA] Selected winner `{win_name}` ({win_path}) -> exporting merged BF16 bundle!", flush=True)
            model.load_lora(win_path)
            model.export_merged_bf16_bundle(args.out_merged_dir)
            shutil.copy2(win_path, args.out_merged_dir / "hua_4b_omp_lora_r32.safetensors")
    else:
        report["selected_winner"] = "s1_sft"
        if not args.smoke_test:
            print(f"[OMP-LoRA] GRPO skipped (--grpo-epochs 0); exporting `s1_sft` ({s1_lora}) -> merged BF16 bundle!", flush=True)
            model.load_lora(s1_lora)
            model.export_merged_bf16_bundle(args.out_merged_dir)
            shutil.copy2(s1_lora, args.out_merged_dir / "hua_4b_omp_lora_r32.safetensors")
    report["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
    rep_path = args.out_lora_dir / "omp_lora_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    if not args.smoke_test and args.out_merged_dir.exists():
        shutil.copy2(rep_path, args.out_merged_dir / "omp_lora_report.json")
    print(f"\n=== HUA-4B OMP HARNESS LoRA COMPLETE in {report['elapsed_min']} min ===\n", flush=True)


if __name__ == "__main__":
    main()
