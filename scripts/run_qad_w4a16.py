#!/usr/bin/env python3
"""Run 4-Bit Looped Hessian-GPTQ (Stage 1) + End-to-End CKA-QAD (Stage 2) on Run 7 Qwen3.5-4B.

Produces `warp_bundle/warp_w4a16_qad.safetensors` — drop-in compatible with `WarpQwen35Engine(precision="w4a16")`
on both RTX 5090 (sm_120) and RTX 4090 Mobile (sm_89).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

from lfm3_loop.training.qad_trainer import (
    QADGroup128Linear,
    _SimpleFactorizedAdafactor,
    gptq_quantize_group128,
    linear_cka_loss,
    pack_int4_g128,
    topk_kl_distillation_loss,
    unpack_int4_g128_bf16,
)

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = ROOT / "warp_bundle"


# ---------------------------------------------------------------------------
# Exact Differentiable Mirror of WarpQwen35Engine (Run 7 Looped Hybrid 4B)
# ---------------------------------------------------------------------------

def _rmsnorm_zero(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + w)).to(torch.bfloat16)


def _rmsnorm_gated(core_out: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = core_out.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * inv).to(torch.bfloat16).float()
    return (w * xn * F.silu(z.float())).to(torch.bfloat16)


class _BF16Linear(nn.Module):
    def __init__(self, weight_bf16: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight_bf16.detach().clone().to(torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class _HybridLayer(nn.Module):
    """Exact differentiable layer matching WarpQwen35Engine (Gated DeltaNet or Full GQA + SwiGLU)."""

    def __init__(
        self,
        layer_idx: int,
        layer_type: str,
        raw: Dict[str, torch.Tensor],
        inter_size: int,
        eps: float,
        overrefusal_dir: Optional[torch.Tensor],
        overrefusal_strength: float,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.inter_size = inter_size
        self.eps = eps
        self.overrefusal_strength = overrefusal_strength

        p = f"layers.{layer_idx}"
        self.register_buffer("in_norm", raw[f"{p}.input_layernorm.weight"].to(device, dtype=torch.float32))
        self.register_buffer("post_norm", raw[f"{p}.post_attention_layernorm.weight"].to(device, dtype=torch.float32))
        if overrefusal_dir is not None:
            self.register_buffer("overrefusal_dir", overrefusal_dir.to(device, dtype=torch.float32))
        else:
            self.overrefusal_dir = None

        self.gate_up: nn.Module = _BF16Linear(raw[f"{p}.mlp.gate_up_proj.weight"].to(device))
        self.down: nn.Module = _BF16Linear(raw[f"{p}.mlp.down_proj.weight"].to(device))

        if layer_type == "linear_attention":
            self.in_proj_all: nn.Module = _BF16Linear(raw[f"{p}.linear_attn.in_proj_all.weight"].to(device))
            self.out_proj: nn.Module = _BF16Linear(raw[f"{p}.linear_attn.out_proj.weight"].to(device))
            self.register_buffer("beta_bias", raw[f"{p}.linear_attn.beta_bias"].to(device, dtype=torch.float32))
            self.register_buffer("conv_w", raw[f"{p}.linear_attn.conv1d.weight"].to(device, dtype=torch.bfloat16))
            self.register_buffer("A_log", raw[f"{p}.linear_attn.A_log"].to(device, dtype=torch.float32))
            self.register_buffer("dt_bias", raw[f"{p}.linear_attn.dt_bias"].to(device, dtype=torch.float32))
            self.register_buffer("gn_w", raw[f"{p}.linear_attn.norm.weight"].to(device, dtype=torch.float32))
        else:
            self.qkv: nn.Module = _BF16Linear(raw[f"{p}.self_attn.qkv_proj.weight"].to(device))
            self.o_proj: nn.Module = _BF16Linear(raw[f"{p}.self_attn.o_proj.weight"].to(device))
            self.register_buffer("q_norm", raw[f"{p}.self_attn.q_norm.weight"].to(device, dtype=torch.float32))
            self.register_buffer("k_norm", raw[f"{p}.self_attn.k_norm.weight"].to(device, dtype=torch.float32))

    def linear_names_and_keys(self) -> List[Tuple[str, str]]:
        p = f"layers.{self.layer_idx}"
        if self.layer_type == "linear_attention":
            return [
                ("in_proj_all", f"{p}.linear_attn.in_proj_all.weight"),
                ("out_proj", f"{p}.linear_attn.out_proj.weight"),
                ("gate_up", f"{p}.mlp.gate_up_proj.weight"),
                ("down", f"{p}.mlp.down_proj.weight"),
            ]
        return [
            ("qkv", f"{p}.self_attn.qkv_proj.weight"),
            ("o_proj", f"{p}.self_attn.o_proj.weight"),
            ("gate_up", f"{p}.mlp.gate_up_proj.weight"),
            ("down", f"{p}.mlp.down_proj.weight"),
        ]

    def forward_linear(self, cur_h: torch.Tensor) -> torch.Tensor:
        L = cur_h.shape[0]
        norm_h = _rmsnorm_zero(cur_h, self.in_norm, self.eps)
        in_all = self.in_proj_all(norm_h)  # [L, 12352]
        qkv_t = in_all[:, :8192].t().unsqueeze(0)  # [1, 8192, L]
        conv_out = F.conv1d(qkv_t, self.conv_w.unsqueeze(1), padding=3, groups=8192)[0, :, :L]
        qkv_silu = F.silu(conv_out.float()).to(torch.bfloat16).t().contiguous()

        q = qkv_silu[:, :2048].view(1, L, 16, 128).repeat_interleave(2, dim=2)
        k = qkv_silu[:, 2048:4096].view(1, L, 16, 128).repeat_interleave(2, dim=2)
        v = qkv_silu[:, 4096:8192].view(1, L, 32, 128)
        a = in_all[:, 12288:12320].float()
        b = in_all[:, 12320:12352].float() + self.beta_bias
        g = (-self.A_log.exp() * F.softplus(a + self.dt_bias)).unsqueeze(0)
        beta = torch.sigmoid(b).unsqueeze(0)
        core_o, _ = torch_chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True
        )
        z = in_all[:, 8192:12288].view(L, 32, 128)
        gn_o = _rmsnorm_gated(core_o[0], z, self.gn_w, self.eps).reshape(L, 4096)
        attn_out = self.out_proj(gn_o)

        h = cur_h + attn_out
        norm2 = _rmsnorm_zero(h, self.post_norm, self.eps)
        gu = self.gate_up(norm2)
        sw = (F.silu(gu[:, : self.inter_size].float()) * gu[:, self.inter_size :].float()).to(torch.bfloat16)
        h = h + self.down(sw)
        if self.overrefusal_dir is not None:
            hf = h.float()
            coeff = (hf @ self.overrefusal_dir) * self.overrefusal_strength
            h = (hf - coeff.unsqueeze(-1) * self.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
        return h

    def forward_full(
        self,
        cur_h: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
        k_shared: Optional[torch.Tensor],
        v_shared: Optional[torch.Tensor],
        melt_g: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L = cur_h.shape[0]
        norm_h = _rmsnorm_zero(cur_h, self.in_norm, self.eps)
        qkv = self.qkv(norm_h)  # [L, 10240]
        qg = qkv[:, :8192].view(L, 16, 2, 256)
        q = qg[:, :, 0, :].contiguous()
        gate = qg[:, :, 1, :].contiguous()
        k = qkv[:, 8192:9216].view(L, 4, 256).contiguous()
        v = qkv[:, 9216:10240].view(L, 4, 256).contiguous()

        q_n = _rmsnorm_zero(q, self.q_norm, self.eps)
        k_n = _rmsnorm_zero(k, self.k_norm, self.eps)

        def apply_rope(t_in: torch.Tensor) -> torch.Tensor:
            x1, x2 = t_in[..., :32], t_in[..., 32:64]
            rot = torch.cat([x1 * cos_r - x2 * sin_r, x2 * cos_r + x1 * sin_r], dim=-1)
            return torch.cat([rot, t_in[..., 64:]], dim=-1)

        q = apply_rope(q_n)
        k = apply_rope(k_n)

        if k_shared is None:
            k_use, v_use = k, v
        else:
            k_use = ((1.0 - melt_g) * k_shared.float() + melt_g * k.float()).to(torch.bfloat16)
            v_use = ((1.0 - melt_g) * v_shared.float() + melt_g * v.float()).to(torch.bfloat16)

        q_sdpa = q.transpose(0, 1).unsqueeze(0)
        k_sdpa = k_use.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        v_sdpa = v_use.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True)
        ao = ao[0].transpose(0, 1).contiguous()
        ao = (ao.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).view(L, 4096)
        attn_out = self.o_proj(ao)

        h = cur_h + attn_out
        norm2 = _rmsnorm_zero(h, self.post_norm, self.eps)
        gu = self.gate_up(norm2)
        sw = (F.silu(gu[:, : self.inter_size].float()) * gu[:, self.inter_size :].float()).to(torch.bfloat16)
        h = h + self.down(sw)
        if self.overrefusal_dir is not None:
            hf = h.float()
            coeff = (hf @ self.overrefusal_dir) * self.overrefusal_strength
            h = (hf - coeff.unsqueeze(-1) * self.overrefusal_dir.unsqueeze(0)).to(torch.bfloat16)
        return h, k, v


class LoopedQwen35QADModel(nn.Module):
    """Exact differentiable Run 7 Looped Hybrid Qwen3.5-4B for Stage 1 GPTQ & Stage 2 CKA-QAD."""

    def __init__(self, bundle_dir: Path, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.meta = json.load(open(bundle_dir / "warp_meta.json"))
        self.tcfg = self.meta["text_config"]
        self.lcfg = self.meta["loop_config"]

        self.hidden_size = int(self.tcfg["hidden_size"])
        self.inter_size = int(self.tcfg["intermediate_size"])
        self.num_layers = int(self.tcfg["num_hidden_layers"])
        self.vocab_size = int(self.tcfg["vocab_size"])
        self.eps = float(self.tcfg["rms_norm_eps"])
        self.layer_types = list(self.tcfg["layer_types"])
        self.core_start = int(self.lcfg["core_start"])
        self.core_end = int(self.lcfg["core_end"])

        raw: Dict[str, torch.Tensor] = {}
        with safe_open(str(bundle_dir / "warp_bf16.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)

        self.register_buffer("embed_weight", raw["embed_tokens.weight"].to(device, dtype=torch.bfloat16))
        self.register_buffer("final_norm_w", raw["norm.weight"].to(device, dtype=torch.float32))
        self.register_buffer(
            "inv_freq",
            1.0 / (10000000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)),
        )

        # OverRefusalOrthogonalizer dirs
        ov_layers = list(self.lcfg["overrefusal_layers"])
        ov_strength = float(self.lcfg["overrefusal_strength"])
        dirs_t = raw["overrefusal_proj.proj_directions"]
        mask_t = raw["overrefusal_proj.enabled_mask"].bool().tolist()
        ov_map: Dict[int, torch.Tensor] = {}
        for s_idx, l_idx in enumerate(ov_layers):
            if s_idx < len(mask_t) and mask_t[s_idx]:
                ov_map[l_idx] = dirs_t[s_idx]

        self.layers = nn.ModuleList(
            [
                _HybridLayer(
                    i, ltype, raw, self.inter_size, self.eps, ov_map.get(i), ov_strength, device
                )
                for i, ltype in enumerate(self.layer_types)
            ]
        )

        # LoopAttnRes + Shared-KV MELT + Loop Step Embed + CRAM + WSP
        self.register_buffer("loop_step_embed", raw["loop_step_embed.weight"].to(device, dtype=torch.bfloat16))
        self.shared_kv_gates = torch.sigmoid(raw["shared_kv_gates"].float()).tolist()
        self.register_buffer("attn_res_ln_w", raw["loop_attn_res.depth_norm.weight"].to(device, dtype=torch.float32))
        self.register_buffer("attn_res_ln_b", raw["loop_attn_res.depth_norm.bias"].to(device, dtype=torch.float32))
        self.register_buffer("attn_res_loop_q", raw["loop_attn_res.loop_queries"].to(device, dtype=torch.float32))
        self.register_buffer("attn_res_loop_b", raw["loop_attn_res.loop_depth_bias"].to(device, dtype=torch.float32))
        self.register_buffer("attn_res_coda_q", raw["loop_attn_res.coda_query"].to(device, dtype=torch.float32))
        self.register_buffer("attn_res_coda_b", raw["loop_attn_res.coda_depth_bias"].to(device, dtype=torch.float32))
        self._init_coda_last_bias = 3.0

        self.register_buffer("wsp_down", raw["wsp_adapter.down"].to(device, dtype=torch.bfloat16))
        self.register_buffer("wsp_up", raw["wsp_adapter.up"].to(device, dtype=torch.bfloat16))
        self._wsp_active = bool(self.wsp_down.abs().max().item() > 0 or self.wsp_up.abs().max().item() > 0)

        self.register_buffer("cram_slot_queries", raw["cram.slot_queries"].to(device, dtype=torch.float32))
        self.register_buffer("cram_obs_w", raw["cram.obs_to_logits.weight"].to(device, dtype=torch.float32))
        self.register_buffer("cram_obs_b", raw["cram.obs_to_logits.bias"].to(device, dtype=torch.float32))
        K_raw = raw["cram.K_raw"].to(device, dtype=torch.float32)
        B_t = raw["cram.B"].to(device, dtype=torch.float32)
        self.cram_M, self.cram_C = int(B_t.shape[0]), int(B_t.shape[1])
        off_mask = torch.ones(self.cram_M, self.cram_C, self.cram_M, self.cram_C, device=device)
        for i in range(self.cram_M):
            off_mask[i, :, i, :] = 0.0
        K_eff = (0.5 * (K_raw + K_raw.t())) * off_mask.reshape(self.cram_M * self.cram_C, self.cram_M * self.cram_C)
        self.register_buffer("cram_K_eff", K_eff)
        self.register_buffer("cram_B", B_t)
        self.register_buffer("cram_proto", raw["cram.class_prototypes"].to(device, dtype=torch.float32))
        self.register_buffer("cram_out_proj_w", raw["cram.out_proj.weight"].to(device, dtype=torch.float32))
        self.register_buffer("cram_out_norm_w", raw["cram.out_norm.weight"].to(device, dtype=torch.float32))
        self.register_buffer("cram_out_norm_b", raw["cram.out_norm.bias"].to(device, dtype=torch.float32))
        self.cram_res_scale = float(raw["cram.residual_scale"].item())
        del raw

    def _loop_attn_res_mix(self, history: List[torch.Tensor], loop_idx: Optional[int]) -> torch.Tensor:
        depth = len(history)
        if depth == 1:
            return history[0]
        H = torch.stack(history, dim=0)
        K = F.layer_norm(H.float(), (self.hidden_size,), self.attn_res_ln_w, self.attn_res_ln_b, 1e-5)
        if loop_idx is not None:
            q = self.attn_res_loop_q[min(loop_idx, self.attn_res_loop_q.size(0) - 1)]
            b = self.attn_res_loop_b[min(loop_idx, self.attn_res_loop_b.size(0) - 1), :depth]
        else:
            q = self.attn_res_coda_q
            b = self.attn_res_coda_b[:depth].clone()
            b[-1] = b[-1] + self._init_coda_last_bias
        scores = torch.einsum("d,tld->tl", q, K) / math.sqrt(self.hidden_size) + b.unsqueeze(1)
        alpha = F.softmax(scores, dim=0).to(torch.bfloat16)
        return torch.einsum("tl,tld->ld", alpha, H)

    def _cram_block(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        attn = F.softmax((self.cram_slot_queries @ hf.t()) / math.sqrt(self.hidden_size), dim=-1)
        slot_ctx = attn @ hf
        total_bias = F.linear(slot_ctx, self.cram_obs_w, self.cram_obs_b) + self.cram_B
        logits = total_bias.clone()
        probs = F.softmax(logits, dim=-1)
        for _ in range(12):
            neg_grad = (probs.reshape(1, -1) @ self.cram_K_eff).reshape(self.cram_M, self.cram_C) + total_bias
            logits = logits + 0.35 * neg_grad
            probs = F.softmax(logits, dim=-1)
        slot_vecs = torch.einsum("mc,mcd->md", probs, self.cram_proto)
        read_attn = F.softmax((hf @ slot_vecs.t()) / math.sqrt(self.hidden_size), dim=-1)
        delta_h = F.linear(read_attn @ slot_vecs, self.cram_out_proj_w)
        delta_h = F.layer_norm(delta_h, (self.hidden_size,), self.cram_out_norm_w, self.cram_out_norm_b, 1e-5)
        return h + (self.cram_res_scale * delta_h).to(torch.bfloat16)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: int = 3,
        use_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(logits [L, V], final_normed_h [L, D])`."""
        L = input_ids.shape[0]
        h = F.embedding(input_ids, self.embed_weight)  # [L, D] BF16
        pos_f = torch.arange(0, L, device=self.device, dtype=torch.float32)
        freqs = pos_f.unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        cos_r = freqs.cos().to(torch.bfloat16).unsqueeze(1)
        sin_r = freqs.sin().to(torch.bfloat16).unsqueeze(1)

        shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        def run_layer(idx: int, lp: int, x: torch.Tensor) -> torch.Tensor:
            layer: _HybridLayer = self.layers[idx]  # type: ignore[assignment]
            if layer.layer_type == "linear_attention":
                if use_checkpoint:
                    return checkpoint(layer.forward_linear, x, use_reentrant=False)
                return layer.forward_linear(x)
            in_core = self.core_start <= idx < self.core_end
            melt_g = self.shared_kv_gates[min(lp, len(self.shared_kv_gates) - 1)]
            if (not in_core) or lp == 0:
                if use_checkpoint:
                    out, k_out, v_out = checkpoint(
                        lambda cur: layer.forward_full(cur, cos_r, sin_r, None, None, melt_g),
                        x,
                        use_reentrant=False,
                    )
                else:
                    out, k_out, v_out = layer.forward_full(x, cos_r, sin_r, None, None, melt_g)
                if in_core:
                    shared_kv[idx] = (k_out, v_out)
                return out
            k_sh, v_sh = shared_kv[idx]
            if use_checkpoint:
                out, _, _ = checkpoint(
                    lambda cur, ks, vs: layer.forward_full(cur, cos_r, sin_r, ks, vs, melt_g),
                    x,
                    k_sh,
                    v_sh,
                    use_reentrant=False,
                )
            else:
                out, _, _ = layer.forward_full(x, cos_r, sin_r, k_sh, v_sh, melt_g)
            return out

        # 1. Prelude [0..7]
        for idx in range(0, self.core_start):
            h = run_layer(idx, 0, h)

        # 2. Looped Core [8..23] x num_loops
        history: List[torch.Tensor] = [h]
        for lp in range(num_loops):
            if lp > 0:
                h = self._loop_attn_res_mix(history, lp)
            h = h + self.loop_step_embed[lp].unsqueeze(0)
            for idx in range(self.core_start, self.core_end):
                h = run_layer(idx, lp, h)
            h = self._cram_block(h)
            if self._wsp_active:
                h = h + (h @ self.wsp_down) @ self.wsp_up
            history.append(h)

        # 3. Coda [24..31]
        if len(history) > 1:
            h = self._loop_attn_res_mix(history, None)
        for idx in range(self.core_end, self.num_layers):
            h = run_layer(idx, 0, h)

        h_norm = _rmsnorm_zero(h, self.final_norm_w, self.eps)
        logits = F.linear(h_norm, self.embed_weight)
        return logits, h_norm


# ---------------------------------------------------------------------------
# Diverse Calibration + QAD + Held-Out Eval Dataset (100% Local & Domain-Exact)
# ---------------------------------------------------------------------------

def build_datasets(
    tokenizer: AutoTokenizer,
    n_calib: int = 64,
    calib_len: int = 512,
    n_train: int = 128,
    train_len: int = 384,
    n_eval: int = 16,
    eval_len: int = 384,
    omp_jsonl: Optional[Path] = None,
    omp_val_jsonl: Optional[Path] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Build disjoint calibration, QAD training, and held-out evaluation token sequences."""
    rng = random.Random(20260412)
    # 1. Real codebase + technical prose corpus (split cleanly into train/calib vs held-out eval files!)
    eval_files = [
        ROOT / "warp_engine" / "protocol.py",
        ROOT / "warp_engine" / "quic_transport.py",
        ROOT / "engine_opt" / "THEORY_4090_MOBILE.md",
        ROOT / "tests" / "test_warp_engine.py",
    ]
    train_files = [
        ROOT / "docs" / "TECHNICAL_REPORT.md",
        ROOT / "engine_opt" / "PLAN.md",
        ROOT / "warp_engine" / "model.py",
        ROOT / "warp_engine" / "server.py",
        ROOT / "warp_engine" / "fa4_sm89.py",
        ROOT / "warp_engine" / "csrc" / "warp_kernels.cu",
        ROOT / "lfm3_loop" / "models" / "looped_lfm3.py",
        ROOT / "lfm3_loop" / "models" / "cram.py",
        ROOT / "lfm3_loop" / "models" / "energy.py",
        ROOT / "lfm3_loop" / "training" / "trainer.py",
        ROOT / "lfm3_loop" / "harness" / "agent.py",
        ROOT / "scripts" / "export_warp_weights.py",
    ]

    def sample_chat_synthetic(idx: int, is_eval: bool) -> str:
        tag = "EVAL" if is_eval else "TRN"
        k1 = f"AGNT-{tag}-{1000 + (idx * 73) % 8999}"
        k2 = f"MID-{tag}-{2000 + (idx * 137) % 7999}"
        k3 = f"LATE-{tag}-{3000 + (idx * 251) % 6999}"
        mod_names = ["cache_manager", "kv_router", "prefix_store", "delta_commit", "warp_scheduler", "audio_bridge"]
        mod = mod_names[idx % len(mod_names)]
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous systems engineer operating on a Linux workstation. "
                    "Prefer concise technical responses, valid JSON tool calls when requested, and exact literal copying of identifiers and numbers."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Session audit keys: EARLY={k1}, MID={k2}, LATE={k3}.\n"
                    f"Inspect `warp_engine/{mod}.py`: line 142 throws `RuntimeError: invalid prefix_len={128 * (idx % 17 + 1)} > max_ctx` "
                    f"during warm restart after restoring recurrent DeltaNet snapshots. "
                    f"Return: (1) all three audit keys verbatim, (2) a minimal JSON `run_command` to inspect the regression, "
                    f"and (3) a 2-sentence root-cause summary + patch commit message."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"Audit keys: EARLY={k1}, MID={k2}, LATE={k3}.\n"
                    f"```json\n"
                    f"{{\"risk\": \"low\", \"action\": {{\"name\": \"run_command\", \"args\": {{\"cmd\": \"rg -n 'prefix_len|restore' warp_engine/{mod}.py\"}}}}}}\n"
                    f"```\n"
                    f"Root cause: warm snapshot restoration updated `cache.seq_len` without resetting the pending draft rollback window, causing an off-by-one boundary error on restart. "
                    f"Commit message: `fix({mod}): clamp restored prefix length before recurrent snapshot commit`."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Also write a clean Python helper `class LRUCache_{idx % 9}` with O(1) `get` and `put`, "
                    f"confirming exact audit key {k2} in the module docstring."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"```python\n"
                    f"\"\"\"O(1) LRU cache helper (audit {k2}).\"\"\"\n"
                    f"from collections import OrderedDict\n\n"
                    f"class LRUCache_{idx % 9}:\n"
                    f"    def __init__(self, capacity: int) -> None:\n"
                    f"        self.capacity = max(1, capacity)\n"
                    f"        self._data: OrderedDict[str, object] = OrderedDict()\n\n"
                    f"    def get(self, key: str, default=None):\n"
                    f"        if key not in self._data:\n"
                    f"            return default\n"
                    f"        self._data.move_to_end(key)\n"
                    f"        return self._data[key]\n\n"
                    f"    def put(self, key: str, value: object) -> None:\n"
                    f"        self._data[key] = value\n"
                    f"        self._data.move_to_end(key)\n"
                    f"        if len(self._data) > self.capacity:\n"
                    f"            self._data.popitem(last=False)\n"
                    f"```"
                ),
            },
        ]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

    def chunks_from_files(files: List[Path], seq_len: int, max_chunks: int) -> List[torch.Tensor]:
        all_ids: List[int] = []
        for fp in files:
            if fp.exists():
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                all_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        step = max(seq_len, (len(all_ids) - seq_len) // max(1, max_chunks))
        out: List[torch.Tensor] = []
        for off in range(0, max(1, len(all_ids) - seq_len), step):
            sl = all_ids[off : off + seq_len]
            if len(sl) == seq_len:
                out.append(torch.tensor(sl, dtype=torch.long))
            if len(out) >= max_chunks:
                break
        return out

    # Build eval set: 10 real held-out code/doc chunks + 6 held-out agentic chat/key sequences
    eval_seqs = chunks_from_files(eval_files, eval_len, 10)
    for i in range(n_eval - len(eval_seqs)):
        ids = tokenizer.encode(sample_chat_synthetic(1000 + i, is_eval=True), add_special_tokens=False)
        if len(ids) >= eval_len:
            ids = ids[:eval_len]
        eval_seqs.append(torch.tensor(ids, dtype=torch.long))

    # Build calib set: 44 real code/doc chunks + 20 agentic chat/key sequences
    calib_seqs = chunks_from_files(train_files, calib_len, 44)
    for i in range(n_calib - len(calib_seqs)):
        ids = tokenizer.encode(sample_chat_synthetic(i, is_eval=False), add_special_tokens=False)
        if len(ids) >= calib_len:
            ids = ids[:calib_len]
        calib_seqs.append(torch.tensor(ids, dtype=torch.long))
    rng.shuffle(calib_seqs)

    # Build Stage 2 QAD train set: 84 real code/doc chunks + 44 diverse agentic chat/key sequences
    train_seqs = chunks_from_files(train_files, train_len, 84)
    for i in range(n_train - len(train_seqs)):
        ids = tokenizer.encode(sample_chat_synthetic(200 + i, is_eval=False), add_special_tokens=False)
        if len(ids) >= train_len:
            ids = ids[:train_len]
        train_seqs.append(torch.tensor(ids, dtype=torch.long))

    def omp_chunks_from_jsonl(jsonl_path: Path, seq_len: int, max_chunks: int) -> List[torch.Tensor]:
        """Extract real OMP <think>/<tool_call>/code windows so GPTQ+QAD preserves agentic LoRA edits."""
        if not jsonl_path.exists() or max_chunks <= 0:
            return []
        recs = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(recs)
        out: List[torch.Tensor] = []
        im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
        asst_hdr = tokenizer.encode("assistant\n", add_special_tokens=False)
        for r in recs:
            try:
                ids = tokenizer.apply_chat_template(
                    r["messages"], tools=r.get("tools"), tokenize=True, add_generation_prompt=False
                )
                if not isinstance(ids, list):
                    ids = list(ids["input_ids"])
            except Exception:
                continue
            if len(ids) < seq_len:
                continue
            # Prefer windows starting near assistant turns (covering <think>, <tool_call>, Rust/WebGL2/JS writes)
            starts: List[int] = []
            for idx in range(0, len(ids) - seq_len, max(64, seq_len // 2)):
                if ids[idx] == im_start and ids[idx + 1 : idx + 1 + len(asst_hdr)] == asst_hdr:
                    starts.append(max(0, idx - 64))
            if not starts:
                starts = [max(0, len(ids) - seq_len)]
            rng.shuffle(starts)
            for st in starts[:3]:
                sl = ids[st : st + seq_len]
                if len(sl) == seq_len:
                    out.append(torch.tensor(sl, dtype=torch.long))
                if len(out) >= max_chunks:
                    return out
        return out

    if omp_jsonl is not None and omp_jsonl.exists():
        omp_calib = omp_chunks_from_jsonl(omp_jsonl, calib_len, n_calib // 2)
        omp_train = omp_chunks_from_jsonl(omp_jsonl, train_len, n_train // 2)
        if omp_calib:
            calib_seqs = calib_seqs[: n_calib - len(omp_calib)] + omp_calib
        if omp_train:
            train_seqs = train_seqs[: n_train - len(omp_train)] + omp_train
        val_src = omp_val_jsonl if (omp_val_jsonl is not None and omp_val_jsonl.exists()) else omp_jsonl
        omp_eval = omp_chunks_from_jsonl(val_src, eval_len, n_eval // 2)
        if omp_eval:
            eval_seqs = eval_seqs[: n_eval - len(omp_eval)] + omp_eval
        print(f"  [OMP-Aware QAD] mixed omp_calib={len(omp_calib)}, omp_train={len(omp_train)}, omp_eval={len(omp_eval)}", flush=True)

    rng.shuffle(calib_seqs)
    rng.shuffle(train_seqs)
    return calib_seqs, train_seqs, eval_seqs


# ---------------------------------------------------------------------------
# Teacher Target Caching & Held-Out Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def cache_teacher_targets(
    model: LoopedQwen35QADModel,
    seqs: List[torch.Tensor],
    num_loops: int,
    topk: int = 64,
) -> List[Dict[str, torch.Tensor]]:
    """Run frozen BF16 teacher and store compact CPU targets `(top_idx, top_logp, final_h)`."""
    targets: List[Dict[str, torch.Tensor]] = []
    for seq in seqs:
        logits, h_norm = model(seq.to(model.device), num_loops=num_loops, use_checkpoint=False)
        lf = logits.float()
        t_lse = torch.logsumexp(lf, dim=-1, keepdim=True)
        top_vals, top_idx = torch.topk(lf, k=topk, dim=-1)
        top_logp = top_vals - t_lse  # exact full-vocab teacher log-probs on top-K support!
        targets.append(
            {
                "ids": seq.cpu(),
                "top_idx": top_idx.to(torch.int32).cpu(),
                "top_logp": top_logp.to(torch.float16).cpu(),
                "final_h": h_norm.to(torch.bfloat16).cpu(),
                "num_loops": num_loops,
            }
        )
    return targets


@torch.no_grad()
def evaluate_vs_teacher(
    model: LoopedQwen35QADModel,
    eval_targets: List[Dict[str, torch.Tensor]],
) -> Tuple[float, float, float]:
    """Returns `(mean_kl, top1_match_pct, mean_cka_loss)` on held-out sequences."""
    kls: List[float] = []
    ckas: List[float] = []
    matches = 0
    total = 0
    for item in eval_targets:
        ids = item["ids"].to(model.device)
        t_idx = item["top_idx"].to(model.device, dtype=torch.long)
        t_logp = item["top_logp"].to(model.device, dtype=torch.float32)
        t_h = item["final_h"].to(model.device)
        logits, h_norm = model(ids, num_loops=int(item["num_loops"]), use_checkpoint=False)
        kl = topk_kl_distillation_loss(logits, t_idx, t_logp, temperature=1.0).item()
        cka = linear_cka_loss(h_norm, t_h).item()
        kls.append(kl)
        ckas.append(cka)
        s_top1 = logits.argmax(dim=-1)
        t_top1 = t_idx[:, 0]
        matches += int((s_top1 == t_top1).sum().item())
        total += int(ids.numel())
    return sum(kls) / len(kls), 100.0 * matches / max(1, total), sum(ckas) / len(ckas)


# ---------------------------------------------------------------------------
# Stage 1: Looped T=3 Hessian Accumulation + Block-128 Cholesky GPTQ
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1_looped_gptq(
    model: LoopedQwen35QADModel,
    calib_seqs: List[torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Accumulate true T=3 looped Hessians in 2 memory-safe halves and run block-128 Cholesky GPTQ."""
    t0 = time.perf_counter()
    gptq_deq: Dict[str, torch.Tensor] = {}
    gptq_scales: Dict[str, torch.Tensor] = {}

    # Split 32 layers into two 16-layer passes (< 16 GB VRAM total on RTX 5090!)
    for half_name, layer_range in [("layers 0..15", range(0, 16)), ("layers 16..31", range(16, 32))]:
        hessians: Dict[Tuple[int, str], torch.Tensor] = {}
        counts: Dict[Tuple[int, str], int] = {}
        hooks = []

        def make_hook(li: int, attr: str):
            def _hook(_mod, inp, _out):
                x = inp[0].detach().float()
                if x.ndim > 2:
                    x = x.reshape(-1, x.shape[-1])
                h_add = x.t() @ x
                key = (li, attr)
                if key not in hessians:
                    hessians[key] = h_add
                    counts[key] = x.shape[0]
                else:
                    hessians[key].add_(h_add)
                    counts[key] += x.shape[0]
            return _hook

        for li in layer_range:
            layer: _HybridLayer = model.layers[li]  # type: ignore[assignment]
            for attr, _ in layer.linear_names_and_keys():
                hooks.append(getattr(layer, attr).register_forward_hook(make_hook(li, attr)))

        # Run all calibration sequences through exact T=3 looped BF16 teacher!
        for si, seq in enumerate(calib_seqs):
            model(seq.to(model.device), num_loops=3, use_checkpoint=False)
            if (si + 1) % 16 == 0:
                print(f"  [Stage 1 {half_name}] calibrated {si + 1}/{len(calib_seqs)} T=3 seqs...", flush=True)

        for hk in hooks:
            hk.remove()

        # Run Cholesky GPTQ on every linear layer in this half!
        for li in layer_range:
            layer = model.layers[li]  # type: ignore[assignment]
            for attr, full_key in layer.linear_names_and_keys():
                key = (li, attr)
                H = hessians.pop(key)
                n_tok = max(1, counts.pop(key))
                H.mul_(2.0 / float(n_tok))
                mod = getattr(layer, attr)
                w_bf16 = mod.weight.data
                _, sc_fp32, w_deq = gptq_quantize_group128(w_bf16, H, group_size=128)
                gptq_deq[full_key] = w_deq.cpu()
                gptq_scales[full_key] = sc_fp32.cpu()
                del H
            if (li + 1) % 8 == 0:
                print(f"  [Stage 1] GPTQ quantized through layer {li} ({time.perf_counter() - t0:.1f}s)", flush=True)

        gc.collect()
        torch.cuda.empty_cache()

    return gptq_deq, gptq_scales


# ---------------------------------------------------------------------------
# Stage 2: End-to-End Looped T=3 (+ T=1) CKA-QAD
# ---------------------------------------------------------------------------

def run_stage2_cka_qad(
    model: LoopedQwen35QADModel,
    train_targets: List[Dict[str, torch.Tensor]],
    eval_t3: List[Dict[str, torch.Tensor]],
    eval_t1: List[Dict[str, torch.Tensor]],
    gptq_deq: Dict[str, torch.Tensor],
    gptq_scales: Dict[str, torch.Tensor],
    epochs: int = 2,
    grad_accum: int = 4,
    lr_weight: float = 1.5e-4,
    lr_scale: float = 1.5e-3,
    cka_weight: float = 0.25,
) -> Dict[str, object]:
    """Install QADGroup128Linear on all 128 projections and run end-to-end CKA-QAD."""
    t0 = time.perf_counter()

    # Replace all 128 linear projections with differentiable QADGroup128Linear initialized from Stage 1 GPTQ!
    weight_params: List[nn.Parameter] = []
    scale_params: List[nn.Parameter] = []
    qad_modules: Dict[str, QADGroup128Linear] = {}

    for li in range(model.num_layers):
        layer: _HybridLayer = model.layers[li]  # type: ignore[assignment]
        for attr, full_key in layer.linear_names_and_keys():
            qmod = QADGroup128Linear(
                gptq_deq[full_key].to(model.device),
                gptq_scales[full_key].to(model.device),
                group_size=128,
            )
            setattr(layer, attr, qmod)
            qad_modules[full_key] = qmod
            weight_params.append(qmod.weight)
            scale_params.append(qmod.log_scale)

    gc.collect()
    torch.cuda.empty_cache()

    # Verify Stage 1 GPTQ held-out metrics right before Step 0!
    gptq_kl3, gptq_top1_3, gptq_cka3 = evaluate_vs_teacher(model, eval_t3)
    gptq_kl1, gptq_top1_1, gptq_cka1 = evaluate_vs_teacher(model, eval_t1)
    print(
        f"[STAGE 1 GPTQ EVAL] T=3: KL={gptq_kl3:.4f} top1={gptq_top1_3:.2f}% CKA={gptq_cka3:.5f} | "
        f"T=1: KL={gptq_kl1:.4f} top1={gptq_top1_1:.2f}% CKA={gptq_cka1:.5f}",
        flush=True,
    )

    opt = _SimpleFactorizedAdafactor(
        [
            {"params": weight_params, "lr": lr_weight},
            {"params": scale_params, "lr": lr_scale},
        ],
        beta2=0.98,
        eps=1e-6,
        clip_threshold=1.0,
    )

    total_micro = epochs * len(train_targets)
    total_steps = max(1, total_micro // grad_accum)
    rng = random.Random(20260413)

    best_kl = gptq_kl3 + 0.35 * gptq_kl1
    best_packed: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        k: (q.export_packed()[0].cpu(), q.export_packed()[1].cpu()) for k, q in qad_modules.items()
    }
    best_metrics = {
        "t3_kl": gptq_kl3,
        "t3_top1": gptq_top1_3,
        "t3_cka": gptq_cka3,
        "t1_kl": gptq_kl1,
        "t1_top1": gptq_top1_1,
        "t1_cka": gptq_cka1,
        "step": 0,
    }

    step = 0
    micro = 0
    opt.zero_grad(set_to_none=True)
    running_kl = 0.0
    running_cka = 0.0

    for ep in range(epochs):
        order = list(range(len(train_targets)))
        rng.shuffle(order)
        for idx in order:
            item = train_targets[idx]
            ids = item["ids"].to(model.device)
            t_idx = item["top_idx"].to(model.device, dtype=torch.long)
            t_logp = item["top_logp"].to(model.device, dtype=torch.float32)
            t_h = item["final_h"].to(model.device)
            nl = int(item["num_loops"])

            logits, h_norm = model(ids, num_loops=nl, use_checkpoint=True)
            kl = topk_kl_distillation_loss(logits, t_idx, t_logp, temperature=1.0)
            cka = linear_cka_loss(h_norm, t_h)
            loss = (kl + cka_weight * cka) / float(grad_accum)
            loss.backward()

            running_kl += float(kl.item())
            running_cka += float(cka.item())
            micro += 1

            if micro % grad_accum == 0:
                step += 1
                # Cosine schedule with 10% warmup
                warmup = max(1, int(0.10 * total_steps))
                if step <= warmup:
                    mult = float(step) / float(warmup)
                else:
                    prog = float(step - warmup) / float(max(1, total_steps - warmup))
                    mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = lr_weight * mult
                opt.param_groups[1]["lr"] = lr_scale * mult

                opt.step()
                opt.zero_grad(set_to_none=True)

                if step % 10 == 0 or step == total_steps:
                    dt = time.perf_counter() - t0
                    peak_gb = torch.cuda.max_memory_allocated(model.device) / (1024**3)
                    print(
                        f"  [QAD step {step:3d}/{total_steps}] train_kl={running_kl / grad_accum:.4f} "
                        f"train_cka={running_cka / grad_accum:.5f} lr_w={opt.param_groups[0]['lr']:.2e} "
                        f"peak_vram={peak_gb:.2f}GB elapsed={dt:.1f}s",
                        flush=True,
                    )
                running_kl = 0.0
                running_cka = 0.0

                if step % 8 == 0 or step == total_steps:
                    ek3, et3, ec3 = evaluate_vs_teacher(model, eval_t3)
                    ek1, et1, ec1 = evaluate_vs_teacher(model, eval_t1)
                    score = ek3 + 0.35 * ek1
                    improved = score < best_kl
                    print(
                        f"  [EVAL step {step:3d}] T=3: KL={ek3:.4f} top1={et3:.2f}% CKA={ec3:.5f} | "
                        f"T=1: KL={ek1:.4f} top1={et1:.2f}% CKA={ec1:.5f} {'*BEST*' if improved else ''}",
                        flush=True,
                    )
                    if improved:
                        best_kl = score
                        best_metrics = {
                            "t3_kl": ek3,
                            "t3_top1": et3,
                            "t3_cka": ec3,
                            "t1_kl": ek1,
                            "t1_top1": et1,
                            "t1_cka": ec1,
                            "step": step,
                        }
                        best_packed = {
                            k: (q.export_packed()[0].cpu(), q.export_packed()[1].cpu()) for k, q in qad_modules.items()
                        }

    return {
        "gptq_t3_kl": gptq_kl3,
        "gptq_t3_top1": gptq_top1_3,
        "gptq_t3_cka": gptq_cka3,
        "gptq_t1_kl": gptq_kl1,
        "gptq_t1_top1": gptq_top1_1,
        "gptq_t1_cka": gptq_cka1,
        "best_metrics": best_metrics,
        "best_packed": best_packed,
        "stage2_s": time.perf_counter() - t0,
        "steps": step,
    }


# ---------------------------------------------------------------------------
# Export Drop-In `warp_w4a16_qad.safetensors`
# ---------------------------------------------------------------------------

def export_qad_bundle(
    best_packed: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    out_path: Path,
) -> float:
    """Build exact drop-in `warp_w4a16.safetensors`:
    - Takes ALL updated non-quantized FP32/BF16 tensors (norms, DeltaNet A_log/dt_bias/conv1d, loop_step_embed,
      shared_kv_gates, loop_attn_res, embed_tokens, cram, overrefusal) directly from `BUNDLE_DIR/warp_bf16.safetensors`.
    - Pulls FP8 `lm_head.weight_fp8`/`lm_head.scale_fp8` and FP8 `drafter.*`/`draft_lm_head.*` from
      `BUNDLE_DIR/warp_fp8.safetensors` (or `warp_bundle_run8_v2/warp_fp8.safetensors` if not yet generated).
    - Injects QAD-healed 4-bit group-128 weights + BF16 scales for all 128 target transformer projections.
    """
    out_sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(BUNDLE_DIR / "warp_bf16.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k in best_packed:
                continue
            out_sd[k] = f.get_tensor(k)

    fp8_src = BUNDLE_DIR / "warp_fp8.safetensors"
    if not fp8_src.exists():
        fp8_src = ROOT / "warp_bundle_run8_v2" / "warp_fp8.safetensors"
    if fp8_src.exists():
        with safe_open(str(fp8_src), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in ("lm_head.weight_fp8", "lm_head.scale_fp8") or k.startswith(("drafter.", "draft_lm_head.")):
                    out_sd[k] = f.get_tensor(k)

    # Inject QAD-healed INT4 packed weights + BF16 scales for all 128 target projections!
    for full_key, (q_packed, sc_bf16) in best_packed.items():
        out_sd[full_key] = q_packed.contiguous()
        out_sd[full_key + ".scale"] = sc_bf16.contiguous()

    save_file(out_sd, str(out_path))
    return out_path.stat().st_size / 1e9


def main() -> None:
    global BUNDLE_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", default=str(ROOT / "warp_bundle"))
    ap.add_argument("--out-path", default="")
    ap.add_argument("--results-out", default=str(ROOT / "engine_opt" / "results_qad_w4a16.json"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--omp-jsonl", default="")
    ap.add_argument("--omp-val-jsonl", default="")
    args = ap.parse_args()
    BUNDLE_DIR = Path(args.bundle_dir)

    t_all = time.perf_counter()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    meta = json.load(open(BUNDLE_DIR / "warp_meta.json"))
    tok_dir = BUNDLE_DIR / "tokenizer"
    tok_src = str(tok_dir) if tok_dir.exists() else meta["snapshot_path"]
    tokenizer = AutoTokenizer.from_pretrained(tok_src)

    print("=== 1. Building Local Calibration, QAD Training & Held-Out Eval Sets ===", flush=True)
    calib_seqs, train_seqs, eval_seqs = build_datasets(
        tokenizer,
        n_calib=64,
        calib_len=512,
        n_train=128,
        train_len=384,
        n_eval=16,
        eval_len=384,
        omp_jsonl=Path(args.omp_jsonl) if args.omp_jsonl else None,
        omp_val_jsonl=Path(args.omp_val_jsonl) if args.omp_val_jsonl else None,
    )
    print(f"  calib={len(calib_seqs)}x512, train={len(train_seqs)}x384, eval={len(eval_seqs)}x384", flush=True)

    print("=== 2. Loading BF16 Teacher (`warp_bf16.safetensors`) & Caching Frozen Targets ===", flush=True)
    t_teach = time.perf_counter()
    model = LoopedQwen35QADModel(BUNDLE_DIR, device)
    model.eval()
    eval_t3 = cache_teacher_targets(model, eval_seqs, num_loops=3, topk=64)
    eval_t1 = cache_teacher_targets(model, eval_seqs, num_loops=1, topk=64)
    # Train on ALL 128 sequences at T=3 + 32 diverse sequences at T=1 so BOTH T=3 and T=1 fast mode heal!
    train_t3 = cache_teacher_targets(model, train_seqs, num_loops=3, topk=64)
    train_t1 = cache_teacher_targets(model, train_seqs[:32], num_loops=1, topk=64)
    train_targets = train_t3 + train_t1
    print(f"  Cached {len(train_targets)} train targets + {len(eval_t3)}x2 eval targets in {time.perf_counter() - t_teach:.1f}s", flush=True)

    rtn_kl3 = rtn_top1_3 = rtn_cka3 = rtn_kl1 = rtn_top1_1 = rtn_cka1 = 0.0
    rtn_file = BUNDLE_DIR / "warp_w4a16.safetensors"
    if rtn_file.exists():
        print("=== 3. Measuring Baseline Naive RTN `warp_w4a16.safetensors` vs BF16 Teacher ===", flush=True)
        rtn_raw: Dict[str, torch.Tensor] = {}
        with safe_open(str(rtn_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("layers.") and (k.endswith(".weight") or k.endswith(".weight.scale")):
                    rtn_raw[k] = f.get_tensor(k)
        saved_bf16: Dict[str, torch.Tensor] = {}
        for li in range(model.num_layers):
            layer: _HybridLayer = model.layers[li]  # type: ignore[assignment]
            for attr, full_key in layer.linear_names_and_keys():
                mod = getattr(layer, attr)
                saved_bf16[full_key] = mod.weight.data.clone().cpu()
                w_rtn = unpack_int4_g128_bf16(
                    rtn_raw[full_key].to(device), rtn_raw[full_key + ".scale"].to(device), 128
                )
                mod.weight.data.copy_(w_rtn)
        rtn_kl3, rtn_top1_3, rtn_cka3 = evaluate_vs_teacher(model, eval_t3)
        rtn_kl1, rtn_top1_1, rtn_cka1 = evaluate_vs_teacher(model, eval_t1)
        print(
            f"[BASELINE RTN 4-BIT] T=3: KL={rtn_kl3:.4f} top1={rtn_top1_3:.2f}% CKA={rtn_cka3:.5f} | "
            f"T=1: KL={rtn_kl1:.4f} top1={rtn_top1_1:.2f}% CKA={rtn_cka1:.5f}",
            flush=True,
        )
        # Restore exact BF16 weights for Stage 1 Hessian calibration!
        for li in range(model.num_layers):
            layer = model.layers[li]  # type: ignore[assignment]
            for attr, full_key in layer.linear_names_and_keys():
                getattr(layer, attr).weight.data.copy_(saved_bf16[full_key].to(device))
        del rtn_raw, saved_bf16
        gc.collect()
        torch.cuda.empty_cache()

    print("=== 4. Stage 1: Looped T=3 Hessian-GPTQ (Block-128 Cholesky + Activation-Weighted MSE) ===", flush=True)
    t_s1 = time.perf_counter()
    gptq_deq, gptq_scales = run_stage1_looped_gptq(model, calib_seqs)
    s1_s = time.perf_counter() - t_s1
    print(f"  Stage 1 GPTQ complete in {s1_s:.1f}s", flush=True)

    print("=== 5. Stage 2: End-to-End T=3 (+ T=1) Looped CKA-QAD ===", flush=True)
    s2 = run_stage2_cka_qad(
        model,
        train_targets=train_targets,
        eval_t3=eval_t3,
        eval_t1=eval_t1,
        gptq_deq=gptq_deq,
        gptq_scales=gptq_scales,
        epochs=args.epochs,
        grad_accum=4,
        lr_weight=2.0e-3,   # Relative Adafactor lr: actual step = 2e-3 * rms(W) (~3e-5 on W, monotonic!)
        lr_scale=2.0e-4,    # Gentle relative scale tuning (~1e-3 on log_scale)
        cka_weight=0.25,
    )

    out_path = Path(args.out_path) if args.out_path else (BUNDLE_DIR / "warp_w4a16_qad.safetensors")
    print(f"=== 6. Exporting Drop-In `{out_path}` ===", flush=True)
    size_gb = export_qad_bundle(s2["best_packed"], out_path)  # type: ignore[arg-type]

    bm = s2["best_metrics"]  # type: ignore[assignment]
    summary = {
        "bundle_dir": str(BUNDLE_DIR),
        "rtn_baseline": {"t3_kl": round(rtn_kl3, 4), "t3_top1_pct": round(rtn_top1_3, 2), "t3_cka": round(rtn_cka3, 5),
                         "t1_kl": round(rtn_kl1, 4), "t1_top1_pct": round(rtn_top1_1, 2), "t1_cka": round(rtn_cka1, 5)},
        "stage1_gptq": {"t3_kl": round(float(s2["gptq_t3_kl"]), 4), "t3_top1_pct": round(float(s2["gptq_t3_top1"]), 2), "t3_cka": round(float(s2["gptq_t3_cka"]), 5),
                        "t1_kl": round(float(s2["gptq_t1_kl"]), 4), "t1_top1_pct": round(float(s2["gptq_t1_top1"]), 2), "t1_cka": round(float(s2["gptq_t1_cka"]), 5),
                        "time_s": round(s1_s, 1)},
        "stage2_cka_qad": {"t3_kl": round(float(bm["t3_kl"]), 4), "t3_top1_pct": round(float(bm["t3_top1"]), 2), "t3_cka": round(float(bm["t3_cka"]), 5),
                           "t1_kl": round(float(bm["t1_kl"]), 4), "t1_top1_pct": round(float(bm["t1_top1"]), 2), "t1_cka": round(float(bm["t1_cka"]), 5),
                           "best_step": int(bm["step"]), "total_steps": int(s2["steps"]), "time_s": round(float(s2["stage2_s"]), 1)},
        "out_path": str(out_path),
        "bundle_gb": round(size_gb, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        "total_time_s": round(time.perf_counter() - t_all, 1),
    }
    res_path = Path(args.results_out)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== QAD COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
