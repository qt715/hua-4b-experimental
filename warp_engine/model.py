"""Custom Warp-Speed CUDA Inference Engine for Looped Hybrid Qwen/Qwen3.5-4B + MMFlash (Run 7).

Supports:
  - Precision modes: `bf16` (exact lossless reference), `fp8` (W8A16 custom uint4 GEMV + Blackwell FP8 Tensor Cores),
    and `w4a16` (Group-128 INT4 custom uint4 GEMV).
  - KV Cache modes: `bf16` or `q8` (constant 4.55 GB @ 256K context across ANY loop depth T!).
  - Full Run 7 architecture: Prelude [0..7] -> T x Looped Core [8..23] (`LoopAttnRes` + Cross-Loop Shared-KV
    with MELT gate + per-loop isolated O(1) Gated DeltaNet states + `CRAM` + `EBT` + `WSP` + `OverRefusalOrthogonalizer`)
    -> Coda [24..31] -> Full 248K LM Head.
  - Persistent CUDA Graph capture for both M=1 decode (`T=1..5`) and M=K `MMFlash` speculative verify
    with zero-matmul GPU-driven DeltaNet/conv1d rollback commit.
  - Pruned 64K Draft LM Head for `FSCCS/Qwen3.5-4B-MMFlash` (3.8x smaller draft head, 100% lossless target verify).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from warp_engine.ops import load_warp_ext


@dataclass
class WarpGenerateResult:
    generated_ids: List[int]
    text: str
    prompt_tokens: int
    completion_tokens: int
    loops_executed: int
    ttft_s: float
    decode_s: float
    total_s: float
    decode_tok_s: float
    prefill_tok_s: float
    mean_accepted: float = 1.0
    target_steps: int = 0
    ebt_energies: List[float] = field(default_factory=list)
    cached_tokens: int = 0
    new_prompt_tokens: int = 0
    active_concepts: List[int] = field(default_factory=list)
    latent_thoughts_run: int = 0
    thinking_route: str = "direct"
    think_tokens_used: int = 0
    think_budget_hit: bool = False
    prob_uncertainty: float = 0.0
    prob_logit_uncertainty: float = 0.0
    prob_entropy: float = 0.0
    final_loop_mixture_active: bool = False


class WarpLinear:
    """Precision-aware fused linear layer dispatching custom uint4 GEMV (M<=4) and Tensor Cores (M>=5)."""

    def __init__(
        self,
        ext: Any,
        mode: str,
        weight: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        shared_dequant_buf: Optional[torch.Tensor] = None,
        col_scale: Optional[torch.Tensor] = None,
    ) -> None:
        self.ext = ext
        self.mode = mode  # "bf16", "fp8", "w4a16", "w3a16"
        self.weight = weight
        self.scale = scale
        self.col_scale = col_scale
        self._dequant_buf = shared_dequant_buf
        self.lora_a: Optional[torch.Tensor] = None
        self.lora_b: Optional[torch.Tensor] = None
        self.lora_scale: float = 1.0
        self.mopd_a: Optional[torch.Tensor] = None
        self.mopd_b: Optional[torch.Tensor] = None
        self.mopd_scale: float = 1.0

        if mode == "bf16":
            self.N, self.K = weight.shape
            self.w_t = weight.t()
        elif mode == "fp8":
            self.N, self.K = weight.shape
            self.w_u8 = weight.view(torch.uint8)
            self.w_fp8_t = weight.t()  # [K, N] column-major required by torch._scaled_mm
            self.scale_row = scale.contiguous()  # [N] fp32
            self.scale_col = scale.view(1, -1).contiguous()  # [1, N] fp32
            cc = torch.cuda.get_device_capability(weight.device)
            # Ada Lovelace (sm_89): PyTorch 2.11 CUTLASS rowwise _scaled_mm deadlocks on non-default streams!
            # Use native cuBLASLt scalar-scale _scaled_mm (M padded to 16) + 2us fused 2D FP32 scale epilogue!
            self._use_scalar_scaled_mm = (cc[0] == 8 and cc[1] == 9)
            self._one_scale = torch.tensor(1.0, device=weight.device, dtype=torch.float32) if self._use_scalar_scaled_mm else None
        elif mode == "w4a16":
            self.N = weight.shape[0]
            self.K = weight.shape[1] * 2
        elif mode == "w3a16":
            # weight: [N, n_u4, 4] int32 (Q3.2: 40 weights/uint4); scale: [N, n_grp] bf16 (Group-80)
            self.N = weight.shape[0]
            # Exact K is stored in col_scale length if provided, else inferred from layer shape
            self.K = int(col_scale.numel()) if col_scale is not None else int(weight.shape[1] * 40)
            if self.col_scale is None:
                self.col_scale = torch.ones((self.K,), device=weight.device, dtype=torch.bfloat16)
        else:
            raise ValueError(f"Unknown linear mode: {mode}")

    def set_lora_fa(self, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float) -> None:
        """Bind in-place CUDA-Graph-safe LoRA-FA tensors (`A [K, r]` frozen, `B [r, N]` updated in-place)."""
        self.lora_a = lora_a
        self.lora_b = lora_b
        self.lora_scale = float(scale)

    def set_mopd_lora(self, mopd_a: torch.Tensor, mopd_b: torch.Tensor, scale: float) -> None:
        """Bind permanent MOPD consolidated LoRA-FA tensors (`A [K, r]`, `B [r, N]`) unaffected by `/v1/learn/reset`."""
        self.mopd_a = mopd_a
        self.mopd_b = mopd_b
        self.mopd_scale = float(scale)

    def _apply_lora_inplace(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        if self.mopd_b is not None and self.mopd_a is not None:
            if x.shape[0] == 1 and self.mopd_a.shape[1] <= 16:
                self.ext.lora_fa_add_m1(x, self.mopd_a, self.mopd_b, res, self.mopd_scale)
            else:
                h_m = torch.mm(x, self.mopd_a)
                res.addmm_(h_m, self.mopd_b, beta=1.0, alpha=self.mopd_scale)
        if self.lora_b is not None and self.lora_a is not None:
            if x.shape[0] == 1 and self.lora_a.shape[1] <= 16:
                # Single-block 2us fused CUDA kernel (40x faster than 2 cuBLAS calls & CUDA-Graph safe!)
                self.ext.lora_fa_add_m1(x, self.lora_a, self.lora_b, res, self.lora_scale)
            else:
                h_low = torch.mm(x, self.lora_a)
                res.addmm_(h_low, self.lora_b, beta=1.0, alpha=self.lora_scale)
        return res

    def forward(
        self,
        x: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        x_fp8_buf: Optional[torch.Tensor] = None,
        x_scale_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        if self.mode == "bf16":
            if out is None:
                res = torch.mm(x, self.w_t)
            else:
                torch.mm(x, self.w_t, out=out)
                res = out
            return self._apply_lora_inplace(x, res)

        if self.mode == "fp8":
            if M == 1:
                if out is None:
                    out = torch.empty((M, self.N), device=x.device, dtype=torch.bfloat16)
                self.ext.fp8_gemv(x, self.w_u8, self.scale_row, out)
                return self._apply_lora_inplace(x, out)
            if self._use_scalar_scaled_mm:
                # Ada sm_89: native cuBLASLt scalar-scale _scaled_mm (M padded to multiple of 16) + 2us fused 2D scale!
                M_pad = ((M + 15) // 16) * 16
                if x_fp8_buf is None or x_fp8_buf.numel() < M_pad * self.K:
                    x8 = torch.zeros((M_pad, self.K), device=x.device, dtype=torch.float8_e4m3fn)
                else:
                    x8 = x_fp8_buf[: M_pad * self.K].view(M_pad, self.K)
                if x_scale_buf is None or x_scale_buf.numel() < M:
                    sx = torch.empty((M,), device=x.device, dtype=torch.float32)
                else:
                    sx = x_scale_buf[:M]
                self.ext.quant_fp8_rowwise(x, x8[:M].view(torch.uint8), sx)
                if M == M_pad:
                    if out is None:
                        out = torch.empty((M, self.N), device=x.device, dtype=torch.bfloat16)
                    torch._scaled_mm(
                        x8, self.w_fp8_t, scale_a=self._one_scale, scale_b=self._one_scale,
                        out_dtype=torch.bfloat16, use_fast_accum=True, out=out,
                    )
                    self.ext.scale_2d_bf16(out, sx, self.scale_row, out)
                    return self._apply_lora_inplace(x, out)
                o_pad = torch._scaled_mm(
                    x8, self.w_fp8_t, scale_a=self._one_scale, scale_b=self._one_scale,
                    out_dtype=torch.bfloat16, use_fast_accum=True,
                )
                if out is None:
                    out = torch.empty((M, self.N), device=x.device, dtype=torch.bfloat16)
                self.ext.scale_2d_bf16(o_pad[:M], sx, self.scale_row, out)
                return self._apply_lora_inplace(x, out)

            # Blackwell sm_120+ / Hopper: 3us fused rowwise quant + FP8 Tensor Core rowwise _scaled_mm!
            if x_fp8_buf is None or x_fp8_buf.numel() < M * self.K:
                x8 = torch.empty((M, self.K), device=x.device, dtype=torch.float8_e4m3fn)
            else:
                x8 = x_fp8_buf[: M * self.K].view(M, self.K)
            if x_scale_buf is None or x_scale_buf.numel() < M:
                sx = torch.empty((M, 1), device=x.device, dtype=torch.float32)
            else:
                sx = x_scale_buf[:M].view(M, 1)
            self.ext.quant_fp8_rowwise(x, x8.view(torch.uint8), sx.view(-1))
            if out is None:
                res = torch._scaled_mm(
                    x8, self.w_fp8_t, scale_a=sx, scale_b=self.scale_col, out_dtype=torch.bfloat16
                )
                return self._apply_lora_inplace(x, res)
            torch._scaled_mm(
                x8, self.w_fp8_t, scale_a=sx, scale_b=self.scale_col, out_dtype=torch.bfloat16, out=out
            )
            return self._apply_lora_inplace(x, out)

        if self.mode == "w3a16":
            if M == 1:
                if out is None:
                    out = torch.empty((M, self.N), device=x.device, dtype=torch.bfloat16)
                self.ext.w3a16_gemv_m1(x, self.weight, self.scale, self.col_scale, out)
                return self._apply_lora_inplace(x, out)
            assert self._dequant_buf is not None and self._dequant_buf.numel() >= self.N * self.K
            w_bf16 = self._dequant_buf[: self.N * self.K].view(self.N, self.K)
            self.ext.w3a16_dequant_bf16(self.weight, self.scale, self.col_scale, w_bf16)
            if out is None:
                res = torch.mm(x, w_bf16.t())
                return self._apply_lora_inplace(x, res)
            torch.mm(x, w_bf16.t(), out=out)
            return self._apply_lora_inplace(x, out)

        # w4a16
        if M <= 8:
            if out is None:
                out = torch.empty((M, self.N), device=x.device, dtype=torch.bfloat16)
            # M == 1 -> w4a16_g128_gemv_m1; 2 <= M <= 8 -> zero-barrier register W4A16 GEMM (1.8x-3.3x faster than cuBLAS!)
            self.ext.w4a16_gemv(x, self.weight, self.scale, out)
            return self._apply_lora_inplace(x, out)
        # M >= 9 (B=9..16 decode & prefill): fast fused dequant into 100MB scratch -> cuBLAS BF16 Tensor Cores!
        assert self._dequant_buf is not None and self._dequant_buf.numel() >= self.N * self.K
        w_bf16 = self._dequant_buf[: self.N * self.K].view(self.N, self.K)
        self.ext.w4a16_dequant_bf16(self.weight, self.scale, w_bf16)
        if out is None:
            res = torch.mm(x, w_bf16.t())
            return self._apply_lora_inplace(x, res)
        torch.mm(x, w_bf16.t(), out=out)
        return self._apply_lora_inplace(x, out)


class WarpSharedKVCache:
    """Static preallocated hybrid cache: 8 Shared-KV Full-Attn slots (BF16 or Q8) + isolated per-loop DeltaNet states."""

    def __init__(
        self,
        max_ctx: int,
        max_loops: int,
        kv_dtype: str,
        layer_types: List[str],
        core_start: int,
        core_end: int,
        device: torch.device,
        max_verify_k: int = 16,
    ) -> None:
        self.max_ctx = max_ctx
        self.max_loops = max_loops
        self.kv_dtype = kv_dtype  # "bf16" or "q8"
        self.device = device
        self.max_verify_k = max_verify_k

        # Map Full-Attention layer_idx -> slot 0..7 (ONLY 8 slots regardless of loop depth T!)
        self.full_attn_map: Dict[int, int] = {}
        for i, lt in enumerate(layer_types):
            if lt == "full_attention":
                self.full_attn_map[i] = len(self.full_attn_map)
        self.num_full_slots = len(self.full_attn_map)

        if kv_dtype == "bf16":
            self.k_cache = torch.zeros(
                (self.num_full_slots, max_ctx, 4, 256), device=device, dtype=torch.bfloat16
            )
            self.v_cache = torch.zeros(
                (self.num_full_slots, max_ctx, 4, 256), device=device, dtype=torch.bfloat16
            )
            self.k_scale = None
            self.v_scale = None
        elif kv_dtype == "q8":
            self.k_cache = torch.zeros(
                (self.num_full_slots, max_ctx, 4, 256), device=device, dtype=torch.int8
            )
            self.v_cache = torch.zeros(
                (self.num_full_slots, max_ctx, 4, 256), device=device, dtype=torch.int8
            )
            self.k_scale = torch.ones((self.num_full_slots, max_ctx, 4), device=device, dtype=torch.float32)
            self.v_scale = torch.ones((self.num_full_slots, max_ctx, 4), device=device, dtype=torch.float32)
        elif kv_dtype == "q4":
            # 4-Bit TurboQuant-KVarN Shared-KV: 2 nibbles/byte -> 2.15 GB + 0.07 GB scales = 2.22 GB @ 262K!
            self.k_cache = torch.zeros(
                (self.num_full_slots, max_ctx, 4, 128), device=device, dtype=torch.uint8
            )
            self.v_cache = torch.zeros(
                (self.num_full_slots, max_ctx, 4, 128), device=device, dtype=torch.uint8
            )
            self.k_scale = torch.ones((self.num_full_slots, max_ctx, 4), device=device, dtype=torch.float32)
            self.v_scale = torch.ones((self.num_full_slots, max_ctx, 4), device=device, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")

        # Map (layer_idx, loop_idx) -> DeltaNet state slot (isolated per loop in Core!)
        self.dn_map: Dict[Tuple[int, int], int] = {}
        for i, lt in enumerate(layer_types):
            if lt != "linear_attention":
                continue
            if core_start <= i < core_end:
                for lp in range(max_loops):
                    self.dn_map[(i, lp)] = len(self.dn_map)
            else:
                self.dn_map[(i, 0)] = len(self.dn_map)
        self.num_dn_slots = len(self.dn_map)

        # DeltaNet recurrent state [slots, 32, 128, 128] FP32 & conv state [slots, 8192, 4] BF16
        self.dn_state = torch.zeros(
            (self.num_dn_slots, 32, 128, 128), device=device, dtype=torch.float32
        )
        self.conv_state = torch.zeros(
            (self.num_dn_slots, 8192, 4), device=device, dtype=torch.bfloat16
        )

        # Zero-matmul speculative verify rollback buffers (only ~28 MB total for 48 slots!)
        self.saved_pre_conv = torch.empty(
            (self.num_dn_slots, max_verify_k, 8192), device=device, dtype=torch.bfloat16
        )
        self.saved_qkv_silu = torch.empty(
            (self.num_dn_slots, max_verify_k, 8192), device=device, dtype=torch.bfloat16
        )
        self.saved_ab = torch.empty(
            (self.num_dn_slots, max_verify_k, 64), device=device, dtype=torch.bfloat16
        )

        # Cached CRAM relaxed slots per loop [max_loops, 1, M, D]
        self.cram_slots: List[Optional[torch.Tensor]] = [None] * max_loops

        # Drafter KV cache for 5 MMFlash layers: sliding window capped at 4096 tokens (84 MB vs 5.37 GB @ 256K!)
        self.draft_max_ctx = min(max_ctx, 4096)
        self.draft_k = torch.zeros((5, self.draft_max_ctx, 8, 128), device=device, dtype=torch.bfloat16)
        self.draft_v = torch.zeros((5, self.draft_max_ctx, 8, 128), device=device, dtype=torch.bfloat16)
        self.draft_kv_len = 0

        # GPU scalar position counter (avoids CUDA Graph recapture as context grows!)
        self.pos_gpu = torch.zeros((1,), device=device, dtype=torch.int32)
        self.seq_len = 0

    def reset(self) -> None:
        self.dn_state.zero_()
        self.conv_state.zero_()
        self.cram_slots = [None] * self.max_loops
        self.draft_kv_len = 0
        self.pos_gpu.zero_()
        self.seq_len = 0


def _apply_rope_1d_bf16(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Exact 1D RoPE for MMFlash drafter: x [L, H, Dh], positions [L], inv_freq [Dh//2]."""
    Dh = x.size(-1)
    half = Dh // 2
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [L, Dh//2]
    cos = freqs.cos().to(x.dtype).unsqueeze(1)  # [L, 1, Dh//2]
    sin = freqs.sin().to(x.dtype).unsqueeze(1)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class WarpQwen35Engine:
    """Custom Warp-Speed CUDA Engine for Looped Hybrid Qwen/Qwen3.5-4B + MMFlash."""

    def __init__(
        self,
        bundle_dir: str = "./bundle",
        precision: str = "fp8",          # "bf16", "fp8", "w4a16"
        kv_dtype: str = "bf16",          # "bf16" or "q8"
        max_ctx: int = 32768,
        max_loops: int = 3,
        use_cuda_graph: bool = True,
        enable_overrefusal: bool = True,
        enable_cram: bool = True,
        enable_ebt: bool = True,
        enable_mmflash: bool = True,
        use_pruned_draft_head: bool = True,
        cpu_embed: bool = False,
        device: str = "cuda",
    ) -> None:
        t0 = time.perf_counter()
        self.bundle_dir = Path(bundle_dir)
        self.precision = precision
        self.kv_dtype = kv_dtype
        self.max_ctx = max_ctx
        self.max_loops = max_loops
        self.use_cuda_graph = use_cuda_graph
        self.enable_overrefusal = enable_overrefusal
        self.enable_cram = enable_cram
        self.enable_ebt = enable_ebt
        self.enable_mmflash = enable_mmflash
        self.use_pruned_draft_head = use_pruned_draft_head
        self.cpu_embed = cpu_embed
        self.device = torch.device(device)

        self.ext = load_warp_ext(verbose=False)
        self.meta = json.load(open(self.bundle_dir / "warp_meta.json"))
        self.tcfg = self.meta["text_config"]
        self.lcfg = self.meta["loop_config"]
        self.dcfg = self.meta["drafter_config"]

        self.hidden_size = int(self.tcfg["hidden_size"])
        self.inter_size = int(self.tcfg["intermediate_size"])
        self.num_layers = int(self.tcfg["num_hidden_layers"])
        self.vocab_size = int(self.tcfg["vocab_size"])
        self.eps = float(self.tcfg["rms_norm_eps"])
        self.layer_types: List[str] = list(self.tcfg["layer_types"])
        self.core_start = int(self.lcfg["core_start"])
        self.core_end = int(self.lcfg["core_end"])
        self.eos_token_id = int(self.tcfg["eos_token_id"])
        self.mask_token_id = int(self.dcfg["mask_token_id"])
        self.target_layer_ids = tuple(int(i) for i in self.dcfg["target_layer_ids"])

        # Tokenizer & Optional Real Qwen3.5 Vision Encoder (`warp_vision.safetensors`, ~0.67 GB BF16)
        tok_dir = self.bundle_dir / "tokenizer"
        tok_src = str(tok_dir) if tok_dir.exists() else self.meta["snapshot_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
        # Stop on BOTH <|im_end|> (248046) and <|endoftext|> (248044) so chat turns never bleed into fake user turns!
        self.stop_token_ids = {self.eos_token_id}
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.stop_token_ids.add(int(self.tokenizer.eos_token_id))
        for _st in ("<|im_end|>", "<|endoftext|>"):
            _sid = self.tokenizer.convert_tokens_to_ids(_st)
            if isinstance(_sid, int) and _sid >= 0:
                self.stop_token_ids.add(_sid)
        _im_start = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_start_token_id = int(_im_start) if isinstance(_im_start, int) and _im_start >= 0 else 248045
        _think_start = self.tokenizer.convert_tokens_to_ids("<think>")
        self._think_token_id = int(_think_start) if isinstance(_think_start, int) and _think_start >= 0 else 248068
        _think_end = self.tokenizer.convert_tokens_to_ids("</think>")
        self.think_end_token_id = int(_think_end) if isinstance(_think_end, int) and _think_end >= 0 else 248069
        _tool_start = self.tokenizer.convert_tokens_to_ids("<tool_call>")
        self.tool_call_token_id = int(_tool_start) if isinstance(_tool_start, int) and _tool_start >= 0 else 248058
        self.audio_start_token_id = int(self.tokenizer.convert_tokens_to_ids("<|audio_start|>") or 248070)
        self.audio_end_token_id = int(self.tokenizer.convert_tokens_to_ids("<|audio_end|>") or 248071)
        self.audio_token_id = int(self.tokenizer.convert_tokens_to_ids("<|audio_pad|>") or 248076)
        from warp_engine.sampling import SpecialTokenIds, ToolGrammarRegistry
        self.special_token_ids = SpecialTokenIds.from_tokenizer(self.tokenizer)
        self.tool_grammar_registry = ToolGrammarRegistry(self.tokenizer, vocab_size=self.vocab_size)
        self.processor = None
        self.vision_model = None
        self._vision_embed_cache: Dict[str, Tuple[torch.Tensor, Tuple[int, int, int]]] = {}
        self.image_token_id = int(self.meta.get("image_token_id", 248056))
        self.audio_tower = None
        self.ncm_pyramid = None
        self.latent_thought = None
        self.ncm_drafter_cond = None
        self.enable_ncm = False
        self.default_latent_thinking = False
        self._last_use_latent_thinking = False
        self._last_thinking_route = "direct"
        self._last_think_budget = 0
        vis_path = self.bundle_dir / "warp_vision.safetensors"
        if vis_path.exists() and "vision_config" in self.meta:
            try:
                from transformers import AutoProcessor
                from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
                from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

                self.processor = AutoProcessor.from_pretrained(tok_src)
                vcfg = Qwen3_5VisionConfig(**self.meta["vision_config"])
                vcfg._attn_implementation = "sdpa"
                vmod = Qwen3_5VisionModel(vcfg)
                vis_sd: Dict[str, torch.Tensor] = {}
                with safe_open(str(vis_path), framework="pt", device="cpu") as vf:
                    for vk in vf.keys():
                        vis_sd[vk] = vf.get_tensor(vk)
                vmod.load_state_dict(vis_sd, strict=True)
                self.vision_model = vmod.to(device=self.device, dtype=torch.bfloat16).eval()
                for p in self.vision_model.parameters():
                    p.requires_grad_(False)
                del vis_sd
            except Exception as exc:
                print(f"[WarpEngine] Vision encoder load skipped: {exc}", flush=True)

        # Optional Native Audio-to-Latent Omni Tower (`warp_audio_omni.safetensors`, ~203 MB BF16)
        aud_path = self.bundle_dir / "warp_audio_omni.safetensors"
        if aud_path.exists():
            try:
                from warp_engine.omni_audio import NativeOmniAudioTower

                self.audio_tower = NativeOmniAudioTower.load_safetensors(
                    aud_path, self.device, hidden_size=self.hidden_size
                )
            except Exception as exc:
                print(f"[WarpEngine] Native Omni Audio tower load skipped: {exc}", flush=True)

        # Optional Stanford NCM 3-Scale Concept Pyramid + CODI Silent Latent Thinking (`warp_ncm_pyramid.safetensors`, ~18 MB)
        ncm_path = self.bundle_dir / "warp_ncm_pyramid.safetensors"
        if ncm_path.exists():
            try:
                from warp_engine.ncm_pyramid import load_ncm_bundle

                self.ncm_pyramid, self.latent_thought, self.ncm_drafter_cond = load_ncm_bundle(
                    ncm_path, self.device, hidden_size=self.hidden_size
                )
                self.enable_ncm = True
                self.default_latent_thinking = True
            except Exception as exc:
                print(f"[WarpEngine] NCM Concept Pyramid load skipped: {exc}", flush=True)

        # Optional Final-Loop Mixture (arXiv:2612.04683, ~2.5 MB BF16, zero extra KV cache!)
        self.final_loop_mixture: Optional[Any] = None
        self.enable_final_loop_mixture: bool = False
        flm_path = self.bundle_dir / "warp_final_loop_mix.safetensors"
        if flm_path.exists():
            try:
                from warp_engine.final_loop_mixture import FinalLoopMixture

                self.final_loop_mixture = FinalLoopMixture.load_safetensors(flm_path, self.device)
                self.enable_final_loop_mixture = True
            except Exception as exc:
                print(f"[WarpEngine] Final-Loop Mixture load skipped: {exc}", flush=True)

        # Zero-Training ProbFormer Token Uncertainty Monitor (arXiv:2612.05810)
        from warp_engine.probformer import ProbFormerMonitor

        self.probformer = ProbFormerMonitor(escalate_threshold=0.42)
        self.mopd_enabled: bool = False

        # RoPE inverse frequencies
        # Target Full-Attn: partial_rotary_factor=0.25 -> rotary_dim=64 -> 32 freqs
        self.inv_freq = (
            1.0 / (10000000.0 ** (torch.arange(0, 64, 2, device=self.device, dtype=torch.float32) / 64.0))
        ).contiguous()
        # MMFlash Drafter: full 1D RoPE head_dim=128 -> 64 freqs
        self.draft_inv_freq = (
            1.0 / (10000000.0 ** (torch.arange(0, 128, 2, device=self.device, dtype=torch.float32) / 128.0))
        ).contiguous()

        # Load safetensors eagerly
        st_name = {
            "bf16": "warp_bf16.safetensors",
            "fp8": "warp_fp8.safetensors",
            "w4a16": "warp_w4a16.safetensors",
            "w34": "warp_w34_mixed.safetensors",
        }[precision]
        st_path = self.bundle_dir / st_name
        raw: Dict[str, torch.Tensor] = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)

        # Shared dequant scratch buffer for W4A16/W34 prefill M>16 (covers max layer 19456 x 2560 = 100 MB)
        self._dequant_buf = (
            torch.empty(20000 * 2560, device=self.device, dtype=torch.bfloat16)
            if precision in ("w4a16", "w34")
            else None
        )

        def to_gpu(k: str) -> torch.Tensor:
            return raw[k].to(self.device, non_blocking=True).contiguous()

        def make_linear(key: str, force_mode: Optional[str] = None) -> WarpLinear:
            w = raw[key].to(self.device, non_blocking=True).contiguous()
            sc_k = key + ".scale"
            cs_k = key + ".col_scale"
            if force_mode is not None:
                sc = raw[sc_k].to(self.device, non_blocking=True).contiguous() if sc_k in raw else None
                cs = raw[cs_k].to(self.device, non_blocking=True).contiguous() if cs_k in raw else None
                return WarpLinear(self.ext, force_mode, w, sc, self._dequant_buf, col_scale=cs)
            if precision == "bf16":
                return WarpLinear(self.ext, "bf16", w)
            if w.dtype == torch.float8_e4m3fn:
                return WarpLinear(self.ext, "fp8", w, to_gpu(sc_k))
            if w.dtype == torch.int32 and w.ndim == 3 and w.shape[-1] == 4:
                cs = to_gpu(cs_k) if cs_k in raw else None
                return WarpLinear(self.ext, "w3a16", w, to_gpu(sc_k), self._dequant_buf, col_scale=cs)
            if w.dtype == torch.uint8:
                return WarpLinear(self.ext, "w4a16", w, to_gpu(sc_k), self._dequant_buf)
            return WarpLinear(self.ext, "bf16", w)

        # Embeddings & LM Head
        if cpu_embed:
            self.embed_weight = raw["embed_tokens.weight"].pin_memory()
        else:
            self.embed_weight = to_gpu("embed_tokens.weight")

        if precision in ("fp8", "w4a16", "w34") and "lm_head.weight_fp8" in raw:
            self.lm_head = WarpLinear(
                self.ext, "fp8", to_gpu("lm_head.weight_fp8"), to_gpu("lm_head.scale_fp8")
            )
        else:
            self.lm_head = WarpLinear(
                self.ext, "bf16", self.embed_weight if not cpu_embed else to_gpu("embed_tokens.weight")
            )

        self.draft_vocab_ids = to_gpu("draft_lm_head.vocab_ids").long()
        self.draft_lm_head = make_linear("draft_lm_head.weight")
        self.final_norm_w = to_gpu("norm.weight")

        # Per-layer weights
        self.layers: List[Dict[str, Any]] = []
        for i, ltype in enumerate(self.layer_types):
            p = f"layers.{i}"
            ld: Dict[str, Any] = {
                "type": ltype,
                "in_norm": to_gpu(f"{p}.input_layernorm.weight"),
                "post_norm": to_gpu(f"{p}.post_attention_layernorm.weight"),
                "gate_up": make_linear(f"{p}.mlp.gate_up_proj.weight"),
                "down": make_linear(f"{p}.mlp.down_proj.weight"),
            }
            if ltype == "linear_attention":
                ld.update(
                    {
                        "in_proj_all": make_linear(f"{p}.linear_attn.in_proj_all.weight"),
                        "beta_bias": to_gpu(f"{p}.linear_attn.beta_bias"),
                        "conv_w": to_gpu(f"{p}.linear_attn.conv1d.weight"),
                        "A_log": to_gpu(f"{p}.linear_attn.A_log"),
                        "dt_bias": to_gpu(f"{p}.linear_attn.dt_bias"),
                        "gn_w": to_gpu(f"{p}.linear_attn.norm.weight"),
                        "out_proj": make_linear(f"{p}.linear_attn.out_proj.weight"),
                    }
                )
            else:
                ld.update(
                    {
                        "qkv": make_linear(f"{p}.self_attn.qkv_proj.weight"),
                        "o_proj": make_linear(f"{p}.self_attn.o_proj.weight"),
                        "q_norm": to_gpu(f"{p}.self_attn.q_norm.weight"),
                        "k_norm": to_gpu(f"{p}.self_attn.k_norm.weight"),
                    }
                )
            self.layers.append(ld)

        # LoopAttnRes + Shared-KV MELT gates + Loop Step Embed
        self.loop_step_embed = to_gpu("loop_step_embed.weight").to(torch.bfloat16)
        self.shared_kv_gates = torch.sigmoid(raw["shared_kv_gates"].float()).tolist()
        self.attn_res_ln_w = to_gpu("loop_attn_res.depth_norm.weight")
        self.attn_res_ln_b = to_gpu("loop_attn_res.depth_norm.bias")
        self.attn_res_loop_q = to_gpu("loop_attn_res.loop_queries")
        self.attn_res_loop_b = to_gpu("loop_attn_res.loop_depth_bias")
        self.attn_res_coda_q = to_gpu("loop_attn_res.coda_query")
        self.attn_res_coda_b = to_gpu("loop_attn_res.coda_depth_bias")
        self._init_coda_last_bias = 3.0

        # WSP steering adapter
        self.wsp_down = to_gpu("wsp_adapter.down").to(torch.bfloat16)
        self.wsp_up = to_gpu("wsp_adapter.up").to(torch.bfloat16)
        self._wsp_active = bool(self.wsp_down.abs().max().item() > 0 or self.wsp_up.abs().max().item() > 0)

        # OverRefusalOrthogonalizer (layers 12, 16, 20)
        self.overrefusal_layers = list(self.lcfg["overrefusal_layers"])
        self.overrefusal_strength = float(self.lcfg["overrefusal_strength"])
        self.overrefusal_dirs: Dict[int, torch.Tensor] = {}
        dirs_t = to_gpu("overrefusal_proj.proj_directions")
        mask_t = raw["overrefusal_proj.enabled_mask"].bool().tolist()
        for s_idx, l_idx in enumerate(self.overrefusal_layers):
            if s_idx < len(mask_t) and mask_t[s_idx]:
                self.overrefusal_dirs[l_idx] = dirs_t[s_idx].contiguous()

        # CRAM weights
        self.cram_slot_queries = to_gpu("cram.slot_queries")
        self.cram_obs_w = to_gpu("cram.obs_to_logits.weight")
        self.cram_obs_b = to_gpu("cram.obs_to_logits.bias")
        K_raw = to_gpu("cram.K_raw")
        self.cram_B = to_gpu("cram.B")
        self.cram_M, self.cram_C = int(self.cram_B.shape[0]), int(self.cram_B.shape[1])
        off_mask = torch.ones(self.cram_M, self.cram_C, self.cram_M, self.cram_C, device=self.device)
        for i in range(self.cram_M):
            off_mask[i, :, i, :] = 0.0
        self.cram_K_eff = (0.5 * (K_raw + K_raw.t())) * off_mask.reshape(self.cram_M * self.cram_C, self.cram_M * self.cram_C)
        self.cram_proto = to_gpu("cram.class_prototypes")
        self.cram_out_proj_w = to_gpu("cram.out_proj.weight")
        self.cram_out_norm_w = to_gpu("cram.out_norm.weight")
        self.cram_out_norm_b = to_gpu("cram.out_norm.bias")
        self.cram_res_scale = float(raw["cram.residual_scale"].item())

        # EBT Energy Head weights
        self.ebt_pool_w = to_gpu("energy_head.pool_query.weight")
        self.ebt_pool_b = to_gpu("energy_head.pool_query.bias")
        self.ebt_ln_w = to_gpu("energy_head.mlp.0.weight")
        self.ebt_ln_b = to_gpu("energy_head.mlp.0.bias")
        self.ebt_fc1_w = to_gpu("energy_head.mlp.1.weight")
        self.ebt_fc1_b = to_gpu("energy_head.mlp.1.bias")
        self.ebt_fc2_w = to_gpu("energy_head.mlp.3.weight")
        self.ebt_fc2_b = to_gpu("energy_head.mlp.3.bias")
        self.ebt_fc3_w = to_gpu("energy_head.mlp.5.weight")
        self.ebt_fc3_b = to_gpu("energy_head.mlp.5.bias")

        # FSCCS/Qwen3.5-4B-MMFlash 5-layer block-diffusion drafter
        self.draft_fc = make_linear("drafter.fc.weight")
        self.draft_hidden_norm = to_gpu("drafter.hidden_norm.weight")
        self.draft_final_norm = to_gpu("drafter.norm.weight")
        self.draft_layers: List[Dict[str, Any]] = []
        for di in range(5):
            dp = f"drafter.layers.{di}"
            self.draft_layers.append(
                {
                    "in_norm": to_gpu(f"{dp}.input_layernorm.weight"),
                    "post_norm": to_gpu(f"{dp}.post_attention_layernorm.weight"),
                    "qkv": make_linear(f"{dp}.self_attn.qkv_proj.weight"),
                    "o_proj": make_linear(f"{dp}.self_attn.o_proj.weight"),
                    "q_norm": to_gpu(f"{dp}.self_attn.q_norm.weight"),
                    "k_norm": to_gpu(f"{dp}.self_attn.k_norm.weight"),
                    "gate_up": make_linear(f"{dp}.mlp.gate_up_proj.weight"),
                    "down": make_linear(f"{dp}.mlp.down_proj.weight"),
                }
            )
        del raw

        # TurboQuant-KVarN 4-bit KV constants (deterministic Rademacher signs + 16-level Lloyd-Max codebook)
        from warp_engine.kvarn_kv import (
            LLOYD_MAX_4BIT_CENTROIDS,
            LLOYD_MAX_4BIT_THRESHOLDS,
            make_rademacher_signs,
        )
        self.q4_signs = make_rademacher_signs(256, seed=202604, device=self.device)
        self.q4_centroids = torch.tensor(LLOYD_MAX_4BIT_CENTROIDS, dtype=torch.float32, device=self.device)
        self.q4_thresholds = torch.tensor(LLOYD_MAX_4BIT_THRESHOLDS, dtype=torch.float32, device=self.device)

        # Allocate static Hybrid Shared-KV + DeltaNet Cache
        self.cache = WarpSharedKVCache(
            max_ctx=max_ctx,
            max_loops=max_loops,
            kv_dtype=kv_dtype,
            layer_types=self.layer_types,
            core_start=self.core_start,
            core_end=self.core_end,
            device=self.device,
        )

        # Pre-packed per-slot DeltaNet parameter tables for 2-kernel batched rollback commit!
        n_dn = self.cache.num_dn_slots
        self._dn_all_beta_bias = torch.zeros((n_dn, 32), device=self.device, dtype=torch.float32)
        self._dn_all_A_log = torch.zeros((n_dn, 32), device=self.device, dtype=torch.float32)
        self._dn_all_dt_bias = torch.zeros((n_dn, 32), device=self.device, dtype=torch.float32)
        for (l_idx, _lp), slot in self.cache.dn_map.items():
            self._dn_all_beta_bias[slot].copy_(self.layers[l_idx]["beta_bias"])
            self._dn_all_A_log[slot].copy_(self.layers[l_idx]["A_log"])
            self._dn_all_dt_bias[slot].copy_(self.layers[l_idx]["dt_bias"])
        self._active_dn_slots_by_loops: Dict[int, torch.Tensor] = {}
        for nl in range(1, max_loops + 1):
            slots = []
            for l_idx, lt in enumerate(self.layer_types):
                if lt != "linear_attention":
                    continue
                if self.core_start <= l_idx < self.core_end:
                    for lp in range(nl):
                        slots.append(self.cache.dn_map[(l_idx, lp)])
                else:
                    slots.append(self.cache.dn_map[(l_idx, 0)])
            self._active_dn_slots_by_loops[nl] = torch.tensor(slots, device=self.device, dtype=torch.int32)

        # Static workspace buffers for zero-allocation CUDA Graph execution (up to M=16!)
        # Auto-tune Split-KV splits for 4-KV-head GQA-packed FlashDecode (64 splits = 256 CTAs x 4 warps on 4090M 76 SMs; 128 on 5090 170 SMs!)
        self._max_k = 16
        sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        self._num_splits = 64 if sm_count <= 96 else 128
        self._ws = {
            "h_in": torch.empty((self._max_k, self.hidden_size), device=self.device, dtype=torch.bfloat16),
            "norm": torch.empty((self._max_k, self.hidden_size), device=self.device, dtype=torch.bfloat16),
            "in_all": torch.empty((self._max_k, 12352), device=self.device, dtype=torch.bfloat16),
            "qkv_silu": torch.empty((self._max_k, 8192), device=self.device, dtype=torch.bfloat16),
            "core_out": torch.empty((self._max_k, 32, 128), device=self.device, dtype=torch.bfloat16),
            "gn_out": torch.empty((self._max_k, 4096), device=self.device, dtype=torch.bfloat16),
            "proj_out": torch.empty((self._max_k, self.hidden_size), device=self.device, dtype=torch.bfloat16),
            "qkv_fa": torch.empty((self._max_k, 10240), device=self.device, dtype=torch.bfloat16),
            "q_fa": torch.empty((self._max_k, 16, 256), device=self.device, dtype=torch.bfloat16),
            "gate_fa": torch.empty((self._max_k, 16, 256), device=self.device, dtype=torch.bfloat16),
            "melt_k": torch.empty((self._max_k, 4, 256), device=self.device, dtype=torch.bfloat16),
            "melt_v": torch.empty((self._max_k, 4, 256), device=self.device, dtype=torch.bfloat16),
            "fa_out": torch.empty((self._max_k, 16, 256), device=self.device, dtype=torch.bfloat16),
            "po": torch.empty((self._max_k, 16, self._num_splits, 256), device=self.device, dtype=torch.float32),
            "pm": torch.empty((self._max_k, 16, self._num_splits), device=self.device, dtype=torch.float32),
            "pl": torch.empty((self._max_k, 16, self._num_splits), device=self.device, dtype=torch.float32),
            "gate_up": torch.empty((self._max_k, 2 * self.inter_size), device=self.device, dtype=torch.bfloat16),
            "swiglu": torch.empty((self._max_k, self.inter_size), device=self.device, dtype=torch.bfloat16),
            "x_fp8": torch.zeros(self._max_k * 12800, device=self.device, dtype=torch.float8_e4m3fn),
            "x_sc": torch.empty(self._max_k, device=self.device, dtype=torch.float32),
            "logits": torch.empty((self._max_k, self.vocab_size), device=self.device, dtype=torch.bfloat16),
            "cram_slots_static": torch.zeros((max_loops, self.cram_M, self.hidden_size), device=self.device, dtype=torch.float32),
            "cap_hiddens": torch.empty((len(self.target_layer_ids), self._max_k, self.hidden_size), device=self.device, dtype=torch.bfloat16),
            "draft_ids": torch.empty((self._max_k,), device=self.device, dtype=torch.int64),
            "n_acc_gpu": torch.zeros((1,), device=self.device, dtype=torch.int32),
            "out_tokens": torch.zeros((self._max_k,), device=self.device, dtype=torch.int64),
            "mega_bar": torch.zeros((4,), device=self.device, dtype=torch.int32),
            "h_coda_last": torch.empty((1, self.hidden_size), device=self.device, dtype=torch.bfloat16),
            "h_prev_loop": torch.empty((1, self.hidden_size), device=self.device, dtype=torch.bfloat16),
            "logits_branch1": torch.empty((1, self.vocab_size), device=self.device, dtype=torch.bfloat16),
            "ncm_last_ids": torch.zeros((max_loops,), device=self.device, dtype=torch.int64),
        }
        # Optional Permanent MOPD Multi-Domain Consolidated Coda Adapter (`warp_mopd_lora.safetensors`, ~1.4 MB BF16)
        mopd_path = self.bundle_dir / "warp_mopd_lora.safetensors"
        if mopd_path.exists():
            try:
                with safe_open(str(mopd_path), framework="pt", device="cpu") as mf:
                    m_meta = mf.metadata() or {}
                    m_scale = float(m_meta.get("scale", "1.0"))
                    loaded_m = 0
                    for l_idx in range(self.core_end, self.num_layers):
                        ka, kb = f"layer_{l_idx}.lora_a", f"layer_{l_idx}.lora_b"
                        if ka in mf.keys() and kb in mf.keys():
                            la = mf.get_tensor(ka).to(device=self.device, dtype=torch.bfloat16).contiguous()
                            lb = mf.get_tensor(kb).to(device=self.device, dtype=torch.bfloat16).contiguous()
                            self.layers[l_idx]["down"].set_mopd_lora(la, lb, m_scale)
                            loaded_m += 1
                    self.mopd_enabled = loaded_m > 0
            except Exception as exc:
                print(f"[WarpEngine] MOPD adapter load skipped: {exc}", flush=True)
        # Optional Hua-GQA-QSA-v13 Micro-Block Sparse Attention Sidecar (`warp_qsa.safetensors`, 17.7 MB BF16)
        self.qsa_enabled: bool = False
        self.qsa_layers: Dict[int, Dict[str, torch.Tensor]] = {}
        self.qsa_block_size: int = 4
        self.qsa_sink_tokens: int = 64
        self.qsa_local_tokens: int = 128
        self.qsa_top_k_blocks: int = int(os.environ.get("WARP_QSA_TOP_K", "256"))
        self.qsa_min_ctx: int = int(os.environ.get("WARP_QSA_MIN_CTX", "2048"))
        qsa_path = self.bundle_dir / "warp_qsa.safetensors"
        if qsa_path.exists() and os.environ.get("WARP_DISABLE_QSA", "0") != "1":
            try:
                with safe_open(str(qsa_path), framework="pt", device="cpu") as qf:
                    q_meta = qf.metadata() or {}
                    self.qsa_block_size = int(q_meta.get("block_size", "4"))
                    self.qsa_sink_tokens = int(q_meta.get("sink_tokens", "64"))
                    self.qsa_local_tokens = int(q_meta.get("local_tokens", "128"))
                    q_keys = set(qf.keys())
                    for l_idx in self.cache.full_attn_map.keys():
                        pfx = f"{l_idx}."
                        if f"{pfx}w_q_idx" not in q_keys:
                            continue
                        self.qsa_layers[l_idx] = {
                            "w_q_idx": qf.get_tensor(f"{pfx}w_q_idx").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "w_k_idx": qf.get_tensor(f"{pfx}w_k_idx").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "w_head_w": qf.get_tensor(f"{pfx}w_head_w").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "b_head_w": qf.get_tensor(f"{pfx}b_head_w").to(device=self.device, dtype=torch.float32).contiguous(),
                            "q_idx_norm": qf.get_tensor(f"{pfx}q_idx_norm").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "k_idx_norm": qf.get_tensor(f"{pfx}k_idx_norm").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "q_pool": qf.get_tensor(f"{pfx}q_pool").to(device=self.device, dtype=torch.float32).contiguous(),
                            "q_lora_A": qf.get_tensor(f"{pfx}q_lora_A").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "q_lora_B": qf.get_tensor(f"{pfx}q_lora_B").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "o_lora_A": qf.get_tensor(f"{pfx}o_lora_A").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                            "o_lora_B": qf.get_tensor(f"{pfx}o_lora_B").to(device=self.device, dtype=torch.bfloat16).contiguous(),
                        }
                    self.qsa_enabled = len(self.qsa_layers) == self.cache.num_full_slots
            except Exception as exc:
                print(f"[WarpEngine] QSA sidecar load skipped: {exc}", flush=True)
        self._eot_ids = self.tokenizer.encode("</think>\n\n", add_special_tokens=False)
        self._eot_emb_const = self._embed(torch.tensor(self._eot_ids, device=self.device, dtype=torch.long)).detach()

        # Captured CUDA Graphs keyed by (num_loops, M, mode)
        self._decode_graphs: Dict[Tuple[int, int, str], torch.cuda.CUDAGraph] = {}
        # Hybrid Prefix Cache: tracks exact live KV+DeltaNet+Conv1d token sequence + up to 2 O(1) recurrent snapshots (~188 MB each)
        self._cached_tokens: List[int] = []
        self._cached_loops: int = 0
        self._prefix_snapshots: List[Dict[str, Any]] = []
        self.load_time_s = time.perf_counter() - t0
        torch.cuda.synchronize()

    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.cpu_embed:
            return self.embed_weight[token_ids.cpu()].to(self.device, non_blocking=True)
        return F.embedding(token_ids, self.embed_weight)

    @torch.no_grad()
    @torch.no_grad()
    def _encode_single_image_fast(self, raw_b: bytes) -> Tuple[torch.Tensor, int, str]:
        """Fast GPU patchifier + SDPA ViT + SHA-256 LRU embedding cache (`cos = 1.000000` vs HF!)."""
        import hashlib
        import io
        import numpy as np
        from PIL import Image

        digest = hashlib.sha256(raw_b).hexdigest()
        cached = self._vision_embed_cache.get(digest)
        if cached is not None:
            v_emb, n_toks = cached
            return v_emb, n_toks, digest

        # Auto-detect native 3D video container bytes (MP4/MOV/WebM/MKV/AVI) -> spatiotemporal tubes!
        is_vid = (
            (len(raw_b) >= 12 and raw_b[4:8] == b"ftyp")
            or raw_b[:4] == b"\x1a\x45\xdf\xa3"
            or (len(raw_b) >= 12 and raw_b[:4] == b"RIFF" and raw_b[8:12] == b"AVI ")
        )
        if is_vid:
            return self._encode_video_fast(raw_b, digest)

        im = Image.open(io.BytesIO(raw_b)).convert("RGB")
        if max(im.size) > 1280:
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)

        ip = self.processor.image_processor
        patch_size = int(getattr(ip, "patch_size", 16))
        merge_size = int(getattr(ip, "merge_size", 2))
        temporal_patch_size = int(getattr(ip, "temporal_patch_size", 2))
        mean = tuple(getattr(ip, "image_mean", (0.5, 0.5, 0.5)))
        std = tuple(getattr(ip, "image_std", (0.5, 0.5, 0.5)))

        w, h = im.size
        factor = patch_size * merge_size
        rh = max(factor, round(h / factor) * factor)
        rw = max(factor, round(w / factor) * factor)

        arr = torch.from_numpy(np.array(im, copy=True)).to(device=self.device, dtype=torch.float32)
        x = arr.permute(2, 0, 1).unsqueeze(0) / 255.0
        if h != rh or w != rw:
            x = F.interpolate(x, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        m_t = torch.tensor(mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        s_t = torch.tensor(std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        x = (x - m_t) / s_t
        patches = x.repeat(temporal_patch_size, 1, 1, 1)
        grid_t = patches.shape[0] // temporal_patch_size
        grid_h = rh // patch_size
        grid_w = rw // patch_size
        patches = patches.view(
            grid_t, temporal_patch_size, 3,
            grid_h // merge_size, merge_size, patch_size,
            grid_w // merge_size, merge_size, patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        pv = patches.view(grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size).to(torch.bfloat16)
        gthw = torch.tensor([[grid_t, grid_h, grid_w]], device=self.device, dtype=torch.long)

        v_out = self.vision_model(pv, grid_thw=gthw)
        v_emb = (
            v_out.pooler_output
            if hasattr(v_out, "pooler_output") and v_out.pooler_output is not None
            else (v_out[0] if isinstance(v_out, tuple) else v_out)
        ).detach().to(torch.bfloat16).contiguous()
        n_toks = int(v_emb.shape[0])

        # Maintain bounded 16-image LRU cache (< ~40 MB total GPU RAM!)
        if len(self._vision_embed_cache) >= 16:
            self._vision_embed_cache.pop(next(iter(self._vision_embed_cache)))
        self._vision_embed_cache[digest] = (v_emb, n_toks)
        return v_emb, n_toks, digest

    @torch.no_grad()
    def _encode_video_fast(
        self,
        raw_b: bytes,
        digest: str,
        num_frames: int = 16,
        frame_size: int = 352,
    ) -> Tuple[torch.Tensor, int, str]:
        """Native 3D spatiotemporal video encoding (`temporal_patch_size=2`, `grid_t = num_frames // 2`).
        Decodes evenly-spaced RGB frames in-memory via PyAV (with ffmpeg fallback) and feeds ONE native
        3D tube tensor into `Qwen3_5VisionModel(pv, grid_thw=[[grid_t, grid_h, grid_w]])`!
        """
        import numpy as np

        ip = self.processor.image_processor
        patch_size = int(getattr(ip, "patch_size", 16))
        merge_size = int(getattr(ip, "merge_size", 2))
        temporal_patch_size = int(getattr(ip, "temporal_patch_size", 2))
        mean = tuple(getattr(ip, "image_mean", (0.5, 0.5, 0.5)))
        std = tuple(getattr(ip, "image_std", (0.5, 0.5, 0.5)))
        factor = patch_size * merge_size
        side = max(factor, (frame_size // factor) * factor)

        frames_np: List[np.ndarray] = []
        try:
            import av

            with av.open(io.BytesIO(raw_b)) as container:
                vstream = container.streams.video[0]
                all_f = []
                for frame in container.decode(vstream):
                    all_f.append(frame)
                if all_f:
                    idxs = np.linspace(0, len(all_f) - 1, num=num_frames).round().astype(int)
                    for idx in idxs:
                        im = all_f[int(idx)].to_image().convert("RGB").resize((side, side))
                        frames_np.append(np.array(im, copy=True))
        except Exception:
            frames_np = []

        if not frames_np:
            # Clean ffmpeg fallback if PyAV unavailable on host
            import os, subprocess, tempfile

            tmp_p = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                    tf.write(raw_b)
                    tmp_p = tf.name
                # Probe duration, sample num_frames evenly
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", tmp_p],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10,
                )
                dur = max(0.5, float(probe.stdout.decode().strip() or "4.0"))
                fps = max(0.25, num_frames / dur)
                proc = subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", tmp_p,
                        "-vf", f"fps={fps:.4f},scale={side}:{side}",
                        "-vframes", str(num_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=25, check=True,
                )
                fbytes = side * side * 3
                n_got = len(proc.stdout) // fbytes
                for i in range(n_got):
                    arr = np.frombuffer(proc.stdout[i * fbytes : (i + 1) * fbytes], dtype=np.uint8).reshape(side, side, 3)
                    frames_np.append(arr.copy())
            finally:
                if tmp_p and os.path.exists(tmp_p):
                    try:
                        os.unlink(tmp_p)
                    except Exception:
                        pass

        if not frames_np:
            frames_np = [np.zeros((side, side, 3), dtype=np.uint8) for _ in range(temporal_patch_size)]
        # Ensure frame count is an even multiple of temporal_patch_size
        while len(frames_np) % temporal_patch_size != 0:
            frames_np.append(frames_np[-1])

        arr_t = torch.from_numpy(np.stack(frames_np, axis=0)).to(device=self.device, dtype=torch.float32)  # [T, H, W, 3]
        x = arr_t.permute(0, 3, 1, 2) / 255.0  # [T, 3, H, W]
        m_t = torch.tensor(mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        s_t = torch.tensor(std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        x = (x - m_t) / s_t

        grid_t = x.shape[0] // temporal_patch_size
        grid_h = side // patch_size
        grid_w = side // patch_size
        patches = x.view(
            grid_t, temporal_patch_size, 3,
            grid_h // merge_size, merge_size, patch_size,
            grid_w // merge_size, merge_size, patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        pv = patches.view(grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size).to(torch.bfloat16)
        gthw = torch.tensor([[grid_t, grid_h, grid_w]], device=self.device, dtype=torch.long)

        v_out = self.vision_model(pv, grid_thw=gthw)
        v_emb = (
            v_out.pooler_output
            if hasattr(v_out, "pooler_output") and v_out.pooler_output is not None
            else (v_out[0] if isinstance(v_out, tuple) else v_out)
        ).detach().to(torch.bfloat16).contiguous()
        n_toks = int(v_emb.shape[0])

        if len(self._vision_embed_cache) >= 16:
            self._vision_embed_cache.pop(next(iter(self._vision_embed_cache)))
        self._vision_embed_cache[digest] = (v_emb, n_toks)
        return v_emb, n_toks, digest

    @torch.no_grad()
    def prepare_multimodal_inputs(
        self,
        msgs: List[Dict[str, Any]],
        vision_bytes_list: Optional[List[bytes]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        audio_chunks_list: Optional[List[Any]] = None,
        use_latent_thinking: Optional[bool] = None,
    ) -> Tuple[List[int], Optional[torch.Tensor], bool]:
        """Tokenize messages + fast GPU `Qwen3_5VisionModel` + Native `12.5 Hz` `AuT` Audio-to-Latent + CODI Latent Mode.

        Returns `(prompt_ids_or_cache_key_ids, inputs_embeds_or_None, prompt_starts_in_think)`.
        """
        ct_kw = dict(chat_template_kwargs or {})
        if tools:
            ct_kw["tools"] = tools

        # Hybrid Adaptive Thinking Router (`adaptive` default when NCM+CODI loaded!):
        # Routine turns -> Silent Latent NCM (`latent=4`, 0 verbal <think>, 1.7-3.5x faster).
        # Tool errors, visual critiques, or complex algorithmic/AoC prompts -> Budgeted Verbal `<think>` + NCM!
        thinking_mode = str(ct_kw.pop("thinking_mode", "")).strip().lower()
        explicit_budget = int(ct_kw.pop("think_budget", 0) or 0)
        explicit_et = "enable_thinking" in ct_kw

        def _should_escalate_adaptive(in_msgs: List[Dict[str, Any]]) -> Tuple[bool, str]:
            if not in_msgs:
                return False, "routine"
            err_markers = (
                '"ok": false', '"valid": false', '"passed": false', '"error":',
                'error[', 'error:', 'fatal error:', 'undefined reference', 'segmentation fault',
                'failed', 'traceback', 'exception', 'hard_fails', 'critique ruthlessly',
                'not valid json', 'mismatch', 'wrong answer', 'assertionerror', 'bad_links',
                'fail ', 'could not compile',
            )
            # Only escalate on tool/user errors in the MOST RECENT 2 messages (prevents staying stuck in slow verbal mode
            # forever after an old resolved error in long multi-turn coding sessions!)
            for m in in_msgs[-2:]:
                role = str(m.get("role", ""))
                c = m.get("content", "")
                txt = c if isinstance(c, str) else " ".join(
                    str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text"
                )
                low = txt.lower()
                if role in ("tool", "user") and any(mk in low for mk in err_markers):
                    return True, "error_or_critique"
            # For pure reasoning / puzzle prompts (non-tool or first turn), escalate on explicit algorithmic markers.
            # Inside active multi-turn tool sessions (len > 3 with tools), keep routine build/edit/inspect turns in fast
            # adaptive_latent (`0` verbal tokens, 80+ tok/s) so the agent gets 4-5x more compile/profile iterations!
            if tools and len(in_msgs) > 3:
                return False, "routine"
            last_u = ""
            for m in reversed(in_msgs):
                if m.get("role") == "user":
                    c = m.get("content", "")
                    last_u = c if isinstance(c, str) else " ".join(
                        str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text"
                    )
                    break
            lu_low = last_u.lower()
            algo_markers = (
                "advent of code", "part 1", "part 2", "puzzle input", "algorithm",
                "dynamic programming", "shortest path", "solve this", "write a python",
                "step by step", "debug", "refactor", "comfyui", "workflow",
            )
            if (not tools and len(last_u) >= 520) or (len(last_u) >= 160 and any(ak in lu_low for ak in algo_markers)):
                return True, "complex_reasoning"
            return False, "routine"

        think_budget = explicit_budget
        if thinking_mode == "latent_ncm":
            do_latent = self.latent_thought is not None
            ct_kw["enable_thinking"] = True
            route = "latent_ncm" if do_latent else "verbal"
        elif thinking_mode == "verbal":
            do_latent = False
            ct_kw["enable_thinking"] = True
            route = "verbal"
            if think_budget <= 0:
                think_budget = 768
        elif thinking_mode in ("none", "off", "direct"):
            do_latent = False
            ct_kw["enable_thinking"] = False
            route = "direct"
        elif use_latent_thinking is not None:
            do_latent = bool(use_latent_thinking) and (self.latent_thought is not None)
            if do_latent:
                ct_kw["enable_thinking"] = True
            route = "latent_ncm" if do_latent else ("verbal" if ct_kw.get("enable_thinking") else "direct")
        elif (thinking_mode == "adaptive" or not explicit_et) and self.default_latent_thinking and self.latent_thought is not None:
            escalate, reason = _should_escalate_adaptive(msgs)
            ct_kw["enable_thinking"] = True
            if escalate:
                do_latent = False
                route = f"adaptive_verbal({reason})"
                if think_budget <= 0:
                    think_budget = 768
            else:
                do_latent = True
                route = "adaptive_latent"
        else:
            do_latent = False
            route = "verbal" if ct_kw.get("enable_thinking") else "direct"
            if route == "verbal" and think_budget <= 0:
                think_budget = 1024
        self._last_use_latent_thinking = do_latent
        self._last_thinking_route = route
        self._last_think_budget = think_budget

        # Normalize OpenAI `tool_calls[].function.arguments` (JSON string -> dict required by Qwen3.5 Jinja `|items`!)
        # and `developer` role -> `system` so multi-turn tool calls never throw Jinja TypeError!
        def _clean_msgs_for_qwen(in_msgs: List[Dict[str, Any]], flatten_lists: bool) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for m in in_msgs:
                fm = dict(m)
                if fm.get("role") == "developer":
                    fm["role"] = "system"
                if fm.get("tool_calls"):
                    norm_tcs = []
                    for tc in fm["tool_calls"]:
                        tc_c = dict(tc)
                        fn = dict(tc_c.get("function") or {})
                        args = fn.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                parsed = json.loads(args)
                                fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn["arguments"] = {"raw": args} if args.strip() else {}
                        elif not isinstance(args, dict):
                            fn["arguments"] = {}
                        tc_c["function"] = fn
                        norm_tcs.append(tc_c)
                    fm["tool_calls"] = norm_tcs
                if flatten_lists and isinstance(fm.get("content"), list):
                    fm["content"] = "\n".join(
                        str(p.get("text", "[image]")) if isinstance(p, dict) else str(p) for p in fm["content"]
                    )
                if fm.get("content") is None:
                    fm["content"] = ""
                out.append(fm)
            return out

        has_vis = bool(vision_bytes_list and self.vision_model is not None and self.processor is not None)
        has_aud = bool(audio_chunks_list and self.audio_tower is not None)

        if has_vis or has_aud:
            vis_embeds: List[torch.Tensor] = []
            vis_counts: List[int] = []
            vis_digests: List[str] = []
            if has_vis and vision_bytes_list:
                for raw_b in vision_bytes_list:
                    ve, nt, dg = self._encode_single_image_fast(raw_b)
                    vis_embeds.append(ve)
                    vis_counts.append(nt)
                    vis_digests.append(dg)

            aud_embeds: List[torch.Tensor] = []
            aud_counts: List[int] = []
            aud_digests: List[str] = []
            if has_aud and audio_chunks_list:
                for item in audio_chunks_list:
                    if isinstance(item, tuple) and len(item) == 2:
                        a_meta, a_raw = item
                        if isinstance(a_meta, (bytes, bytearray)) and not isinstance(a_raw, (bytes, bytearray)):
                            # Handle Binary QUIC `(payload_bytes, AudioChunkSpec)` ordering!
                            a_raw, a_meta = a_meta, a_raw
                        sr = int(getattr(a_meta, "sample_rate", a_meta.get("sample_rate", 16000) if isinstance(a_meta, dict) else 16000))
                    else:
                        a_raw, sr = item, 16000
                    ae, nt, dg = self.audio_tower.encode_audio_bytes(bytes(a_raw), sample_rate=sr)
                    aud_embeds.append(ae)
                    aud_counts.append(nt)
                    aud_digests.append(dg)

            proc_msgs = _clean_msgs_for_qwen(msgs, flatten_lists=not has_vis)
            if has_vis:
                img_count = sum(
                    1
                    for m in proc_msgs
                    if isinstance(m.get("content"), list)
                    for p in m["content"]
                    if isinstance(p, dict) and p.get("type") == "image"
                )
                if img_count < len(vis_embeds) and proc_msgs:
                    last = dict(proc_msgs[-1])
                    c = last.get("content", "")
                    extra = [{"type": "image"} for _ in range(len(vis_embeds) - img_count)]
                    if isinstance(c, list):
                        last["content"] = extra + list(c)
                    else:
                        last["content"] = extra + [{"type": "text", "text": str(c)}]
                    proc_msgs[-1] = last

            tpl_obj = self.processor if (has_vis and self.processor is not None) else self.tokenizer
            try:
                chat = tpl_obj.apply_chat_template(
                    proc_msgs, tokenize=False, add_generation_prompt=True, **ct_kw
                )
            except TypeError:
                ct_fallback = {k: v for k, v in ct_kw.items() if k != "enable_thinking"}
                chat = tpl_obj.apply_chat_template(
                    proc_msgs, tokenize=False, add_generation_prompt=True, **ct_fallback
                )

            # Expand each `<|image_pad|>` marker to exact `n_toks`
            if has_vis:
                img_tok_str = getattr(self.processor, "image_token", "<|image_pad|>")
                for nt in vis_counts:
                    chat = chat.replace(img_tok_str, "<|__WARP_IMG_PLACEHOLDER__|>" * nt, 1)
                chat = chat.replace("<|__WARP_IMG_PLACEHOLDER__|>", img_tok_str)

            # Ensure & expand each `<|audio_start|><|audio_pad|><|audio_end|>` marker to exact `T_12.5hz + 2` slots!
            if has_aud:
                aud_marker = "<|audio_start|><|audio_pad|><|audio_end|>"
                missing_aud = len(aud_counts) - chat.count(aud_marker)
                if missing_aud > 0:
                    # Inject right after the final `<|im_start|>user\n` so audio aligns naturally with user turn
                    u_tag = "<|im_start|>user\n"
                    pos_u = chat.rfind(u_tag)
                    inj = (aud_marker + "\n") * missing_aud
                    if pos_u >= 0:
                        ins_at = pos_u + len(u_tag)
                        chat = chat[:ins_at] + inj + chat[ins_at:]
                    else:
                        chat = inj + chat
                for nt in aud_counts:
                    n_inner = max(0, nt - 2)
                    exp_s = "<|audio_start|>" + ("<|__WARP_AUD_PLACEHOLDER__|>" * n_inner) + "<|audio_end|>"
                    chat = chat.replace(aud_marker, exp_s, 1)
                chat = chat.replace("<|__WARP_AUD_PLACEHOLDER__|>", "<|audio_pad|>")

            raw_ids = self.tokenizer.encode(chat, add_special_tokens=False)
            ids_t = torch.tensor(raw_ids, device=self.device, dtype=torch.long)
            h = self._embed(ids_t).clone()

            # Splice Vision embeddings in-place
            if has_vis and vis_embeds:
                v_cat = torch.cat(vis_embeds, dim=0)
                mask = ids_t == self.image_token_id
                n_slots = int(mask.sum().item())
                if n_slots > 0 and v_cat.shape[0] >= n_slots:
                    h[mask] = v_cat[:n_slots].to(h.dtype)

            # Splice Native 12.5 Hz AuT Audio embeddings (`[audio_bos, h_0..h_{T-1}, audio_eos]`) in-place!
            if has_aud and aud_embeds:
                a_idx = 0
                pos_i = 0
                L_raw = len(raw_ids)
                while pos_i < L_raw and a_idx < len(aud_embeds):
                    if raw_ids[pos_i] == self.audio_start_token_id:
                        nt = aud_counts[a_idx]
                        if pos_i + nt <= L_raw:
                            h[pos_i : pos_i + nt] = aud_embeds[a_idx].to(h.dtype)
                            pos_i += nt
                            a_idx += 1
                            continue
                    pos_i += 1

            # Build collision-free multimodal cache key IDs for BOTH Vision & Audio!
            cache_ids = list(raw_ids)
            if has_vis and vis_digests:
                img_idx = 0
                patch_off = 0
                cur_base = -((int(vis_digests[0][:12], 16) & 0x0FFFFFFF) + 1000)
                for pos_i, tid in enumerate(cache_ids):
                    if tid == self.image_token_id:
                        cache_ids[pos_i] = cur_base - patch_off
                        patch_off += 1
                        if img_idx < len(vis_counts) and patch_off >= vis_counts[img_idx]:
                            img_idx += 1
                            patch_off = 0
                            if img_idx < len(vis_digests):
                                cur_base = -((int(vis_digests[img_idx][:12], 16) & 0x0FFFFFFF) + 1000)
            if has_aud and aud_digests:
                a_idx = 0
                pos_i = 0
                L_raw = len(cache_ids)
                while pos_i < L_raw and a_idx < len(aud_counts):
                    if cache_ids[pos_i] == self.audio_start_token_id:
                        nt = aud_counts[a_idx]
                        a_base = -((int(aud_digests[a_idx][:12], 16) & 0x0FFFFFFF) + 0x30000000)
                        for off in range(min(nt, L_raw - pos_i)):
                            cache_ids[pos_i + off] = a_base - off
                        pos_i += nt
                        a_idx += 1
                        continue
                    pos_i += 1

            # When Silent Latent Thinking is active, outputs start directly at Answer Token 1 (NOT verbal <think>!)
            starts_in_think = False if do_latent else chat.rstrip().endswith("<think>")
            return cache_ids, h, starts_in_think

        # Text-only path: flatten any remaining list content safely
        flat_msgs = _clean_msgs_for_qwen(msgs, flatten_lists=True)
        try:
            chat = self.tokenizer.apply_chat_template(
                flat_msgs, tokenize=False, add_generation_prompt=True, **ct_kw
            )
        except TypeError:
            ct_fallback = {k: v for k, v in ct_kw.items() if k != "enable_thinking"}
            chat = self.tokenizer.apply_chat_template(
                flat_msgs, tokenize=False, add_generation_prompt=True, **ct_fallback
            )
        starts_in_think = False if do_latent else chat.rstrip().endswith("<think>")
        return self.tokenizer.encode(chat), None, starts_in_think

    def _loop_attn_res_mix(self, history: List[torch.Tensor], loop_idx: Optional[int]) -> torch.Tensor:
        depth = len(history)
        if depth == 1:
            return history[0]
        H = torch.stack(history, dim=0)  # [depth, L, D]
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

    def _cram_prefill(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Hopfield-Tank CRAM relaxation during prefill -> returns (h_out, slot_vecs [16, D])."""
        hf = h.float()  # [L, D]
        q = self.cram_slot_queries  # [16, D]
        attn = F.softmax((q @ hf.t()) / math.sqrt(self.hidden_size), dim=-1)  # [16, L]
        slot_ctx = attn @ hf  # [16, D]
        total_bias = F.linear(slot_ctx, self.cram_obs_w, self.cram_obs_b) + self.cram_B  # [16, 8]
        logits = total_bias.clone()
        probs = F.softmax(logits, dim=-1)
        for _ in range(12):
            neg_grad = (probs.reshape(1, -1) @ self.cram_K_eff).reshape(self.cram_M, self.cram_C) + total_bias
            logits = logits + 0.35 * neg_grad
            probs = F.softmax(logits, dim=-1)
        slot_vecs = torch.einsum("mc,mcd->md", probs, self.cram_proto)  # [16, D]
        return self._cram_readout(h, slot_vecs), slot_vecs

    def _cram_readout(self, h: torch.Tensor, slot_vecs: torch.Tensor) -> torch.Tensor:
        """Strictly causal O(M) CRAM slot readout (CUDA-Graph safe!)."""
        hf = h.float()
        read_attn = F.softmax((hf @ slot_vecs.t()) / math.sqrt(self.hidden_size), dim=-1)  # [L, 16]
        delta_h = read_attn @ slot_vecs
        delta_h = F.linear(delta_h, self.cram_out_proj_w)
        delta_h = F.layer_norm(delta_h, (self.hidden_size,), self.cram_out_norm_w, self.cram_out_norm_b, 1e-5)
        return h + (self.cram_res_scale * delta_h).to(torch.bfloat16)

    def _ebt_score(self, h: torch.Tensor) -> float:
        hf = h.float()
        w = F.softmax(F.linear(hf, self.ebt_pool_w, self.ebt_pool_b).squeeze(-1), dim=0)
        pooled = torch.cat([w @ hf, hf[-1]], dim=-1)
        x = F.layer_norm(pooled, (self.hidden_size * 2,), self.ebt_ln_w, self.ebt_ln_b, 1e-5)
        x = F.silu(F.linear(x, self.ebt_fc1_w, self.ebt_fc1_b))
        x = F.silu(F.linear(x, self.ebt_fc2_w, self.ebt_fc2_b))
        return float(F.linear(x, self.ebt_fc3_w, self.ebt_fc3_b).item())

    # ------------------------------------------------------------------
    # Single-Step / K-Step CUDA-Graphable Forward Body
    # ------------------------------------------------------------------

    def _step_body(
        self,
        h: torch.Tensor,         # [M, D] BF16 (in-place modified)
        num_loops: int,
        M: int,
        update_dn_state: bool,   # True for M=1 decode, False for M=K speculative verify (saves for rollback commit!)
        capture_for_draft: bool,
    ) -> None:
        ws = self._ws
        norm = ws["norm"][:M]
        in_all = ws["in_all"][:M]
        qkv_silu = ws["qkv_silu"][:M]
        core_out = ws["core_out"][:M]
        gn_out = ws["gn_out"][:M]
        proj_out = ws["proj_out"][:M]
        qkv_fa = ws["qkv_fa"][:M]
        q_fa = ws["q_fa"][:M]
        gate_fa = ws["gate_fa"][:M]
        melt_k = ws["melt_k"][:M]
        melt_v = ws["melt_v"][:M]
        fa_out = ws["fa_out"][:M]
        po, pm, pl = ws["po"][:M], ws["pm"][:M], ws["pl"][:M]
        gate_up = ws["gate_up"][:M]
        swiglu = ws["swiglu"][:M]
        x_fp8 = ws["x_fp8"]
        x_sc = ws["x_sc"]
        pos_gpu = self.cache.pos_gpu
        cap_idx_map = {lid: ci for ci, lid in enumerate(self.target_layer_ids)}

        def run_layer(l_idx: int, loop_idx: int, cur_h: torch.Tensor, readonly: bool = False) -> torch.Tensor:
            layer = self.layers[l_idx]
            self.ext.rmsnorm_zero(cur_h, layer["in_norm"], norm, self.eps)
            eff_upd_dn = update_dn_state and (not readonly)

            if layer["type"] == "linear_attention":
                slot = self.cache.dn_map[(l_idx, loop_idx if self.core_start <= l_idx < self.core_end else 0)]
                layer["in_proj_all"].forward(norm, out=in_all, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                self.ext.causal_conv1d_silu_step(
                    in_all, self.cache.conv_state[slot], layer["conv_w"], qkv_silu, eff_upd_dn
                )
                self.ext.deltanet_recurrent_step(
                    qkv_silu,
                    in_all,
                    layer["beta_bias"],
                    layer["A_log"],
                    layer["dt_bias"],
                    self.cache.dn_state[slot],
                    core_out,
                    eff_upd_dn,
                )
                if (not update_dn_state) and (not readonly):
                    # Save lightweight pre-conv & post-conv vectors for exact zero-matmul n_acc commit!
                    self.cache.saved_pre_conv[slot, :M].copy_(in_all[:, :8192])
                    self.cache.saved_qkv_silu[slot, :M].copy_(qkv_silu)
                    self.cache.saved_ab[slot, :M].copy_(in_all[:, 12288:12352])
                self.ext.rmsnorm_gated(core_out, in_all, layer["gn_w"], gn_out, self.eps)
                layer["out_proj"].forward(gn_out, out=proj_out, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
            else:
                f_slot = self.cache.full_attn_map[l_idx]
                write_kv = (not readonly) and ((loop_idx == 0) or not (self.core_start <= l_idx < self.core_end))
                melt_g = self.shared_kv_gates[min(loop_idx, len(self.shared_kv_gates) - 1)]
                layer["qkv"].forward(norm, out=qkv_fa, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                if self.kv_dtype == "bf16":
                    self.ext.qkv_rope_kvwrite_bf16(
                        qkv_fa, layer["q_norm"], layer["k_norm"], self.inv_freq, pos_gpu,
                        q_fa, gate_fa, self.cache.k_cache[f_slot], self.cache.v_cache[f_slot],
                        melt_k, melt_v, melt_g, write_kv, self.eps,
                    )
                    self.ext.flash_decode_bf16(
                        q_fa, self.cache.k_cache[f_slot], self.cache.v_cache[f_slot],
                        melt_k, melt_v, gate_fa, pos_gpu, po, pm, pl, fa_out, not write_kv,
                    )
                elif self.kv_dtype == "q4":
                    self.ext.qkv_rope_kvwrite_q4(
                        qkv_fa, layer["q_norm"], layer["k_norm"], self.inv_freq, self.q4_signs, pos_gpu,
                        q_fa, gate_fa,
                        self.cache.k_cache[f_slot], self.cache.k_scale[f_slot],
                        self.cache.v_cache[f_slot], self.cache.v_scale[f_slot],
                        melt_k, melt_v, melt_g, write_kv, self.eps,
                    )
                    self.ext.flash_decode_q4(
                        q_fa,
                        self.cache.k_cache[f_slot], self.cache.k_scale[f_slot],
                        self.cache.v_cache[f_slot], self.cache.v_scale[f_slot],
                        melt_k, melt_v, gate_fa, self.q4_signs, pos_gpu, po, pm, pl, fa_out, not write_kv,
                    )
                else:
                    self.ext.qkv_rope_kvwrite_q8(
                        qkv_fa, layer["q_norm"], layer["k_norm"], self.inv_freq, pos_gpu,
                        q_fa, gate_fa,
                        self.cache.k_cache[f_slot], self.cache.k_scale[f_slot],
                        self.cache.v_cache[f_slot], self.cache.v_scale[f_slot],
                        melt_k, melt_v, melt_g, write_kv, self.eps,
                    )
                    self.ext.flash_decode_q8(
                        q_fa,
                        self.cache.k_cache[f_slot], self.cache.k_scale[f_slot],
                        self.cache.v_cache[f_slot], self.cache.v_scale[f_slot],
                        melt_k, melt_v, gate_fa, pos_gpu, po, pm, pl, fa_out, not write_kv,
                    )
                layer["o_proj"].forward(fa_out.view(M, 4096), out=proj_out, x_fp8_buf=x_fp8, x_scale_buf=x_sc)

            # High-Occupancy Zero-Barrier Fused W3A16 / W4A16 MLP!
            if M == 1 and layer["gate_up"].mode == "w3a16" and layer["down"].mode == "w3a16":
                self.ext.w3a16_mlp_fused_m1(
                    proj_out,
                    cur_h,
                    layer["post_norm"],
                    layer["gate_up"].weight,
                    layer["gate_up"].scale,
                    layer["gate_up"].col_scale,
                    layer["down"].weight,
                    layer["down"].scale,
                    layer["down"].col_scale,
                    norm,
                    swiglu,
                    self.eps,
                )
                if layer["down"].mopd_b is not None and layer["down"].mopd_a is not None:
                    self.ext.lora_fa_add_m1(
                        swiglu, layer["down"].mopd_a, layer["down"].mopd_b, cur_h, layer["down"].mopd_scale
                    )
                if layer["down"].lora_b is not None and layer["down"].lora_a is not None:
                    self.ext.lora_fa_add_m1(
                        swiglu, layer["down"].lora_a, layer["down"].lora_b, cur_h, layer["down"].lora_scale
                    )
            elif M == 1 and layer["gate_up"].mode == "w4a16" and layer["down"].mode == "w4a16":
                self.ext.w4a16_mlp_fused_m1(
                    proj_out,
                    cur_h,
                    layer["post_norm"],
                    layer["gate_up"].weight,
                    layer["gate_up"].scale,
                    layer["down"].weight,
                    layer["down"].scale,
                    norm,
                    swiglu,
                    self.eps,
                )
                if layer["down"].mopd_b is not None and layer["down"].mopd_a is not None:
                    self.ext.lora_fa_add_m1(
                        swiglu, layer["down"].mopd_a, layer["down"].mopd_b, cur_h, layer["down"].mopd_scale
                    )
                if layer["down"].lora_b is not None and layer["down"].lora_a is not None:
                    self.ext.lora_fa_add_m1(
                        swiglu, layer["down"].lora_a, layer["down"].lora_b, cur_h, layer["down"].lora_scale
                    )
            else:
                # Fused residual add + post_attention_layernorm!
                self.ext.add_rmsnorm_zero(proj_out, cur_h, layer["post_norm"], norm, self.eps)
                layer["gate_up"].forward(norm, out=gate_up, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                self.ext.swiglu(gate_up, swiglu)
                layer["down"].forward(swiglu, out=proj_out, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                cur_h.add_(proj_out)

            # Caution-Preserving OverRefusalOrthogonalizer on layers 12, 16, 20
            if self.enable_overrefusal and l_idx in self.overrefusal_dirs:
                self.ext.overrefusal_project(cur_h, self.overrefusal_dirs[l_idx], self.overrefusal_strength)

            if capture_for_draft and l_idx in cap_idx_map:
                ws["cap_hiddens"][cap_idx_map[l_idx], :M].copy_(cur_h)
            return cur_h

        # 1. Prelude [0..7]
        for idx in range(0, self.core_start):
            h = run_layer(idx, 0, h)

        # 2. Looped Core [8..23] x num_loops + 3-Scale NCM Concept Pyramid + Optional Final-Loop Mixture (CUDA-Graph safe!)
        history: List[torch.Tensor] = [h.clone()]
        ncm_res: Optional[torch.Tensor] = None
        use_flm = bool(M == 1 and self.enable_final_loop_mixture and self.final_loop_mixture is not None and num_loops >= 2)
        flm_log_pi: Optional[torch.Tensor] = None

        for lp in range(num_loops):
            if lp > 0:
                h = self._loop_attn_res_mix(history, lp)
            if M == 1 and lp == num_loops - 1:
                ws["h_prev_loop"].copy_(h)
            if use_flm and lp == num_loops - 1:
                # Final-Loop Mixture (arXiv:2612.04683): Run Specialist Branch 1 FIRST in read-only mode
                # (exact pre-step DeltaNet/KV states, ZERO extra KV cache!), then Generalist Branch 0 mutates state cleanly!
                h_branches, flm_log_pi = self.final_loop_mixture.make_branches(h)
                h_b1 = h_branches[1] + self.loop_step_embed[lp].unsqueeze(0)
                for idx in range(self.core_start, self.core_end):
                    h_b1 = run_layer(idx, lp, h_b1, readonly=True)
                if self.enable_cram:
                    h_b1 = self._cram_readout(h_b1, ws["cram_slots_static"][lp])
                if self._wsp_active:
                    h_b1 = h_b1 + (h_b1 @ self.wsp_down) @ self.wsp_up
                if self.enable_ncm and self.ncm_pyramid is not None:
                    h_b1, _, _, _ = self.ncm_pyramid.infer_scale(lp, h_b1, ncm_res)
                hist_b1 = history + [h_b1]
                h_b1 = self._loop_attn_res_mix(hist_b1, None)
                for idx in range(self.core_end, self.num_layers):
                    h_b1 = run_layer(idx, 0, h_b1, readonly=True)
                self.ext.rmsnorm_zero(h_b1, self.final_norm_w, norm, self.eps)
                self.lm_head.forward(norm, out=ws["logits_branch1"][:1], x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                h = h_branches[0]

            h = h + self.loop_step_embed[lp].unsqueeze(0)
            for idx in range(self.core_start, self.core_end):
                h = run_layer(idx, lp, h)
            if self.enable_cram:
                h = self._cram_readout(h, ws["cram_slots_static"][lp])
            if self._wsp_active:
                h = h + (h @ self.wsp_down) @ self.wsp_up
            if self.enable_ncm and self.ncm_pyramid is not None:
                h, ncm_res, ncm_ids, _ = self.ncm_pyramid.infer_scale(lp, h, ncm_res)
                if M == 1:
                    ws["ncm_last_ids"][lp].copy_(ncm_ids[-1])
            history.append(h.clone())

        # 3. Coda [24..31]
        if len(history) > 1:
            h = self._loop_attn_res_mix(history, None)
        for idx in range(self.core_end, self.num_layers):
            h = run_layer(idx, 0, h)

        # Save pre-final-norm Coda output for CODI silent latent thinking + ProbFormer (zero overhead, CUDA-Graph safe!)
        if M == 1:
            ws["h_coda_last"].copy_(h)

        # 4. Final norm + Full 248K LM Head
        self.ext.rmsnorm_zero(h, self.final_norm_w, norm, self.eps)
        self.lm_head.forward(norm, out=ws["logits"][:M], x_fp8_buf=x_fp8, x_scale_buf=x_sc)
        if use_flm and flm_log_pi is not None:
            from warp_engine.final_loop_mixture import FinalLoopMixture

            br_logits = torch.stack([ws["logits"][:1], ws["logits_branch1"][:1]], dim=0)
            ws["logits"][:1].copy_(FinalLoopMixture.mix_branch_logits(br_logits, flm_log_pi).to(ws["logits"].dtype))

    def _commit_deltanet_after_verify(self, num_loops: int) -> None:
        """Advance ALL active DeltaNet + conv1d states in parallel in just 2 batched kernels (ZERO matmuls!)."""
        self.ext.commit_deltanet_batched(
            self.cache.saved_pre_conv,
            self.cache.conv_state,
            self.cache.saved_qkv_silu,
            self.cache.saved_ab,
            self._dn_all_beta_bias,
            self._dn_all_A_log,
            self._dn_all_dt_bias,
            self.cache.dn_state,
            self._active_dn_slots_by_loops[num_loops],
            self._ws["n_acc_gpu"],
        )

    def _get_or_capture_graph(self, num_loops: int, M: int, mode: str) -> torch.cuda.CUDAGraph:
        key = (num_loops, M, mode)
        if key in self._decode_graphs:
            return self._decode_graphs[key]

        # Snapshot cache state so warmup + capture don't corrupt live sequence!
        saved_dn = self.cache.dn_state.clone()
        saved_conv = self.cache.conv_state.clone()
        saved_pos = self.cache.pos_gpu.clone()

        # Warmup on side stream (required by PyTorch CUDA Graph allocator)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                if mode == "decode":
                    self._step_body(self._ws["h_in"][:M].clone(), num_loops, M, True, False)
                else:
                    self._step_body(self._ws["h_in"][:M].clone(), num_loops, M, False, True)
                    preds = self._ws["logits"][:M].argmax(dim=-1)
                    self.ext.gpu_greedy_verify(
                        self._ws["draft_ids"][:M], preds, self._ws["n_acc_gpu"], self._ws["out_tokens"][:M], self.cache.pos_gpu
                    )
                    self._commit_deltanet_after_verify(num_loops)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            if mode == "decode":
                h_work = self._ws["h_in"][:M].clone()
                self._step_body(h_work, num_loops, M, True, False)
            else:
                h_work = self._ws["h_in"][:M].clone()
                self._step_body(h_work, num_loops, M, False, True)
                preds = self._ws["logits"][:M].argmax(dim=-1)
                self.ext.gpu_greedy_verify(
                    self._ws["draft_ids"][:M], preds, self._ws["n_acc_gpu"], self._ws["out_tokens"][:M], self.cache.pos_gpu
                )
                self._commit_deltanet_after_verify(num_loops)

        # Restore exact pre-capture cache state
        self.cache.dn_state.copy_(saved_dn)
        self.cache.conv_state.copy_(saved_conv)
        self.cache.pos_gpu.copy_(saved_pos)
        self._decode_graphs[key] = g
        return g

    # ------------------------------------------------------------------
    # Hybrid Prefix Cache (Shared-KV + O(1) DeltaNet/Conv1d/CRAM Snapshots)
    # ------------------------------------------------------------------

    def _save_prefix_snapshot(self, tokens: List[int], num_loops: int, pinned: bool = False) -> None:
        """Save an O(1) recurrent-state checkpoint (~104 MB DeltaNet/Conv + draft window) at `len(tokens)`."""
        if not tokens:
            return
        # Deduplicate exact same (length, loops) snapshot
        for i, snap in enumerate(self._prefix_snapshots):
            if snap["num_loops"] == num_loops and snap["tokens"] == tokens:
                snap["pinned"] = snap["pinned"] or pinned
                return
        # Keep up to 3 snapshots (e.g., 1 pinned base prefix + 2 latest multi-turn stable checkpoints)
        while len(self._prefix_snapshots) >= 3:
            evict_idx = next((i for i, s in enumerate(self._prefix_snapshots) if not s["pinned"]), 0)
            self._prefix_snapshots.pop(evict_idx)
        # Store on GPU if >1.5 GiB free headroom (0.35 ms restore!), else pinned CPU RAM
        free_b, _ = torch.cuda.mem_get_info(self.device)
        snap_dev = self.device if free_b > int(1.5 * 1024**3) else torch.device("cpu")
        dk_len = self.cache.draft_kv_len
        self._prefix_snapshots.append({
            "tokens": list(tokens),
            "num_loops": num_loops,
            "pinned": pinned,
            "dn_state": self.cache.dn_state.to(snap_dev, copy=True),
            "conv_state": self.cache.conv_state.to(snap_dev, copy=True),
            "cram_slots": self._ws["cram_slots_static"].to(snap_dev, copy=True),
            "draft_k": self.cache.draft_k[:, :dk_len].to(snap_dev, copy=True) if dk_len > 0 else None,
            "draft_v": self.cache.draft_v[:, :dk_len].to(snap_dev, copy=True) if dk_len > 0 else None,
            "draft_kv_len": dk_len,
        })

    def _match_and_restore_prefix(self, input_ids: List[int], num_loops: int) -> int:
        """Find longest exact live or snapshotted recurrent prefix (< len(input_ids)) and restore state."""
        L = len(input_ids)
        # 1. Exact live cache hit (e.g. growing multi-turn agentic session!)
        live_len = len(self._cached_tokens)
        if (
            live_len > 0
            and live_len < L
            and live_len == self.cache.seq_len
            and num_loops == self._cached_loops
            and input_ids[:live_len] == self._cached_tokens
        ):
            return live_len

        # 2. Exact snapshot hit (e.g. warmed 100K-200K prefix reused across probes/branches!)
        best_snap = None
        best_len = 0
        for snap in self._prefix_snapshots:
            slen = len(snap["tokens"])
            if (
                slen > best_len
                and slen < L
                and snap["num_loops"] == num_loops
                and input_ids[:slen] == snap["tokens"]
            ):
                best_snap = snap
                best_len = slen

        if best_snap is not None:
            self.cache.dn_state.copy_(best_snap["dn_state"], non_blocking=False)
            self.cache.conv_state.copy_(best_snap["conv_state"], non_blocking=False)
            self._ws["cram_slots_static"].copy_(best_snap["cram_slots"], non_blocking=False)
            dk_len = best_snap["draft_kv_len"]
            self.cache.draft_kv_len = dk_len
            if dk_len > 0 and best_snap["draft_k"] is not None:
                self.cache.draft_k[:, :dk_len].copy_(best_snap["draft_k"], non_blocking=False)
                self.cache.draft_v[:, :dk_len].copy_(best_snap["draft_v"], non_blocking=False)
            self.cache.seq_len = best_len
            self.cache.pos_gpu.fill_(best_len)
            self._cached_tokens = list(best_snap["tokens"])
            self._cached_loops = num_loops
            return best_len

        # 3. Cold miss -> reset cleanly
        self.cache.reset()
        self._cached_tokens = []
        self._cached_loops = 0
        return 0

    def clear_prefix_cache(self) -> None:
        self.cache.reset()
        self._cached_tokens = []
        self._cached_loops = 0
        self._prefix_snapshots.clear()

    # ------------------------------------------------------------------
    # Fast Chunked Prefill (Supports 4K..256K Contexts + Prefix Caching!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _prefill_chunk(
        self,
        chunk_ids: List[int],
        start_pos: int,
        num_loops: int,
        allow_early_exit: bool,
        capture_for_draft: bool,
        compute_logits: bool,
        chunk_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], int, List[float]]:
        """Prefill one contiguous chunk `[start_pos .. start_pos + C)` with constant O(C) activation memory."""
        C = len(chunk_ids)
        if chunk_embeds is not None:
            h = chunk_embeds.to(self.device, dtype=torch.bfloat16).contiguous()
        else:
            ids_t = torch.tensor(chunk_ids, device=self.device, dtype=torch.long)
            h = self._embed(ids_t)  # [C, D] BF16
        cap_hiddens: Dict[int, torch.Tensor] = {}

        # Precompute RoPE cos/sin for exact positions [start_pos .. start_pos + C - 1]
        pos_f = torch.arange(start_pos, start_pos + C, device=self.device, dtype=torch.float32)
        freqs = pos_f.unsqueeze(-1) * self.inv_freq.unsqueeze(0)  # [C, 32]
        cos_r = freqs.cos().to(torch.bfloat16).unsqueeze(1)  # [C, 1, 32]
        sin_r = freqs.sin().to(torch.bfloat16).unsqueeze(1)

        def apply_partial_rope(t_in: torch.Tensor) -> torch.Tensor:
            x1, x2 = t_in[..., :32], t_in[..., 32:64]
            rot = torch.cat([x1 * cos_r - x2 * sin_r, x2 * cos_r + x1 * sin_r], dim=-1)
            return torch.cat([rot, t_in[..., 64:]], dim=-1)

        def run_layer_chunk(l_idx: int, loop_idx: int, cur_h: torch.Tensor) -> torch.Tensor:
            layer = self.layers[l_idx]
            norm_h = torch.empty_like(cur_h)
            self.ext.rmsnorm_zero(cur_h, layer["in_norm"], norm_h, self.eps)

            if layer["type"] == "linear_attention":
                slot = self.cache.dn_map[(l_idx, loop_idx if self.core_start <= l_idx < self.core_end else 0)]
                in_all = layer["in_proj_all"].forward(norm_h)  # [C, 12352]
                qkv_raw = in_all[:, :8192]  # [C, 8192]
                # Bit-exact causal_conv1d across chunk boundaries using saved conv_state[:, 1:] (last 3 tokens)!
                if start_pos == 0:
                    qkv_t = qkv_raw.t().unsqueeze(0)  # [1, 8192, C]
                    conv_out = F.conv1d(qkv_t, layer["conv_w"].unsqueeze(1), padding=3, groups=8192)[0, :, :C]
                else:
                    hist3 = self.cache.conv_state[slot, :, 1:]  # [8192, 3]
                    qkv_cat = torch.cat([hist3, qkv_raw.t()], dim=1).unsqueeze(0)  # [1, 8192, C + 3]
                    conv_out = F.conv1d(qkv_cat, layer["conv_w"].unsqueeze(1), padding=0, groups=8192)[0]
                qkv_silu = F.silu(conv_out.float()).to(torch.bfloat16).t().contiguous()  # [C, 8192]
                # Update conv_state[slot] with exact last 4 pre-conv inputs
                if C >= 4:
                    self.cache.conv_state[slot].copy_(qkv_raw[-4:].t())
                else:
                    comb = torch.cat([self.cache.conv_state[slot], qkv_raw.t()], dim=1)
                    self.cache.conv_state[slot].copy_(comb[:, -4:])

                # Chunked DeltaNet chaining exact recurrent initial_state across chunks!
                if C > 32:
                    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

                    q = qkv_silu[:, :2048].view(1, C, 16, 128)
                    k = qkv_silu[:, 2048:4096].view(1, C, 16, 128)
                    v = qkv_silu[:, 4096:8192].view(1, C, 32, 128)
                    a = in_all[:, 12288:12320].float()
                    b = in_all[:, 12320:12352].float() + layer["beta_bias"]
                    g = (-layer["A_log"].exp() * F.softplus(a + layer["dt_bias"])).unsqueeze(0)
                    beta = torch.sigmoid(b).unsqueeze(0)
                    init_st = self.cache.dn_state[slot].unsqueeze(0) if start_pos > 0 else None
                    core_o, final_st = torch_chunk_gated_delta_rule(
                        q, k, v, g=g, beta=beta, chunk_size=64,
                        initial_state=init_st, output_final_state=True, use_qk_l2norm_in_kernel=True,
                    )
                    self.cache.dn_state[slot].copy_(final_st[0])
                    core_o = core_o[0].contiguous()
                else:
                    core_o = torch.empty((C, 32, 128), device=self.device, dtype=torch.bfloat16)
                    self.ext.deltanet_recurrent_step(
                        qkv_silu, in_all, layer["beta_bias"], layer["A_log"], layer["dt_bias"],
                        self.cache.dn_state[slot], core_o, True,
                    )
                gn_o = torch.empty((C, 4096), device=self.device, dtype=torch.bfloat16)
                self.ext.rmsnorm_gated(core_o, in_all, layer["gn_w"], gn_o, self.eps)
                attn_out = layer["out_proj"].forward(gn_o)
            else:
                f_slot = self.cache.full_attn_map[l_idx]
                write_kv = (loop_idx == 0) or not (self.core_start <= l_idx < self.core_end)
                melt_g = self.shared_kv_gates[min(loop_idx, len(self.shared_kv_gates) - 1)]
                qkv = layer["qkv"].forward(norm_h)  # [C, 10240]
                qg = qkv[:, :8192].view(C, 16, 2, 256)
                q = qg[:, :, 0, :].contiguous()
                gate = qg[:, :, 1, :].contiguous()
                k = qkv[:, 8192:9216].view(C, 4, 256).contiguous()
                v = qkv[:, 9216:10240].view(C, 4, 256).contiguous()

                q_n = torch.empty_like(q)
                k_n = torch.empty_like(k)
                self.ext.rmsnorm_zero(q, layer["q_norm"], q_n, self.eps)
                self.ext.rmsnorm_zero(k, layer["k_norm"], k_n, self.eps)
                q = apply_partial_rope(q_n)
                k = apply_partial_rope(k_n)

                end_pos = start_pos + C
                if self.kv_dtype == "q4":
                    from warp_engine.kvarn_kv import (
                        dequantize_kv_q4_turbo,
                        quantize_kv_q4_turbo,
                        turboquant_rotate,
                        turboquant_unrotate,
                    )
                    q_rot = turboquant_rotate(q, self.q4_signs).to(torch.bfloat16)
                    k_rot = turboquant_rotate(k, self.q4_signs).to(torch.bfloat16)
                    v_rot = turboquant_rotate(v, self.q4_signs).to(torch.bfloat16)
                    if write_kv:
                        kp, ks = quantize_kv_q4_turbo(k_rot, self.q4_thresholds, self.q4_centroids)
                        vp, vs = quantize_kv_q4_turbo(v_rot, self.q4_thresholds, self.q4_centroids)
                        self.cache.k_cache[f_slot, start_pos:end_pos].copy_(kp)
                        self.cache.v_cache[f_slot, start_pos:end_pos].copy_(vp)
                        self.cache.k_scale[f_slot, start_pos:end_pos].copy_(ks)
                        self.cache.v_scale[f_slot, start_pos:end_pos].copy_(vs)
                        k_use, v_use = k_rot, v_rot
                    else:
                        k_sh = dequantize_kv_q4_turbo(
                            self.cache.k_cache[f_slot, start_pos:end_pos],
                            self.cache.k_scale[f_slot, start_pos:end_pos],
                            self.q4_centroids,
                        )
                        v_sh = dequantize_kv_q4_turbo(
                            self.cache.v_cache[f_slot, start_pos:end_pos],
                            self.cache.v_scale[f_slot, start_pos:end_pos],
                            self.q4_centroids,
                        )
                        k_use = ((1.0 - melt_g) * k_sh + melt_g * k_rot.float()).to(torch.bfloat16)
                        v_use = ((1.0 - melt_g) * v_sh + melt_g * v_rot.float()).to(torch.bfloat16)

                    if start_pos > 0:
                        from warp_engine.fa4_sm89 import fa4_chunked_kv_prefill

                        ao_rot = fa4_chunked_kv_prefill(
                            q_rot,
                            k_use,
                            v_use,
                            self.cache.k_cache[f_slot],
                            self.cache.v_cache[f_slot],
                            self.cache.k_scale[f_slot],
                            self.cache.v_scale[f_slot],
                            prefix_len=start_pos,
                            rescale_tau=0.25,
                            q4_centroids=self.q4_centroids,
                        )
                    else:
                        q_sdpa = q_rot.transpose(0, 1).unsqueeze(0)
                        k_sdpa = k_use.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
                        v_sdpa = v_use.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
                        ao_rot = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True)[0].transpose(0, 1).contiguous()
                    ao = turboquant_unrotate(ao_rot, self.q4_signs)
                else:
                    if write_kv:
                        if self.kv_dtype == "bf16":
                            self.cache.k_cache[f_slot, start_pos:end_pos].copy_(k)
                            self.cache.v_cache[f_slot, start_pos:end_pos].copy_(v)
                        else:
                            kf, vf = k.float(), v.float()
                            sk = (kf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0)  # [C, 4]
                            sv = (vf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0)
                            self.cache.k_cache[f_slot, start_pos:end_pos].copy_(
                                torch.round(kf / sk.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                            )
                            self.cache.v_cache[f_slot, start_pos:end_pos].copy_(
                                torch.round(vf / sv.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                            )
                            self.cache.k_scale[f_slot, start_pos:end_pos].copy_(sk)
                            self.cache.v_scale[f_slot, start_pos:end_pos].copy_(sv)
                        k_use, v_use = k, v
                    else:
                        if self.kv_dtype == "bf16":
                            k_sh = self.cache.k_cache[f_slot, start_pos:end_pos]
                            v_sh = self.cache.v_cache[f_slot, start_pos:end_pos]
                        else:
                            k_sh = (
                                self.cache.k_cache[f_slot, start_pos:end_pos].float()
                                * self.cache.k_scale[f_slot, start_pos:end_pos].unsqueeze(-1)
                            ).to(torch.bfloat16)
                            v_sh = (
                                self.cache.v_cache[f_slot, start_pos:end_pos].float()
                                * self.cache.v_scale[f_slot, start_pos:end_pos].unsqueeze(-1)
                            ).to(torch.bfloat16)
                        k_use = ((1.0 - melt_g) * k_sh.float() + melt_g * k.float()).to(torch.bfloat16)
                        v_use = ((1.0 - melt_g) * v_sh.float() + melt_g * v.float()).to(torch.bfloat16)

                    if start_pos > 0:
                        # Direct GQA-packed Split-KV FlashAttention over cached Q8/BF16 prefix [0..start_pos) + local causal [start_pos..end_pos)!
                        from warp_engine.fa4_sm89 import fa4_chunked_kv_prefill

                        ao = fa4_chunked_kv_prefill(
                            q,
                            k_use,
                            v_use,
                            self.cache.k_cache[f_slot],
                            self.cache.v_cache[f_slot],
                            self.cache.k_scale[f_slot] if self.kv_dtype == "q8" else None,
                            self.cache.v_scale[f_slot] if self.kv_dtype == "q8" else None,
                            prefix_len=start_pos,
                            rescale_tau=0.25,
                        )
                    elif self.precision == "fp8" and C >= 12288:
                        from warp_engine.fa4_sm89 import fa4_fp8_prefill

                        ao = fa4_fp8_prefill(
                            q.transpose(0, 1).contiguous(),
                            k_use.transpose(0, 1).contiguous(),
                            v_use.transpose(0, 1).contiguous(),
                            use_poly_exp2=False,
                            rescale_tau=0.25,
                        )
                        ao = ao.transpose(0, 1).contiguous()
                    else:
                        q_sdpa = q.transpose(0, 1).unsqueeze(0)
                        k_sdpa = k_use.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
                        v_sdpa = v_use.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
                        ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True)
                        ao = ao[0].transpose(0, 1).contiguous()
                ao = (ao.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).view(C, 4096)
                attn_out = layer["o_proj"].forward(ao)

            self.ext.add_rmsnorm_zero(attn_out, cur_h, layer["post_norm"], norm_h, self.eps)
            gu = layer["gate_up"].forward(norm_h)
            sw = torch.empty((C, self.inter_size), device=self.device, dtype=torch.bfloat16)
            self.ext.swiglu(gu, sw)
            cur_h.add_(layer["down"].forward(sw))

            if self.enable_overrefusal and l_idx in self.overrefusal_dirs:
                self.ext.overrefusal_project(cur_h, self.overrefusal_dirs[l_idx], self.overrefusal_strength)

            if capture_for_draft and l_idx in self.target_layer_ids:
                cap_hiddens[l_idx] = cur_h.clone()
            return cur_h

        # 1. Prelude [0..7]
        for idx in range(0, self.core_start):
            h = run_layer_chunk(idx, 0, h)

        # 2. Looped Core [8..23] + 3-Scale NCM Concept Pyramid
        history: List[torch.Tensor] = [h.clone()]
        ebt_energies: List[float] = []
        ncm_res: Optional[torch.Tensor] = None
        loops_exec = 0
        for lp in range(num_loops):
            if lp > 0:
                h = self._loop_attn_res_mix(history, lp)
            h = h + self.loop_step_embed[lp].unsqueeze(0)
            for idx in range(self.core_start, self.core_end):
                h = run_layer_chunk(idx, lp, h)
            if self.enable_cram:
                if start_pos == 0:
                    h, s_vecs = self._cram_prefill(h)
                    self._ws["cram_slots_static"][lp].copy_(s_vecs)
                else:
                    h = self._cram_readout(h, self._ws["cram_slots_static"][lp])
            if self._wsp_active:
                h = h + (h @ self.wsp_down) @ self.wsp_up
            if self.enable_ncm and self.ncm_pyramid is not None:
                h, ncm_res, ncm_ids, _ = self.ncm_pyramid.infer_scale(lp, h, ncm_res)
                self._ws["ncm_last_ids"][lp].copy_(ncm_ids[-1])
            loops_exec = lp + 1
            if self.enable_ebt and compute_logits:
                e_val = self._ebt_score(h)
                ebt_energies.append(e_val)
                history.append(h.clone())
                if allow_early_exit and lp + 1 < num_loops and e_val <= -0.5:
                    break
            else:
                history.append(h.clone())

        # 3. Coda [24..31]
        if len(history) > 1:
            h = self._loop_attn_res_mix(history, None)
        for idx in range(self.core_end, self.num_layers):
            h = run_layer_chunk(idx, 0, h)

        logits = None
        if compute_logits:
            last_norm = torch.empty((1, self.hidden_size), device=self.device, dtype=torch.bfloat16)
            self.ext.rmsnorm_zero(h[-1:], self.final_norm_w, last_norm, self.eps)
            logits = self.lm_head.forward(last_norm)[0]  # [vocab]

        self.cache.seq_len = start_pos + C
        self.cache.pos_gpu.fill_(start_pos + C)

        if capture_for_draft and self.enable_mmflash and cap_hiddens:
            self._append_draft_context(
                torch.cat([cap_hiddens[lid] for lid in self.target_layer_ids], dim=-1),
                start_pos=start_pos,
            )

        return logits, loops_exec, ebt_energies

    @torch.no_grad()
    def prefill(
        self,
        input_ids: List[int],
        num_loops: int = 3,
        allow_early_exit: bool = False,
        capture_for_draft: bool = True,
        chunk_size: int = 4096,
        use_prefix_cache: bool = True,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int, List[float], int]:
        """Chunked prefix-cached prefill supporting 4K..256K contexts with O(chunk_size) peak activation memory."""
        L = len(input_ids)
        if L > self.max_ctx:
            raise ValueError(f"Prompt length {L} exceeds engine max_ctx={self.max_ctx}")

        if use_prefix_cache:
            start_pos = self._match_and_restore_prefix(input_ids, num_loops)
        else:
            self.cache.reset()
            self._cached_tokens = []
            self._cached_loops = 0
            start_pos = 0

        cached_len = start_pos
        logits: Optional[torch.Tensor] = None
        loops_exec = num_loops
        ebt_energies: List[float] = []
        draft_window_start = max(0, L - self.cache.draft_max_ctx)

        # Find the stable pre-generation boundary right before the final `<|im_start|>assistant\n<think>\n`!
        # Also pin the immutable `system + tools` boundary (second `<|im_start|>`) on first cold prefill so
        # multi-turn agents NEVER fall back to 0 cached tokens even if a middle message is pruned or edited!
        stable_cut = 0
        sys_cut = 0
        if use_prefix_cache and L > start_pos + 16:
            for idx in range(L - 1, start_pos, -1):
                if input_ids[idx] == self.im_start_token_id:
                    stable_cut = idx
                    break
            has_pinned = any(s.get("pinned") for s in self._prefix_snapshots)
            if not has_pinned and inputs_embeds is None and start_pos == 0 and L > 2048:
                # Find the second <|im_start|> (exact end of immutable system + tools header)
                for idx in range(1, min(L, stable_cut if stable_cut > 0 else L)):
                    if input_ids[idx] == self.im_start_token_id:
                        if idx >= 1024:
                            sys_cut = idx
                        break

        def _run_span(span_start: int, span_end: int, final_logits: bool) -> None:
            nonlocal logits, loops_exec, ebt_energies
            pos = span_start
            while pos < span_end:
                nxt = min(pos + chunk_size, span_end)
                is_last = final_logits and (nxt == span_end)
                need_draft = capture_for_draft and self.enable_mmflash and (nxt > draft_window_start)
                logits, loops_exec, ebt_energies = self._prefill_chunk(
                    input_ids[pos:nxt],
                    start_pos=pos,
                    num_loops=num_loops,
                    allow_early_exit=allow_early_exit and is_last,
                    capture_for_draft=need_draft,
                    compute_logits=is_last,
                    chunk_embeds=inputs_embeds[pos:nxt] if inputs_embeds is not None else None,
                )
                pos = nxt

        cur = start_pos
        if sys_cut > cur and sys_cut < (stable_cut if stable_cut > 0 else L):
            _run_span(cur, sys_cut, final_logits=False)
            self._save_prefix_snapshot(input_ids[:sys_cut], num_loops, pinned=True)
            cur = sys_cut
        if stable_cut > cur and stable_cut < L:
            _run_span(cur, stable_cut, final_logits=False)
            self._save_prefix_snapshot(input_ids[:stable_cut], num_loops, pinned=False)
            _run_span(stable_cut, L, final_logits=True)
        else:
            _run_span(cur, L, final_logits=True)

        assert logits is not None
        self._cached_tokens = list(input_ids)
        self._cached_loops = loops_exec
        if use_prefix_cache and stable_cut <= start_pos:
            self._save_prefix_snapshot(input_ids, loops_exec, pinned=False)
        return logits, loops_exec, ebt_energies, cached_len

    @torch.no_grad()
    def prewarm_prefix(
        self,
        prefix_ids: List[int],
        num_loops: int = 3,
        chunk_size: int = 4096,
    ) -> Dict[str, Any]:
        """Prewarm Shared-KV + DeltaNet + Conv1d + CRAM cache for a long agentic prefix (e.g. 100K-200K) and pin snapshot."""
        L = len(prefix_ids)
        if L <= 0 or L >= self.max_ctx:
            raise ValueError(f"prefix_ids length {L} must be in [1, {self.max_ctx - 1}]")
        t0 = time.perf_counter()
        start_pos = self._match_and_restore_prefix(prefix_ids, num_loops)
        draft_window_start = max(0, L - self.cache.draft_max_ctx)
        pos = start_pos
        while pos < L:
            nxt = min(pos + chunk_size, L)
            need_draft = self.enable_mmflash and (nxt > draft_window_start)
            self._prefill_chunk(
                prefix_ids[pos:nxt],
                start_pos=pos,
                num_loops=num_loops,
                allow_early_exit=False,
                capture_for_draft=need_draft,
                compute_logits=False,
            )
            pos = nxt
        torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        self._cached_tokens = list(prefix_ids)
        self._cached_loops = num_loops
        self._save_prefix_snapshot(prefix_ids, num_loops, pinned=True)
        new_toks = L - start_pos
        return {
            "prefix_tokens": L,
            "cached_tokens": start_pos,
            "new_tokens_prefilled": new_toks,
            "num_loops": num_loops,
            "elapsed_s": round(dt, 3),
            "prefill_tok_s": round(new_toks / dt, 1) if new_toks > 0 else 0.0,
            "vram_allocated_gib": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "vram_peak_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }

    # ------------------------------------------------------------------
    # FSCCS/Qwen3.5-4B-MMFlash Parallel Block-Diffusion Drafter
    # ------------------------------------------------------------------

    def _append_draft_context(self, cat_hiddens: torch.Tensor, start_pos: int) -> None:
        """Project multi-layer target hidden states `[N, 5*D]` into MMFlash's sliding-window KV cache (<= 4096)."""
        W = self.cache.draft_max_ctx
        N = cat_hiddens.shape[0]
        if N > W:
            # Keep only the most recent W tokens for drafter conditioning
            start_pos = start_pos + (N - W)
            cat_hiddens = cat_hiddens[-W:]
            N = W
        ctx = self.draft_fc.forward(cat_hiddens)  # [N, D]
        ctx_n = torch.empty_like(ctx)
        self.ext.rmsnorm_std(ctx, self.draft_hidden_norm, ctx_n, self.eps)
        pos = torch.arange(start_pos, start_pos + N, device=self.device, dtype=torch.long)

        # Slide window left if appending exceeds draft_max_ctx
        cur = self.cache.draft_kv_len
        if cur + N > W:
            keep = max(0, W - N)
            if keep > 0:
                self.cache.draft_k[:, :keep].copy_(self.cache.draft_k[:, cur - keep : cur].clone())
                self.cache.draft_v[:, :keep].copy_(self.cache.draft_v[:, cur - keep : cur].clone())
            write_off = keep
        else:
            write_off = cur

        for di, dl in enumerate(self.draft_layers):
            qkv = dl["qkv"].forward(ctx_n)  # [N, 4096 + 1024 + 1024]
            k = qkv[:, 4096:5120].view(N, 8, 128).contiguous()
            v = qkv[:, 5120:6144].view(N, 8, 128).contiguous()
            k_n = torch.empty_like(k)
            self.ext.rmsnorm_std(k, dl["k_norm"], k_n, self.eps)
            k_rot = _apply_rope_1d_bf16(k_n, pos, self.draft_inv_freq)
            self.cache.draft_k[di, write_off : write_off + N].copy_(k_rot)
            self.cache.draft_v[di, write_off : write_off + N].copy_(v)
        self.cache.draft_kv_len = write_off + N

    @torch.no_grad()
    def draft_block(self, anchor_token: int, block_size: int = 16) -> torch.Tensor:
        """Run 1 parallel 5-layer MMFlash pass to propose `block_size - 1` draft tokens!"""
        K = block_size
        pos_start = self.cache.seq_len
        ctx_len = self.cache.draft_kv_len

        toks = torch.full((K,), self.mask_token_id, device=self.device, dtype=torch.long)
        toks[0] = anchor_token
        h = self._embed(toks)  # [K, D]
        blk_pos = torch.arange(pos_start, pos_start + K, device=self.device, dtype=torch.long)

        norm = torch.empty_like(h)
        sw = torch.empty((K, 9728), device=self.device, dtype=torch.bfloat16)

        for di, dl in enumerate(self.draft_layers):
            self.ext.rmsnorm_std(h, dl["in_norm"], norm, self.eps)
            qkv = dl["qkv"].forward(norm)  # [K, 6144]
            q = qkv[:, :4096].view(K, 32, 128).contiguous()
            k_b = qkv[:, 4096:5120].view(K, 8, 128).contiguous()
            v_b = qkv[:, 5120:6144].view(K, 8, 128).contiguous()

            q_n = torch.empty_like(q)
            k_n = torch.empty_like(k_b)
            self.ext.rmsnorm_std(q, dl["q_norm"], q_n, self.eps)
            self.ext.rmsnorm_std(k_b, dl["k_norm"], k_n, self.eps)
            q_rot = _apply_rope_1d_bf16(q_n, blk_pos, self.draft_inv_freq)
            k_rot = _apply_rope_1d_bf16(k_n, blk_pos, self.draft_inv_freq)

            # Non-causal attention over [ctx_kv[:ctx_len], blk_kv]
            k_all = torch.cat([self.cache.draft_k[di, :ctx_len], k_rot], dim=0)  # [ctx+K, 8, 128]
            v_all = torch.cat([self.cache.draft_v[di, :ctx_len], v_b], dim=0)
            q_sdpa = q_rot.transpose(0, 1).unsqueeze(0)  # [1, 32, K, 128]
            k_sdpa = k_all.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
            v_sdpa = v_all.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
            ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=False)
            ao = ao[0].transpose(0, 1).contiguous().view(K, 4096)
            h = h + dl["o_proj"].forward(ao)

            self.ext.rmsnorm_std(h, dl["post_norm"], norm, self.eps)
            gu = dl["gate_up"].forward(norm)
            self.ext.swiglu(gu, sw)
            h = h + dl["down"].forward(sw)

        # Final norm + Pruned 64K (or full 248K) Draft LM Head on positions [1..K-1]
        self.ext.rmsnorm_std(h[1:], self.draft_final_norm, norm[1:], self.eps)
        if self.use_pruned_draft_head:
            d_logits = self.draft_lm_head.forward(norm[1:])  # [K-1, 65536]
            local_ids = d_logits.argmax(dim=-1)
            toks[1:] = self.draft_vocab_ids[local_ids]
        else:
            d_logits = self.lm_head.forward(norm[1:])
            toks[1:] = d_logits.argmax(dim=-1)
        return toks

    # ------------------------------------------------------------------
    # High-Level Autoregressive & MMFlash Speculative Generation
    # ------------------------------------------------------------------

    @staticmethod
    def _sample(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        recent_tokens: Optional[List[int]] = None,
    ) -> int:
        if recent_tokens and (repetition_penalty != 1.0 or presence_penalty != 0.0):
            win = [t for t in set(recent_tokens[-256:]) if 0 <= t < logits.shape[-1]]
            if win:
                lf = logits.float().clone()
                idx_t = torch.tensor(win, device=lf.device, dtype=torch.long)
                vals = lf.gather(0, idx_t)
                if presence_penalty != 0.0:
                    vals = vals - float(presence_penalty)
                if repetition_penalty != 1.0:
                    rp = float(repetition_penalty)
                    vals = torch.where(vals > 0, vals / rp, vals * rp)
                lf.scatter_(0, idx_t, vals)
                logits = lf
        if temperature <= 0.0:
            return int(logits.argmax(dim=-1).item())
        probs = F.softmax(logits.float() / temperature, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            mask = (cdf - sp) > top_p
            sp = sp.masked_fill(mask, 0.0)
            sp = sp / sp.sum().clamp(min=1e-8)
            idx = torch.multinomial(sp, 1)
            return int(si[idx].item())
        return int(torch.multinomial(probs, 1).item())
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 256,
        num_loops: int = 3,
        temperature: float = 0.0,
        top_p: float = 0.9,
        use_mmflash: Optional[bool] = None,
        block_size: int = 16,
        allow_early_exit: bool = False,
        stop_on_eos: bool = True,
        on_token: Optional[Callable[[int], None]] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        starts_in_think: bool = False,
        use_latent_thinking: Optional[bool] = None,
    ) -> WarpGenerateResult:
        use_spec = self.enable_mmflash if use_mmflash is None else (use_mmflash and self.enable_mmflash)
        # Auto-disable K=16 verify at >= 16K context when not explicitly forced (M=1 reads Q8 KV 1x vs 16x -> 2.5-3x faster!)
        if use_mmflash is None and len(prompt_ids) >= 16384:
            use_spec = False
        # Greedy speculative verify is mathematically 100% lossless! (Fall back to M=1 decode for non-greedy temp>0)
        if temperature > 0.0:
            use_spec = False

        # Determine if CODI Silent Latent Thinking runs inside `<think> [z0..z3] </think>\n\n` (0 verbal <think> toks!)
        req_latent = self._last_use_latent_thinking if use_latent_thinking is None else bool(use_latent_thinking)
        thinking_route = self._last_thinking_route
        eff_think_budget = self._last_think_budget
        self._last_use_latent_thinking = False
        self._last_thinking_route = "direct"
        self._last_think_budget = 0
        if eff_think_budget > 0:
            # Never let verbal <think> consume > 65% of max_new_tokens so answer/<tool_call> always fits!
            eff_think_budget = min(eff_think_budget, max(128, int(max_new_tokens * 0.65)))
        ends_at_think = len(prompt_ids) >= 2 and (
            prompt_ids[-1] == self._think_token_id or prompt_ids[-2] == self._think_token_id
        )
        do_latent = bool(req_latent and self.latent_thought is not None and ends_at_think)

        t0 = time.perf_counter()
        logits, locked_loops, ebt_energies, cached_len = self.prefill(
            prompt_ids,
            num_loops=num_loops,
            allow_early_exit=allow_early_exit,
            capture_for_draft=use_spec,
            inputs_embeds=inputs_embeds,
        )
        new_prompt_toks = len(prompt_ids) - cached_len

        latent_thoughts_run = 0
        if do_latent and self.latent_thought is not None:
            # Execute K_latent=4 silent continuous latent thought steps + closing `</think>\n\n` bridge!
            g_lat = self._get_or_capture_graph(locked_loops, 1, "decode") if self.use_cuda_graph else None
            k_lat = self.latent_thought.num_latent_steps
            z_cur = self.latent_thought.bot_embed.to(torch.bfloat16)
            h_last = self._ws["h_coda_last"]
            for k_i in range(k_lat):
                self._ws["h_in"][:1].copy_(z_cur)
                if g_lat is not None:
                    g_lat.replay()
                else:
                    self._step_body(self._ws["h_in"][:1].clone(), locked_loops, 1, True, False)
                self.cache.seq_len += 1
                self.cache.pos_gpu.fill_(self.cache.seq_len)
                h_last = self._ws["h_coda_last"]
                if k_i < k_lat - 1:
                    z_cur = self.latent_thought.project_thought(h_last, k_i)
            # Feed closing `</think>\n\n` boundary conditioned on final latent thought -> Answer Token 1!
            eot_mod = self._eot_emb_const.clone()
            eot_mod[-1:] = self.latent_thought.bridge_eot(self._eot_emb_const[-1:], h_last)
            for ei in range(eot_mod.size(0)):
                self._ws["h_in"][:1].copy_(eot_mod[ei : ei + 1])
                if g_lat is not None:
                    g_lat.replay()
                else:
                    self._step_body(self._ws["h_in"][:1].clone(), locked_loops, 1, True, False)
                self.cache.seq_len += 1
                self.cache.pos_gpu.fill_(self.cache.seq_len)
            logits = self._ws["logits"][0]
            latent_thoughts_run = k_lat
            starts_in_think = False

        first_tok = self._sample(logits, temperature=temperature, top_p=top_p)
        torch.cuda.synchronize()
        t_first = time.perf_counter()

        generated: List[int] = [first_tok]
        committed_ids: List[int] = list(prompt_ids)
        think_open = bool(starts_in_think)
        think_tokens_used = 1 if think_open else 0
        think_budget_hit = False
        rescued_premature_eos = False
        if first_tok in (self.think_end_token_id, self.tool_call_token_id):
            think_open = False
        if stop_on_eos and first_tok in self.stop_token_ids and think_open and not rescued_premature_eos:
            # Premature <|im_end|> right after <think>: close </think> once so model emits its answer/tool_call!
            first_tok = self.think_end_token_id
            generated[0] = first_tok
            think_open = False
            rescued_premature_eos = True
        if on_token is not None:
            on_token(first_tok)
        if stop_on_eos and first_tok in self.stop_token_ids:
            txt = self.tokenizer.decode(generated, skip_special_tokens=True)
            active_c = self._ws["ncm_last_ids"][:locked_loops].tolist() if self.enable_ncm else []
            if do_latent:
                self._cached_tokens = []
                self._cached_loops = 0
            return WarpGenerateResult(
                generated_ids=generated, text=txt, prompt_tokens=len(prompt_ids),
                completion_tokens=1, loops_executed=locked_loops,
                ttft_s=t_first - t0, decode_s=0.0, total_s=t_first - t0,
                decode_tok_s=0.0, prefill_tok_s=new_prompt_toks / max(1e-6, t_first - t0),
                ebt_energies=ebt_energies,
                cached_tokens=cached_len,
                new_prompt_tokens=new_prompt_toks,
                active_concepts=active_c,
                latent_thoughts_run=latent_thoughts_run,
                thinking_route=thinking_route,
                think_tokens_used=think_tokens_used,
                think_budget_hit=think_budget_hit,
            )

        target_steps = 0
        total_emitted_after_first = 0

        if not use_spec:
            g = self._get_or_capture_graph(locked_loops, 1, "decode") if self.use_cuda_graph else None
            cur_tok = first_tok
            while len(generated) < max_new_tokens:
                if cancel_check is not None and cancel_check():
                    break
                tok_t = torch.tensor([cur_tok], device=self.device, dtype=torch.long)
                self._ws["h_in"][:1].copy_(self._embed(tok_t))
                if g is not None:
                    g.replay()
                else:
                    self._step_body(self._ws["h_in"][:1].clone(), locked_loops, 1, True, False)
                self.cache.seq_len += 1
                self.cache.pos_gpu.fill_(self.cache.seq_len)
                committed_ids.append(cur_tok)
                nxt = self._sample(self._ws["logits"][0], temperature=temperature, top_p=top_p)
                if nxt in (self.think_end_token_id, self.tool_call_token_id):
                    think_open = False
                elif stop_on_eos and nxt in self.stop_token_ids and think_open and not rescued_premature_eos:
                    # Guard against premature <|im_end|> inside unclosed <think> (prevents empty-stop hangs in omp!)
                    nxt = self.think_end_token_id
                    think_open = False
                    rescued_premature_eos = True
                elif think_open:
                    think_tokens_used += 1
                    if eff_think_budget > 0 and think_tokens_used >= eff_think_budget:
                        # Soft-close verbal <think> cleanly at budget cap so model emits final answer / <tool_call>!
                        nxt = self.think_end_token_id
                        think_open = False
                        think_budget_hit = True
                target_steps += 1
                generated.append(nxt)
                total_emitted_after_first += 1
                if on_token is not None:
                    on_token(nxt)
                cur_tok = nxt
                if stop_on_eos and nxt in self.stop_token_ids:
                    break
        else:
            K = block_size
            g_ver = self._get_or_capture_graph(locked_loops, K, "verify") if self.use_cuda_graph else None
            cur_anchor = first_tok
            while len(generated) < max_new_tokens:
                if cancel_check is not None and cancel_check():
                    break
                draft_toks = self.draft_block(cur_anchor, block_size=K)  # [K]
                self._ws["draft_ids"][:K].copy_(draft_toks)
                self._ws["h_in"][:K].copy_(self._embed(draft_toks))
                if g_ver is not None:
                    g_ver.replay()
                else:
                    self._step_body(self._ws["h_in"][:K].clone(), locked_loops, K, False, True)
                    preds = self._ws["logits"][:K].argmax(dim=-1)
                    self.ext.gpu_greedy_verify(
                        self._ws["draft_ids"][:K], preds, self._ws["n_acc_gpu"], self._ws["out_tokens"][:K], self.cache.pos_gpu
                    )
                    self._commit_deltanet_after_verify(locked_loops)

                # Read n_acc (1..K) and emitted tokens [0..n_acc-1]
                n_acc = int(self._ws["n_acc_gpu"].item())
                emitted = self._ws["out_tokens"][:n_acc].tolist()
                old_seq = self.cache.seq_len
                self.cache.seq_len = old_seq + n_acc
                committed_ids.extend(draft_toks[:n_acc].tolist())
                target_steps += 1

                # Append ONLY the n_acc committed target hiddens to MMFlash drafter context KV!
                cat_h = torch.cat(
                    [self._ws["cap_hiddens"][ci, :n_acc] for ci in range(len(self.target_layer_ids))],
                    dim=-1,
                )
                self._append_draft_context(cat_h, start_pos=old_seq)

                hit_eos = False
                for tok_id in emitted:
                    if len(generated) >= max_new_tokens:
                        break
                    generated.append(tok_id)
                    total_emitted_after_first += 1
                    if on_token is not None:
                        on_token(tok_id)
                    if stop_on_eos and tok_id in self.stop_token_ids:
                        hit_eos = True
                        break
                if hit_eos or len(generated) >= max_new_tokens:
                    break
                cur_anchor = emitted[-1]

        if inputs_embeds is None and not do_latent:
            self._cached_tokens = committed_ids
            self._cached_loops = locked_loops
        else:
            self._cached_tokens = []
            self._cached_loops = 0
        active_c = self._ws["ncm_last_ids"][:locked_loops].tolist() if self.enable_ncm else []
        # Zero-training ProbFormer analytical token uncertainty (arXiv:2612.05810)
        pf_stats = self.probformer.estimate_step_uncertainty(
            self._ws["h_coda_last"],
            self._ws["h_prev_loop"] if locked_loops >= 2 else None,
            self.final_norm_w,
            self._ws["logits"][:1],
            lm_head_w=self.lm_head.weight if self.lm_head.mode == "bf16" else None,
            eps=self.eps,
        )
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        decode_s = max(1e-6, t_end - t_first)
        decode_tok_s = (len(generated) - 1) / decode_s if len(generated) > 1 else 0.0
        mean_acc = (total_emitted_after_first / max(1, target_steps)) if target_steps > 0 else 1.0
        txt = self.tokenizer.decode(generated, skip_special_tokens=True)
        return WarpGenerateResult(
            generated_ids=generated,
            text=txt,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(generated),
            loops_executed=locked_loops,
            ttft_s=t_first - t0,
            decode_s=decode_s,
            total_s=t_end - t0,
            decode_tok_s=decode_tok_s,
            prefill_tok_s=new_prompt_toks / max(1e-6, t_first - t0),
            mean_accepted=mean_acc,
            target_steps=target_steps,
            ebt_energies=ebt_energies,
            cached_tokens=cached_len,
            new_prompt_tokens=new_prompt_toks,
            active_concepts=active_c,
            latent_thoughts_run=latent_thoughts_run,
            thinking_route=thinking_route,
            think_tokens_used=think_tokens_used,
            think_budget_hit=think_budget_hit,
            prob_uncertainty=pf_stats.token_uncertainty,
            prob_logit_uncertainty=pf_stats.logit_uncertainty,
            prob_entropy=pf_stats.entropy_nats,
            final_loop_mixture_active=bool(self.enable_final_loop_mixture and self.final_loop_mixture is not None and locked_loops >= 2),
        )
