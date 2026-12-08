"""WARP-Swarm C=16 Continuous Batching + Paged Q4 TurboQuant-KVarN Engine.

Provides:
  1. `PagedSwarmPool`: Shared paged Q4 KV pool (`block_size=16`) + `max_seqs=16`
     isolated looped DeltaNet/Conv1d slots with warm multi-turn LRU prefix reuse
     (ZERO cross-session KV thrashing across up to 16 concurrent agents!).
  2. `SwarmBatchRunner`: Exact chunked prefill into paged slots + CUDA-Graph-backed
     batched decode (`B = 1..16`) using BF16 Tensor Core W4A16 WMMA, batched
     DeltaNet/Conv1d, and GQA-packed Paged Q4 FlashDecode (100% parity with `C=1`).
  3. `WarpContinuousBatcher`: Iteration-level async scheduler eliminating `gpu_lock`
     head-of-line blocking so 1..16 concurrent QUIC / HTTP / swarm requests share
     weight reads (`6x–10x` aggregate tok/s!) and stream tokens simultaneously.
"""

from __future__ import annotations

import asyncio
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from warp_engine.model import WarpGenerateResult, WarpQwen35Engine
from warp_engine.radix_cache import HybridRadixCache, RadixNode
from warp_engine.sampling import SamplingParams, SamplingState, SpecialTokenIds, ToolCallMatcher, sample_next_token


def _build_normalized_hadamard_256(device: torch.device) -> torch.Tensor:
    """Build exact normalized 256x256 Walsh-Hadamard matrix H (H^T = H, H^2 = I) matching `fwht_256_smem`."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(8):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / 16.0).to(device=device, dtype=torch.bfloat16).contiguous()


@dataclass
class SlotMeta:
    slot_id: int
    state: str = "free"  # "free" | "active"
    tokens: List[int] = field(default_factory=list)
    num_loops: int = 3
    blocks: List[int] = field(default_factory=list)
    seq_len: int = 0
    last_used_ts: float = 0.0
    is_multimodal: bool = False
    radix_node: Optional[RadixNode] = None
    radix_shared_blocks: int = 0
    last_ckpt_tokens: int = 0


class PagedSwarmPool:
    """Shared Paged Q4 KV block pool + BF16 DeltaNet/Conv1d slots + SGLang Hybrid RadixAttention Cache."""

    BLOCK_SIZE = 16

    @staticmethod
    def ckpt_interval_for(seq_len: int) -> int:
        # Fine-grained 512-tok checkpoints for shared agent system prompts/tools (<=4K),
        # and 2,048-tok checkpoints for deep 100K+ multi-turn histories (<2.5s worst-case divergence!).
        return 512 if seq_len <= 4096 else 2048

    def __init__(
        self,
        eng: WarpQwen35Engine,
        max_seqs: int = 16,
        pool_tokens: Optional[int] = None,
        max_seq_len: int = 262144,
        dn_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.eng = eng
        self.device = eng.device
        self.max_seqs = int(max_seqs)
        self.max_seq_len = int(max_seq_len)
        self.dn_dtype = dn_dtype
        self.max_blocks_per_seq = (self.max_seq_len + self.BLOCK_SIZE - 1) // self.BLOCK_SIZE

        total_vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
        if pool_tokens is None:
            # 16 GB GPU -> 262,144 pooled Q4 tokens (2.15 GiB); >=24 GB GPU -> 524,288 tokens (4.30 GiB)
            pool_tokens = 524288 if total_vram_gb >= 24.0 else 262144
        self.num_blocks = max(64, int(pool_tokens) // self.BLOCK_SIZE)
        self.pool_tokens = self.num_blocks * self.BLOCK_SIZE

        self.num_full_slots = eng.cache.num_full_slots  # 8
        self.num_dn_slots = eng.cache.num_dn_slots      # 48 (for T=3)
        self.full_attn_map = eng.cache.full_attn_map
        self.dn_map = eng.cache.dn_map

        # Paged Q4 TurboQuant-KVarN KV pool: [num_blocks, 8, 16, 4, 128] uint8 + [num_blocks, 8, 16, 4] fp32
        self.k_pool_q4 = torch.zeros(
            (self.num_blocks, self.num_full_slots, self.BLOCK_SIZE, 4, 128),
            device=self.device,
            dtype=torch.uint8,
        )
        self.k_scale_pool = torch.ones(
            (self.num_blocks, self.num_full_slots, self.BLOCK_SIZE, 4),
            device=self.device,
            dtype=torch.float32,
        )
        self.v_pool_q4 = torch.zeros(
            (self.num_blocks, self.num_full_slots, self.BLOCK_SIZE, 4, 128),
            device=self.device,
            dtype=torch.uint8,
        )
        self.v_scale_pool = torch.ones(
            (self.num_blocks, self.num_full_slots, self.BLOCK_SIZE, 4),
            device=self.device,
            dtype=torch.float32,
        )
        # Optional Hua-GQA-QSA-v13 paged INT8 micro-block (B=4) indexer pool (4 micro-blocks per 16-tok page!)
        # Shares physical `block_tables` 1-to-1 with `k_pool_q4`, so RadixAttention prefix reuse works automatically!
        if eng.qsa_enabled:
            self.k_idx_pool: Optional[torch.Tensor] = torch.zeros(
                (self.num_blocks, self.num_full_slots, 4, 64),
                device=self.device,
                dtype=torch.int8,
            )
            self.k_idx_scale_pool: Optional[torch.Tensor] = torch.ones(
                (self.num_blocks, self.num_full_slots, 4),
                device=self.device,
                dtype=torch.float32,
            )
            self.k_idx_cur: Optional[torch.Tensor] = torch.zeros(
                (self.max_seqs, self.num_full_slots, 4, 64),
                device=self.device,
                dtype=torch.bfloat16,
            )
        else:
            self.k_idx_pool = None
            self.k_idx_scale_pool = None
            self.k_idx_cur = None

        # Isolated looped DeltaNet (BF16 storage, FP32 register accumulation -> 2x lower HBM traffic & -0.83 GiB VRAM!)
        self.dn_pool = torch.zeros(
            (self.max_seqs, self.num_dn_slots, 32, 128, 128),
            device=self.device,
            dtype=self.dn_dtype,
        )
        self.conv_pool = torch.zeros(
            (self.max_seqs, self.num_dn_slots, 8192, 4),
            device=self.device,
            dtype=torch.bfloat16,
        )

        self.block_tables = torch.zeros(
            (self.max_seqs, self.max_blocks_per_seq),
            device=self.device,
            dtype=torch.int32,
        )
        self.free_blocks: List[int] = list(range(self.num_blocks - 1, -1, -1))
        self.slots: List[SlotMeta] = [SlotMeta(slot_id=i) for i in range(self.max_seqs)]

        # SGLang-style Hybrid RadixAttention Prefix Tree (Hot GPU + Warm CPU BF16 checkpoints)
        max_gpu_ckpts = 16 if total_vram_gb >= 24.0 else 8
        max_cpu_ckpts = 64 if total_vram_gb >= 24.0 else 48
        self.radix = HybridRadixCache(
            device=self.device,
            max_gpu_ckpts=max_gpu_ckpts,
            max_cpu_ckpts=max_cpu_ckpts,
        )

    def has_available_slot(self) -> bool:
        return any(s.state == "free" for s in self.slots)

    def acquire_slot(
        self, prompt_ids: List[int], num_loops: int, is_multimodal: bool = False
    ) -> Optional[Tuple[int, int]]:
        """Acquire an isolated active slot; reuses deepest RadixAttention prefix + BF16 checkpoint if available!"""
        chosen = next((s for s in self.slots if s.state == "free"), None)
        if chosen is None:
            return None

        chosen.state = "active"
        chosen.num_loops = num_loops
        chosen.is_multimodal = is_multimodal
        chosen.last_used_ts = time.monotonic()
        chosen.radix_node = None
        chosen.radix_shared_blocks = 0
        chosen.last_ckpt_tokens = 0
        chosen.blocks.clear()
        chosen.tokens.clear()
        chosen.seq_len = 0

        if not is_multimodal and len(prompt_ids) > self.BLOCK_SIZE:
            node, shared_blocks, matched_tokens = self.radix.match_prefix(prompt_ids, num_loops)
            if node is not None and node.ckpt_id is not None:
                ok = self.radix.ckpts.restore_into(
                    node.ckpt_id, self.dn_pool[chosen.slot_id], self.conv_pool[chosen.slot_id]
                )
                if ok:
                    chosen.radix_node = node
                    chosen.radix_shared_blocks = len(shared_blocks)
                    chosen.blocks = list(shared_blocks)
                    chosen.tokens = list(prompt_ids[:matched_tokens])
                    chosen.seq_len = matched_tokens
                    chosen.last_ckpt_tokens = matched_tokens
                    t_blks = torch.tensor(shared_blocks, device=self.device, dtype=torch.int32)
                    self.block_tables[chosen.slot_id, : len(shared_blocks)].copy_(t_blks)
                    return chosen.slot_id, matched_tokens
                self.radix.dec_lock(node)

        self.dn_pool[chosen.slot_id].zero_()
        self.conv_pool[chosen.slot_id].zero_()
        return chosen.slot_id, 0

    def checkpoint_slot(self, slot_id: int) -> None:
        """Insert all full 16-token pages of `slot_id` into RadixAttention and snapshot its BF16 recurrent state."""
        s = self.slots[slot_id]
        if s.is_multimodal or s.seq_len < self.BLOCK_SIZE or (s.seq_len % self.BLOCK_SIZE) != 0:
            return
        if s.seq_len <= s.last_ckpt_tokens:
            return
        n_pages = s.seq_len // self.BLOCK_SIZE
        if len(s.blocks) < n_pages or len(s.tokens) < s.seq_len:
            return

        new_node, canonical_blocks, dup_to_free = self.radix.insert_prefix(
            tokens=s.tokens[: s.seq_len],
            blocks=s.blocks[:n_pages],
            num_loops=s.num_loops,
            dn_slot=self.dn_pool[slot_id],
            conv_slot=self.conv_pool[slot_id],
            already_shared_blocks=s.radix_shared_blocks,
        )
        if dup_to_free:
            self.free_blocks.extend(dup_to_free)
        if new_node is not None:
            # Swap pin atomically: pin deeper node first, then release old ancestor pin
            self.radix.inc_lock(new_node)
            if s.radix_node is not None:
                self.radix.dec_lock(s.radix_node)
            s.radix_node = new_node
            s.radix_shared_blocks = len(canonical_blocks)
            s.blocks[: len(canonical_blocks)] = canonical_blocks
            t_blks = torch.tensor(canonical_blocks, device=self.device, dtype=torch.int32)
            self.block_tables[slot_id, : len(canonical_blocks)].copy_(t_blks)
            s.last_ckpt_tokens = s.seq_len

    def ensure_blocks(self, slot_id: int, target_seq_len: int) -> bool:
        """Ensure `slot_id` owns enough physical 16-token blocks for `target_seq_len`, evicting Radix LRU leaves if needed."""
        s = self.slots[slot_id]
        need = (target_seq_len + self.BLOCK_SIZE - 1) // self.BLOCK_SIZE
        if need > self.max_blocks_per_seq:
            return False
        if len(s.blocks) >= need:
            return True
        need_new = need - len(s.blocks)
        if len(self.free_blocks) < need_new:
            evicted = self.radix.evict(need_new - len(self.free_blocks))
            if evicted:
                self.free_blocks.extend(evicted)
        if len(self.free_blocks) < need_new:
            return False
        new_blks = [self.free_blocks.pop() for _ in range(need_new)]
        start_idx = len(s.blocks)
        s.blocks.extend(new_blks)
        t_blks = torch.tensor(new_blks, device=self.device, dtype=torch.int32)
        self.block_tables[slot_id, start_idx : start_idx + len(new_blks)].copy_(t_blks)
        return True

    def release_slot(self, slot_id: int, keep_warm: bool = True) -> None:
        s = self.slots[slot_id]
        if keep_warm and not s.is_multimodal and s.seq_len >= self.BLOCK_SIZE and (s.seq_len % self.BLOCK_SIZE) == 0:
            self.checkpoint_slot(slot_id)
        # Return ONLY private (non-Radix-owned) suffix blocks back to `free_blocks`!
        if len(s.blocks) > s.radix_shared_blocks:
            self.free_blocks.extend(s.blocks[s.radix_shared_blocks :])
        if s.radix_node is not None:
            self.radix.dec_lock(s.radix_node)
            s.radix_node = None
        s.radix_shared_blocks = 0
        s.last_ckpt_tokens = 0
        s.blocks.clear()
        s.tokens.clear()
        s.seq_len = 0
        s.is_multimodal = False
        s.state = "free"
        self.dn_pool[slot_id].zero_()
        self.conv_pool[slot_id].zero_()

    def clear_radix_cache(self) -> int:
        freed = self.radix.clear()
        if freed:
            self.free_blocks.extend(freed)
        return len(freed)

    def stats(self) -> Dict[str, Any]:
        return {
            "max_seqs": self.max_seqs,
            "dn_dtype": str(self.dn_dtype).replace("torch.", ""),
            "active_slots": sum(1 for s in self.slots if s.state == "active"),
            "free_slots": sum(1 for s in self.slots if s.state == "free"),
            "free_blocks": len(self.free_blocks),
            "total_blocks": self.num_blocks,
            "pool_tokens": self.pool_tokens,
            "used_tokens": (self.num_blocks - len(self.free_blocks)) * self.BLOCK_SIZE,
            "radix": self.radix.stats(),
        }


class SwarmBatchRunner:
    """Executes exact chunked paged prefill + CUDA-Graph batched decode (`B=1..16`) over `PagedSwarmPool`."""

    def __init__(
        self,
        eng: WarpQwen35Engine,
        pool: PagedSwarmPool,
        use_cuda_graph: bool = True,
    ) -> None:
        self.eng = eng
        self.pool = pool
        self.device = eng.device
        self.use_cuda_graph = bool(use_cuda_graph)
        self.max_b = pool.max_seqs
        self._hadamard_256 = _build_normalized_hadamard_256(self.device)

        # Static workspace buffers for batched decode (B <= max_b), CUDA-Graph safe!
        B = self.max_b
        D = eng.hidden_size
        I = eng.inter_size
        self.num_splits = eng._num_splits
        self.ws: Dict[str, torch.Tensor] = {
            "h_in": torch.empty((B, D), device=self.device, dtype=torch.bfloat16),
            "norm": torch.empty((B, D), device=self.device, dtype=torch.bfloat16),
            "in_all": torch.empty((B, 12352), device=self.device, dtype=torch.bfloat16),
            "qkv_silu": torch.empty((B, 8192), device=self.device, dtype=torch.bfloat16),
            "core_out": torch.empty((B, 32, 128), device=self.device, dtype=torch.bfloat16),
            "gn_out": torch.empty((B, 4096), device=self.device, dtype=torch.bfloat16),
            "proj_out": torch.empty((B, D), device=self.device, dtype=torch.bfloat16),
            "qkv_fa": torch.empty((B, 10240), device=self.device, dtype=torch.bfloat16),
            "q_fa": torch.empty((B, 16, 256), device=self.device, dtype=torch.bfloat16),
            "gate_fa": torch.empty((B, 16, 256), device=self.device, dtype=torch.bfloat16),
            "melt_k": torch.empty((B, 4, 256), device=self.device, dtype=torch.bfloat16),
            "melt_v": torch.empty((B, 4, 256), device=self.device, dtype=torch.bfloat16),
            "fa_out": torch.empty((B, 16, 256), device=self.device, dtype=torch.bfloat16),
            "po": torch.empty((B, 16, self.num_splits, 256), device=self.device, dtype=torch.float32),
            "pm": torch.empty((B, 16, self.num_splits), device=self.device, dtype=torch.float32),
            "pl": torch.empty((B, 16, self.num_splits), device=self.device, dtype=torch.float32),
            "gate_up": torch.empty((B, I * 2), device=self.device, dtype=torch.bfloat16),
            "swiglu": torch.empty((B, I), device=self.device, dtype=torch.bfloat16),
            "logits": torch.empty((B, eng.vocab_size), device=self.device, dtype=torch.bfloat16),
            "slot_ids": torch.zeros((B,), device=self.device, dtype=torch.int32),
            "pos_arr": torch.zeros((B,), device=self.device, dtype=torch.int32),
            "x_fp8": torch.empty((max(B, 16) * max(I, 4096),), device=self.device, dtype=torch.float8_e4m3fn),
            "x_sc": torch.empty((max(B, 16),), device=self.device, dtype=torch.float32),
        }
        self._num_splits_sparse = min(self.num_splits, 16)
        self._qsa_sink_mb = eng.qsa_sink_tokens // eng.qsa_block_size
        self._qsa_local_mb = (eng.qsa_local_tokens // eng.qsa_block_size) + 1
        self._qsa_k_sel = self._qsa_sink_mb + self._qsa_local_mb + eng.qsa_top_k_blocks
        if eng.qsa_enabled:
            max_mblocks = max(1024, (pool.max_seq_len + 3) // 4)
            self.ws.update(
                {
                    "qsa_q_raw": torch.empty((B, 256), device=self.device, dtype=torch.bfloat16),
                    "qsa_k_raw": torch.empty((B, 64), device=self.device, dtype=torch.bfloat16),
                    "qsa_hw_raw": torch.empty((B, 4), device=self.device, dtype=torch.bfloat16),
                    "qsa_q_out": torch.empty((B, 4, 64), device=self.device, dtype=torch.bfloat16),
                    "qsa_hw_out": torch.empty((B, 4), device=self.device, dtype=torch.float32),
                    "qsa_scores_flat": torch.empty((B * max_mblocks,), device=self.device, dtype=torch.float32),
                    "qsa_sel_mblocks": torch.zeros((pool.num_full_slots, B, self._qsa_k_sel), device=self.device, dtype=torch.int32),
                    "qsa_lora_tmp": torch.empty((B, 16), device=self.device, dtype=torch.bfloat16),
                    "po_sp": torch.empty((B, 16, self._num_splits_sparse, 256), device=self.device, dtype=torch.float32),
                    "pm_sp": torch.empty((B, 16, self._num_splits_sparse), device=self.device, dtype=torch.float32),
                    "pl_sp": torch.empty((B, 16, self._num_splits_sparse), device=self.device, dtype=torch.float32),
                }
            )
        self._graphs: Dict[Tuple[int, int, int], torch.cuda.CUDAGraph] = {}

    def _qsa_cap_for_pos(self, max_pos: int) -> int:
        """Select a small set of CUDA-Graph-friendly micro-block score capacities (0 = dense fast path)."""
        if (not self.eng.qsa_enabled) or (max_pos < self.eng.qsa_min_ctx):
            return 0
        need_mb = max((max_pos + 4) >> 2, self._qsa_k_sel)
        for cap in (1024, 4096, 16384, 65536):
            if need_mb <= cap:
                return cap
        return ((need_mb + 4095) // 4096) * 4096

    def _update_qsa_k_idx_prefill(
        self,
        slot_id: int,
        f_slot: int,
        l_idx: int,
        norm: torch.Tensor,
        pos0: int,
    ) -> None:
        """Exact MFlashKV 4x softmax-pooled INT8 micro-block indexer update during chunked prefill."""
        eng = self.eng
        pool = self.pool
        qsa = eng.qsa_layers[l_idx]
        L = int(norm.shape[0])
        k_raw = F.linear(norm, qsa["w_k_idx"])  # [L, 64] BF16
        kf = k_raw.float()
        inv_rms = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eng.eps)
        k_tok = (kf * inv_rms * (1.0 + qsa["k_idx_norm"].float())).to(torch.bfloat16)  # [L, 64]

        first_mb = pos0 >> 2
        last_mb = (pos0 + L - 1) >> 2
        n_mb = last_mb - first_mb + 1
        pad_l = pos0 & 3
        pad_r = (last_mb + 1) * 4 - (pos0 + L)

        # Stitch any partial leading micro-block tokens saved in `k_idx_cur` from previous chunk
        if pad_l > 0:
            lead = pool.k_idx_cur[slot_id, f_slot, :pad_l]
            k_cat = torch.cat([lead, k_tok], dim=0)
        else:
            k_cat = k_tok
        if pad_r > 0:
            k_cat = F.pad(k_cat, (0, 0, 0, pad_r))

        valid = torch.ones((n_mb * 4,), device=self.device, dtype=torch.bool)
        if pad_r > 0:
            valid[-pad_r:] = False
        valid_2d = valid.view(n_mb, 4)

        k_blk = k_cat.view(n_mb, 4, 64)
        # Keep trailing partial micro-block in `k_idx_cur` for the next chunk/decode step
        tail_valid = 4 - pad_r
        if tail_valid < 4:
            pool.k_idx_cur[slot_id, f_slot, :tail_valid].copy_(k_blk[-1, :tail_valid])

        logits = torch.einsum("nbd,d->nb", k_blk.float(), qsa["q_pool"]) * 0.125
        logits = logits.masked_fill(~valid_2d, -1e9)
        pw = F.softmax(logits, dim=-1)
        kp = torch.einsum("nb,nbd->nd", pw, k_blk.float()).to(torch.bfloat16)

        mb_ids = torch.arange(first_mb, last_mb + 1, device=self.device, dtype=torch.long)
        blk_pos = (mb_ids * 4).float()
        freqs = blk_pos.unsqueeze(-1) * eng.inv_freq.unsqueeze(0)  # [n_mb, 32]
        cs = freqs.cos().to(torch.bfloat16)
        sn = freqs.sin().to(torch.bfloat16)
        k1, k2 = kp[:, :32], kp[:, 32:64]
        kr = torch.cat([k1 * cs - k2 * sn, k2 * cs + k1 * sn], dim=-1).float()

        amax = kr.abs().amax(dim=-1)
        sc = (amax / 127.0).clamp_min(1e-8)
        kq8 = torch.round((kr / sc.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)

        phys_blks = pool.block_tables[slot_id, (mb_ids >> 2)].long()
        sub_mbs = mb_ids & 3
        pool.k_idx_pool[phys_blks, f_slot, sub_mbs] = kq8
        pool.k_idx_scale_pool[phys_blks, f_slot, sub_mbs] = sc
    def _run_decode_body_batched(self, B: int, num_loops: int, qsa_cap_mblocks: int = 0) -> None:
        """Exact batched forward body over `ws['h_in'][:B]` using `ws['slot_ids'][:B]` & `ws['pos_arr'][:B]`."""
        eng = self.eng
        pool = self.pool
        ws = self.ws
        h = ws["h_in"][:B]
        norm = ws["norm"][:B]
        in_all = ws["in_all"][:B]
        qkv_silu = ws["qkv_silu"][:B]
        core_out = ws["core_out"][:B]
        gn_out = ws["gn_out"][:B]
        proj_out = ws["proj_out"][:B]
        qkv_fa = ws["qkv_fa"][:B]
        q_fa = ws["q_fa"][:B]
        gate_fa = ws["gate_fa"][:B]
        melt_k = ws["melt_k"][:B]
        melt_v = ws["melt_v"][:B]
        fa_out = ws["fa_out"][:B]
        po, pm, pl = ws["po"][:B], ws["pm"][:B], ws["pl"][:B]
        gate_up = ws["gate_up"][:B]
        swiglu = ws["swiglu"][:B]
        slot_ids = ws["slot_ids"][:B]
        pos_arr = ws["pos_arr"][:B]
        x_fp8 = ws["x_fp8"]
        x_sc = ws["x_sc"]

        def run_layer(l_idx: int, loop_idx: int, cur_h: torch.Tensor) -> torch.Tensor:
            layer = eng.layers[l_idx]
            eng.ext.rmsnorm_zero(cur_h, layer["in_norm"], norm, eng.eps)
            if layer["type"] == "linear_attention":
                dn_s = pool.dn_map[(l_idx, loop_idx if eng.core_start <= l_idx < eng.core_end else 0)]
                layer["in_proj_all"].forward(norm, out=in_all, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                eng.ext.causal_conv1d_silu_batch(
                    in_all, pool.conv_pool, slot_ids, dn_s, layer["conv_w"], qkv_silu, True
                )
                eng.ext.deltanet_recurrent_batch(
                    qkv_silu,
                    in_all,
                    layer["beta_bias"],
                    layer["A_log"],
                    layer["dt_bias"],
                    pool.dn_pool,
                    slot_ids,
                    dn_s,
                    core_out,
                    True,
                )
                eng.ext.rmsnorm_gated(core_out, in_all, layer["gn_w"], gn_out, eng.eps)
                layer["out_proj"].forward(gn_out, out=proj_out, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
            else:
                f_slot = pool.full_attn_map[l_idx]
                write_kv = (loop_idx == 0) or not (eng.core_start <= l_idx < eng.core_end)
                melt_g = eng.shared_kv_gates[min(loop_idx, len(eng.shared_kv_gates) - 1)]
                layer["qkv"].forward(norm, out=qkv_fa, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                use_qsa_sparse = eng.qsa_enabled and (qsa_cap_mblocks > 0)
                if use_qsa_sparse:
                    qsa = eng.qsa_layers[l_idx]
                    lora_tmp = ws["qsa_lora_tmp"][:B]
                    torch.matmul(norm, qsa["q_lora_A"].t(), out=lora_tmp)
                    qkv_fa[:, :8192].addmm_(lora_tmp, qsa["q_lora_B"].t())
                eng.ext.qkv_rope_kvwrite_paged_q4(
                    qkv_fa,
                    layer["q_norm"],
                    layer["k_norm"],
                    eng.inv_freq,
                    eng.q4_signs,
                    pos_arr,
                    slot_ids,
                    pool.block_tables,
                    f_slot,
                    q_fa,
                    gate_fa,
                    pool.k_pool_q4,
                    pool.k_scale_pool,
                    pool.v_pool_q4,
                    pool.v_scale_pool,
                    melt_k,
                    melt_v,
                    melt_g,
                    write_kv,
                    False,
                    eng.eps,
                )
                if eng.qsa_enabled and write_kv:
                    qsa = eng.qsa_layers[l_idx]
                    q_raw = ws["qsa_q_raw"][:B]
                    k_raw = ws["qsa_k_raw"][:B]
                    hw_raw = ws["qsa_hw_raw"][:B]
                    q_idx_out = ws["qsa_q_out"][:B]
                    hw_out = ws["qsa_hw_out"][:B]
                    torch.matmul(norm, qsa["w_q_idx"].t(), out=q_raw)
                    torch.matmul(norm, qsa["w_k_idx"].t(), out=k_raw)
                    torch.matmul(norm, qsa["w_head_w"].t(), out=hw_raw)
                    eng.ext.qsa_prep_and_kvwrite_paged_q8(
                        q_raw,
                        k_raw,
                        hw_raw,
                        qsa["b_head_w"],
                        qsa["q_idx_norm"],
                        qsa["k_idx_norm"],
                        qsa["q_pool"],
                        eng.inv_freq,
                        pos_arr,
                        slot_ids,
                        pool.block_tables,
                        f_slot,
                        q_idx_out,
                        hw_out,
                        pool.k_idx_cur,
                        pool.k_idx_pool,
                        pool.k_idx_scale_pool,
                        True,
                        eng.eps,
                    )
                    if use_qsa_sparse:
                        scores_buf = ws["qsa_scores_flat"][: B * qsa_cap_mblocks].view(B, qsa_cap_mblocks)
                        eng.ext.qsa_indexer_score_paged_q8(
                            q_idx_out,
                            hw_out,
                            pool.k_idx_pool,
                            pool.k_idx_scale_pool,
                            pos_arr,
                            slot_ids,
                            pool.block_tables,
                            f_slot,
                            scores_buf,
                            self._qsa_sink_mb,
                            self._qsa_local_mb,
                        )
                        _, top_mb = torch.topk(scores_buf, k=self._qsa_k_sel, dim=-1, sorted=False)
                        ws["qsa_sel_mblocks"][f_slot, :B].copy_(top_mb.to(torch.int32))
                if use_qsa_sparse:
                    eng.ext.flash_decode_paged_q4_sparse(
                        q_fa,
                        pool.k_pool_q4,
                        pool.k_scale_pool,
                        pool.v_pool_q4,
                        pool.v_scale_pool,
                        melt_k,
                        melt_v,
                        gate_fa,
                        eng.q4_signs,
                        pos_arr,
                        slot_ids,
                        pool.block_tables,
                        f_slot,
                        ws["qsa_sel_mblocks"][f_slot, :B],
                        ws["po_sp"][:B],
                        ws["pm_sp"][:B],
                        ws["pl_sp"][:B],
                        fa_out,
                        not write_kv,
                    )
                else:
                    eng.ext.flash_decode_paged_q4(
                        q_fa,
                        pool.k_pool_q4,
                        pool.k_scale_pool,
                        pool.v_pool_q4,
                        pool.v_scale_pool,
                        melt_k,
                        melt_v,
                        gate_fa,
                        eng.q4_signs,
                        pos_arr,
                        slot_ids,
                        pool.block_tables,
                        f_slot,
                        po,
                        pm,
                        pl,
                        fa_out,
                        not write_kv,
                    )
                layer["o_proj"].forward(fa_out.view(B, 4096), out=proj_out, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                if use_qsa_sparse:
                    qsa = eng.qsa_layers[l_idx]
                    lora_tmp = ws["qsa_lora_tmp"][:B]
                    torch.matmul(fa_out.view(B, 4096), qsa["o_lora_A"].t(), out=lora_tmp)
                    proj_out.addmm_(lora_tmp, qsa["o_lora_B"].t())
            # MLP: fused m1 kernel at B=1, BF16 Tensor Core W4A16 WMMA at B=2..16!
            if B == 1 and layer["gate_up"].mode == "w4a16" and layer["down"].mode == "w4a16":
                eng.ext.w4a16_mlp_fused_m1(
                    proj_out,
                    cur_h,
                    layer["post_norm"],
                    layer["gate_up"].weight,
                    layer["gate_up"].scale,
                    layer["down"].weight,
                    layer["down"].scale,
                    norm,
                    swiglu,
                    eng.eps,
                )
                if layer["down"].mopd_b is not None and layer["down"].mopd_a is not None:
                    eng.ext.lora_fa_add_m1(
                        swiglu, layer["down"].mopd_a, layer["down"].mopd_b, cur_h, layer["down"].mopd_scale
                    )
                if layer["down"].lora_b is not None and layer["down"].lora_a is not None:
                    eng.ext.lora_fa_add_m1(
                        swiglu, layer["down"].lora_a, layer["down"].lora_b, cur_h, layer["down"].lora_scale
                    )
            else:
                eng.ext.add_rmsnorm_zero(proj_out, cur_h, layer["post_norm"], norm, eng.eps)
                layer["gate_up"].forward(norm, out=gate_up, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                eng.ext.swiglu(gate_up, swiglu)
                layer["down"].forward(swiglu, out=proj_out, x_fp8_buf=x_fp8, x_scale_buf=x_sc)
                cur_h.add_(proj_out)

            if eng.enable_overrefusal and l_idx in eng.overrefusal_dirs:
                eng.ext.overrefusal_project(cur_h, eng.overrefusal_dirs[l_idx], eng.overrefusal_strength)
            return cur_h

        # 1. Prelude [0..7]
        for idx in range(0, eng.core_start):
            h = run_layer(idx, 0, h)

        # 2. Looped Core [8..23] x num_loops + NCM Concept Pyramid
        history: List[torch.Tensor] = [h.clone()]
        ncm_res: Optional[torch.Tensor] = None
        for lp in range(num_loops):
            if lp > 0:
                h = eng._loop_attn_res_mix(history, lp)
            h = h + eng.loop_step_embed[lp].unsqueeze(0)
            for idx in range(eng.core_start, eng.core_end):
                h = run_layer(idx, lp, h)
            if eng._wsp_active:
                h = h + (h @ eng.wsp_down) @ eng.wsp_up
            if eng.enable_ncm and eng.ncm_pyramid is not None:
                h, ncm_res, _, _ = eng.ncm_pyramid.infer_scale(lp, h, ncm_res)
            history.append(h.clone())

        # 3. Coda [24..31]
        if len(history) > 1:
            h = eng._loop_attn_res_mix(history, None)
        for idx in range(eng.core_end, eng.num_layers):
            h = run_layer(idx, 0, h)

        # 4. Final Norm + LM Head
        eng.ext.rmsnorm_zero(h, eng.final_norm_w, norm, eng.eps)
        eng.lm_head.forward(norm, out=ws["logits"][:B], x_fp8_buf=x_fp8, x_scale_buf=x_sc)

    @torch.no_grad()
    def decode_step_batch(
        self,
        slot_ids: List[int],
        token_ids: List[int],
        num_loops: int,
    ) -> torch.Tensor:
        """Advance `B = len(slot_ids)` active sequences by 1 token in lockstep; returns `[B, vocab]` logits."""
        B = len(slot_ids)
        assert 1 <= B <= self.max_b
        pos_list = []
        for s_id, tid in zip(slot_ids, token_ids):
            sm = self.pool.slots[s_id]
            pos = sm.seq_len
            if not self.pool.ensure_blocks(s_id, pos + 1):
                raise RuntimeError(f"PagedSwarmPool out of KV blocks at seq_len={pos + 1}")
            pos_list.append(pos)

        tok_t = torch.tensor(token_ids, device=self.device, dtype=torch.long)
        self.ws["h_in"][:B].copy_(self.eng._embed(tok_t))
        self.ws["slot_ids"][:B].copy_(torch.tensor(slot_ids, device=self.device, dtype=torch.int32))
        self.ws["pos_arr"][:B].copy_(torch.tensor(pos_list, device=self.device, dtype=torch.int32))

        qsa_cap = self._qsa_cap_for_pos(max(pos_list))
        key = (B, num_loops, qsa_cap)
        if self.use_cuda_graph and key in self._graphs:
            self._graphs[key].replay()
        elif self.use_cuda_graph:
            # Warmup cuBLAS/allocator on first encounter eagerly, capture on second encounter -> ZERO duplicate mutation!
            warm_key = (-B, num_loops, qsa_cap)
            if warm_key not in self._graphs:
                self._run_decode_body_batched(B, num_loops, qsa_cap)
                self._graphs[warm_key] = None  # type: ignore[assignment]
            else:
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._run_decode_body_batched(B, num_loops, qsa_cap)
                self._graphs[key] = g
                g.replay()
        else:
            self._run_decode_body_batched(B, num_loops, qsa_cap)
        for s_id, tid in zip(slot_ids, token_ids):
            sm = self.pool.slots[s_id]
            sm.seq_len += 1
            sm.tokens.append(int(tid))

        return self.ws["logits"][:B]

    @torch.no_grad()
    def prefill_chunk_into_slot(
        self,
        slot_id: int,
        chunk_ids: List[int],
        num_loops: int,
        chunk_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Prefill `L` tokens into `slot_id`'s paged Q4 KV + DeltaNet state; returns `[1, vocab]` last-token logits."""
        eng = self.eng
        pool = self.pool
        sm = pool.slots[slot_id]
        pos0 = sm.seq_len
        L = len(chunk_ids) if chunk_embeds is None else int(chunk_embeds.size(0))
        if L <= 0:
            raise ValueError("Empty prefill chunk")

        # Fast path: single-token chunk uses exact batched decode kernel!
        if L == 1 and chunk_embeds is None:
            return self.decode_step_batch([slot_id], [chunk_ids[0]], num_loops)

        if not pool.ensure_blocks(slot_id, pos0 + L):
            raise RuntimeError(f"PagedSwarmPool out of KV blocks during prefill (pos0={pos0}, L={L})")

        if chunk_embeds is not None:
            h = chunk_embeds.to(device=self.device, dtype=torch.bfloat16)
        else:
            h = eng._embed(torch.tensor(chunk_ids, device=self.device, dtype=torch.long))

        slot_t = torch.tensor([slot_id], device=self.device, dtype=torch.int32)
        pos0_t = torch.tensor([pos0], device=self.device, dtype=torch.int32)
        kv_len = pos0 + L

        # Precompute causal mask once for this chunk when pos0 > 0
        causal_mask: Optional[torch.Tensor] = None
        if pos0 > 0:
            causal_mask = torch.ones((L, kv_len), device=self.device, dtype=torch.bool).tril(diagonal=pos0)

        def run_layer_chunk(l_idx: int, loop_idx: int, cur_h: torch.Tensor) -> torch.Tensor:
            layer = eng.layers[l_idx]
            norm = torch.empty_like(cur_h)
            eng.ext.rmsnorm_zero(cur_h, layer["in_norm"], norm, eng.eps)
            if layer["type"] == "linear_attention":
                dn_s = pool.dn_map[(l_idx, loop_idx if eng.core_start <= l_idx < eng.core_end else 0)]
                in_all = layer["in_proj_all"].forward(norm)
                qkv_silu = torch.empty((L, 8192), device=self.device, dtype=torch.bfloat16)
                eng.ext.causal_conv1d_silu_step(in_all, pool.conv_pool[slot_id, dn_s], layer["conv_w"], qkv_silu, True)
                core_out = torch.empty((L, 32, 128), device=self.device, dtype=torch.bfloat16)
                eng.ext.deltanet_recurrent_step(
                    qkv_silu,
                    in_all,
                    layer["beta_bias"],
                    layer["A_log"],
                    layer["dt_bias"],
                    pool.dn_pool[slot_id, dn_s],
                    core_out,
                    True,
                )
                gn_out = torch.empty((L, 4096), device=self.device, dtype=torch.bfloat16)
                eng.ext.rmsnorm_gated(core_out, in_all, layer["gn_w"], gn_out, eng.eps)
                attn_out = layer["out_proj"].forward(gn_out)
            else:
                f_slot = pool.full_attn_map[l_idx]
                write_kv = (loop_idx == 0) or not (eng.core_start <= l_idx < eng.core_end)
                melt_g = eng.shared_kv_gates[min(loop_idx, len(eng.shared_kv_gates) - 1)]
                qkv_fa = layer["qkv"].forward(norm)
                q_rot = torch.empty((L, 16, 256), device=self.device, dtype=torch.bfloat16)
                gate = torch.empty((L, 16, 256), device=self.device, dtype=torch.bfloat16)
                melt_k = torch.empty((L, 4, 256), device=self.device, dtype=torch.bfloat16)
                melt_v = torch.empty((L, 4, 256), device=self.device, dtype=torch.bfloat16)
                eng.ext.qkv_rope_kvwrite_paged_q4(
                    qkv_fa,
                    layer["q_norm"],
                    layer["k_norm"],
                    eng.inv_freq,
                    eng.q4_signs,
                    pos0_t,
                    slot_t,
                    pool.block_tables,
                    f_slot,
                    q_rot,
                    gate,
                    pool.k_pool_q4,
                    pool.k_scale_pool,
                    pool.v_pool_q4,
                    pool.v_scale_pool,
                    melt_k,
                    melt_v,
                    melt_g,
                    write_kv,
                    True,
                    eng.eps,
                )
                if eng.qsa_enabled and write_kv:
                    self._update_qsa_k_idx_prefill(slot_id, f_slot, l_idx, norm, pos0)
                # Gather exact rotated Q4 K/V prefix [0..kv_len) for FlashAttention SDPA!
                k_all = torch.empty((kv_len, 4, 256), device=self.device, dtype=torch.bfloat16)
                v_all = torch.empty((kv_len, 4, 256), device=self.device, dtype=torch.bfloat16)
                eng.ext.dequant_paged_q4_prefix(
                    pool.k_pool_q4,
                    pool.k_scale_pool,
                    pool.v_pool_q4,
                    pool.v_scale_pool,
                    pool.block_tables,
                    slot_id,
                    f_slot,
                    k_all,
                    v_all,
                )
                if not write_kv:
                    k_all[pos0:kv_len].copy_(melt_k)
                    v_all[pos0:kv_len].copy_(melt_v)
                q_t = q_rot.transpose(0, 1).unsqueeze(0)  # [1, 16, L, 256]
                k_t = k_all.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)  # [1, 16, kv_len, 256]
                v_t = v_all.transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
                if pos0 == 0:
                    o_rot = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
                else:
                    o_rot = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=causal_mask)
                # Exact inverse orthogonal transform R^T = D * H, then sigmoid gate!
                o_rot = o_rot[0].transpose(0, 1).contiguous()  # [L, 16, 256]
                o_unrot = torch.matmul(o_rot, self._hadamard_256) * eng.q4_signs.to(torch.bfloat16)
                fa_out = (o_unrot.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).view(L, 4096)
                attn_out = layer["o_proj"].forward(fa_out)

            eng.ext.add_rmsnorm_zero(attn_out, cur_h, layer["post_norm"], norm, eng.eps)
            gate_up = layer["gate_up"].forward(norm)
            swiglu = torch.empty((L, eng.inter_size), device=self.device, dtype=torch.bfloat16)
            eng.ext.swiglu(gate_up, swiglu)
            cur_h.add_(layer["down"].forward(swiglu))
            if eng.enable_overrefusal and l_idx in eng.overrefusal_dirs:
                eng.ext.overrefusal_project(cur_h, eng.overrefusal_dirs[l_idx], eng.overrefusal_strength)
            return cur_h

        for idx in range(0, eng.core_start):
            h = run_layer_chunk(idx, 0, h)
        history: List[torch.Tensor] = [h.clone()]
        ncm_res: Optional[torch.Tensor] = None
        for lp in range(num_loops):
            if lp > 0:
                h = eng._loop_attn_res_mix(history, lp)
            h = h + eng.loop_step_embed[lp].unsqueeze(0)
            for idx in range(eng.core_start, eng.core_end):
                h = run_layer_chunk(idx, lp, h)
            if eng._wsp_active:
                h = h + (h @ eng.wsp_down) @ eng.wsp_up
            if eng.enable_ncm and eng.ncm_pyramid is not None:
                h, ncm_res, _, _ = eng.ncm_pyramid.infer_scale(lp, h, ncm_res)
            history.append(h.clone())
        if len(history) > 1:
            h = eng._loop_attn_res_mix(history, None)
        for idx in range(eng.core_end, eng.num_layers):
            h = run_layer_chunk(idx, 0, h)

        # Only run LM head on the last token of the chunk!
        last_norm = torch.empty((1, eng.hidden_size), device=self.device, dtype=torch.bfloat16)
        eng.ext.rmsnorm_zero(h[-1:], eng.final_norm_w, last_norm, eng.eps)
        logits = eng.lm_head.forward(last_norm)

        sm.seq_len += L
        if chunk_embeds is None:
            sm.tokens.extend(int(t) for t in chunk_ids)
        else:
            sm.tokens.extend(int(t) for t in chunk_ids[:L])
        return logits


@dataclass
class _ActiveReq:
    req_id: int
    prompt_ids: List[int]
    inputs_embeds: Optional[torch.Tensor]
    starts_in_think: bool
    num_loops: int
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    presence_penalty: float
    sampling_params: SamplingParams
    sampling_state: SamplingState
    on_token: Optional[Callable[[int], None]]
    cancel_check: Optional[Callable[[], bool]]
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future
    slot_id: int = -1
    cached_tokens: int = 0
    prefill_cursor: int = 0
    generated_ids: List[int] = field(default_factory=list)
    last_tok: int = -1
    t_submit: float = field(default_factory=time.perf_counter)
    t_first_tok: float = 0.0
    t_prefill_start: float = 0.0
    t_prefill_end: float = 0.0


class WarpContinuousBatcher:
    """Iteration-level async continuous batcher (`C=1..16`) with chunked prefill & warm multi-turn LRU slots."""

    def __init__(
        self,
        eng: WarpQwen35Engine,
        gpu_lock: Optional[threading.Lock] = None,
        max_seqs: int = 16,
        pool_tokens: Optional[int] = None,
        prefill_chunk: int = 512,
        use_cuda_graph: bool = True,
    ) -> None:
        self.eng = eng
        self.gpu_lock = gpu_lock or threading.Lock()
        self.pool = PagedSwarmPool(eng, max_seqs=max_seqs, pool_tokens=pool_tokens)
        self.runner = SwarmBatchRunner(eng, self.pool, use_cuda_graph=use_cuda_graph)
        self.prefill_chunk = int(prefill_chunk)
        self._pending: "queue.Queue[_ActiveReq]" = queue.Queue()
        self._active: List[_ActiveReq] = []
        self._prefilling: List[_ActiveReq] = []
        self._req_counter = 0
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self.peak_batch_size = 0
        self.total_batched_steps = 0
        self.total_tokens_generated = 0
        self.total_grammar_jump_tokens = 0
        self.total_dry_penalized_steps = 0
        self._specials: SpecialTokenIds = getattr(eng, "special_token_ids", SpecialTokenIds.from_tokenizer(eng.tokenizer))
        self._thread = threading.Thread(target=self._worker_loop, name="warp-swarm-batcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        self._thread.join(timeout=5.0)

    def invalidate_graphs(self) -> None:
        """Call if adapter weights are structurally rebound (not needed for in-place LoRA updates)."""
        self.runner._graphs.clear()

    async def generate_async(
        self,
        prompt_ids: List[int],
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        starts_in_think: bool = False,
        num_loops: int = 3,
        max_new_tokens: int = 1024,
        temperature: float = 0.6,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        sampling_params: Optional[SamplingParams] = None,
        tool_matcher: Optional[ToolCallMatcher] = None,
        on_token: Optional[Callable[[int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> WarpGenerateResult:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._req_counter += 1
        sp = sampling_params if sampling_params is not None else SamplingParams(
            temperature=float(temperature),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            presence_penalty=float(presence_penalty),
            dry_multiplier=0.0 if float(temperature) <= 0.0 else 0.8,
        )
        st = SamplingState(
            in_think=bool(starts_in_think),
            tool_matcher=tool_matcher,
        )
        req = _ActiveReq(
            req_id=self._req_counter,
            prompt_ids=list(prompt_ids),
            inputs_embeds=inputs_embeds,
            starts_in_think=starts_in_think,
            num_loops=int(num_loops),
            max_new_tokens=max(1, int(max_new_tokens)),
            temperature=float(sp.temperature),
            top_p=float(sp.top_p),
            repetition_penalty=float(sp.repetition_penalty),
            presence_penalty=float(sp.presence_penalty),
            sampling_params=sp,
            sampling_state=st,
            on_token=on_token,
            cancel_check=cancel_check,
            loop=loop,
            future=fut,
        )
        self._pending.put(req)
        self._wake_evt.set()
        return await fut
    def _finish_req(self, req: _ActiveReq, exc: Optional[Exception] = None) -> None:
        if req.slot_id >= 0:
            self.pool.release_slot(req.slot_id, keep_warm=(exc is None))
            req.slot_id = -1
        if exc is not None:
            if not req.future.done():
                req.loop.call_soon_threadsafe(req.future.set_exception, exc)
            return
        t_end = time.perf_counter()
        n_gen = len(req.generated_ids)
        ttft = (req.t_first_tok - req.t_submit) if req.t_first_tok > 0 else (t_end - req.t_submit)
        dec_dt = max(1e-6, t_end - req.t_first_tok) if req.t_first_tok > 0 else max(1e-6, t_end - req.t_submit)
        pf_dt = max(1e-6, req.t_prefill_end - req.t_prefill_start) if req.t_prefill_end > 0 else 1e-6
        new_p = max(1, len(req.prompt_ids) - req.cached_tokens)
        text = self.eng.tokenizer.decode(req.generated_ids, skip_special_tokens=True)
        if req.sampling_state.tool_matcher is not None:
            self.total_grammar_jump_tokens += req.sampling_state.tool_matcher.forced_jump_tokens
        self.total_dry_penalized_steps += req.sampling_state.dry_penalized_steps
        res = WarpGenerateResult(
            generated_ids=list(req.generated_ids),
            text=text,
            prompt_tokens=len(req.prompt_ids),
            completion_tokens=n_gen,
            loops_executed=req.num_loops,
            ttft_s=ttft,
            decode_s=dec_dt,
            total_s=t_end - req.t_submit,
            decode_tok_s=(max(0, n_gen - 1) / dec_dt) if n_gen > 1 else (n_gen / max(1e-6, t_end - req.t_submit)),
            prefill_tok_s=new_p / pf_dt,
            cached_tokens=req.cached_tokens,
            new_prompt_tokens=new_p,
            thinking_route="verbal" if req.starts_in_think else "direct",
            think_tokens_used=req.sampling_state.think_tokens,
            think_budget_hit=req.sampling_state.thinking_budget_forced,
        )
        if not req.future.done():
            req.loop.call_soon_threadsafe(req.future.set_result, res)

    def _admit_pending(self) -> None:
        while not self._pending.empty() and self.pool.has_available_slot():
            try:
                req = self._pending.get_nowait()
            except queue.Empty:
                break
            if req.cancel_check and req.cancel_check():
                self._finish_req(req)
                continue
            acq = self.pool.acquire_slot(
                req.prompt_ids,
                req.num_loops,
                is_multimodal=(req.inputs_embeds is not None),
            )
            if acq is None:
                self._pending.put(req)
                break
            slot_id, matched = acq
            req.slot_id = slot_id
            req.cached_tokens = matched
            req.prefill_cursor = matched
            req.t_prefill_start = time.perf_counter()
            self._prefilling.append(req)

    def _step_prefill_one_chunk(self) -> bool:
        """Advance one prefilling request by up to `prefill_chunk` tokens (interleaved with decode!)."""
        if not self._prefilling:
            return False
        req = self._prefilling[0]
        if req.cancel_check and req.cancel_check():
            self._prefilling.pop(0)
            self._finish_req(req)
            return True
        total_len = len(req.prompt_ids) if req.inputs_embeds is None else int(req.inputs_embeds.size(0))
        end_c = min(total_len, req.prefill_cursor + self.prefill_chunk)
        # Align cleanly to the final full 16-token page of the prompt so RadixAttention ALWAYS
        # checkpoints the prompt boundary (within <=15 tokens of end of prompt!) for instant next-turn reuse!
        p_aligned = (total_len // self.pool.BLOCK_SIZE) * self.pool.BLOCK_SIZE
        if req.inputs_embeds is None and req.prefill_cursor < p_aligned < end_c:
            end_c = p_aligned
        c_ids = req.prompt_ids[req.prefill_cursor : end_c]
        c_emb = req.inputs_embeds[req.prefill_cursor : end_c] if req.inputs_embeds is not None else None
        try:
            logits = self.runner.prefill_chunk_into_slot(req.slot_id, c_ids, req.num_loops, chunk_embeds=c_emb)
        except Exception as exc:
            self._prefilling.pop(0)
            self._finish_req(req, exc=exc)
            return True
        req.prefill_cursor = end_c

        # Multi-resolution Radix checkpoints: every 512 tok up to 4K (shared swarm system prompts/tools!),
        # every 2,048 tok above 4K (deep 100K+ omp turns!), plus exact prompt-end page boundary `p_aligned`!
        if req.inputs_embeds is None and end_c > 0 and (end_c % self.pool.BLOCK_SIZE) == 0:
            sm = self.pool.slots[req.slot_id]
            interval = self.pool.ckpt_interval_for(end_c)
            if end_c == p_aligned or (end_c - sm.last_ckpt_tokens) >= interval:
                self.pool.checkpoint_slot(req.slot_id)

        if req.prefill_cursor >= total_len:
            self._prefilling.pop(0)
            req.t_prefill_end = time.perf_counter()
            first_tok = sample_next_token(logits[0], req.sampling_params, req.sampling_state, self._specials, recent_tokens=None)
            req.t_first_tok = time.perf_counter()
            req.generated_ids.append(first_tok)
            req.last_tok = first_tok
            self.total_tokens_generated += 1
            if req.on_token is not None:
                req.on_token(first_tok)
            if first_tok in self.eng.stop_token_ids or len(req.generated_ids) >= req.max_new_tokens:
                self._finish_req(req)
            else:
                self._active.append(req)
        return True

    def _step_decode_active(self) -> None:
        if not self._active:
            return
        # Retire any cancelled requests before launching GPU step
        still: List[_ActiveReq] = []
        for r in self._active:
            if r.cancel_check and r.cancel_check():
                self._finish_req(r)
            else:
                still.append(r)
        self._active = still
        if not self._active:
            return

        # Group active requests by num_loops (almost always 1 single group of all B active agents!)
        groups: Dict[int, List[_ActiveReq]] = {}
        for r in self._active:
            groups.setdefault(r.num_loops, []).append(r)

        next_active: List[_ActiveReq] = []
        for n_loops, reqs in groups.items():
            B = len(reqs)
            if B > self.peak_batch_size:
                self.peak_batch_size = B
            slot_ids = [r.slot_id for r in reqs]
            tok_ids = [r.last_tok for r in reqs]
            try:
                logits = self.runner.decode_step_batch(slot_ids, tok_ids, n_loops)
            except Exception as exc:
                for r in reqs:
                    self._finish_req(r, exc=exc)
                continue
            self.total_batched_steps += 1
            for b, r in enumerate(reqs):
                nxt = sample_next_token(
                    logits[b],
                    r.sampling_params,
                    r.sampling_state,
                    self._specials,
                    recent_tokens=r.generated_ids,
                )
                r.generated_ids.append(nxt)
                r.last_tok = nxt
                self.total_tokens_generated += 1
                if r.on_token is not None:
                    r.on_token(nxt)
                # Exact periodic-tail circuit breaker: stop runaway 3x verbatim loops (e.g. duplicate tool calls)
                hit_loop = False
                n_gen = len(r.generated_ids)
                if n_gen >= 48 and (n_gen & 7) == 0:
                    g = r.generated_ids
                    max_p = min(192, n_gen // 3)
                    for p in range(16, max_p + 1):
                        if g[-p:] == g[-2 * p : -p] and g[-p:] == g[-3 * p : -2 * p]:
                            hit_loop = True
                            break
                if nxt in self.eng.stop_token_ids or n_gen >= r.max_new_tokens or hit_loop:
                    self._finish_req(r)
                else:
                    # Lightweight periodic decode checkpoint every 64 tokens so long replies also hit Radix!
                    sm = self.pool.slots[r.slot_id]
                    if not sm.is_multimodal and (sm.seq_len % 64) == 0:
                        self.pool.checkpoint_slot(r.slot_id)
                    next_active.append(r)
        self._active = next_active

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            if not self._active and not self._prefilling and self._pending.empty():
                self._wake_evt.wait(timeout=0.05)
                self._wake_evt.clear()
                continue
            with self.gpu_lock:
                self._admit_pending()
                if not self._active and self._prefilling:
                    # Drain burst prefills up to 0.5s per lock hold so short C=16 bursts join B=16 on step 1
                    # while 100K+ prefills yield gpu_lock every 0.5s for responsive admin/reset calls!
                    t_lock = time.perf_counter()
                    while self._prefilling and (time.perf_counter() - t_lock) < 0.5:
                        self._step_prefill_one_chunk()
                        self._admit_pending()
                else:
                    # Interleave 1 prefill chunk per decode step so running agents keep smooth ITL!
                    self._step_prefill_one_chunk()
                self._step_decode_active()

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "active_seqs": len(self._active),
            "prefilling_seqs": len(self._prefilling),
            "queued_reqs": self._pending.qsize(),
            "peak_batch_size": self.peak_batch_size,
            "total_batched_steps": self.total_batched_steps,
            "total_tokens_generated": self.total_tokens_generated,
            "total_grammar_jump_tokens": self.total_grammar_jump_tokens,
            "total_dry_penalized_steps": self.total_dry_penalized_steps,
            "pool": self.pool.stats(),
        }
