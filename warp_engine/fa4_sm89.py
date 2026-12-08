"""FA4-Style FP8 FlashAttention for Ada Lovelace (sm_89) & Blackwell (sm_120) via Triton 3.6.

Ports FlashAttention-4's portable algorithmic breakthroughs to sm_89 (RTX 4090 Mobile, 173.8 TFLOPS FP8
vs 87.0 TFLOPS BF16 — 2.0x Tensor Core throughput!) without requiring Blackwell-only TMEM/tcgen05:
  1. Native FP8 E4M3 QK^T and PV Tensor Core MMAs (`mma.sync.aligned.m16n8k32` on sm_89).
  2. FA4 software-emulated cubic polynomial exp2(x) on FP32 FMA pipes (avoids SFU MUFU.EX2 bottleneck).
  3. FA4 conditional online softmax rescaling (skips accumulator rescaling when block max stays within tau).
  4. Native Qwen3.5 GQA (16 Q heads / 4 KV heads, head_dim = 256) causal prefill.
"""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fa4_fast_exp2_neg(x):
    """FA4-style Cody-Waite + degree-3 Horner polynomial 2^x for x <= 0 on FMA pipes."""
    x_clamped = tl.maximum(x, -126.0)
    xf = tl.floor(x_clamped)
    f = x_clamped - xf
    # Degree-3 minimax polynomial for 2^f on [0, 1]
    p = f * 0.05550410866 + 0.24022650696
    p = f * p + 0.69314718056
    p = f * p + 1.0
    n_int = xf.to(tl.int32)
    pow2n = ((n_int + 127) << 23).to(tl.float32, bitcast=True)
    return p * pow2n


@triton.jit
def _fa4_fp8_prefill_kernel(
    Q, K, V, Out,
    Sq, Sk, Sv,
    stride_qh, stride_ql, stride_qd,
    stride_kh, stride_kl, stride_kd,
    stride_vh, stride_vl, stride_vd,
    stride_oh, stride_ol, stride_od,
    L,
    qk_scale_log2: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_POLY_EXP2: tl.constexpr,
    RESCALE_TAU: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_h = pid_h // GQA_GROUPS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + pid_h * stride_qh + offs_m[:, None] * stride_ql + offs_d[None, :] * stride_qd
    q_mask = offs_m[:, None] < L
    q_fp8 = tl.load(q_ptrs, mask=q_mask, other=0.0)
    sq_val = tl.load(Sq + pid_h)
    sk_val = tl.load(Sk + kv_h)
    sv_val = tl.load(Sv + kv_h)

    # Combined QK scale in base-2
    eff_scale = qk_scale_log2 * sq_val * sk_val

    m_i = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal upper bound for this Q block
    n_end = tl.minimum((pid_m + 1) * BLOCK_M, L)
    # Full non-causal interior blocks first (zero masking overhead!)
    n_full_end = pid_m * BLOCK_M

    k_base = K + kv_h * stride_kh
    v_base = V + kv_h * stride_vh

    # Load K_T [HEAD_DIM, BLOCK_N] and V [BLOCK_N, HEAD_DIM] — use BLOCK_M=128, num_warps=8 for 2x Tensor Core utilization!
    # Also split loop into interior (no causal mask!) and diagonal (causal mask) so interior skips tl.where completely!
    for start_n in range(0, n_full_end, BLOCK_N):
        cols = start_n + offs_n
        k_ptrs = k_base + cols[:, None] * stride_kl + offs_d[None, :] * stride_kd
        k_fp8 = tl.load(k_ptrs)
        qk = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * eff_scale

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        diff_m = m_new - m_i
        if tl.max(diff_m, axis=0) > RESCALE_TAU:
            if USE_POLY_EXP2:
                alpha = _fa4_fast_exp2_neg(m_i - m_new)
                p = _fa4_fast_exp2_neg(qk - m_new[:, None])
            else:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            m_i = m_new
        else:
            if USE_POLY_EXP2:
                p = _fa4_fast_exp2_neg(qk - m_i[:, None])
            else:
                p = tl.math.exp2(qk - m_i[:, None])
            l_i = l_i + tl.sum(p, axis=1)

        v_ptrs = v_base + cols[:, None] * stride_vl + offs_d[None, :] * stride_vd
        v_fp8 = tl.load(v_ptrs)
        p_fp8 = (p * 448.0).to(tl.float8e4nv)
        acc = tl.dot(p_fp8, v_fp8, acc=acc, out_dtype=tl.float32)

    for start_n in range(n_full_end, n_end, BLOCK_N):
        cols = start_n + offs_n
        kv_mask = cols[:, None] < L
        k_ptrs = k_base + cols[:, None] * stride_kl + offs_d[None, :] * stride_kd
        k_fp8 = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        qk = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * eff_scale
        causal_mask = offs_m[:, None] >= cols[None, :]
        qk = tl.where(causal_mask & (cols[None, :] < L), qk, -1e30)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        if USE_POLY_EXP2:
            alpha = _fa4_fast_exp2_neg(m_i - m_new)
            p = _fa4_fast_exp2_neg(qk - m_new[:, None])
        else:
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        m_i = m_new

        v_ptrs = v_base + cols[:, None] * stride_vl + offs_d[None, :] * stride_vd
        v_fp8 = tl.load(v_ptrs, mask=kv_mask, other=0.0)
        p_fp8 = (p * 448.0).to(tl.float8e4nv)
        acc = tl.dot(p_fp8, v_fp8, acc=acc, out_dtype=tl.float32)

    out_f = (acc * (sv_val / 448.0)) / tl.maximum(l_i[:, None], 1e-12)
    o_ptrs = Out + pid_h * stride_oh + offs_m[:, None] * stride_ol + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out_f.to(tl.bfloat16), mask=q_mask)


def fa4_fp8_prefill(
    q: torch.Tensor,  # [H_q, L, 256] BF16
    k: torch.Tensor,  # [H_kv, L, 256] BF16
    v: torch.Tensor,  # [H_kv, L, 256] BF16
    use_poly_exp2: bool = True,
    rescale_tau: float = 0.25,
) -> torch.Tensor:
    """Run FA4-style FP8 E4M3 causal prefill attention on sm_89 / sm_120."""
    H_q, L, D = q.shape
    H_kv = k.shape[0]
    gqa_groups = H_q // H_kv

    # Per-head symmetric FP8 quantization (3 tiny reductions)
    sq = (q.abs().amax(dim=(1, 2)).float().clamp(min=1e-8) / 448.0).contiguous()
    sk = (k.abs().amax(dim=(1, 2)).float().clamp(min=1e-8) / 448.0).contiguous()
    sv = (v.abs().amax(dim=(1, 2)).float().clamp(min=1e-8) / 448.0).contiguous()

    q8 = (q.float() / sq[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    k8 = (k.float() / sk[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    v8 = (v.float() / sv[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

    # Transpose V to [H_kv, D, L] contiguous then view back as [H_kv, L, D] column-major so FP8 PV MMA has zero smem transpose!
    v8 = v8.transpose(1, 2).contiguous().transpose(1, 2)

    out = torch.empty_like(q)
    BLOCK_M = 128
    BLOCK_N = 64
    grid = (triton.cdiv(L, BLOCK_M), H_q)
    qk_scale_log2 = (1.0 / math.sqrt(D)) * 1.4426950408889634

    _fa4_fp8_prefill_kernel[grid](
        q8, k8, v8, out,
        sq, sk, sv,
        q8.stride(0), q8.stride(1), q8.stride(2),
        k8.stride(0), k8.stride(1), k8.stride(2),
        v8.stride(0), v8.stride(1), v8.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        L,
        qk_scale_log2=qk_scale_log2,
        GQA_GROUPS=gqa_groups,
        HEAD_DIM=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        USE_POLY_EXP2=use_poly_exp2,
        RESCALE_TAU=rescale_tau,
        num_warps=8,
        num_stages=2,
    )
    return out


@triton.jit
def _fa4_kv_prefix_split_fp8_kernel(
    Q_fp8,      # [L_q, H_q, D] float8_e4m3fn
    Q_scale,    # [H_q] FP32
    K_cache,    # [max_ctx, H_kv, D] INT8
    K_scale,    # [max_ctx, H_kv] FP32
    V_cache,    # [max_ctx, H_kv, D] INT8
    V_scale,    # [max_ctx, H_kv] FP32
    Part_O,     # [L_q, H_q, NUM_SPLITS, D] FP32
    Part_M,     # [L_q, H_q, NUM_SPLITS] FP32
    Part_L,     # [L_q, H_q, NUM_SPLITS] FP32
    stride_ql, stride_qh, stride_qd,
    stride_kl, stride_kh, stride_kd,
    stride_ksl, stride_ksh,
    stride_vl, stride_vh, stride_vd,
    stride_vsl, stride_vsh,
    stride_pol, stride_poh, stride_pos, stride_pod,
    stride_pml, stride_pmh, stride_pms,
    L_q,
    L_prefix,
    NUM_SPLITS: tl.constexpr,
    qk_scale_log2: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,      # tokens/CTA -> ROWS = BLOCK_M * 4 (e.g. 16*4=64 or 32*4=128 FP8 rows!)
    BLOCK_N: tl.constexpr,
    RESCALE_TAU: tl.constexpr,
):
    """FA4 FP8 E4M3 Tensor Core GQA-packed Split-KV prefix attention directly over INT8 Q8 Shared-KV!"""
    pid_m = tl.program_id(0)
    kv_h = tl.program_id(1)
    pid_s = tl.program_id(2)

    n_blocks_total = tl.cdiv(L_prefix, BLOCK_N)
    blocks_per_split = tl.cdiv(n_blocks_total, NUM_SPLITS)
    b_start = pid_s * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, n_blocks_total)
    start_tok = b_start * BLOCK_N
    end_tok = tl.minimum(b_end * BLOCK_N, L_prefix)

    ROWS: tl.constexpr = BLOCK_M * GQA_GROUPS
    offs_mg = tl.arange(0, ROWS)
    tok_idx = pid_m * BLOCK_M + (offs_mg // GQA_GROUPS)
    q_head = kv_h * GQA_GROUPS + (offs_mg % GQA_GROUPS)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = tok_idx < L_q

    pm_ptrs = Part_M + tok_idx * stride_pml + q_head * stride_pmh + pid_s * stride_pms
    pl_ptrs = Part_L + tok_idx * stride_pml + q_head * stride_pmh + pid_s * stride_pms
    po_ptrs = (
        Part_O
        + tok_idx[:, None] * stride_pol
        + q_head[:, None] * stride_poh
        + pid_s * stride_pos
        + offs_d[None, :] * stride_pod
    )

    if start_tok >= end_tok:
        tl.store(pm_ptrs, tl.full([ROWS], -1e30, dtype=tl.float32), mask=q_mask)
        tl.store(pl_ptrs, tl.zeros([ROWS], dtype=tl.float32), mask=q_mask)
        tl.store(po_ptrs, tl.zeros([ROWS, HEAD_DIM], dtype=tl.float32), mask=q_mask[:, None])
        return

    q_ptrs = Q_fp8 + tok_idx[:, None] * stride_ql + q_head[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_f8 = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
    sq_row = tl.load(Q_scale + q_head) * qk_scale_log2  # [ROWS]

    m_i = tl.full([ROWS], -1e30, dtype=tl.float32)
    l_i = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, HEAD_DIM], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    k_base = K_cache + kv_h * stride_kh
    v_base = V_cache + kv_h * stride_vh
    ks_base = K_scale + kv_h * stride_ksh
    vs_base = V_scale + kv_h * stride_vsh

    for n0 in range(start_tok, end_tok, BLOCK_N):
        cols = n0 + offs_n
        kv_mask = cols < end_tok
        k_i8 = tl.load(k_base + cols[:, None] * stride_kl + offs_d[None, :] * stride_kd, mask=kv_mask[:, None], other=0)
        ks = tl.load(ks_base + cols * stride_ksl, mask=kv_mask, other=0.0)
        # int8 [-127, 127] casts cleanly via float16 into float8_e4m3fn [-448, 448] for 2x FP8 Tensor Core QK^T MMA!
        k_f8 = k_i8.to(tl.float16).to(tl.float8e4nv)
        qk = tl.dot(q_f8, tl.trans(k_f8), out_dtype=tl.float32) * (sq_row[:, None] * ks[None, :])
        qk = tl.where(kv_mask[None, :], qk, -1e30)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        diff_m = m_new - m_i
        if tl.max(diff_m, axis=0) > RESCALE_TAU:
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            m_i = m_new
        else:
            p = tl.math.exp2(qk - m_i[:, None])
            l_i = l_i + tl.sum(p, axis=1)

        v_i8 = tl.load(v_base + cols[:, None] * stride_vl + offs_d[None, :] * stride_vd, mask=kv_mask[:, None], other=0)
        vs = tl.load(vs_base + cols * stride_vsl, mask=kv_mask, other=0.0)
        # Keep PV in BF16 MMA (avoids FP8 PV transpose constraint & preserves full V scale dynamic range!)
        p_bf16 = (p * vs[None, :]).to(tl.bfloat16)
        acc = tl.dot(p_bf16, v_i8.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)

    tl.store(pm_ptrs, m_i, mask=q_mask)
    tl.store(pl_ptrs, l_i, mask=q_mask)
    tl.store(po_ptrs, acc, mask=q_mask[:, None])


@triton.jit
def _dequant_q4_lloyd_max(nib):
    """Zero-memory-load bit-exact 16-level Lloyd-Max N(0,1) register LUT via 3-level balanced select tree."""
    neg = nib < 8
    idx = tl.where(neg, 7 - nib, nib - 8)
    b0 = (idx & 1) != 0
    b1 = (idx & 2) != 0
    b2 = (idx & 4) != 0
    v01 = tl.where(b0, 0.388048, 0.128397)
    v23 = tl.where(b0, 0.942343, 0.656761)
    v45 = tl.where(b0, 1.618048, 1.256157)
    v67 = tl.where(b0, 2.732589, 2.069016)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    mag = tl.where(b2, v47, v03)
    return tl.where(neg, -mag, mag).to(tl.bfloat16)


@triton.jit
def _fa4_kv_prefix_split_kernel(
    Q,          # [L_q, H_q, D] BF16
    K_cache,    # [max_ctx, H_kv, D] INT8 (IS_Q8) / BF16, or [max_ctx, H_kv, D//2] UINT8 (IS_Q4)
    K_scale,    # [max_ctx, H_kv] FP32 (unused if BF16)
    V_cache,    # [max_ctx, H_kv, D] INT8 / BF16, or [max_ctx, H_kv, D//2] UINT8 (IS_Q4)
    V_scale,    # [max_ctx, H_kv] FP32 (unused if BF16)
    Centroids,  # [16] FP32 Lloyd-Max centroids (IS_Q4 only)
    Part_O,     # [L_q, H_q, NUM_SPLITS, D] FP32
    Part_M,     # [L_q, H_q, NUM_SPLITS] FP32
    Part_L,     # [L_q, H_q, NUM_SPLITS] FP32
    stride_ql, stride_qh, stride_qd,
    stride_kl, stride_kh, stride_kd,
    stride_ksl, stride_ksh,
    stride_vl, stride_vh, stride_vd,
    stride_vsl, stride_vsh,
    stride_pol, stride_poh, stride_pos, stride_pod,
    stride_pml, stride_pmh, stride_pms,
    L_q,
    L_prefix,
    NUM_SPLITS: tl.constexpr,
    qk_scale_log2: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,      # tokens per CTA; total Q rows packed = BLOCK_M * GQA_GROUPS (4x less KV HBM reads!)
    BLOCK_N: tl.constexpr,
    IS_Q8: tl.constexpr,
    IS_Q4: tl.constexpr,
    RESCALE_TAU: tl.constexpr,
):
    """GQA-packed Split-KV FlashAttention over cached prefix [0..L_prefix) reading Q8 INT8 or BF16 Shared-KV ONCE per 4 Q heads!"""
    pid_m = tl.program_id(0)
    kv_h = tl.program_id(1)
    pid_s = tl.program_id(2)

    n_blocks_total = tl.cdiv(L_prefix, BLOCK_N)
    blocks_per_split = tl.cdiv(n_blocks_total, NUM_SPLITS)
    b_start = pid_s * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, n_blocks_total)
    start_tok = b_start * BLOCK_N
    end_tok = tl.minimum(b_end * BLOCK_N, L_prefix)

    ROWS: tl.constexpr = BLOCK_M * GQA_GROUPS
    offs_mg = tl.arange(0, ROWS)
    tok_idx = pid_m * BLOCK_M + (offs_mg // GQA_GROUPS)
    q_head = kv_h * GQA_GROUPS + (offs_mg % GQA_GROUPS)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = tok_idx < L_q

    pm_ptrs = Part_M + tok_idx * stride_pml + q_head * stride_pmh + pid_s * stride_pms
    pl_ptrs = Part_L + tok_idx * stride_pml + q_head * stride_pmh + pid_s * stride_pms
    po_ptrs = (
        Part_O
        + tok_idx[:, None] * stride_pol
        + q_head[:, None] * stride_poh
        + pid_s * stride_pos
        + offs_d[None, :] * stride_pod
    )

    if start_tok >= end_tok:
        tl.store(pm_ptrs, tl.full([ROWS], -1e30, dtype=tl.float32), mask=q_mask)
        tl.store(pl_ptrs, tl.zeros([ROWS], dtype=tl.float32), mask=q_mask)
        tl.store(po_ptrs, tl.zeros([ROWS, HEAD_DIM], dtype=tl.float32), mask=q_mask[:, None])
        return

    q_ptrs = Q + tok_idx[:, None] * stride_ql + q_head[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_bf16 = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full([ROWS], -1e30, dtype=tl.float32)
    l_i = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, HEAD_DIM], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    byte_offs = offs_d // 2
    is_hi = (offs_d & 1) == 1
    k_base = K_cache + kv_h * stride_kh
    v_base = V_cache + kv_h * stride_vh
    ks_base = K_scale + kv_h * stride_ksh
    vs_base = V_scale + kv_h * stride_vsh

    for n0 in range(start_tok, end_tok, BLOCK_N):
        cols = n0 + offs_n
        kv_mask = cols < end_tok
        if IS_Q4:
            k_bytes = tl.load(k_base + cols[:, None] * stride_kl + byte_offs[None, :] * stride_kd, mask=kv_mask[:, None], other=0)
            k_nib = tl.where(is_hi[None, :], (k_bytes >> 4) & 0xF, k_bytes & 0xF).to(tl.int32)
            k_bf16 = _dequant_q4_lloyd_max(k_nib)
            ks = tl.load(ks_base + cols * stride_ksl, mask=kv_mask, other=0.0)
            qk = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32) * (ks[None, :] * qk_scale_log2)
        elif IS_Q8:
            k_ptrs = k_base + cols[:, None] * stride_kl + offs_d[None, :] * stride_kd
            k_raw = tl.load(k_ptrs, mask=kv_mask[:, None], other=0)
            ks = tl.load(ks_base + cols * stride_ksl, mask=kv_mask, other=0.0)
            k_bf16 = k_raw.to(tl.bfloat16)
            qk = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32) * (ks[None, :] * qk_scale_log2)
        else:
            k_ptrs = k_base + cols[:, None] * stride_kl + offs_d[None, :] * stride_kd
            k_bf16 = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
            qk = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32) * qk_scale_log2

        qk = tl.where(kv_mask[None, :], qk, -1e30)
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        diff_m = m_new - m_i
        if tl.max(diff_m, axis=0) > RESCALE_TAU:
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            m_i = m_new
        else:
            p = tl.math.exp2(qk - m_i[:, None])
            l_i = l_i + tl.sum(p, axis=1)

        if IS_Q4:
            v_bytes = tl.load(v_base + cols[:, None] * stride_vl + byte_offs[None, :] * stride_vd, mask=kv_mask[:, None], other=0)
            v_nib = tl.where(is_hi[None, :], (v_bytes >> 4) & 0xF, v_bytes & 0xF).to(tl.int32)
            v_bf16 = _dequant_q4_lloyd_max(v_nib)
            vs = tl.load(vs_base + cols * stride_vsl, mask=kv_mask, other=0.0)
            p_bf16 = (p * vs[None, :]).to(tl.bfloat16)
            acc = tl.dot(p_bf16, v_bf16, acc=acc, out_dtype=tl.float32)
        elif IS_Q8:
            v_ptrs = v_base + cols[:, None] * stride_vl + offs_d[None, :] * stride_vd
            v_raw = tl.load(v_ptrs, mask=kv_mask[:, None], other=0)
            vs = tl.load(vs_base + cols * stride_vsl, mask=kv_mask, other=0.0)
            p_bf16 = (p * vs[None, :]).to(tl.bfloat16)
            acc = tl.dot(p_bf16, v_raw.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        else:
            v_ptrs = v_base + cols[:, None] * stride_vl + offs_d[None, :] * stride_vd
            v_bf16 = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
            acc = tl.dot(p.to(tl.bfloat16), v_bf16, acc=acc, out_dtype=tl.float32)

    tl.store(pm_ptrs, m_i, mask=q_mask)
    tl.store(pl_ptrs, l_i, mask=q_mask)
    tl.store(po_ptrs, acc, mask=q_mask[:, None])


@triton.jit
def _fa4_local_causal_and_merge_kernel(
    Q,          # [L_q, H_q, D] BF16
    K_loc,      # [L_q, H_kv, D] BF16 (current chunk K or MELT-blended K)
    V_loc,      # [L_q, H_kv, D] BF16 (current chunk V or MELT-blended V)
    Part_O,     # [L_q, H_q, NUM_SPLITS, D] FP32 (from prefix splits)
    Part_M,     # [L_q, H_q, NUM_SPLITS] FP32
    Part_L,     # [L_q, H_q, NUM_SPLITS] FP32
    Out,        # [L_q, H_q, D] BF16
    stride_ql, stride_qh, stride_qd,
    stride_kl, stride_kh, stride_kd,
    stride_vl, stride_vh, stride_vd,
    stride_pol, stride_poh, stride_pos, stride_pod,
    stride_pml, stride_pmh, stride_pms,
    stride_ol, stride_oh, stride_od,
    L_q,
    NUM_SPLITS: tl.constexpr,
    qk_scale_log2: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
):
    """Computes local causal attention over current chunk [0..L_q) and fuses exact log-sum-exp merge with prefix splits."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_h = pid_h // GQA_GROUPS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = offs_m < L_q

    q_ptrs = Q + offs_m[:, None] * stride_ql + pid_h * stride_qh + offs_d[None, :] * stride_qd
    q_bf16 = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # 1. Merge all cached prefix splits first (exact online softmax merge!)
    if HAS_PREFIX:
        for sp in range(NUM_SPLITS):
            pm = tl.load(Part_M + offs_m * stride_pml + pid_h * stride_pmh + sp * stride_pms, mask=q_mask, other=-1e30)
            pl = tl.load(Part_L + offs_m * stride_pml + pid_h * stride_pmh + sp * stride_pms, mask=q_mask, other=0.0)
            po = tl.load(
                Part_O + offs_m[:, None] * stride_pol + pid_h * stride_poh + sp * stride_pos + offs_d[None, :] * stride_pod,
                mask=q_mask[:, None],
                other=0.0,
            )
            m_new = tl.maximum(m_i, pm)
            w_old = tl.math.exp2(m_i - m_new)
            w_sp = tl.math.exp2(pm - m_new)
            l_i = l_i * w_old + pl * w_sp
            acc = acc * w_old[:, None] + po * w_sp[:, None]
            m_i = m_new

    # 2. Causal attention over local chunk [0 .. (pid_m + 1) * BLOCK_M)
    k_base = K_loc + kv_h * stride_kh
    v_base = V_loc + kv_h * stride_vh
    n_end = tl.minimum((pid_m + 1) * BLOCK_M, L_q)
    for n0 in range(0, n_end, BLOCK_N):
        cols = n0 + offs_n
        kv_mask = cols < L_q
        k_bf16 = tl.load(k_base + cols[:, None] * stride_kl + offs_d[None, :] * stride_kd, mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
        qk = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32) * qk_scale_log2
        causal = (offs_m[:, None] >= cols[None, :]) & kv_mask[None, :]
        qk = tl.where(causal, qk, -1e30)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        m_i = m_new

        v_bf16 = tl.load(v_base + cols[:, None] * stride_vl + offs_d[None, :] * stride_vd, mask=kv_mask[:, None], other=0.0).to(tl.bfloat16)
        acc = tl.dot(p.to(tl.bfloat16), v_bf16, acc=acc, out_dtype=tl.float32)

    out_f = acc / tl.maximum(l_i[:, None], 1e-12)
    o_ptrs = Out + offs_m[:, None] * stride_ol + pid_h * stride_oh + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out_f.to(tl.bfloat16), mask=q_mask[:, None])


def fa4_chunked_kv_prefill(
    q: torch.Tensor,            # [L_q, H_q=16, 256] BF16 (in rotated basis if Q4)
    k_loc: torch.Tensor,        # [L_q, H_kv=4, 256] BF16 (current chunk K or MELT-blended K)
    v_loc: torch.Tensor,        # [L_q, H_kv=4, 256] BF16
    k_cache: torch.Tensor,      # [max_ctx, H_kv=4, 256] INT8/BF16, or [max_ctx, 4, 128] UINT8 (Q4)
    v_cache: torch.Tensor,      # [max_ctx, H_kv=4, 256] INT8/BF16, or [max_ctx, 4, 128] UINT8 (Q4)
    k_scale: torch.Tensor | None,  # [max_ctx, H_kv=4] FP32 (when Q8 or Q4)
    v_scale: torch.Tensor | None,  # [max_ctx, H_kv=4] FP32 (when Q8 or Q4)
    prefix_len: int,
    rescale_tau: float = 0.25,
    q4_centroids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Split-KV FlashAttention for chunked prefill & warm prefix-cache hits (supports 100K-256K Q4/Q8/BF16 KV!)."""
    L_q, H_q, D = q.shape
    H_kv = k_loc.shape[1]
    gqa_groups = H_q // H_kv
    is_q8 = k_cache.dtype == torch.int8
    is_q4 = k_cache.dtype == torch.uint8
    has_scale = is_q8 or is_q4
    qk_scale_log2 = (1.0 / math.sqrt(D)) * 1.4426950408889634

    BLOCK_M_PRE = 8 if L_q <= 256 else 16  # 8*4=32 or 16*4=64 GQA-packed rows -> zero register spill!
    BLOCK_M_LOC = 16 if L_q <= 32 else (32 if L_q <= 128 else 64)
    BLOCK_N = 32 if is_q4 else 64
    num_warps_pre = 4 if BLOCK_M_PRE == 8 else 8
    out = torch.empty_like(q)

    # Choose Split-KV parallelism so small cached-turn L_q (e.g. 64-512) at 100K-200K KV saturates all SMs!
    # Keep full 7-bit int8->BF16 Q8 key precision (3-bit FP8 key truncation degraded T=1 100K exact digit recall!).
    if prefix_len > 0:
        use_fp8_qk = False
        if use_fp8_qk:
            BLOCK_M_PRE = 16 if L_q <= 128 else 32  # 32*4=128 FP8 Q rows -> 32 KB Q (4x fewer KV HBM reads!)
            num_warps_pre = 4 if BLOCK_M_PRE == 16 else 8
            n_q_blocks = triton.cdiv(L_q, BLOCK_M_PRE)
            sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
            target_ctas = sm_count * 4
            if n_q_blocks * H_kv >= target_ctas:
                num_splits = 1
            elif n_q_blocks * H_kv * 4 >= target_ctas:
                num_splits = 4
            elif n_q_blocks * H_kv * 8 >= target_ctas:
                num_splits = 8
            elif n_q_blocks * H_kv * 16 >= target_ctas:
                num_splits = 16
            else:
                num_splits = 32
            max_useful = max(1, prefix_len // 1024)
            if num_splits > max_useful:
                num_splits = 1 if max_useful < 4 else (4 if max_useful < 8 else (8 if max_useful < 16 else 16))
            if L_q >= 2048:
                num_splits = min(num_splits, 4)
            elif L_q >= 1024:
                num_splits = min(num_splits, 8)

            sq = (q.abs().amax(dim=(0, 2)).float().clamp(min=1e-8) / 448.0).contiguous()  # [H_q]
            q8 = (q.float() / sq[None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

            part_o = torch.empty((L_q, H_q, num_splits, D), device=q.device, dtype=torch.float32)
            part_m = torch.empty((L_q, H_q, num_splits), device=q.device, dtype=torch.float32)
            part_l = torch.empty((L_q, H_q, num_splits), device=q.device, dtype=torch.float32)

            grid_pre = (n_q_blocks, H_kv, num_splits)
            _fa4_kv_prefix_split_fp8_kernel[grid_pre](
                q8, sq, k_cache, k_scale, v_cache, v_scale,
                part_o, part_m, part_l,
                q8.stride(0), q8.stride(1), q8.stride(2),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                k_scale.stride(0), k_scale.stride(1),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                v_scale.stride(0), v_scale.stride(1),
                part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
                part_m.stride(0), part_m.stride(1), part_m.stride(2),
                L_q, prefix_len,
                NUM_SPLITS=num_splits,
                qk_scale_log2=qk_scale_log2,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                BLOCK_M=BLOCK_M_PRE,
                BLOCK_N=64,
                RESCALE_TAU=rescale_tau,
                num_warps=num_warps_pre,
                num_stages=2,
            )
            has_prefix = True
        else:
            n_q_blocks = triton.cdiv(L_q, BLOCK_M_PRE)
            sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
            target_ctas = sm_count * 4
            if n_q_blocks * H_kv >= target_ctas:
                num_splits = 1
            elif n_q_blocks * H_kv * 4 >= target_ctas:
                num_splits = 4
            elif n_q_blocks * H_kv * 8 >= target_ctas:
                num_splits = 8
            elif n_q_blocks * H_kv * 16 >= target_ctas:
                num_splits = 16
            else:
                num_splits = 32
            max_useful = max(1, prefix_len // 1024)
            if num_splits > max_useful:
                num_splits = 1 if max_useful < 4 else (4 if max_useful < 8 else (8 if max_useful < 16 else 16))
            if L_q >= 2048:
                num_splits = min(num_splits, 4)
            elif L_q >= 1024:
                num_splits = min(num_splits, 8)

            part_o = torch.empty((L_q, H_q, num_splits, D), device=q.device, dtype=torch.float32)
            part_m = torch.empty((L_q, H_q, num_splits), device=q.device, dtype=torch.float32)
            part_l = torch.empty((L_q, H_q, num_splits), device=q.device, dtype=torch.float32)

            ks_arg = k_scale if has_scale else q
            vs_arg = v_scale if has_scale else q
            ks_s0, ks_s1 = (k_scale.stride(0), k_scale.stride(1)) if has_scale else (0, 0)
            vs_s0, vs_s1 = (v_scale.stride(0), v_scale.stride(1)) if has_scale else (0, 0)
            cent_arg = q4_centroids.to(torch.bfloat16) if (is_q4 and q4_centroids is not None) else q

            grid_pre = (n_q_blocks, H_kv, num_splits)
            _fa4_kv_prefix_split_kernel[grid_pre](
                q, k_cache, ks_arg, v_cache, vs_arg, cent_arg,
                part_o, part_m, part_l,
                q.stride(0), q.stride(1), q.stride(2),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                ks_s0, ks_s1,
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                vs_s0, vs_s1,
                part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
                part_m.stride(0), part_m.stride(1), part_m.stride(2),
                L_q, prefix_len,
                NUM_SPLITS=num_splits,
                qk_scale_log2=qk_scale_log2,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                BLOCK_M=BLOCK_M_PRE,
                BLOCK_N=BLOCK_N,
                IS_Q8=is_q8,
                IS_Q4=is_q4,
                RESCALE_TAU=rescale_tau,
                num_warps=num_warps_pre,
                num_stages=1 if is_q4 else (2 if is_q8 else 1),
            )
            has_prefix = True
    else:
        num_splits = 1
        part_o = part_m = part_l = q  # unused
        has_prefix = False

    grid_loc = (triton.cdiv(L_q, BLOCK_M_LOC), H_q)
    _fa4_local_causal_and_merge_kernel[grid_loc](
        q, k_loc, v_loc,
        part_o, part_m, part_l, out,
        q.stride(0), q.stride(1), q.stride(2),
        k_loc.stride(0), k_loc.stride(1), k_loc.stride(2),
        v_loc.stride(0), v_loc.stride(1), v_loc.stride(2),
        part_o.stride(0) if has_prefix else 0,
        part_o.stride(1) if has_prefix else 0,
        part_o.stride(2) if has_prefix else 0,
        part_o.stride(3) if has_prefix else 0,
        part_m.stride(0) if has_prefix else 0,
        part_m.stride(1) if has_prefix else 0,
        part_m.stride(2) if has_prefix else 0,
        out.stride(0), out.stride(1), out.stride(2),
        L_q,
        NUM_SPLITS=num_splits,
        qk_scale_log2=qk_scale_log2,
        GQA_GROUPS=gqa_groups,
        HEAD_DIM=D,
        BLOCK_M=BLOCK_M_LOC,
        BLOCK_N=32,
        HAS_PREFIX=has_prefix,
        num_warps=4,
        num_stages=2,
    )
    return out


if __name__ == "__main__":
    import torch.nn.functional as F

    dev = "cuda"
    print(f"Benchmarking FA4-style FP8 Prefill vs PyTorch BF16 SDPA on {torch.cuda.get_device_name(0)}")
    for L in (4096, 16384, 32768):
        q = torch.randn(16, L, 256, device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn(4, L, 256, device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn(4, L, 256, device=dev, dtype=torch.bfloat16) * 0.5

        def run_sdpa():
            kr = k.repeat_interleave(4, dim=0)
            vr = v.repeat_interleave(4, dim=0)
            return F.scaled_dot_product_attention(q.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0), is_causal=True)[0]

        ref = run_sdpa()
        out_poly = fa4_fp8_prefill(q, k, v, use_poly_exp2=True, rescale_tau=0.25)
        out_hw = fa4_fp8_prefill(q, k, v, use_poly_exp2=False, rescale_tau=0.25)
        cos_poly = F.cosine_similarity(out_poly.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
        max_err = (out_poly.float() - ref.float()).abs().max().item()

        def bench(fn):
            for _ in range(5): fn()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(15):
                e0.record(); fn(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            ts.sort()
            return ts[len(ts) // 2]

        ms_sdpa = bench(run_sdpa)
        ms_poly = bench(lambda: fa4_fp8_prefill(q, k, v, use_poly_exp2=True, rescale_tau=0.25))
        ms_hw = bench(lambda: fa4_fp8_prefill(q, k, v, use_poly_exp2=False, rescale_tau=0.25))
        flops = 2.0 * 16 * L * L * 256  # causal = 0.5 * 4 * H * L^2 * D
        print(
            f"  L={L:5d}: SDPA_BF16={ms_sdpa:6.2f}ms ({flops/ms_sdpa/1e9:5.1f} TF) | "
            f"FA4_FP8(poly)={ms_poly:6.2f}ms ({flops/ms_poly/1e9:5.1f} TF, {ms_sdpa/ms_poly:.2f}x) | "
            f"FA4_FP8(hw_exp2)={ms_hw:6.2f}ms ({ms_sdpa/ms_hw:.2f}x) | cos={cos_poly:.5f} max_err={max_err:.4f}"
        )
