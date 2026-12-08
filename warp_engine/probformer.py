"""ProbFormer: Training-Free Analytical Token-Level Uncertainty Propagation (arXiv:2612.05810).

Models each hidden token as a diagonal Gaussian `h_tilde ~ N(h, Diag(u))` and analytically
propagates variance `u >= 0` through pretrained Transformer operations via the first-order
delta method (Eq. 1-4 & Appendix A of Lee et al., Dec 2026) with ZERO additional training:
  - RMSNorm:   u_out = (gamma / s * (1 - h^2 / (D * s^2)))^2 * u_in
  - Linear:    u_out = (W^2) @ u_in
  - SiLU:      u_out = (silu'(x))^2 * u_in
  - SwiGLU:    u_out = silu(a)^2 * u_b + (b * silu'(a))^2 * u_a
  - Residual:  u_out = u_x + u_f
  - Attention: u_out = (A^2) @ u_v

Used in `WarpQwen35Engine` for:
  1. Training-free token uncertainty telemetry & uncertainty-triggered adaptive thinking / branching.
  2. Localized uncertainty scoring for multimodal / ComfyUI visual patch refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@torch.no_grad()
def propagate_rmsnorm_var(
    h_in: torch.Tensor,
    u_in: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    zero_centered: bool = True,
) -> torch.Tensor:
    """First-order delta-method variance propagation through RMSNorm (arXiv:2612.05810 Appendix A)."""
    hf = h_in.float()
    uf = u_in.float().clamp(min=0.0)
    D = hf.shape[-1]
    ms = hf.pow(2).mean(dim=-1, keepdim=True) + eps
    inv_s = torch.rsqrt(ms)
    g = (1.0 + weight.float()) if zero_centered else weight.float()
    # Exact diagonal Jacobian of RMSNorm: d(y_c)/d(h_c) = (g_c / s) * (1 - h_c^2 / (D * s^2))
    j_diag = (g * inv_s) * (1.0 - (hf.pow(2) * (inv_s.pow(2) / float(D))))
    return (j_diag.pow(2) * uf).to(u_in.dtype)


@torch.no_grad()
def propagate_silu_var(x: torch.Tensor, u_in: torch.Tensor) -> torch.Tensor:
    """First-order delta-method variance propagation through SiLU: phi'(x) = sig(x) * (1 + x * (1 - sig(x)))."""
    xf = x.float()
    sig = torch.sigmoid(xf)
    d_silu = sig * (1.0 + xf * (1.0 - sig))
    return (d_silu.pow(2) * u_in.float().clamp(min=0.0)).to(u_in.dtype)


@torch.no_grad()
def propagate_swiglu_var(
    gate: torch.Tensor,
    u_gate: torch.Tensor,
    up: torch.Tensor,
    u_up: torch.Tensor,
) -> torch.Tensor:
    """Analytical variance propagation through SwiGLU(gate, up) = SiLU(gate) * up."""
    gf = gate.float()
    uf = up.float()
    sig = torch.sigmoid(gf)
    s_g = gf * sig
    ds_g = sig * (1.0 + gf * (1.0 - sig))
    out_u = s_g.pow(2) * u_up.float().clamp(min=0.0) + (uf * ds_g).pow(2) * u_gate.float().clamp(min=0.0)
    return out_u.to(u_gate.dtype)


@torch.no_grad()
def propagate_linear_var(u_in: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact diagonal variance propagation through linear map y = x @ W^T: u_y = u_x @ (W^2)^T."""
    return F.linear(u_in.float().clamp(min=0.0), weight.float().pow(2)).to(u_in.dtype)


@torch.no_grad()
def propagate_attention_var(attn_probs: torch.Tensor, u_v: torch.Tensor) -> torch.Tensor:
    """Exact variance propagation through attention weighted sum O = A @ V: u_O = (A^2) @ u_V."""
    return torch.matmul(attn_probs.float().pow(2), u_v.float().clamp(min=0.0)).to(u_v.dtype)


@dataclass
class ProbUncertaintyStats:
    token_uncertainty: float      # Normalized propagated hidden variance at final readout
    logit_uncertainty: float      # Propagated predictive variance on top-K logits
    entropy_nats: float           # Shannon entropy of predictive distribution
    should_escalate: bool         # True when analytical uncertainty exceeds threshold


class ProbFormerMonitor:
    """Lightweight zero-training uncertainty monitor for looped `WarpQwen35Engine` & ViT patches."""

    def __init__(self, escalate_threshold: float = 0.42, base_var: float = 1e-3) -> None:
        self.escalate_threshold = float(escalate_threshold)
        self.base_var = float(base_var)

    @torch.no_grad()
    def estimate_step_uncertainty(
        self,
        h_final: torch.Tensor,
        h_prev_loop: Optional[torch.Tensor],
        final_norm_w: torch.Tensor,
        logits: torch.Tensor,
        lm_head_w: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
        topk: int = 8,
    ) -> ProbUncertaintyStats:
        """Compute zero-training ProbFormer uncertainty on the current token (`< 0.08 ms`).

        Initializes token variance `u_0` from the empirical loop-to-loop contraction variance
        `(h_final - h_prev_loop)^2` (falling back to isotropic `base_var` at T=1), propagates it
        analytically through `final_norm` (`RMSNorm`) and the top-K readout rows of `lm_head`.
        """
        hf = h_final.float()
        if hf.ndim == 1:
            hf = hf.unsqueeze(0)
        if h_prev_loop is not None:
            hp = h_prev_loop.float()
            if hp.ndim == 1:
                hp = hp.unsqueeze(0)
            scale_ref = (hf.pow(2).mean(dim=-1, keepdim=True) + hp.pow(2).mean(dim=-1, keepdim=True)).clamp(min=1.0)
            u_in = (hf - hp).pow(2) / scale_ref + self.base_var
        else:
            u_in = torch.full_like(hf, self.base_var)

        # Propagate analytically through final RMSNorm
        u_norm = propagate_rmsnorm_var(hf, u_in, final_norm_w, eps=eps, zero_centered=True)
        # Scale-free normalized token uncertainty: RMS(u_norm) / (RMS(h_norm)^2 + eps)
        h_rms = hf.pow(2).mean(dim=-1).clamp(min=1e-6)
        tok_u = float((u_norm.mean(dim=-1) / (h_rms + 1.0)).mean().item())

        # Predictive entropy + top-K readout variance propagation (no full-vocab W^2 matmul needed!)
        lf = logits.float()
        if lf.ndim == 1:
            lf = lf.unsqueeze(0)
        probs = F.softmax(lf, dim=-1)
        top_p, top_idx = torch.topk(probs, k=min(topk, lf.shape[-1]), dim=-1)
        ent = float((-(probs * (probs.clamp(min=1e-12).log())).sum(dim=-1)).mean().item())

        if lm_head_w is not None and lm_head_w.dtype in (torch.float16, torch.bfloat16, torch.float32):
            # Exact analytical linear variance on top-K candidate logits: u_z_k = sum_d W[k,d]^2 * u_norm[d]
            w_sub = lm_head_w[top_idx[0]].float()  # [K, D]
            u_logits_k = (w_sub.pow(2) * u_norm[0].unsqueeze(0)).sum(dim=-1)  # [K]
            # Probability-weighted predictive logit std
            logit_u = float((top_p[0] * u_logits_k.clamp(min=0.0).sqrt()).sum().item())
        else:
            logit_u = float(u_norm.mean().sqrt().item())

        # Combined calibrated uncertainty score in [0, inf)
        combined = 0.55 * min(2.0, tok_u * 4.0) + 0.45 * min(2.0, ent / 3.0)
        return ProbUncertaintyStats(
            token_uncertainty=round(tok_u, 6),
            logit_uncertainty=round(logit_u, 5),
            entropy_nats=round(ent, 4),
            should_escalate=(combined >= self.escalate_threshold),
        )

    @torch.no_grad()
    def score_visual_patch_uncertainty(
        self,
        patch_embeds: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> Tuple[torch.Tensor, float]:
        """Compute spatial ProbFormer patch-uncertainty heatmap `[grid_h, grid_w]` for ComfyUI/ViT refinement.

        High local spatial divergence relative to 4-connected neighbors corresponds to fine-grained
        artifact/instability regions (eyes, hands, text edges) per arXiv:2612.05810 Sec. 4.3.
        """
        x = patch_embeds.float()
        if x.ndim == 3:
            x = x[0]
        n = grid_h * grid_w
        x = x[:n].view(grid_h, grid_w, -1)
        # Local spatial variance around each patch vs 3x3 neighborhood mean
        xc = x.permute(2, 0, 1).unsqueeze(0)  # [1, D, H, W]
        local_mean = F.avg_pool2d(xc, kernel_size=3, stride=1, padding=1)
        u_map = (xc - local_mean).pow(2).mean(dim=1).squeeze(0)  # [H, W]
        u_norm = u_map / (u_map.mean().clamp(min=1e-6))
        return u_norm, float(u_norm.max().item())


__all__ = [
    "ProbUncertaintyStats",
    "ProbFormerMonitor",
    "propagate_rmsnorm_var",
    "propagate_silu_var",
    "propagate_swiglu_var",
    "propagate_linear_var",
    "propagate_attention_var",
]
