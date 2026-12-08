"""Final-Loop Mixtures for Looped Language Models (arXiv:2612.04683 — Williams et al., Dec 2026).

Exact implementation of Section 3.1 Eq. (3)-(4) of *Loop Deeper or Branch Wider?*:
  Let h = h^(L-1) be the hidden state entering the final loop, and u = RMSNorm(h) with learnable gain.
  - Branch 0 (generalist): h_0 = h                  (delta_0 = 0)
  - Branch k (specialist): h_k = h + W_out,k * SiLU(W_in * u)     for k = 1..K-1
  - Both branches execute the shared final loop & readout IN PARALLEL (M=K batch -> reads W4A16 weights ONCE,
    ZERO extra KV cache, 14-29% faster than adding another sequential loop!).
  - Token-dependent mixture gate:
      pi(h) = softmax(W_g * u + b_g)
      p_mix(y | x_<=t) = sum_k pi_k(h) * p_k(y | x_<=t)
  - Trained end-to-end with soft Best-of-K log-loss: L_mix = -log p_mix(x_{t+1} | x_<=t)
    (zero separate branch loss -> Branch 1 naturally specializes on rare/hard code & reasoning tokens!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


class FinalLoopMixture(nn.Module):
    """Learned offset branches + token-dependent probability gate for the final loop (`~2.6 MB` BF16)."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_branches: int = 2,
        bottleneck_dim: int = 256,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert num_branches >= 2, "FinalLoopMixture requires K >= 2 branches"
        self.hidden_size = int(hidden_size)
        self.num_branches = int(num_branches)
        self.bottleneck_dim = int(bottleneck_dim)
        self.eps = float(eps)

        # Dedicated RMSNorm gain for offset & gate input u = RMSNorm(h)
        self.norm_weight = nn.Parameter(torch.ones(hidden_size))
        # Shared bottleneck W_in across specialist branches k = 1..K-1
        self.w_in = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        nn.init.normal_(self.w_in.weight, mean=0.0, std=0.02)
        # Per-specialist-branch output projection W_out,k (zero-initialized -> exact identity at step 0!)
        self.w_out = nn.ModuleList([
            nn.Linear(bottleneck_dim, hidden_size, bias=False) for _ in range(num_branches - 1)
        ])
        for proj in self.w_out:
            nn.init.zeros_(proj.weight)
        # Token-dependent mixture gate pi(h) = softmax(W_g * u + b_g)
        self.gate = nn.Linear(hidden_size, num_branches, bias=True)
        nn.init.zeros_(self.gate.weight)
        # Start with mild generalist preference (0.73 / 0.27) so early training stays rock-steady
        with torch.no_grad():
            self.gate.bias.zero_()
            self.gate.bias[0] = 0.5
            for k in range(1, num_branches):
                self.gate.bias[k] = -0.5

    def _rmsnorm(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        inv = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (hf * inv * self.norm_weight.float()).to(self.w_in.weight.dtype)

    def make_branches(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Given `h: [N, D]`, return `(h_branches: [K, N, D], log_pi: [N, K])`.

        Branch 0 is exact unshifted `h`; branches 1..K-1 add learned offsets `delta_k(h)`.
        """
        orig_dtype = h.dtype
        u = self._rmsnorm(h)
        mid = F.silu(self.w_in(u))
        branches = [h]
        for proj in self.w_out:
            delta = proj(mid).to(orig_dtype)
            branches.append(h + delta)
        h_branches = torch.stack(branches, dim=0)  # [K, N, D]
        gate_logits = self.gate(u).float()  # [N, K]
        log_pi = F.log_softmax(gate_logits, dim=-1)
        return h_branches, log_pi

    @staticmethod
    def mix_branch_logits(branch_logits: torch.Tensor, log_pi: torch.Tensor) -> torch.Tensor:
        """Exact log-space probability mixture (Eq. 4):

        Given `branch_logits: [K, N, V]` and `log_pi: [N, K]`, returns `log_p_mix: [N, V]`
        where `exp(log_p_mix) = sum_k pi_k * softmax(logits_k)`.
        """
        # log_p_k: [K, N, V]
        log_p = F.log_softmax(branch_logits.float(), dim=-1)
        # log_pi^T: [K, N, 1]
        weighted = log_p + log_pi.transpose(0, 1).unsqueeze(-1)
        return torch.logsumexp(weighted, dim=0)  # [N, V]

    @staticmethod
    def mixture_loss(branch_logits: torch.Tensor, log_pi: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Soft Best-of-K mixture log-loss L_mix = -log p_mix(y | x_<=t) (no separate branch loss)."""
        log_p_mix = FinalLoopMixture.mix_branch_logits(branch_logits, log_pi)
        loss = F.nll_loss(log_p_mix, targets, ignore_index=-100)

        with torch.no_grad():
            valid = targets != -100
            if valid.any():
                tv = targets[valid]
                lp0 = F.log_softmax(branch_logits[0, valid].float(), dim=-1)
                lp1 = F.log_softmax(branch_logits[1, valid].float(), dim=-1)
                nll0 = F.nll_loss(lp0, tv).item()
                nll1 = F.nll_loss(lp1, tv).item()
                # Fraction of tokens where specialist branch 1 assigns higher prob to ground truth than branch 0!
                p0_gt = lp0.gather(-1, tv.unsqueeze(-1)).squeeze(-1)
                p1_gt = lp1.gather(-1, tv.unsqueeze(-1)).squeeze(-1)
                spec_wins = float((p1_gt > p0_gt).float().mean().item())
                pi_spec = float(log_pi[valid, 1].exp().mean().item())
            else:
                nll0 = nll1 = spec_wins = pi_spec = 0.0
        return loss, {
            "loss_mix": round(float(loss.item()), 4),
            "nll_branch0": round(nll0, 4),
            "nll_branch1": round(nll1, 4),
            "specialist_win_rate": round(spec_wins, 4),
            "mean_pi_specialist": round(pi_spec, 4),
        }

    def save_safetensors(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in self.state_dict().items()}
        meta = {
            "hidden_size": str(self.hidden_size),
            "num_branches": str(self.num_branches),
            "bottleneck_dim": str(self.bottleneck_dim),
        }
        save_file(sd, str(p), metadata=meta)

    @classmethod
    def load_safetensors(cls, path: str | Path, device: torch.device | str = "cuda") -> "FinalLoopMixture":
        from safetensors import safe_open

        p = Path(path)
        with safe_open(str(p), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            h = int(meta.get("hidden_size", 2560))
            k = int(meta.get("num_branches", 2))
            b = int(meta.get("bottleneck_dim", 256))
        mod = cls(hidden_size=h, num_branches=k, bottleneck_dim=b)
        sd = load_file(str(p), device="cpu")
        mod.load_state_dict({kk: vv.float() for kk, vv in sd.items()}, strict=True)
        return mod.to(device=device, dtype=torch.bfloat16).eval()


__all__ = ["FinalLoopMixture"]
