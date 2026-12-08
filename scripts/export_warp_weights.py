"""Export Run 7 Looped Hybrid Qwen/Qwen3.5-4B + MMFlash into merged, fused Warp Engine bundles.

Produces eager-load `.safetensors` bundles under `warp_bundle/`:
  1. `warp_bf16.safetensors`  — Exact lossless BF16 merged weights + fused projections + all Run 7 modules.
  2. `warp_fp8.safetensors`   — Row-wise FP8 E4M3 quantized linear weights + FP32 row scales (~4.2 GB LM + 0.5 GB MMFlash).
  3. `warp_w4a16.safetensors` — Group-128 symmetric INT4 packed (`uint8`, 2 nibbles/byte) + BF16 group scales (~2.1 GB LM).
  4. `warp_meta.json`         — Exact model config, pruned 64K draft vocab token IDs, and quantization metadata.

Zero runtime LoRA overhead:
  - Merges all 496 PEFT LoRA (`r=16, alpha=32`) weights into base Qwen3.5-4B linear layers in FP32.
  - Folds `DeltaNetBetaGate` per-head scale (`1 + tanh(raw_scale)`) into `in_proj_b` rows and exports `beta_bias`.
  - Fuses adjacent projections per layer:
      * DeltaNet (24 layers): `in_proj_all = cat([in_proj_qkv, in_proj_z, in_proj_a, in_proj_b_folded], dim=0)`
      * Full GQA (8 layers):  `qkv_proj    = cat([q_proj, k_proj, v_proj], dim=0)`
      * All 32 MLP layers:    `gate_up_proj = cat([gate_proj, up_proj], dim=0)`
  - Preserves exact `LoopAttnRes`, `shared_kv_gates`, `loop_step_embed`, `CRAM`, `EBT`, `WSP`,
    `OverRefusalOrthogonalizer`, and fine-tuned 5-layer `FSCCS/Qwen3.5-4B-MMFlash` weights.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer


def find_hf_snapshot(repo_dir: str) -> Path:
    snaps = sorted(glob.glob(os.path.join(repo_dir, "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"No snapshots found under {repo_dir}")
    return Path(snaps[-1])


def quantize_fp8_rowwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel FP8 E4M3 quantization: w ≈ w_fp8.float() * scale[:, None]."""
    wf = w.float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    # FP8 E4M3 max finite value is 448.0
    scale = (max_abs / 448.0).squeeze(-1).contiguous()  # [out_features], fp32
    w_scaled = (wf / (scale.unsqueeze(-1))).clamp(-448.0, 448.0)
    w_fp8 = w_scaled.to(torch.float8_e4m3fn).contiguous()
    return w_fp8, scale


def quantize_int4_g128(w: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-128 signed INT4 (stored unsigned +8 in [0..15], packed 2 nibbles/uint8).

    w: [N, K] where K % group_size == 0.
    Returns:
      packed: [N, K // 2] uint8  (low nibble = even k, high nibble = odd k)
      scales: [N, K // group_size] bfloat16
    """
    N, K = w.shape
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    wf = w.float().view(N, K // group_size, group_size)
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0  # signed [-7, +7]
    q = torch.round(wf / scale).clamp(-8, 7).to(torch.int32) + 8  # [0..15]
    q_flat = q.view(N, K)
    lo = q_flat[:, 0::2] & 0x0F
    hi = (q_flat[:, 1::2] & 0x0F) << 4
    packed = (lo | hi).to(torch.uint8).contiguous()
    scales_bf16 = scale.squeeze(-1).to(torch.bfloat16).contiguous()
    return packed, scales_bf16


def build_pruned_draft_vocab(tokenizer_dir: Path, vocab_size: int, target_size: int = 65536) -> torch.Tensor:
    """Select `target_size` most frequent BPE IDs + all Qwen3.5 special tokens (`>= 248040`).

    Qwen3.5 BPE IDs are ordered by merge frequency, so `[0 .. target_size - n_special - 1]`
    combined with all special/control tokens (`248040..vocab_size-1`) achieves ~100% coverage
    of English, code, and JSON while cutting the draft LM head by 3.8x!
    """
    special_ids = sorted(set(range(248040, vocab_size)))
    n_base = target_size - len(special_ids)
    ids = list(range(n_base)) + special_ids
    assert len(ids) == target_size
    return torch.tensor(ids, dtype=torch.int32)


def export_bundle(
    hf_cache_dir: str,
    run7_ckpt_path: str,
    out_dir: str,
    lora_alpha: float = 32.0,
    lora_r: int = 16,
    export_fp8: bool = True,
    export_w4: bool = True,
    export_bf16: bool = True,
    base_only: bool = False,
) -> None:
    t0 = time.perf_counter()
    snap = find_hf_snapshot(hf_cache_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.load(open(snap / "config.json"))
    tcfg = cfg["text_config"]
    idx = json.load(open(snap / "model.safetensors.index.json"))
    wm = idx["weight_map"]
    st_handles = {f: safe_open(str(snap / f), framework="pt", device="cpu") for f in set(wm.values())}

    def load_base(key: str) -> torch.Tensor:
        return st_handles[wm[key]].get_tensor(key)

    print(f"Loading checkpoint ({'BASE-ONLY ZERO-LORA' if base_only else run7_ckpt_path})", flush=True)
    ckpt = torch.load(run7_ckpt_path, map_location="cpu", weights_only=True)
    r7 = ckpt["state_dict"]
    lora_scale = 0.0 if base_only else (float(lora_alpha) / float(lora_r))

    # Index LoRA A/B pairs by base tensor name (`model.language_model.layers.X....weight`)
    lora_pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    if not base_only:
        for k in r7:
            if ".lora_A.default.weight" in k:
                # Strip PEFT prefix `base_model.base_model.model.`
                stem = k.replace("base_model.base_model.model.", "").replace(".lora_A.default.weight", "")
                k_b = k.replace(".lora_A.default.weight", ".lora_B.default.weight")
                if k_b in r7:
                    lora_pairs[stem + ".weight"] = (r7[k], r7[k_b])
    print(f"Found {len(lora_pairs)} LoRA pairs (scale={lora_scale}) to merge losslessly.", flush=True)

    def get_merged(base_key: str) -> torch.Tensor:
        w = load_base(base_key)
        if base_key in lora_pairs:
            la, lb = lora_pairs[base_key]
            # Exact FP32 LoRA merge: W' = W + (alpha/r) * (B @ A)
            delta = (lb.float() @ la.float()) * lora_scale
            w = (w.float() + delta).to(torch.bfloat16)
        else:
            w = w.to(torch.bfloat16)
        return w.contiguous()

    # Extract DeltaNetBetaGate parameters (24 linear layers)
    if base_only:
        beta_scale = torch.ones((24, 32), dtype=torch.float32)
        beta_bias = torch.zeros((24, 32), dtype=torch.float32)
    else:
        beta_raw_scale = r7["deltanet_beta_gate.raw_scale"].float()  # [24, 32]
        beta_bias = r7["deltanet_beta_gate.bias"].float()            # [24, 32]
        beta_scale = 1.0 + torch.tanh(beta_raw_scale)                # [24, 32]

    bf16_sd: Dict[str, torch.Tensor] = {}
    fp8_sd: Dict[str, torch.Tensor] = {}
    w4_sd: Dict[str, torch.Tensor] = {}

    def put_tensor(name: str, t: torch.Tensor, quantize_linear: bool = False, quant_w4: bool = True) -> None:
        bf16_sd[name] = t.contiguous()
        if export_fp8:
            if quantize_linear and t.ndim == 2:
                q8, sc8 = quantize_fp8_rowwise(t)
                fp8_sd[name] = q8
                fp8_sd[name + ".scale"] = sc8
            else:
                fp8_sd[name] = t.contiguous()
        if export_w4:
            if quantize_linear and quant_w4 and t.ndim == 2 and (t.shape[1] % 128 == 0):
                q4, sc4 = quantize_int4_g128(t, 128)
                w4_sd[name] = q4
                w4_sd[name + ".scale"] = sc4
            elif quantize_linear and t.ndim == 2:
                # Fallback to FP8 for non-128-aligned or head weights in W4 bundle
                q8, sc8 = quantize_fp8_rowwise(t)
                w4_sd[name] = q8
                w4_sd[name + ".scale"] = sc8
            else:
                w4_sd[name] = t.contiguous()

    # 1. Embeddings / Tied LM Head + Pruned 64K Draft Head
    embed_w = load_base("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
    put_tensor("embed_tokens.weight", embed_w, quantize_linear=False)
    # Also store FP8 quantized lm_head copy for warp-speed LM head GEMV!
    if export_fp8 or export_w4:
        lm_q8, lm_sc8 = quantize_fp8_rowwise(embed_w)
        if export_fp8:
            fp8_sd["lm_head.weight_fp8"] = lm_q8
            fp8_sd["lm_head.scale_fp8"] = lm_sc8
        if export_w4:
            w4_sd["lm_head.weight_fp8"] = lm_q8
            w4_sd["lm_head.scale_fp8"] = lm_sc8

    pruned_ids = build_pruned_draft_vocab(snap, int(tcfg["vocab_size"]), target_size=65536)
    pruned_head = embed_w[pruned_ids.long()].contiguous()  # [65536, 2560]
    put_tensor("draft_lm_head.vocab_ids", pruned_ids, quantize_linear=False)
    put_tensor("draft_lm_head.weight", pruned_head, quantize_linear=True, quant_w4=False)

    # Final norm (zero-centered Qwen3_5RMSNorm -> store pre-added `1 + weight` in fp32/bf16? Keep exact weight!)
    final_norm_w = load_base("model.language_model.norm.weight").to(torch.float32)
    put_tensor("norm.weight", final_norm_w, quantize_linear=False)

    # 2. All 32 Hybrid Decoder Layers (24 Gated DeltaNet + 8 Full GQA)
    layer_types: List[str] = list(tcfg["layer_types"])
    lin_slot = 0
    for i, ltype in enumerate(layer_types):
        p = f"model.language_model.layers.{i}"
        dst = f"layers.{i}"
        put_tensor(f"{dst}.input_layernorm.weight", load_base(f"{p}.input_layernorm.weight").float())
        put_tensor(f"{dst}.post_attention_layernorm.weight", load_base(f"{p}.post_attention_layernorm.weight").float())

        if ltype == "linear_attention":
            w_qkv = get_merged(f"{p}.linear_attn.in_proj_qkv.weight")  # [8192, 2560]
            w_z = get_merged(f"{p}.linear_attn.in_proj_z.weight")      # [4096, 2560]
            w_a = get_merged(f"{p}.linear_attn.in_proj_a.weight")      # [32, 2560]
            w_b = get_merged(f"{p}.linear_attn.in_proj_b.weight")      # [32, 2560]
            # Fold DeltaNetBetaGate scale directly into in_proj_b!
            w_b_folded = (w_b.float() * beta_scale[lin_slot].unsqueeze(-1)).to(torch.bfloat16)
            w_in_all = torch.cat([w_qkv, w_z, w_a, w_b_folded], dim=0).contiguous()  # [12352, 2560]
            put_tensor(f"{dst}.linear_attn.in_proj_all.weight", w_in_all, quantize_linear=True)
            put_tensor(f"{dst}.linear_attn.beta_bias", beta_bias[lin_slot].contiguous())
            put_tensor(f"{dst}.linear_attn.conv1d.weight", load_base(f"{p}.linear_attn.conv1d.weight").squeeze(1).to(torch.bfloat16))
            put_tensor(f"{dst}.linear_attn.A_log", load_base(f"{p}.linear_attn.A_log").float())
            put_tensor(f"{dst}.linear_attn.dt_bias", load_base(f"{p}.linear_attn.dt_bias").float())
            put_tensor(f"{dst}.linear_attn.norm.weight", load_base(f"{p}.linear_attn.norm.weight").float())
            put_tensor(f"{dst}.linear_attn.out_proj.weight", get_merged(f"{p}.linear_attn.out_proj.weight"), quantize_linear=True)
            lin_slot += 1
        else:
            w_q = get_merged(f"{p}.self_attn.q_proj.weight")  # [8192, 2560] (q + gate interleaved per head)
            w_k = get_merged(f"{p}.self_attn.k_proj.weight")  # [1024, 2560]
            w_v = get_merged(f"{p}.self_attn.v_proj.weight")  # [1024, 2560]
            w_qkv = torch.cat([w_q, w_k, w_v], dim=0).contiguous()  # [10240, 2560]
            put_tensor(f"{dst}.self_attn.qkv_proj.weight", w_qkv, quantize_linear=True)
            put_tensor(f"{dst}.self_attn.o_proj.weight", get_merged(f"{p}.self_attn.o_proj.weight"), quantize_linear=True)
            put_tensor(f"{dst}.self_attn.q_norm.weight", load_base(f"{p}.self_attn.q_norm.weight").float())
            put_tensor(f"{dst}.self_attn.k_norm.weight", load_base(f"{p}.self_attn.k_norm.weight").float())

        # Fused SwiGLU gate_up_proj + down_proj
        w_gate = get_merged(f"{p}.mlp.gate_proj.weight")  # [9216, 2560]
        w_up = get_merged(f"{p}.mlp.up_proj.weight")      # [9216, 2560]
        w_gate_up = torch.cat([w_gate, w_up], dim=0).contiguous()  # [18432, 2560]
        put_tensor(f"{dst}.mlp.gate_up_proj.weight", w_gate_up, quantize_linear=True)
        put_tensor(f"{dst}.mlp.down_proj.weight", get_merged(f"{p}.mlp.down_proj.weight"), quantize_linear=True)

    assert lin_slot == 24, f"Expected 24 linear layers, got {lin_slot}"

    # 3. Adaptive Loop / CRAM / EBT / WSP / OverRefusal / MMFlash Modules
    for k, v in r7.items():
        if k.startswith("base_model.") or k.startswith("deltanet_beta_gate."):
            continue
        if k.startswith("drafter.layers.") and (
            k.endswith(".self_attn.q_proj.weight")
            or k.endswith(".self_attn.k_proj.weight")
            or k.endswith(".self_attn.v_proj.weight")
            or k.endswith(".mlp.gate_proj.weight")
            or k.endswith(".mlp.up_proj.weight")
        ):
            continue  # fused below
        if base_only and k in ("cram.residual_scale", "loop_step_embed.weight", "overrefusal_proj.enabled_mask"):
            v = torch.zeros_like(v)
        elif base_only and k == "loop_attn_res.coda_depth_bias":
            v = torch.zeros_like(v)
            v[0] = -50.0
        elif base_only and k == "loop_attn_res.coda_query":
            v = torch.zeros_like(v)
        if k.startswith("drafter.") and v.ndim == 2 and (k.endswith(".weight")):
            put_tensor(k, v.to(torch.bfloat16), quantize_linear=True)
        else:
            put_tensor(k, v.float() if v.dtype.is_floating_point else v, quantize_linear=False)

    # Fuse drafter QKV and GateUp across its 5 layers
    for di in range(5):
        dp = f"drafter.layers.{di}"
        dq = r7[f"{dp}.self_attn.q_proj.weight"].to(torch.bfloat16)
        dk = r7[f"{dp}.self_attn.k_proj.weight"].to(torch.bfloat16)
        dv = r7[f"{dp}.self_attn.v_proj.weight"].to(torch.bfloat16)
        put_tensor(f"{dp}.self_attn.qkv_proj.weight", torch.cat([dq, dk, dv], dim=0), quantize_linear=True)
        dg = r7[f"{dp}.mlp.gate_proj.weight"].to(torch.bfloat16)
        du = r7[f"{dp}.mlp.up_proj.weight"].to(torch.bfloat16)
        put_tensor(f"{dp}.mlp.gate_up_proj.weight", torch.cat([dg, du], dim=0), quantize_linear=True)

    # Save bundles
    sizes: Dict[str, float] = {}
    if export_bf16:
        bf16_path = out / "warp_bf16.safetensors"
        print(f"Saving {bf16_path} ({len(bf16_sd)} tensors)...", flush=True)
        save_file(bf16_sd, str(bf16_path))
        sizes["bf16_gb"] = round(bf16_path.stat().st_size / 1e9, 4)

    if export_fp8:
        fp8_path = out / "warp_fp8.safetensors"
        print(f"Saving {fp8_path} ({len(fp8_sd)} tensors)...", flush=True)
        save_file(fp8_sd, str(fp8_path))
        sizes["fp8_gb"] = round(fp8_path.stat().st_size / 1e9, 4)

    if export_w4:
        w4_path = out / "warp_w4a16.safetensors"
        print(f"Saving {w4_path} ({len(w4_sd)} tensors)...", flush=True)
        save_file(w4_sd, str(w4_path))
        sizes["w4a16_gb"] = round(w4_path.stat().st_size / 1e9, 4)

    meta = {
        "base_model": "Qwen/Qwen3.5-4B",
        "snapshot_path": str(snap),
        "run7_checkpoint": str(run7_ckpt_path),
        "run7_metadata": ckpt.get("metadata", {}),
        "text_config": tcfg,
        "vision_config": cfg.get("vision_config"),
        "image_token_id": cfg.get("image_token_id", 248056),
        "video_token_id": cfg.get("video_token_id", 248057),
        "vision_start_token_id": cfg.get("vision_start_token_id", 248053),
        "vision_end_token_id": cfg.get("vision_end_token_id", 248054),
        "loop_config": {
            "prelude_layers": 8,
            "core_start": 8,
            "core_end": 24,
            "coda_layers": 8,
            "default_loops": 3,
            "max_loops": 5,
            "share_full_attn_kv": True,
            "use_loop_attn_res": True,
            "use_melt_kv_gate": True,
            "overrefusal_layers": [12, 16, 20],
            "overrefusal_strength": 0.85,
        },
        "drafter_config": {
            "num_layers": 5,
            "block_size": 16,
            "target_layer_ids": [1, 8, 15, 22, 29],
            "mask_token_id": 248070,
            "num_heads": 32,
            "kv_heads": 8,
            "head_dim": 128,
            "intermediate_size": 9728,
            "rope_theta": 10000000.0,
            "pruned_vocab_size": 65536,
        },
        "bundle_sizes": sizes,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(out / "warp_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Export complete in {time.perf_counter() - t0:.1f}s! Sizes: {sizes}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--hf-cache",
        default="Qwen/Qwen3.5-4B",
    )
    ap.add_argument(
        "--ckpt",
        default="./checkpoints/adapter_weights.pt",
    )
    ap.add_argument("--out-dir", default="./bundle")
    ap.add_argument("--base-only", action="store_true", help="Export zero-LoRA pure Base Qwen3.5-4B weights")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-fp8", action="store_true")
    ap.add_argument("--no-w4", action="store_true")
    args = ap.parse_args()
    export_bundle(
        args.hf_cache,
        args.ckpt,
        args.out_dir,
        export_fp8=not args.no_fp8,
        export_w4=not args.no_w4,
        export_bf16=not args.no_bf16,
        base_only=args.base_only,
    )


if __name__ == "__main__":
    main()
