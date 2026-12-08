# Hua-4B-Experimental

Training, quantization, sparse-attention, and Python reference engine for **[Hua-4B-Experimental](https://huggingface.co/sxlvia/Hua-4B-Experimental)** — an experimental looped hybrid transformer (`Qwen/Qwen3.5-4B` backbone with looped `T=1..5` Gated DeltaNet + Full Attention core, QSA block-sparse attention, Neural Context Memory pyramid, and 2-stage Hessian-GPTQ + Looped CKA-QAD W4A16 compression).

For high-throughput production serving (`169.1 tok/s` `C=1 T=3`, `907.4 tok/s` `C=16 T=3`, `0.77 s` cold start on 1x RTX 5090), see the standalone Rust + CUDA daemon **[qt715/warpd](https://github.com/qt715/warpd)**.

## Repository Layout

| Path | Description |
| --- | --- |
| `warp_engine/` | Python + CUDA reference WARP engine (`model.py`, `ops.py`, `qwen4_qsa.py`, `ncm_pyramid.py`, `kvarn_kv.py`, `radix_cache.py`, `sampling.py`, `server.py`, `csrc/warp_kernels.cu`) |
| `scripts/train_hua_omp_lora.py` | Null-Space Base-KL LoRA SFT (`r=32`, 128 Attention + DeltaNet + MLP projections) + optional GRPO post-training and BF16 bundle merge |
| `scripts/train_hua_v13_qsa.py` | QSA block-sparse attention indexer + LoRA training and zero-shot sparse-attention verification |
| `scripts/run_qad_w4a16.py` | 2-stage W4A16 quantization: Stage 1 Hessian-GPTQ + Stage 2 Looped CKA + KL Quantization-Aware Distillation (`T=1` & `T=3`) |
| `scripts/export_warp_weights.py` | Converts HuggingFace `Qwen3.5-4B` + looped adapter weights into the unified `warp_bundle` safetensors layout |
| `scripts/run_v14_preflight.py` | Automated behavioral preflight probes (no-tools chat, safe refusal, tool schema adherence, code writing) |

## Key Experimental Results (`v14.7`)

| Stage / Metric | Result | Notes |
| --- | --- | --- |
| Base-KL Anchored LoRA SFT (`r=32`, 128 projections) | Held-out Val NLL `1.1954 -> 0.8977` | `base_anchor_kl = 0.1129`, 28-task multi-turn sandbox `17.9% -> 25.0%` (`mean_reward 0.342 -> 0.457`) |
| Zero-Shot QSA Block-Sparse Attention (`top_k=256`) | `KL = 0.0056`, `96.71%` Top-1 agreement | Sparse NLL `1.5482` vs Dense `1.5649`; `92.43%` index recall@top-k |
| Stage 1 Hessian-GPTQ (`W4A16`, group 128) | `T=3 KL = 0.0654` (`90.71%` Top-1) | `55.5 s` on 1x RTX 5090 |
| Stage 2 Looped CKA-QAD (`W4A16`, `4.618 GB`) | `T=3 KL = 0.0492` (`91.18%` Top-1), `T=1 KL = 0.0529` (`90.74%` Top-1) | `20.57 GB` peak VRAM, `683 s` end-to-end |

## Quickstart

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### Quantize a Merged BF16 Bundle to W4A16 with Looped CKA-QAD

```bash
python scripts/run_qad_w4a16.py \
  --bundle-dir ./bundle_bf16 \
  --out-path ./bundle_bf16/warp_w4a16.safetensors
```

### Zero-Shot QSA Evaluation

```bash
python scripts/train_hua_v13_qsa.py \
  --eval-only \
  --bundle-dir ./bundle
```

## Related Repositories

- **Model Weights**: [sxlvia/Hua-4B-Experimental](https://huggingface.co/sxlvia/Hua-4B-Experimental)
- **Native Rust + CUDA Serving Engine**: [qt715/warpd](https://github.com/qt715/warpd)

## License

Apache-2.0. See [LICENSE](LICENSE).
