# Hua-4B-Experimental

Training, quantization, sparse-attention, and Python reference engine for **[Hua-4B-Experimental](https://huggingface.co/sxlvia/Hua-4B-Experimental)** — an experimental looped hybrid transformer (`Qwen/Qwen3.5-4B` backbone with looped `T=1..5` Gated DeltaNet + Full Attention core, QSA block-sparse attention, Neural Context Memory pyramid, and 2-stage Hessian-GPTQ + Looped CKA-QAD W4A16 compression).

- **Technical Report (full architecture, Runs 1–14.7 ablations, quantization & `warpd` benchmarks)**: **[`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)**
- **Model Weights (`v14.7`, Apache-2.0)**: **[huggingface.co/sxlvia/Hua-4B-Experimental](https://huggingface.co/sxlvia/Hua-4B-Experimental)**
- **Native Rust + CUDA Inference Engine**: **[github.com/qt715/warpd](https://github.com/qt715/warpd)** (`169.1 tok/s` `C=1 T=3`, `907.4 tok/s` `C=16 T=3`, `0.77 s` cold start on 1x RTX 5090)

## Repository Layout

| Path | Description |
| --- | --- |
| `docs/TECHNICAL_REPORT.md` | Full technical report (Sections 1–12 + 26 academic citations) |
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

## Citation

```bibtex
@misc{hua4b2026,
  title        = {Hua-4B-Experimental: Looped Hybrid Qwen3.5-4B with QSA Sparse Attention, CKA-QAD W4A16, and Native Rust+CUDA Inference},
  author       = {sxlvia (qt715)},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://huggingface.co/sxlvia/Hua-4B-Experimental}},
  note         = {Training \& research code: https://github.com/qt715/hua-4b-experimental; Native Rust+CUDA inference engine: https://github.com/qt715/warpd}
}
```

## Key References & Acknowledgments

Built on and inspired by the following open research (full 26-paper bibliography in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md#references)):

- **Qwen3.5 & Qwen3.5-Omni** — Qwen Team (`arXiv:2604.15804`)
- **Gated Delta Networks** — Yang, Kautz & Hatamizadeh, ICLR 2025 (`arXiv:2412.06464`)
- **LoopUS / Ouro / MELT / Attention Residuals** — Park et al. (`arXiv:2605.11011`), Zhu et al. (`arXiv:2510.25741`), Conchello Vendrell et al. (`arXiv:2605.07721`), Kimi Team (`arXiv:2603.15031`)
- **CRAM / EBT / Final-Loop Mixtures / ProbFormer / NCM** — Hoover et al. (`arXiv:2611.17309`), Gladstone et al. (`arXiv:2507.02092`), Williams et al. (`arXiv:2612.04683`), Lee et al. (`arXiv:2612.05810`), Stanford NCM (`arXiv:2610.14162`)
- **TurboQuant & KVarN Q4 KV-Cache** — Zandieh et al., ICLR 2026 (`arXiv:2504.19874`), Huawei Research (`arXiv:2606.03458`)
- **GPTQ, CKA, LoRA, GRPO, GSPO, SimPO, SEAL, DFlash, MMFlash, Refusal Direction** — Frantar et al. (`arXiv:2210.17323`), Kornblith et al. (`arXiv:1905.00414`), Hu et al. (`arXiv:2106.09685`), Shao et al. (`arXiv:2402.03300`), Zheng et al. (`arXiv:2507.18071`), Meng et al. (`arXiv:2405.14734`), Zweiger et al. (`arXiv:2506.10943`), Chen et al. (`arXiv:2602.06036`), Feng et al. (`arXiv:2611.18482`), Arditi et al. (`arXiv:2406.11717`)

## License

Apache-2.0. See [LICENSE](LICENSE).
