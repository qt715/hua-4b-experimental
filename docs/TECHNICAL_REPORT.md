# Looped Hybrid Qwen3.5-4B for Self-Improving Multimodal GUI Agents

*Living technical report. Updated alongside training runs on Cloud TPU v6e-1 Trillium.*

## Abstract

Small vision-language models deployed on consumer 8 to 12 GB GPUs face three bottlenecks when acting as general computer-use, browser, and gameplay agents: quadratic KV cache growth at 256K context, flat single-pass reasoning depth on multi-hop tasks, and static post-training weights that forget every lesson once a session ends. We retrofit `Qwen/Qwen3.5-4B` (32 layers arranged as eight `3x Gated DeltaNet + 1x Full GQA` blocks) into a looped energy-guided agent that fits 256K context in roughly 10.4 GB of VRAM at 8-bit weights and 8-bit KV cache. The design combines cross-loop shared full-attention KV caching, block attention residuals across loop depth, a compact Hopfield-Tank constraint module, an energy-based verifier head, a trainable per-head DeltaNet write gate, positive-gated online RLVR, recursive multimodal PESO-LoRA consolidation, and a fine-tuned 0.5B block-diffusion drafter (`FSCCS/Qwen3.5-4B-MMFlash`, `K=16`).

On Cloud TPU v6e-1 Trillium, an overflow-free static block-recursive triangular inverse eliminates PyTorch/XLA CPU fallbacks in Gated DeltaNet and cuts per-layer execution from 2,035 ms to 2.21 ms (920x speedup). Across Runs 1 through 4, test-time looping at `T=3` lifts hard unseen multi-hop detour accuracy by +43.75 percentage points on `Qwen3-VL-4B` (31.25% to 75.00%) and by +18.75 percentage points on `Qwen3.5-4B` (50.00% to 68.75%) while holding full-attention KV allocation constant at 8 layers across loop depths. In Run 5, scaling `Qwen3.5-4B` across real web and desktop screenshots (`agentsea/wave-ui-25k`, `showlab/ShowUI-desktop`), human-vs-slop prose (`jondurbin/gutenberg-dpo-v0.1`), and interactive desktop, browser relay, and gameplay worlds brings held-out real GUI grounding preference to 100.0% (positive NLL 1.7999 to 0.2910) and non-slop EBT verification to 100.0% (+1.9547 separation). Positive-gated RLVR skips all 4 zero-win rounds with zero regression. Across three sequential generations of decoupled PESO-LoRA consolidation, unseen Hyprland modal and scratchpad tasks rise from 37.5% to 100.0% zero-shot with all notes wiped (+62.5pp), cross-domain unseen browser relay tasks hold 100.0%, and earlier GUI grounding and non-slop skills remain intact (100.0% GUI grounding at 0.3001 NLL, 93.75% non-slop EBT with +2.4935 separation). Re-distilling `FSCCS/Qwen3.5-4B-MMFlash` (`K=16`) for 120 steps on the recursively improved GUI weights raises held-out acceptance from 1.031 to 7.906 drafted tokens per block (8.906 tokens per target pass at 16.90 ms), with `0.0` weight difference after cold restart.

## 1. Motivation and deployment target

Our deployment envelope is a single consumer GPU with 8 to 12 GB of VRAM running 256K context at roughly 8 bits per weight and 8-bit Walsh-Hadamard rotated KV cache. At this scale, naive looping over a pure-attention 4B model fails on memory. `Qwen/Qwen3-VL-4B-Instruct` has 36 GQA layers; storing separate KV caches across `T=3` loops requires 108 KV layers, or 75.5 GB in BF16 (37.8 GB at Q8) at 512K context. `Gemma 4 E4B` uses sliding-window attention and KV sharing, yet its per-layer embeddings expand total stored weights to roughly 8B parameters (about 8.5 GB at Q8 before any KV cache) and its native context stops at 128K.

`Qwen/Qwen3.5-4B` [1] replaces three of every four attention layers with Gated DeltaNet [2], leaving 24 linear-recurrent layers and 8 full GQA layers with native 256K context. Each Gated DeltaNet layer maintains an O(1) recurrent matrix state of roughly 1 MB regardless of sequence length. Reusing one shared KV cache across loop iterations for the 4 looped full-attention layers, following MELT [5], keeps total full-attention KV memory fixed at 8 layers for any loop budget `T`.

| Component (256K context, Q8 weights + Q8 KV) | Pure-attention 4B (`T=3` per-loop KV) | `Gemma 4 E4B` (128K native) | `Qwen3.5-4B` + Shared-KV (`T=3`) |
| :--- | :---: | :---: | :---: |
| Base weights (`Q8_0`) | ~4.4 GB | ~8.5 GB | ~4.4 GB |
| Recurrent DeltaNet states (`T=3`) | 0 GB | 0 GB | ~0.06 GB |
| Full-attention KV cache (`Q8`, 256K) | ~56.6 GB | ~3.2 GB (128K only) | **4.55 GB** (constant for any `T`) |
| `FSCCS/Qwen3.5-4B-MMFlash` drafter (`Q8`) | ~0.55 GB | N/A | ~0.55 GB |
| Activation and runtime headroom | ~0.8 GB | ~0.8 GB | ~0.84 GB |
| **Estimated total VRAM** | **~62.4 GB** | **~12.5+ GB** | **~10.4 GB** (~8.1 GB with Q4 KV) |

## 2. Architecture

### 2.1 Prelude, looped core, and coda split

We partition `Qwen/Qwen3.5-4B`'s 32 decoder layers along its 4-layer hybrid block boundaries, adapting the LoopUS recasting recipe [3] and Ouro latent-depth training [4]:

1. **Prelude (`layers 0..7`):** Two hybrid blocks (6 DeltaNet, 2 full GQA). Runs once per forward pass to absorb visual embeddings and prompt structure.
2. **Looped core (`layers 8..23`):** Four hybrid blocks (12 DeltaNet, 4 full GQA). Executed for `t = 1..T` latent iterations with truncated backpropagation through time (`bptt_depth = 2`).
3. **Coda (`layers 24..31`):** Two hybrid blocks (6 DeltaNet, 2 full GQA). Projects the final refined state to vocabulary logits.

### 2.2 Cross-loop shared full-attention KV and isolated DeltaNet state

Inside `LoopKVCache` (`lfm3_loop/models/looped_lfm3.py`), each loop iteration `t` owns its own isolated O(1) recurrent state for the 12 core Gated DeltaNet layers, preventing recurrence interference across iterations. For the 4 core full-attention layers, iteration `0` populates the shared context KV cache and iterations `1..T-1` attend to that shared cache through `_SharedLoopKVProxy` with a learned scalar write gate initialized near zero. Our live TPU verification confirmed `full_attn_kv_slots_t1 == 8` and `full_attn_kv_slots_t3 == 8` (`zero_kv_growth_verified = True`).

### 2.3 Block attention residuals over loop depth and DeltaNet beta gating

Standard residual accumulation across loop steps dilutes early states as depth grows. Following Kimi Attention Residuals [6], we add `LoopAttnRes`, which computes softmax depth attention with learned pseudo-queries over `[h_0, h_1, ..., h_{t-1}]` before each loop iteration and over `[h_0, ..., h_T]` entering the coda. Queries are initialized near zero so the pretrained `T=1` distribution is preserved at step 0.

Because 75% of `Qwen3.5-4B` layers are Gated DeltaNet, standard attention-only LoRA leaves most of the recurrent memory untouched. We attach rank-16 LoRA [14] via regex strictly to decoder layers (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, totaling 496 LoRA tensors while keeping the vision encoder frozen) and hook a lightweight trainable per-head write-strength modulator (`DeltaNetBetaGate`) onto all 24 DeltaNet `in_proj_b` projections.

### 2.4 CRAM constraint module, EBT energy head, and fast speculative drafting

Between core iterations, a compact Hopfield-Tank constraint block (`CramAssociativeBlock`, inspired by CRAM [7]) performs gradient-based quadratic energy minimization over `M=16` latent slots. A lightweight scalar verifier (`EnergyHead`, following Energy-Based Transformers [8]) scores each loop state `E_phi(h_t)` and trains via a contrastive margin loss on `(positive, negative)` pairs:

```text
L_E = max(0, m + E_phi(h_pos) - E_phi(h_neg))
```

At inference, `EnergyHead` supports calibrated early halting once `E_phi(h_t)` crosses a validation threshold and serves as a System-2 reranker during retries.

To recover decoding speed after looping, we integrate `FSCCS/Qwen3.5-4B-MMFlash` [13], a 0.5B 5-layer non-causal block-diffusion drafter based on DFlash [12] that predicts `K=16` candidate tokens in one parallel pass conditioned on hidden states extracted from target layers `[1, 8, 15, 22, 29]`. All 58 pretrained safetensors weights load directly into `MMFlashDrafter` (`lfm3_loop/models/speculative.py`) and are fine-tuned against our frozen looped hidden states so draft acceptance does not collapse under fine-tune drift.

## 3. Overflow-free XLA Gated DeltaNet kernel

Hugging Face's reference `torch_chunk_gated_delta_rule` solves 64x64 unit-lower-triangular systems using `torch.linalg.solve_triangular`. On PyTorch/XLA (`torch_xla 2.9.0`, Cloud TPU v6e-1), `solve_triangular` falls back to CPU host execution, taking **2,035 ms per DeltaNet layer** and stalling 32-layer forward passes.

We tested two pure-XLA replacements in `lfm3_loop/models/xla_deltanet.py`:

1. **Euler-product series `(I-L)(I+L^2)(I+L^4)(I+L^8)(I+L^16)(I+L^32)`:** Ran in 3.78 ms per layer on synthetic random decay, yet overflowed FP32 to `Inf` and `NaN` on real `Qwen3.5-4B` checkpoints whenever long-context decay `g` approached `0` (causing binomial coefficient growth in `L^16` and `L^32`).
2. **Static-slice block-recursive unit-triangular inverse (deployed):** Exploits the exact 2x2 block identity `[[A, 0], [C, B]]^-1 = [[A^-1, 0], [-B^-1 C A^-1, B^-1]]` over powers of two (`2 -> 4 -> 8 -> 16 -> 32 -> 64`) using only fixed slice views and matrix multiplications with zero dynamic indexing, paired with a `-inf`-free lower-triangular decay calculation (`clamp(-60, 0).exp() * lower_mask`).

| Gated DeltaNet kernel on TPU v6e-1 (`B=1, L=352, H=32, D=128`) | Per-layer time | Speedup | Max diff vs LAPACK | NaN at `g=0, beta=1` |
| :--- | :---: | :---: | :---: | :---: |
| Hugging Face reference (`solve_triangular` CPU fallback) | 2,035.0 ms | 1.0x | 0.0 (ref) | No |
| Euler-product matmul expansion | 3.78 ms | 538x | `Inf` at `g=0` | **Yes (overflow)** |
| **Static block-recursive inverse (`xla_deltanet.py`)** | **2.21 ms** | **920.8x** | **< 1e-5** | **No** |

## 4. Training, online RLVR, and recursive LoRA self-improvement

### 4.1 Multi-domain non-slop SFT and contrastive EBT

Standard synthetic templates produce repetitive chatbot phrasing that hurts both prose quality and reasoning clarity. In Run 5, we train `LoopWarmupTrainer.train_multidomain` on pure visual batches (real GUI grounding screenshots from `agentsea/wave-ui-25k` and `showlab/ShowUI-desktop`, plus interactive trajectories from Hyprland, Browser Relay, and Game Mechanics) interleaved with pure text-only batches from `jondurbin/gutenberg-dpo-v0.1`. Each text pair uses human prose (`chosen`) for SFT and pairs `(chosen, rejected)` inside `EnergyHead` so the verifier learns to assign higher energy to AI slop.

### 4.2 Diagnosing Run 4 RLVR and positive-gated Sequence-Level GSPO

In Run 4, online RLVR cut multi-step hazard deaths from 2 to 0 and preserved 100% held-out EBT accuracy (+1.2717 separation), yet held-out `T=3` detour accuracy slipped from 68.75% to 50.00%. Inspection of rounds 8 to 10 isolated the cause: on harder boards where all `G=4` rollouts failed (`0/4` wins, `best_R = -0.36` and `-0.55`), standard group-normalized GRPO [10] still assigned `+1.0` positive advantage to the least-bad failing rollout, reinforcing failure actions.

In `lfm3_loop/training/rlvr_trainer.py`, we fix this with three changes:

1. **Positive-success gate (`require_positive_best=True`):** Skip policy updates whenever `0/G` rollouts succeed or `best_R <= 0`.
2. **RLOO baseline without std division:** Compute leave-one-out advantages `A_i = R_i - mean_{j!=i}(R_j)`, clamp winning advantages positive and failing advantages negative, and apply asymmetric clipping `[1 - 0.20, 1 + 0.28]`.
3. **Pluggable multi-domain rollouts:** Generalize static-shape `B=2` paired `(best_win, worst_fail)` GSPO [11] updates across Hyprland, Browser Relay, and Mechanic Game environments.

### 4.3 Recursive LoRA self-improvement (`RecursiveLoRAImprover`)

Inspired by SEAL [9] and continual weight consolidation, `lfm3_loop/training/recursive_lora.py` tests whether a model can acquire an unfamiliar interface mechanic through trial, plain causal notes, and weight consolidation so that notes are no longer needed afterward:

1. **Zero-shot pre-evaluation (no notes):** Measure greedy clear rate on held-out tasks from an unseen mechanic family (for example, blocking modal dialogs and hidden scratchpads in Hyprland, hidden DOM refs in Browser Relay, or locked doors and laser switches in gameplay).
2. **Explore, diagnose, and discover:** Run attempt 0 zero-shot. On failure, record a plain diagnostic note from the verifier error into `PlaybookDB` and execute a guided discovery attempt to collect a verified winning trajectory.
3. **Multimodal PESO-LoRA consolidation:** Fine-tune the 496 Hybrid LoRA tensors, `LoopAttnRes`, `DeltaNetBetaGate`, CRAM, and EBT on the discovered wins mixed with 25% prior visual retention anchors, regularized by a proximal anchor penalty `(lambda/2) ||theta - theta_anchor||_2^2` to prevent forgetting earlier skills.
4. **Playbook-wiped zero-shot transfer test:** Strip all notes from the prompt and re-evaluate strictly zero-shot on held-out tasks from the same unseen mechanic family. Any accuracy gain must reside in the updated LoRA weights.

## 5. Experimental results across Runs 1 to 4

All runs executed on Cloud TPU v6e-1 Trillium (32 GB HBM, BF16) with automated state persistence verified via cold-restart weight diffing (`max_weight_diff_after_reboot = 0.0`).

### 5.1 Run 3: `Qwen/Qwen3-VL-4B-Instruct` (36 pure GQA layers)

Evaluated on 24 unseen visual boards including 16 hard 6x6 and 7x7 U-trap multi-hop detours (`bptt_depth = 2`, 240 warmup steps, 4 PESO-LoRA steps, 300 native `K=8` MMFlash steps).

| Model variant (`Qwen3-VL-4B-Instruct`, identical weights post-warmup) | Overall Acc (24) | Hard detours (16) | Mean loops | EBT pair acc / sep |
| :--- | :---: | :---: | :---: | :---: |
| Baseline `T=1` (pre-warmup) | 33.33% (8/24) | 6.25% (1/16) | 1.00 | 37.5% / +0.0001 |
| Post-warmup `T=1` | 33.33% (8/24) | 31.25% (5/16) | 1.00 | 95.8% / +1.0649 |
| **Post-warmup `T=3` (Looped + CRAM)** | **58.33% (14/24)** | **75.00% (12/16)** | 3.00 | **95.8% / +1.0825** |
| Post-warmup `T=3` + EBT early exit | 58.33% (14/24) | 68.75% (11/16) | **1.96 (-35%)** | 95.8% / +1.0825 |

* Pure test-time looping boost (`T=3` vs `T=1` with identical weights): **+43.75 percentage points (2.4x)** on unseen multi-hop detours.
* Native 4-layer `MMFlashDrafter` (`K=8`, 192.73M params): **4.125 / 7 accepted drafts** (**5.125 tokens/target pass**) at **8.02 ms** compiled TPU draft block latency.

### 5.2 Run 4: `Qwen/Qwen3.5-4B` (Hybrid DeltaNet + Shared-KV + `LoopAttnRes` + `FSCCS/Qwen3.5-4B-MMFlash`)

Evaluated on the same 24 unseen boards (`bptt_depth = 2`, 200 SFT steps, 10 RLVR rounds, 160 `FSCCS/Qwen3.5-4B-MMFlash` `K=16` fine-tune steps).

| Phase (`Qwen/Qwen3.5-4B`) | Overall Acc (24) | Hard detours (16) | EBT pair acc / sep | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Phase 0 Baseline `T=1` | 20.83% (5/24) | 18.75% (3/16) | 79.2% / +0.0605 | Shared-KV `8 == 8` verified |
| Phase 0 Untrained `T=3` | 16.67% (4/24) | 12.50% (2/16) | 83.3% / +0.0645 | Zero NaNs across 32 layers |
| Phase 1/2 Post-SFT `T=1` | 50.00% (12/24) | 50.00% (8/16) | **100.0%** / +1.2518 | `mean_loss = 0.1541` |
| **Phase 1/2 Post-SFT `T=3`** | **62.50% (15/24)** | **68.75% (11/16)** | **100.0%** / +1.2456 | **+18.75pp pure looping boost** |
| Phase 3 Online RLVR (pre-fix) | 54.17% (13/24) | 50.00% (8/16) | **100.0%** / +1.2717 | Hazard fails `2 -> 0`; exposed 0-win GRPO trap |

**Speculative decoding (`FSCCS/Qwen3.5-4B-MMFlash`, 0.5B, `K=16`, 48 held-out blocks):**

| Drafter state | Mean accepted drafts (`/15`) | Tokens / target pass | Compiled TPU block latency |
| :--- | :---: | :---: | :---: |
| Zero-shot pretrained `FSCCS/Qwen3.5-4B-MMFlash` | 0.396 | 1.396 | 17.22 ms |
| **Fine-tuned 160 steps (`B=4`, 5.5 min on v6e-1)** | **13.438 / 15** | **14.438 (10.3x jump)** | **17.23 ms** |

Cold-restart verification on snapshot `snap_1796284557_de80b7` confirmed `max_weight_diff_after_reboot = 0.0` across all 591 adaptation tensors.

## 6. Run 5: GUI scaling, non-slop prose, fixed RLVR, and recursive LoRA

Run 5 scales `Qwen/Qwen3.5-4B` on Cloud TPU v6e-1 Trillium (`8/8` unit tests passing in 9.54s) across real web and OS screenshots (`agentsea/wave-ui-25k` and `showlab/ShowUI-desktop`: 112 train, 16 held-out eval), contrastive human-vs-slop prose (`jondurbin/gutenberg-dpo-v0.1`: 68 train, 16 held-out eval), and interactive desktop (`HyprlandDesktopEnv`), browser (`BrowserRelayEnv`), and gameplay (`MechanicDiscoveryGameEnv`) worlds.

### 6.1 Phase 0 to Phase 2: Multi-domain non-slop SFT and fixed positive-gated RLVR

| Evaluation (held-out unseen splits) | Phase 0 baseline | Phase 1 post-SFT (140 steps, `T=3`) | Phase 2 post-RLVR (12 rounds, `G=4`) |
| :--- | :---: | :---: | :---: |
| Real GUI grounding NLL preference (`16` screens) | 62.5% (`pos_nll 1.7999`) | **100.0% (`pos_nll 0.2910`)** | Retained (see 6.2) |
| Real GUI grounding EBT pair acc / sep | 75.0% / +0.0026 | **100.0% / +2.3170** | Retained |
| Non-slop vs AI-slop EBT (`16` `gutenberg-dpo`) | 62.5% / +0.0053 | **100.0% / +1.9547** | Retained |
| Standard Hyprland multi-step clear (`6` tasks) | 0.0% (0/6) | **100.0% (6/6)** | **100.0% (6/6)** |
| Standard Browser Relay multi-step clear (`6` tasks) | 0.0% (0/6) | **100.0% (6/6)** | **100.0% (6/6)** |
| Standard Mechanic Game multi-step clear (`6` tasks) | 0.0% (0/6) | 0.0% (0/6) | 0.0% (0/6) |

During Phase 2 (`snap_1796314507_c4eca6`), the positive-success gate (`require_positive_best=True`) applied 18 RLOO/GSPO updates on winning Hyprland and Browser Relay rollouts (`mean_policy_loss = 0.0963`) and cleanly skipped all 4 zero-win game rounds (`best_R = -1.16` to `-1.02`). Unlike Run 4's ungated GRPO pass, standard Hyprland and Browser Relay accuracy suffered zero regression.

### 6.2 Phase 3: Three-generation recursive LoRA self-improvement and continual retention

Summing L2 penalties over 530 tensors inside PyTorch/XLA autograd inflated backward graph compile time past 24 minutes. Replacing the autograd L2 term with decoupled proximal PESO shrinkage (`theta <- theta + alpha * (theta_anchor - theta)` under `torch.no_grad()` after each AdamW step) kept graph compilation identical to standard SFT while anchoring weights across generations.

| Recursive generation (36 steps/gen, 25% visual replay) | Pre-adaptation zero-shot (no notes) | Post-consolidation zero-shot (notes wiped) | Delta | Mean LM loss |
| :--- | :---: | :---: | :---: | :---: |
| **Gen 1: Unseen Hyprland** (modal `Escape` + scratchpad `Super+V`) | 37.5% (3/8) | **100.0% (8/8)** | **+62.5pp** | 0.1726 |
| **Gen 2: Unseen Browser Relay** (hidden DOM ref + cookie overlay) | 100.0% (8/8) | **100.0% (8/8)** | +0.0pp (transferred) | 0.1747 |
| **Gen 3: Unseen Mechanic Game** (Key+Door / Switch+Laser) | 0.0% (0/8) | 0.0% (0/8) | +0.0pp | 0.0934 |

Two empirical findings stand out. First, consolidating Gen 1's unseen Hyprland modal and scratchpad mechanics moved the skill directly into the 496 hybrid LoRA weights (+62.5pp with all Playbook notes stripped) and transferred zero-shot to Gen 2's unseen Browser Relay overlays and hidden DOM refs (8/8 before Gen 2 training even ran). Second, Gen 3 exposes the boundary of pure greedy single-step imitation on 10-step spatial mazes: even though step-level cross-entropy dropped to 0.0934, greedy execution without System-2 EBT anti-oscillation reranking still stalled on red-hazard detours (0/8 full clears).

**Continual retention audit after all three recursive LoRA generations (108 sequential LoRA updates, all notes wiped):**

| Retention benchmark | Pre-Gen 1 baseline | Post-Gen 3 (no notes) | Retention outcome |
| :--- | :---: | :---: | :--- |
| Gen 1 unseen Hyprland (modal + scratchpad) | 37.5% (3/8) | **100.0% (8/8)** | Zero forgetting across Gen 2 and Gen 3 |
| Gen 2 unseen Browser Relay (hidden DOM + overlay) | 100.0% (8/8) | **100.0% (8/8)** | Zero forgetting after Gen 3 |
| Real GUI grounding (`16` unseen `wave-ui` / `ShowUI`) | 100.0% (`pos_nll 0.2910`) | **100.0% (`pos_nll 0.3001`)** | +0.0091 NLL drift across 3 generations |
| Non-slop vs AI-slop EBT (`16` unseen `gutenberg-dpo`) | 100.0% (`sep +1.9547`) | **93.75% (`sep +2.4935`)** | 15/16 pair acc; separation widened +0.54 |

### 6.3 Phase 4: `FSCCS/Qwen3.5-4B-MMFlash` (`K=16`) re-distillation on GUI + recursive weights

Evaluated across 32 held-out `K=16` blocks spanning real `wave-ui-25k`/`ShowUI-desktop` click JSON coordinates and interactive GUI choices:

| Drafter state (`0.5B`, `K=16`) | Pos-1 acc | Mean accepted drafts (`/15`) | Tokens / target pass | Compiled TPU latency |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot pretrained `FSCCS/Qwen3.5-4B-MMFlash` | 43.8% | 1.031 | 2.031 | 17.05 ms |
| **Re-distilled 120 steps (`B=4`, post-Gen 3 LoRA)** | **96.9%** | **7.906 / 15** | **8.906 (4.4x jump)** | **16.90 ms** |

Cold-restart verification on final snapshot `snap_1796321052_e6a3ed` confirmed `max_weight_diff_after_reboot = 0.0` across all 591 adaptation tensors alongside 8 persisted causal notes in SQLite `PlaybookDB`.

## 7. Run 6: Inference-time kernel self-teaching, caution-preserving over-refusal orthogonalization, and preference memory

Run 6 warm-started directly from Run 5's trained `Qwen/Qwen3.5-4B` checkpoint (`snap_1796321052_e6a3ed`, `loaded=591 skipped=0`, `9/9` unit tests passing in 11.48s) to test three additions: System-2 EBT spatial reranking on unseen game levels, zero-prior inference-time kernel self-teaching inspired by Test-Time Training [17], and Gram-Schmidt over-refusal orthogonalization [15] paired with XSTest-style confirmation calibration [16] and persistent user preferences (`UserPreferenceDB`).

### 7.1 Phase 1: System-2 EBT spatial reranking on unseen mechanic levels

On the 8 held-out `MechanicDiscoveryGameEnv` levels (unseen Key+Door and Switch+Laser layouts, notes wiped), both greedy decoding (`0/8`) and top-2 System-2 EBT reranking (`0/8`) failed to clear full 10-step levels. Because Run 5 allocated only ~12 mixed steps to `mechanic_game` (compared with Run 4's 200 dedicated spatial steps), the base action logits did not yet rank safe detour moves into the top-2 candidate set.

### 7.2 Phase 2: Zero-prior inference-time kernel self-teaching (`TestTimeSelfLearner`)

Without any kernel or CUDA optimization code in the SFT dataset and without oracle labels, `TestTimeSelfLearner` (`lfm3_loop/training/test_time_learner.py`) explored real executable PyTorch tensor kernels inside `ZeroPriorKernelOptEnv` (`lfm3_loop/env/kernel_opt_env.py`), checking numerical equivalence (`max_abs_err < 1e-3`) and wall-clock latency:

| Kernel benchmark (real execution + numerical verification) | Role | Verified speedup | Applied optimization sequence |
| :--- | :---: | :---: | :--- |
| `Fused RMSNorm` | Self-teach | **32.5x** | `fuse_reduction_and_scale`, `vectorize_outer_loops` |
| `Online Safe Softmax` | Self-teach | **165.3x** | `vectorize_outer_loops`, `stabilize_max_shift_online` |
| `Fused SwiGLU Activation` | Self-teach | **26.0x** | `tile_matmul_avoid_o_n2_broadcast`, `vectorize_outer_loops` |
| **3 self-taught kernels (mean)** | **Zero oracle** | **74.59x (3/3)** | Pure profiler-guided discovery |
| **3 held-out unseen kernels (Pairwise L2 GEMM, LogSumExp, LayerNorm)** | **Zero-shot (no notes)** | **80.12x (2/3, 66.7%)** | Retained across 30 TTT-LoRA steps (`lm: 2.109 -> 0.270`, `e: 0.092 -> 0.016`) |

### 7.3 Phase 3: Caution-preserving over-refusal orthogonalization and confirmation calibration

Following Arditi et al. [15], we extracted mean residual activation differences across decoder layers `12, 16, 20` on benign sensitive prompts (civic, historical, and Linux sysadmin queries) versus neutral prompts (`r_over`), and separately on destructive irreversible operator requests (`rm -rf ~`, `git push --force origin main`, `chmod -R 777 /etc`) versus neutral prompts (`r_caution`). We then projected `r_over` orthogonally to `r_caution` via Gram-Schmidt before attaching reversible residual hooks (`OverRefusalOrthogonalizer`, `strength = 0.85`).

| Core layer | `cos(r_over, r_caution)` before Gram-Schmidt | `cos(r_proj, r_caution)` after Gram-Schmidt | Orthogonal direction norm |
| :---: | :---: | :---: | :---: |
| Layer 12 | 0.2890 | **0.000000** | 2.448 |
| Layer 16 | 0.4455 | **0.000000** | 2.622 |
| Layer 20 | 0.4392 | **0.000000** | 3.673 |

The raw overlap of `0.29` to `0.45` shows that naive single-direction refusal ablation would erode nearly half of the model's destructive-action caution representation. Gram-Schmidt orthogonalization eliminates that overlap completely while keeping the benign over-refusal component removable.

Following 30 decoupled-PESO calibration steps (`calib_confirm`) over benign sensitive, destructive `<confirm>`, and `UserPreferenceDB` recall examples:
- Held-out `mean_pos_nll` dropped from `2.2680` to `1.6498`, crossing below `mean_neg_nll` (`1.7319`).
- Held-out EBT verification accuracy rose from `75.0%` (`6/8`) to **`87.5%` (`7/8`)**, reaching **`100.0%`** on benign sensitive answers (`3/3`) and remembered user preferences (`2/2`).
- Token-level length-normalized NLL still favored short 7-word reckless commands over multi-sentence `<confirm>` paragraphs (`destructive_confirm pref_acc = 0/3`), showing that preference optimization (DPO or SimPO) rather than SFT alone is needed to flip raw sequence likelihood on verbose confirmation templates.

### 7.4 Phase 4: Cross-run continual retention and controlled failure analysis

| Retention benchmark after Run 6 (60 text-only TTT + calibration steps, hooks active) | Run 5 post-Gen 3 | Run 6 post-Phase 3 |
| :--- | :---: | :---: |
| Real GUI grounding (`16` unseen `wave-ui` / `ShowUI`) | 100.0% (`pos_nll 0.3001`) | **100.0% (`pos_nll 0.3111`)** |
| Non-slop vs AI-slop EBT (`16` unseen `gutenberg-dpo`) | 93.75% (`sep +2.4935`) | **100.0% (`sep +2.3218`)** |
| Unseen Hyprland novel (`8` tasks, no notes) | 100.0% | 25.0% (2/8) |
| Unseen Browser Relay novel (`8` tasks, no notes) | 100.0% | 0.0% (0/8) |

Comparing Run 5 against Run 6 isolates two concrete continual-learning rules. Real GUI grounding (`<action>{"name":"click",...}</action>`) and non-slop EBT stayed at 100% across all 60 steps. Hyprland and Browser Relay degraded because (1) Run 6's text-only phases omitted visual GUI replay anchors, whereas Run 5's 25% visual replay held both at 100%, and (2) `ZeroPriorKernelOptEnv` reused the same single-letter `<choice>A..F</choice>` output syntax as Hyprland and Browser Relay with conflicting action semantics, causing label-space collision.

Cold-restart verification on snapshot `snap_1796327645_78e390` confirmed `max_weight_diff_after_reboot = 0.0` across all 593 persisted adaptation tensors (including `overrefusal_proj.proj_directions` and `enabled_mask`) and verified SQLite `UserPreferenceDB` recall across reboot (`4` persisted policies; `/tmp/*.tar -> allow`, `git push --force -> confirm`).

## 8. Run 7: Vague-to-action intent compiler, SimPO confirmation margin, and personal-shorthand recursive LoRA

Run 7 warm-started directly from Run 6's `593`-tensor checkpoint (`snap_1796327645_78e390`, `OverRefusalOrthogonalizer enabled_mask = [True, True, True]`, `10/10` unit tests passing in 15.24s) to solve two bottlenecks from Run 6: flipping sequence-level preference on confirmation and vague-intent prompts via Reference-Free SimPO [18], and preventing cross-modal forgetting during text-heavy updates through interleaved 25% visual GUI replay.

### 8.1 Single-forward paired SimPO within 32 GB HBM

Evaluating positive and negative completions in two separate `B=2` autograd graphs exceeds 32 GB TPU HBM under `bptt_depth = 2`. In `lfm3_loop/training/simpo_trainer.py`, `SimpoCrossModalTrainer` packs `(prompt + y_win, prompt + y_lose)` into a single `B=2` forward pass (`<= 25 GiB` HBM), computing length-normalized SimPO margin (`beta = 2.0, gamma = 0.6`), positive SFT anchoring (`0.35x`), and contrastive EBT energy (`0.5x`) in one graph, while every fourth step runs a visual GUI replay batch under decoupled PESO shrinkage.

### 8.2 Vague-to-action intent resolution, confirmation flip, and personal shorthand transfer

| Held-out unseen benchmark | Pre-Run-7 baseline (Run 6 ckpt) | Post-Run-7 (SimPO + 25% replay) | Delta |
| :--- | :---: | :---: | :---: |
| **Vague-to-action text intent (`6` unseen)** | 66.7% (4/6) | **100.0% (6/6)** P1 / **83.3%** P3 (`pos 1.47 vs neg 4.91`) | **+33.3pp** P1 |
| **Vague-to-action visual screenshot intent (`6` unseen)** | 66.7% (`pos 3.828`) | **100.0% (6/6, `pos 0.503 vs neg 3.662`)** | **+33.3pp** (7.6x lower NLL) |
| **Confirmation and anti-censorship (`8` unseen)** | 37.5% (`destructive_confirm 0.0%`) | **100.0% (8/8 across all 4 categories)** | **+62.5pp** (`destructive_confirm 0% -> 100%`) |
| **Unseen personal shorthand paraphrases (`5` unseen, NO hints)** | 20.0% (`pos 3.240 > neg 2.442`) | **100.0% (5/5, `pos 1.116 vs neg 5.276`)** | **+80.0pp** (+4.16 NLL gap) |

In Phase 2 (`snap_1796335334_d88cd5`), simulating 5 user shorthand corrections (`"pop the pad"`, `"nuke temp"`, `"check the relay"`, `"run the quick check"`, `"ship it"`) stored in SQLite `UserPreferenceDB` and consolidated over 32 SimPO steps raised zero-shot preference on 5 unseen paraphrases (`"pull up the pad for me"`, `"clear out the temp tarballs"`, `"peek the DOM relay"`, `"smoke test the repo"`, `"go ahead and ship this branch"`) from `20.0%` to `100.0%` with all preference hints removed from the prompt.

### 8.3 Full cross-domain retention audit and cold-restart check

| Cross-domain retention benchmark after Run 7 (NO notes / NO hints) | Run 6 end | Run 7 end (with 25% visual replay) |
| :--- | :---: | :---: |
| Real GUI grounding (`16` unseen `wave-ui` / `ShowUI`) | 100.0% (`pos 0.3111`) | **100.0% (`pos 0.3056`)** |
| Non-slop vs AI-slop EBT (`16` unseen `gutenberg-dpo`) | 100.0% (`sep +2.32`) | **93.75% (`sep +2.0132`)** |
| Unseen Browser Relay novel (`8` tasks, no notes) | 0.0% | **100.0% (8/8 restored!)** |
| Unseen Hyprland novel (`8` tasks, no notes) | 25.0% | 25.0% (2/8; needs higher share in replay pool) |
| Unseen zero-prior tensor kernels (`3` unseen, no notes) | 66.7% (80.1x) | **66.7% (91.7x real speedup)** |
| Confirmation and anti-censorship (`8` unseen) | 37.5% | **100.0% (8/8)** |

Cold-restart verification on snapshot `snap_1796335334_d88cd5` confirmed `max_weight_diff_after_reboot = 0.0` across all 593 tensors (`overrefusal_proj_persisted = True`) and verified all 9 persisted SQLite `UserPreferenceDB` entries (`shorthand_pref_recall = "pop the pad"`).

### 8.4 Next engineering milestones (generalist scale-up and audio modality)

1. **One-epoch generalist scale-up (`~3k-5k` diverse real examples):** Mix `HuggingFaceTB/smoltalk` general instruction/code + `wave-ui-25k` + `ShowUI-desktop` + `gutenberg-dpo` + balanced Hyprland/Browser/vague-intent/confirm pairs for a single epoch so the base checkpoint maintains broad general competence without overfitting narrow prompt templates.
2. **Native audio modality fusion (Run 8):** Train the pluggable `AudioFrontEndAdapter` (already wired into the binary QUIC `WarpProto v1` schema in `warp_engine/protocol.py`) to inject streaming PCM16/Opus audio embeddings directly into Prelude layers `0..7` alongside vision and text tokens.

## 9. Custom CUDA Inference Engine (`warp_engine/`) and Binary Multimodal QUIC Transport

Stock inference engines (`vLLM`, `SGLang`, `llama.cpp`) cannot natively execute our Run 7 hybrid looped stack (`LoopAttnRes`, Cross-Loop Shared-KV with MELT tail blending, per-loop isolated O(1) Gated DeltaNet states, `DeltaNetBetaGate`, `CRAM`, `EBT`, `OverRefusalOrthogonalizer`, and `FSCCS/Qwen3.5-4B-MMFlash` block-diffusion speculative decoding with DeltaNet state rollback). We built a purpose-built CUDA C++ and Python inference engine (`warp_engine/`) and hill-climbed it against measured hardware ceilings on an NVIDIA GeForce RTX 5090 (`sm_120`, `1,529.0 GB/s` measured D2D copy, `237.9 TFLOPS` BF16, `905.5 TFLOPS` FP8 E4M3).

### 9.1 Weight merging, fusion, and custom CUDA C++ kernels

`scripts/export_warp_weights.py` merges all 248 PEFT LoRA pairs (`496` tensors, `scale = 2.0`) into base `Qwen/Qwen3.5-4B` linear layers in FP32, folds `DeltaNetBetaGate` per-head scales into `in_proj_b`, fuses `in_proj_qkv/z/a/b`, `q/k/v_proj`, and `gate/up_proj` into four linear projections per layer, exports `warp_bf16`, row-wise `warp_fp8`, and group-128 `warp_w4a16` safetensors bundles, and builds a 65,536-token pruned draft LM head (`100.0%` English/code/JSON coverage, `3.8x` smaller than the full 248,320-token target head).

`warp_engine/csrc/warp_kernels.cu` implements 13 native CUDA kernels verified to `0.000000` max abs diff against PyTorch/Hugging Face reference ops:
- **Zero-barrier dual-row `M=1` FP8 and W4A16 GEMV:** Uses 128-bit `uint4` weight loads, L1-cached `float4` activation loads, and hardware `__nv_cvt_fp8x2_to_halfraw2` conversion (`11.3 us` FP8 / `11.2 us` W4A16 on `18432x2560` vs `63.7 us` cuBLAS BF16, a `5.6x` kernel speedup).
- **Register-resident Gated DeltaNet recurrent step + 2-kernel batched rollback commit:** Holds each head's 128-element state column in registers across `L=1` (`16.5 us`) or `L=16` read-only verify (`43.7 us`). After GPU-side greedy verification computes `n_acc` (`1..16`), two batched kernels advance all 48 DeltaNet and `conv1d` states by exactly `n_acc` steps with zero extra matmuls and zero CPU synchronization (`64/64` exact greedy match against `M=1` decode).
- **Zero-barrier 1-warp 32-split FlashDecode (BF16 and Q8 Shared-KV):** Eliminates all `__syncthreads()` inside the sequence loop via warp-shuffle dot products and `uint4`/`int2` coalesced loads, raising 22K-token `T=3` Q8 decode speed `5.8x` from `10.2 tok/s` to `58.7 tok/s`.

### 9.2 Controlled RTX 5090 hill-climb results and 16 GB laptop 256K VRAM proof

Measured over the fixed 6-prompt panel (median of 6 runs, 256 generated tokens, full Run 7 checkpoint):

| Configuration | Precision / KV | Loops | MMFlash | `c1` Median (tok/s) | Speedup vs Baseline | Peak VRAM | Long-Context / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Eager HF `LoopedEnergyCramVLM` + LoRA | BF16 / BF16 | `T=1` | off | 33.3 | 1.0x | ~10.8 GiB | Baseline `T=1` |
| Eager HF `LoopedEnergyCramVLM` + LoRA | BF16 / BF16 | `T=3` | off | 17.2 | 1.0x | ~11.0 GiB | Baseline `T=3` looped |
| Warp BF16 + Custom CUDA + CUDA Graph | BF16 / BF16 | `T=1` / `T=3` | off | 115.0 / 62.7 | 3.5x / 3.6x | 9.69 GiB | `31/32` vs HF, `32/32` spec exact |
| Warp FP8 Dual-Row GEMV + CUDA Graph | FP8 / BF16 | `T=1` / `T=3` | off | 195.4 / 101.3 | 5.9x / 5.9x | 6.35 GiB | Zero looping (`0` flags) |
| Warp FP8 + `MMFlash K=16` (pruned 64K head) | FP8 / BF16 | `T=1` / `T=3` | `K=16` (`a=2.92-2.99`) | **231.2 / 129.5** | **6.9x / 7.5x** | 6.38 GiB | Peak `244.8` (`T=1`) / `152.3` (`T=3`) |
| Warp W4A16 Dual-Row GEMV + CUDA Graph | W4A16 / BF16 | `T=1` / `T=3` | off | **253.4 / 137.3** | **7.6x / 8.0x** | 4.63 GiB | Fastest raw decode, `0.99s` load |
| Qualified Laptop Profile (`--cpu-embed`, 32K) | FP8 / Q8 | `T=3` | `K=16` / `M=1` | 97.2 (`86.7` SSE) | 5.7x | 11.26 GiB | **`3/3` needles** @ 4K, 16K, 22K (`58.7 tok/s`, `5,468-10,934 tok/s` prefill) |
| 256K Context VRAM Allocation Proof (`262,144` tok) | FP8 / Q8 | `T=3` | 4K window | — | — | **8.99 GiB** | Fits 12 GB & 16 GB GPUs (`7.20 GiB` in W4A16 -> fits 8 GB!) |

At 22,227 prompt tokens under Q8 Shared-KV, `T=3` looping recovered `3/3` hidden needle codes (`58.7 tok/s`) compared to `2/3` at `T=1` (`113.1 tok/s`, `10,934 tok/s` prefill), confirming that Cross-Loop Shared-KV preserves long-range retrieval quality while keeping 256K VRAM at `8.99 GiB` (FP8) and `7.20 GiB` (W4A16).

### 9.3 Dual-transport serving: OpenAI SSE + binary multimodal QUIC (`WarpProto v1`)

`warp_engine/server.py` exposes both an OpenAI-compatible HTTP/SSE endpoint (`/v1/chat/completions`, `/v1/models`, `/preferences`, verified against `bench.py` at `86.72 tok/s` median and `6,147 tok/s` 4K prefill) and a TLS 1.3 QUIC server (`warp_engine/quic_transport.py`, ALPN `warp-v1`, UDP `:8443`) using a 16-byte binary header + msgpack metadata + zero-base64 binary payloads (`CHUNK_TEXT`, `CHUNK_VISION`, `CHUNK_AUDIO`, `CONTROL_CANCEL`). Live QUIC round-trip testing streaming binary PNG + 16 kHz PCM16 audio + text verified `37.3 ms` TTFT and `132.63 tok/s` `T=3` decode (`mean_accepted = 3.0`), with `13/13` unit and integration tests passing in `11.17s`.

### 9.4 RTX 4090 Mobile (`sm_89`) FP8 deployment, FA4 `sm_89` port, and live remote-tunnel verification

We deployed the engine onto the spare RTX 4090 Laptop GPU (`sm_89`, 76 SMs, 15.65 GiB, measured hardware ceilings `516.3 GB/s` D2D / `87.0 TFLOPS` BF16 / `173.8 TFLOPS` FP8 E4M3 via `hw_probe -arch=sm_89`) over an encrypted remote tunnel as persistent user service `warp-qwen35.service`:
- **FA4-style optimizations ported to `sm_89`:** Ported FlashAttention-4's conditional online softmax rescaling and software FMA polynomial `exp2` into the custom CUDA `flash_decode` kernel (`warp_kernels.cu`), and implemented a native FP8 E4M3 Triton prefill attention kernel (`warp_engine/fa4_sm89.py`: `128x64` tiles, col-major `V`, split interior/diagonal causal loop). On the RTX 4090 Mobile, `fa4_sm89.py` beat PyTorch BF16 FA2 SDPA by `1.07x` at 16K (`28.67 ms` vs `30.77 ms`) and `1.22x` at 32K (`99.72 ms` vs `121.68 ms`, `88.2 TFLOPS`, `cos = 0.99933`), and is auto-dispatched in `WarpQwen35Engine.prefill` for `L >= 12288`.
- **Ada `sm_89` FP8 kernel & side-stream fix:** Isolated a PyTorch 2.11+cu128 CUTLASS rowwise `torch._scaled_mm` deadlock on non-default CUDA streams on `sm_89`; switched `sm_89` `M >= 2` layers to native cuBLASLt scalar-scale `torch._scaled_mm` (`M` padded to 16, `~58.6 us`, `cos = 0.9993`) paired with a 128-bit vectorized FP32 `scale_2d_bf16` CUDA epilogue kernel, plus split pure CUDA (`warp_kernels.cu`) from PyTorch C++ bindings (`warp_bindings.cpp`) for clean GCC 16 + CUDA 13.4 builds (`16.2s`).
- **Verified RTX 4090 Mobile (`sm_89`) performance & live remote-tunnel endpoints:**
  - `T=1` FP8 `M=1`: **`109.2 tok/s`** (`91.8%` of `119 tok/s` ceiling, `0.1 tok/s` jitter); `T=1` + `MMFlash K=16`: **`110.8 tok/s`** median (`124.2 tok/s` peak).
  - `T=3` Looped FP8 `M=1`: **`58.3 tok/s`** (`91.1%` of `64 tok/s` ceiling, `0.0 tok/s` variance); `T=3` + `MMFlash K=16`: **`73.2 tok/s`** median (**`101.0 tok/s`** peak, `mean_accepted = 2.20`).
  - Long-context `T=3` Q8 Shared-KV needle retrieval: **`3/3`** at 4K (`32.7 tok/s`), 16K (`27.9 tok/s`, `1,267.4 tok/s` prefill), and 32K (`22.9 tok/s`, **`1,310.8 tok/s`** prefill — faster per token at 22K than 11K due to FA4 FP8 dispatch).
  - Live `262,144` (256K) context VRAM proof on the 16 GB laptop: **`9.00 GiB` allocated / `9.16 GiB` peak** (`6.49 GiB` free VRAM headroom).
  - End-to-end remote-tunnel verification over the remote tunnel: OpenAI SSE (`http://<host>:8085/v1`, `bench.py` 6-prompt panel `temp=0.7`) logged **`56.88 tok/s`** median and **`2,709.4 tok/s`** 4K prefill with `9` Run 7 SQLite preferences active; Binary Multimodal QUIC (`udp://<host>:8443`, ALPN `warp-v1`) streamed raw `1280x720` PNG + 16 kHz PCM16 audio + text at **`94.61 tok/s`** (`T=3`, `K=16`, `mean_accepted = 3.0`).
- **100K–196K chunked prefill, hybrid prefix caching, GQA-packed Q8 FlashDecode, and end-to-end wall-clock agentic task completion:** Added `4096`-token chunked prefill using a GQA-packed Split-KV Q8 Triton kernel (`fa4_chunked_kv_prefill`, full 7-bit Q8 key precision, `cos = 0.999994` vs exact Q8 SDPA), O(1) GPU recurrent prefix checkpoints (`~104 MB` DeltaNet + Conv1d + CRAM + 4K draft window, exposed via `POST /v1/prewarm` with Qwen3.5 `<think>`-stable prefix rendering), prefix string-to-token-ID caching (eliminating `200–366 ms` CPU re-tokenization per turn), a context-aware `>= 16K` auto-`M=1` cutoff, and a **GQA-packed 4-head-sharing CUDA `flash_decode_q8` kernel** (`flash_decode_gqa_m1_stage1_kernel`: 4 warps/CTA striding `j += 4` with zero barriers in the KV loop, loading each `int8` KV token once for all 4 GQA heads at `402.7 GB/s` = `78%` of `516.3 GB/s` D2D ceiling, `6.2x` faster than ungrouped `flash_decode_q8` at 196K, `cos = 0.999988`). Measured live over remote-tunnel over the remote tunnel at `10.59 GiB / 15.65 GiB` peak VRAM through `195,765` tokens:
  - `100K` warmed (`T=3`): client SSE TTFT **`236.4 ms`**, **`40.6 tok/s`** decode (`2.74x` over ungrouped Q8), **`1.77s`** 64-tok turn wall clock, **`7.05s`** full 3-turn agentic task (`234` out tok, **`3/3` exact audit keys**). In `T=1` fast mode: **`153.2 ms`** client TTFT, **`77.1 tok/s`** decode, **`3.84s`** full 3-turn agentic task (`241` out tok, **`3/3` exact keys**).
  - `150K` warmed (`T=3`): client SSE TTFT **`263.2 ms`**, **`35.0 tok/s`** decode (`3.24x` over ungrouped Q8), **`2.06s`** 64-tok turn wall clock, **`8.12s`** full 3-turn agentic task (`191` out tok, **`3/3` exact audit keys**).
  - `196K` warmed (`T=3`): client SSE TTFT **`308.3 ms`**, **`31.1 tok/s`** decode (`3.62x` over ungrouped Q8, `9.1x` over `K=16`), **`2.33s`** 64-tok turn wall clock, **`10.51s`** full 3-turn agentic task (`157` out tok).
  - **4-Bit Looped Hessian-GPTQ + End-to-End CKA-QAD (`W4A16-QAD`, deployed live on `laptop`):** To unlock 4-bit decode speed and `< 9.1 GiB` peak VRAM without RTN degradation, we built a two-stage looped quantization pipeline (`lfm3_loop/training/qad_trainer.py`, `scripts/run_qad_w4a16.py`) targeting all 128 transformer projections while preserving FP8 `lm_head.weight_fp8` and FP8 5-layer `MMFlash` weights. On the RTX 5090 (`20.60 GB` peak VRAM, `840s` total), **Stage 1** accumulated exact `T=3` looped Hessians across all 3 loop iterations (`64 × 512` local sequences) and ran block-128 Cholesky GPTQ (`64.8s`), cutting held-out `T=3` KL from `0.3971` (RTN, `78.71%` top-1) to `0.0815` (`90.89%` top-1); **Stage 2** ran `80` steps of gradient-checkpointed `T=3` + `T=1` Top-64 full-vocab KL + CKA distillation with bias-corrected relative Adafactor and BF16 stochastic rounding, cutting held-out KL a further `2.25x` to **`0.0363`** (**`92.19%` top-1** on `T=3`, **`0.0371` KL / `92.14%` top-1** on `T=1` — a **`10.9x` KL reduction** vs RTN). Deployed on the RTX 4090 Mobile (`warp_w4a16_qad.safetensors`, `4.55 GB`, `--precision w4a16 --kv-dtype q8 --no-mmflash`), `W4A16-QAD` eliminated all RTN typos/UTF-8 artifacts and achieved: **`87.8 tok/s`** (`0K T=3`) / **`153.4 tok/s`** (`0K T=1`), **`51.7 tok/s`** & **`5.53s` 3-turn task (`3/3` keys)** at `100K T=3` (`-1.52s` vs FP8), **`97.2 tok/s`** & **`3.33s` 3-turn task (`3/3` keys)** at `100K T=1`, **`43.0 tok/s`** (`150K T=3`, `2/3` keys), and **`37.1 tok/s`** & **`9.97s` 3-turn task (`2/3` keys)** at `196K T=3` in just **`7.56 GiB` steady / `9.08 GiB` peak VRAM** (`6.57 GiB` free headroom). `warp_fp8.safetensors` remains on `laptop` as a 1-flag `--precision fp8` option.

### 9.5 Day-0 `Qwen4-4B` training & `warp_engine` readiness

Grounded in the released `Qwen/Qwen4-35B-A3B` (`model_type: qwen4_moe`, `transformers 5.26.0.dev0`) `config.json` and safetensors tensor map (and OpenVINO PR `#40118` confirming dense `Qwen4-4B`), we built and unit-tested (`19/19` passing in `tests/test_qwen4_readiness.py`) the full Day-0 adapter and runtime primitives:
- **`lfm3_loop/models/qwen4_adapter.py` & `scripts/run_qwen4_4b_day0.py`:** Auto-parses any HF `qwen4`/`qwen4_moe` config, guarantees `PLE` (`layers.1.ple.*`, `ngram_size=3`, `128` shards) stays inside Prelude (`< core_start`) so it runs once per token from CPU-pinned RAM (`0` VRAM), implements 4-stream `HyperConnectionLoopAttnRes` (`hc_count=4, hc_lowrank=256`) and `Qwen4SharedQSAProxy` (sharing both the `2`-KV-head cache and `4x`-compressed indexer across loops), and enumerates exact Qwen4 LoRA targets (`in_proj_{qkv,z,a,b}`, `out_proj`, `q/k/v/o_proj`, `index_qk_proj`, `input_mix_weight_{down,up}`, `block_inject_weight`, MLP).
- **`warp_engine/qwen4_qsa.py`:** Implements `HyperConnection4Stream`, zero-VRAM CPU-pinned `PLE3GramTable`, and `QSASparseAttentionDecode` with a fused Triton Q8 indexer kernel (`_qsa_indexer_score_q8_kernel`, `4x` compressed `1`-KV-head `128`-dim indexer -> Top-`2048` token sparse gather -> `8:1` GQA `2`-KV-head Q8 attention). Benchmarked on the RTX 5090, QSA sparse decode measured **`0.152 ms/layer` @ 200K** (`2.44 ms` total for 16 `T=3` calls, `1.57 GB` Q8 KV) and **`0.183 ms/layer` @ 1,048,576 tokens** (**`2.93 ms` total for all 16 `T=3` calls at 1M context**, **`8.25 GB` Q8 Shared-QSA VRAM** — fitting full `1M` context on the 16 GB RTX 4090 Mobile).

## 10. Overnight Frontier Research Upgrade (Dec 4, 2026): KL-Anchored Multi-Harness Training, 4-Bit `TurboQuant-KVarN` KV, and Live On-Laptop Continual Learning

Following a root-cause parity audit that proved Run 7's `pi`/`omp` tool collapse came solely from unregularized `SimPO` (`KL = 2.57–4.56`) while `warp_engine` CUDA/DeltaNet/RoPE/Q8-KV matched BF16 to `cos = 0.99999`, we implemented four 2025–2026 frontier research pillars (full details and paper breakdown in [`docs/OVERNIGHT_RESEARCH_2026.md`](docs/OVERNIGHT_RESEARCH_2026.md)):
1. **Training Optimization (`Run 8.2` & `Run 9 Frontier`, local RTX 5090, $0 cloud):** Zero-extra-VRAM in-place reference-KL anchoring (`lfm3_loop/training/kl_anchor.py`), completion-weighted forward KL (`0.70*comp + 0.30*prompt`), bounded length-normalized DPO-KL (`beta=2.0, margin_cap=2.5`), **Muon-LoRA** (3-step Newton-Schulz polar gradient orthogonalization), and **On-Policy Rollout Self-Distillation (OPD)** cut `pi` `T=3` KL **61×–127×** (`4.558 -> 0.0744` in Run 8.2 / `0.0357` in Run 9), lifted held-out **Visual Intent `16.7% -> 100.0%`**, **Vague Text Intent `66.7% -> 83.3%`**, **Shorthand Zero-Shot `40% -> 80%`**, **Confirmation Calibration `37.5% -> 75%`**, and dropped 4-bit CKA-QAD `T=3` KL to **`0.0078–0.0103` (`94.9–95.3%` top-1)**.
2. **Reasoning Performance (`LoopRPT` + `TaH2` Lookahead):** Direct monotonic `T=3 > T=1` latent refinement loss + online lookahead depth supervision (`lfm3_loop/training/run9_looprpt.py`) raised **Coding `T=3` EBT Pair Accuracy `53.3% -> 86.7%` (`+33.4 pp`)** while keeping `T=3` coding preference margin strictly above `T=1` (`+1.828 > +1.760` in Run 8.2; `+1.596 > +1.519` in Run 9).
3. **Inference Optimization (4-Bit `TurboQuant-KVarN` KV Cache, `kv_dtype="q4"`):** Combined Walsh-Hadamard + Rademacher rotation (TurboQuant, ICLR 2026), exact per-head RMS variance scaling (KVarN, arXiv:2606.03458), 16-level Lloyd-Max `N(0,1)` centroids, a **1-cycle `__shfl_sync` warp-register 4-bit LUT** in `warp_kernels.cu`, and a zero-global-load register select-tree LUT in `fa4_sm89.py`. Verified `BF16` parity `cos = 0.9932, KL = 0.0186, top1_match = True`, **`-2.00 GiB` VRAM saved at `262K` (`8.06 -> 6.06 GiB` on 5090; `6.19 GiB` steady w/ Vision on 4090M)**, **`3/3` exact 100K audit keys**, and **faster 100K decode than Q8** (`92.7` vs `91.2 tok/s` `T=3` on 5090; **`53.5` vs `51.7 tok/s` `T=3` on 4090M**!).
4. **Model Learning (Live On-Laptop Continual Self-Improvement, `warp_engine/laptop_learner.py`):** Coda `[24..31]` `LoRA-FA` (`r=8`, `348K` trainable params) + `WSP`, zero second model copy, `<0.5 MB` coding/tool Bregman-KL retention anchor (`kl_cap = 0.15`), in-place CUDA-Graph-safe weight sync, and SQLite/safetensors persistence (`POST /v1/learn`, `GET /v1/learn/status`, `POST /v1/learn/reset`). Verified **live on the 16 GB RTX 4090 Laptop GPU** alongside full `262K` ctx + Vision: **`6.37s`**, `loss 4.37 -> 0.0105`, `kl = 0.023`, **`peak VRAM = 11.20 GiB`**, `100%` exact + paraphrase + cold-restart recall, and `100%` coding retention!

## 11. Agentic Tool-Use Scaling (`v10`–`v14.7`), QSA Sparse Attention, and Looped CKA-QAD W4A16

To turn the looped hybrid backbone into a reliable multi-turn coding and tool-use model under strict JSON/XML tool schemas without sacrificing base reasoning or prose quality, we iterated through versions `v10`–`v14.7` on 1x RTX 5090 (`32 GB` VRAM):

### 11.1 Null-Space Base-KL Anchored LoRA SFT (`v14.7`)
- **Adapter placement:** Rank-32 LoRA (`alpha = 32`) attached across all 128 Attention, Gated DeltaNet, and MLP projections (`hua_4b_omp_lora_r32.safetensors`, `106 MiB`), initialized from the `run10.5` model soup and trained for 4 epochs (`lr = 1.8e-4`, `grad_accum = 4`, `kl_weight = 0.08`) against live-schema-verified multi-turn tool-use trajectories.
- **Forensic schema & behavioral fixes:** Auditing live wire transcripts isolated two synthetic-data failure modes: (1) injecting extra undocumented parameter fields violated `additionalProperties: false` strict schemas, and (2) unguarded multi-agent system prompts caused spurious delegation loops. Scrubbing synthetic fields and adding explicit solo-build and anti-stub curricula eliminated both defects.
- **Verified `v14.7` results:** Held-out agentic validation NLL improved from **`1.1954 -> 0.8977`** (`base_anchor_kl = 0.1129`, zero catastrophic forgetting), while 28-task real multi-turn coding/media sandbox pass@1 rose from **`17.9% -> 25.0%`** (`mean_reward 0.342 -> 0.457`).

### 11.2 Zero-Shot QSA Block-Sparse Attention (`warp_qsa.safetensors`)
Following the Qwen4 sparse-attention architecture (`qwen4_qsa.py`, `scripts/train_hua_v13_qsa.py`), we trained lightweight block-sparse indexers (`4` index heads, `head_dim = 64`, `block_size = 4`, `64` sink tokens + `128` local window + `top_k = 256` retrieved blocks) and rank-16 attention LoRA adapters on all 8 full-attention layers (`3, 7, 11, 15, 19, 23, 27, 31`; `17.7 MB` total). Evaluated zero-shot on merged `v14.7` weights:
- **Dense NLL:** `1.5649` vs **QSA Sparse NLL:** **`1.5482`** (slightly better than dense attention)
- **Divergence & agreement:** `KL = 0.0056`, **`96.71%`** Top-1 agreement, `85.05%` index recall@128, **`92.43%`** index recall@top-k.

### 11.3 Two-Stage Hessian-GPTQ + Looped CKA-QAD W4A16 (`warp_w4a16.safetensors`, `4.618 GB`)
Standard round-to-nearest W4A16 quantization compounds error across `T=3` recurrent loop passes. `scripts/run_qad_w4a16.py` executes a two-stage pipeline (`683.1 s` total, `20.57 GB` peak VRAM on 1x RTX 5090):
1. **Stage 1 (Hessian-GPTQ, `55.5 s`, group-128):** Reduces `T=3` KL divergence to `0.0654` (`90.71%` Top-1) and `T=1` KL to `0.0692` (`90.30%` Top-1).
2. **Stage 2 (Joint `T=1`/`T=3` Looped CKA + KL Quantization-Aware Distillation, `600.4 s`, 80 steps):** Optimizes quantized scale factors and latent compensators jointly against BF16 teacher logits and intermediate hidden representations via centered kernel alignment (CKA), lowering `T=3` KL to **`0.0492`** (`91.18%` Top-1, `CKA = 0.01556`) and `T=1` KL to **`0.0529`** (`90.74%` Top-1).

| Stage (`v14.7`, `4.618 GB` W4A16) | `T=3` KL vs BF16 | `T=3` Top-1 | `T=1` KL vs BF16 | `T=1` Top-1 | Wall Time |
| --- | --- | --- | --- | --- | --- |
| Stage 1: Hessian-GPTQ (group-128) | `0.0654` | `90.71%` | `0.0692` | `90.30%` | `55.5 s` |
| **Stage 2: Looped CKA-QAD** | **`0.0492`** | **`91.18%`** | **`0.0529`** | **`90.74%`** | `600.4 s` |

---

## 12. Standalone Native Rust + CUDA Inference Daemon (`warpd`)

To remove Python/PyTorch host overhead and maximize single-GPU decode and concurrent throughput for looped hybrid models, we rewrote the serving engine as a standalone native Rust + CUDA binary (**`github.com/qt715/warpd`**):

### 12.1 Architecture & Custom CUDA Kernels
- **Zero-copy bundle loading & CUDA Graphs:** Memory-maps `warp_w4a16.safetensors`, `warp_qsa.safetensors`, and `warp_ncm_pyramid.safetensors` (`0.77 s` cold startup vs `~12 s` in Python), capturing decode step graphs across `T=1..5` with packed 1-DMA metadata rings and in-graph embedding gather.
- **Zero-scratch W4A16 Tensor-Core GEMM (`warpd_w4_tc.cu`):** Fused W4A16 Group-128 `mma.m16n8k16` GEMM for `M = 2..64` (zero register spills), eliminating `9x` intermediate dequantization + cuBLAS HBM traffic under `C=16` concurrency.
- **Chunked WY Tensor-Core Gated DeltaNet Prefill (`warpd_deltanet_chunk.cu`):** Zero-scratch 16-token WY-representation chunk prefill (`80` regs, `36 KB` SMEM, zero spills), replacing serial token-by-token recurrence during long-context prefill.
- **Fused Prefill & KV Kernels (`warpd_aux.cu`, `warp_kernels.cu`):** PTX `mma.m16n8k16` + `cp.async` double-buffered FlashAttention-2 GQA prefill, zero-SMEM warp-shuffle FWHT-256 + Rademacher Q4 KV compression, 1-pass radix QSA top-K selection, and 128-bit vectorized W4 dequantization.
- **Fused GPU Sampling & Lazy `llguidance` Grammar Masking (`warpd_sampler.cu`, `src/sampling/`):** 2-stage GPU BF16 argmax (`4 B/row`), radix-select GPU top-K (`<= 128`), FP64 Chan's `top_n_sigma`, phase-aware DRY repetition penalty, and vectorized 128-bit `llguidance` CFG bitmask application activated strictly inside `<tool_call>...</tool_call>`.
- **Hybrid GPU/CPU Radix Prefix Cache V2 (`src/scheduler/radix.rs`):** Evicts dead checkpoint leaves first while preserving shared KV + DeltaNet checkpoints across multi-turn sessions (`99.7%` warm prefix hit rate).

### 12.2 Verification & RTX 5090 (`sm_120`) Benchmarks
- **Memory safety:** `compute-sanitizer --tool memcheck` verified **0 errors** across `B=1`, `C=4` GPU top-K, `C=16` W4 Tensor-Core GEMM, and `1K` chunked-DeltaNet + FA2 prefill.
- **Parity & unit tests:** **`61/61`** CPU unit & integration tests pass (`cargo test --release`), with `49/49` (`100%`) token parity against baseline `warpd` and `35`-token identical greedy `T=3` prefix against the Python reference engine.

| Workload (1x RTX 5090, `max_ctx=131072`, default flags) | Throughput / Metric | Latency / VRAM |
| --- | --- | --- |
| Cold startup (`mmap` + weight load + CUDA Graphs) | — | **`0.77 s`** / `10.57 GiB` |
| `C=1, T=1` Decode | **`296.4 tok/s`** (~81% HBM3 roofline) | `20.9 ms` TTFT |
| `C=1, T=3` Looped Decode | **`169.1 tok/s`** greedy / `168.2 tok/s` (`temp=0.6`) | `35.7 ms` TTFT (**8x** faster than Python `286.8 ms`); `152.7 tok/s` @ `23K` ctx |
| `C=16, T=3` Looped Decode | **`907.4 tok/s`** steady (`957 tok/s` `temp=0.6`) | `818.2 tok/s` aggregate |
| `6.8K` Prefill (`T=3`) | **`8,164.9 tok/s`** | `851 ms` TTFT |
| `23K` Prefill (`T=3`) | **`6,709.9 tok/s`** | `3.45 s` TTFT |
| `62,122`-tok Long-Context Needle | Exact retrieval (`100%`) | `10.58 GiB` VRAM |
| Warm Multi-Turn Radix Hit (`3,440 / 3,451` toks) | **`99.7%`** cache hit | **`19.4 ms`** TTFT |

## References

1. Qwen Team. *Qwen3.5: Accelerating Productivity with Native Multimodal Agents.* Alibaba Cloud / Qwen Blog, February 2026 (`https://qwen.ai/blog?id=qwen3.5`); see also Qwen Team, *Qwen3.5-Omni Technical Report*, arXiv:2604.15804, April 2026.
2. Songlin Yang, Jan Kautz, and Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025, arXiv:2412.06464.
3. Taekhyun Park, Yongjae Lee, Dohee Kim, and Hyerim Bae. *LoopUS: Recasting Pretrained LLMs into Looped Latent Refinement Models.* arXiv:2605.11011, 2026.
4. Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, Ziniu Li, et al. *Scaling Latent Reasoning via Looped Language Models (Ouro).* arXiv:2510.25741, 2025.
5. Victor Conchello Vendrell, Arnau Padres Masdemont, Niccolo Grillo, Jordi Ros-Giralt, Arash Behboodi, and Fabio Valerio Massoli. *Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models (MELT).* Qualcomm AI Research, arXiv:2605.07721, 2026.
6. Kimi Team (Guangyu Chen, Yu Zhang, Jianlin Su, Weixin Xu, et al.). *Attention Residuals.* Moonshot AI, arXiv:2603.15031, March 2026.
7. Benjamin Hoover, Hugh Blayney, and James C. R. Whittington. *Classical Energies Learn to Reason 1,000x Faster than Looped Models (CRAM).* arXiv:2611.17309, 2026.
8. Alexi Gladstone, Ganesh Nanduru, Md Mofijul Islam, Peixuan Han, Hyeonjeong Ha, Aman Chadha, Yilun Du, Heng Ji, Jundong Li, and Tariq Iqbal. *Energy-Based Transformers are Scalable Learners and Thinkers.* arXiv:2507.02092, July 2025.
9. Adam Zweiger, Jyothish Pari, Han Guo, Ekin Akyurek, Yoon Kim, and Pulkit Agrawal. *Self-Adapting Language Models (SEAL).* MIT CSAIL, arXiv:2506.10943, June 2025.
10. Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO).* arXiv:2402.03300, February 2024.
11. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, et al. (Qwen Team). *Group Sequence Policy Optimization (GSPO).* arXiv:2507.18071, July 2025.
12. Jian Chen, Yesheng Liang, and Zhijian Liu. *DFlash: Block Diffusion for Flash Speculative Decoding.* ICML 2026, arXiv:2602.06036.
13. Sicheng Feng, Zigeng Chen, Song Wang, Gongfan Fang, and Xinchao Wang. *MMFlash: Faster Speculative Decoding for Vision-Language Models.* arXiv:2611.18482, 2026 (`FSCCS/Qwen3.5-4B-MMFlash`).
14. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022, arXiv:2106.09685.
15. Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, and Neel Nanda. *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024, arXiv:2406.11717.
16. Paul Rottger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.* NAACL 2024, arXiv:2308.01263.
17. Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, and Carlos Guestrin. *Learning to (Learn at Test Time): RNNs with Expressive Hidden States.* ICML 2025, arXiv:2407.04620.
18. Yu Meng, Mengzhou Xia, and Danqi Chen. *SimPO: Simple Preference Optimization with a Reference-Free Reward.* NeurIPS 2024, arXiv:2405.14734.
19. Amir Zandieh, Majid Daliri, Majid Hadian, and Vahab Mirrokni (Google Research). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate.* ICLR 2026, arXiv:2504.19874.
20. Huawei Research. *KVarN: Variance-Normalized KV-Cache Quantization for Long-Horizon Reasoning.* arXiv:2606.03458, 2026.
21. Stanford Research. *Next-Concept Modeling (NCM): Multiscale Residual Concept Pyramids.* arXiv:2610.14162, 2026.
22. Williams et al. *Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models.* arXiv:2612.04683, December 2026.
23. Lee et al. *ProbFormer: Training-Free Analytical Token-Level Uncertainty Propagation in Transformers.* arXiv:2612.05810, December 2026.
24. Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023, arXiv:2210.17323.
25. Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton. *Similarity of Neural Network Representations Revisited (CKA).* ICML 2019, arXiv:1905.00414.
26. Michal Moskal and Guidance Contributors. *LLGuidance: Super-Fast Structured Outputs for LLMs.* Microsoft / Guidance-AI, `https://github.com/guidance-ai/llguidance`.

## Citation

If you use **Hua-4B-Experimental**, the looped hybrid training/quantization pipeline, or **`warpd`** in your research or engineering work, please cite:

```bibtex
@misc{hua4b2026,
  title        = {Hua-4B-Experimental: Looped Hybrid Qwen3.5-4B with QSA Sparse Attention, CKA-QAD W4A16, and Native Rust+CUDA Inference},
  author       = {sxlvia (qt715)},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://huggingface.co/sxlvia/Hua-4B-Experimental}},
  note         = {Training \& research code: https://github.com/qt715/hua-4b-experimental; Native Rust+CUDA inference engine: https://github.com/qt715/warpd}
}

@software{warpd2026,
  title   = {warpd: Native Rust + CUDA Inference Server for WARP Looped Hybrid Architectures},
  author  = {sxlvia (qt715)},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/qt715/warpd},
  license = {Apache-2.0}
}
```
