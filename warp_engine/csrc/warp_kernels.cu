// Custom Warp-Speed CUDA C++ Kernels for Looped Hybrid Qwen3.5-4B + MMFlash (Run 7)
// Targets sm_120 (RTX 5090 Blackwell) and portable sm_80/86/89/120 laptops.
//
// Kernels:
//   1. rmsnorm_zero_centered / add_rmsnorm_zero_centered / rmsnorm_standard
//   2. swiglu (fused gate_up -> silu(gate) * up)
//   3. causal_conv1d_silu_step (+ GPU-driven n_acc state commit)
//   4. deltanet_recurrent_step (register-resident 128-block fused L2-norm + decay + delta rule)
//      + deltanet_commit_step (zero-matmul rollback-exact commit for speculative n_acc)
//   5. rmsnorm_gated (exact Qwen3_5RMSNormGated)
//   6. qkv_rope_kvwrite (fused Q/gate split + zero-centered QK-norm + partial RoPE + BF16/Q8_0 Shared-KV write & MELT blend)
//   7. flash_decode_shared_kv (split-KV FlashDecoding over BF16 or Q8_0 Shared-KV + MELT tail + sigmoid output gate)
//   8. fp8_gemv (uint4 128-bit vectorized W8A16 FP8 E4M3 GEMV/small-GEMM for M=1..16)
//   9. w4a16_gemv (uint4 128-bit vectorized group-128 INT4 W4A16 GEMV/small-GEMM for M=1..16)
//  10. overrefusal_project (fused Gram-Schmidt orthogonal projection)
//  11. gpu_speculative_verify (zero-CPU-sync greedy verification for MMFlash K=16)

#include "warp_launchers.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cstdint>
#include <cmath>

using namespace nvcuda;

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// FA4-style software-emulated exp2(x) for x <= 0 using Cody-Waite split + degree-3 Horner polynomial on FMA pipes!
// Eliminates SFU (MUFU.EX2) bottleneck on sm_89 Ada & sm_120 Blackwell; max relative error < 1.5e-4.
__device__ __forceinline__ float fast_exp2_neg_fma(float x) {
    if (x <= -126.0f) return 0.0f;
    float xf = floorf(x);
    int n = (int)xf;
    float f = x - xf;  // f in [0, 1)
    // Minimax degree-3 polynomial for 2^f on [0, 1]
    float p = fmaf(f, 0.05550410866f, 0.24022650696f);
    p = fmaf(f, p, 0.69314718056f);
    p = fmaf(f, p, 1.0f);
    // Scale by 2^n via IEEE-754 exponent field
    float pow2n = __int_as_float((n + 127) << 23);
    return p * pow2n;
}

// ============================================================================
// 1. RMSNorm Kernels (Zero-Centered Qwen3.5 & Standard 1-Centered MMFlash)
// ============================================================================

template <bool ZERO_CENTERED>
__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* yr = out + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv_rms;
        float scale = ZERO_CENTERED ? (1.0f + w[i]) : w[i];
        yr[i] = __float2bfloat16(v * scale);
    }
}

__global__ void add_rmsnorm_zero_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out_norm,
    int D,
    float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* rr = residual + (size_t)row * D;
    __nv_bfloat16* yr = out_norm + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(rr[i]) + __bfloat162float(xr[i]);
        __nv_bfloat16 vb = __float2bfloat16(v);
        rr[i] = vb;
        float vf = __bfloat162float(vb);
        sum_sq += vf * vf;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float vf = __bfloat162float(rr[i]);
        yr[i] = __float2bfloat16(vf * inv_rms * (1.0f + w[i]));
    }
}

// ============================================================================
// 2. Fused SwiGLU: gate_up [M, 2*I] -> out [M, I]
// ============================================================================

__global__ void swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int M,
    int I
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * I;
    if (idx >= total) return;
    int row = (int)(idx / I);
    int col = (int)(idx % I);
    const __nv_bfloat16* base = gate_up + (size_t)row * (2 * I);
    float g = __bfloat162float(base[col]);
    float u = __bfloat162float(base[I + col]);
    out[idx] = __float2bfloat16(silu_f(g) * u);
}

// ============================================================================
// 3. Causal Conv1d (kernel=4) + SiLU Step & GPU-Driven Commit
// ============================================================================

// qkv_in: [L, C] BF16 (extracted from in_proj_all[:, :8192] with stride in_stride)
// conv_state: [C, 4] BF16
// conv_w: [C, 4] BF16
// qkv_out: [L, C] BF16
__global__ void causal_conv1d_silu_step_kernel(
    const __nv_bfloat16* __restrict__ in_all,
    int in_stride,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ qkv_out,
    int L,
    int C,
    int update_state
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (size_t)c * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    __nv_bfloat16* st = conv_state + (size_t)c * 4;
    // conv_state holds [s0, s1, s2, s3]; window for t=0 is [s1, s2, s3, x_0]
    float h0 = __bfloat162float(st[1]);
    float h1 = __bfloat162float(st[2]);
    float h2 = __bfloat162float(st[3]);
    __nv_bfloat16 b0 = st[0], b1 = st[1], b2 = st[2], b3 = st[3];

    for (int t = 0; t < L; ++t) {
        __nv_bfloat16 xt_b = in_all[(size_t)t * in_stride + c];
        float xt = __bfloat162float(xt_b);
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt;
        qkv_out[(size_t)t * C + c] = __float2bfloat16(silu_f(acc));
        h0 = h1; h1 = h2; h2 = xt;
        b0 = b1; b1 = b2; b2 = b3; b3 = xt_b;
    }

    if (update_state) {
        st[0] = b0; st[1] = b1; st[2] = b2; st[3] = b3;
    }
}

__global__ void causal_conv1d_commit_kernel(
    const __nv_bfloat16* __restrict__ saved_in,  // [K_max, C]
    __nv_bfloat16* __restrict__ conv_state,      // [C, 4]
    const int* __restrict__ n_acc_ptr,
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int n_acc = *n_acc_ptr;
    __nv_bfloat16* st = conv_state + (size_t)c * 4;
    __nv_bfloat16 b0 = st[0], b1 = st[1], b2 = st[2], b3 = st[3];
    for (int t = 0; t < n_acc; ++t) {
        b0 = b1; b1 = b2; b2 = b3; b3 = saved_in[(size_t)t * C + c];
    }
    st[0] = b0; st[1] = b1; st[2] = b2; st[3] = b3;
}

// ============================================================================
// 4. Register-Resident Fused Gated DeltaNet Recurrent Step + Rollback Commit
// ============================================================================
// Grid: (num_v_heads=32, 4 tiles of 32 dv cols) = 128 blocks; Block: 32 threads (1 warp)
// Each thread holds 128 floats of S[hv, 0..127, dv] in registers!

template <typename StateT>
__device__ __forceinline__ float dn_load_f(const StateT* p);
template <> __device__ __forceinline__ float dn_load_f<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float dn_load_f<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <typename StateT>
__device__ __forceinline__ void dn_store_f(StateT* p, float v);
template <> __device__ __forceinline__ void dn_store_f<float>(float* p, float v) { *p = v; }
template <> __device__ __forceinline__ void dn_store_f<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

template <typename StateT>
__global__ void deltanet_recurrent_step_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu,  // [L, 8192] = Q(2048)|K(2048)|V(4096)
    const __nv_bfloat16* __restrict__ in_all,    // [L, 12352] -> a at 12288..12320, b at 12320..12352
    int in_stride,
    const float* __restrict__ beta_bias,         // [32]
    const float* __restrict__ A_log,             // [32]
    const float* __restrict__ dt_bias,           // [32]
    StateT* __restrict__ state,                  // [32, 128, 128] FP32 or BF16
    __nv_bfloat16* __restrict__ core_out,        // [L, 32, 128] BF16 (may be nullptr if commit-only)
    int L,
    const int* __restrict__ L_ptr,               // if non-null, overrides L (for GPU-driven commit!)
    int write_state
) {
    const int hv = blockIdx.x;           // 0..31
    const int dv_tile = blockIdx.y;      // 0..3
    const int lane = threadIdx.x;        // 0..31
    const int dv = dv_tile * 32 + lane;  // 0..127
    const int hk = hv >> 1;              // 16 key heads -> 32 value heads (repeat_interleave(2))

    const int steps = (L_ptr != nullptr) ? (*L_ptr) : L;
    if (steps <= 0) return;

    StateT* S_head = state + (size_t)hv * (128 * 128);

    // Load entire 128-element column S[0..127, dv] into FP32 registers ONCE (coalesced warp reads!)
    float s_col[128];
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        s_col[k] = dn_load_f(&S_head[k * 128 + dv]);
    }

    __shared__ float smem_q[128];
    __shared__ float smem_k[128];

    const float neg_exp_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv];
    const float b_bias = beta_bias[hv];
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t < steps; ++t) {
        const __nv_bfloat16* row_qkv = qkv_silu + (size_t)t * 8192;
        const __nv_bfloat16* q_ptr = row_qkv + hk * 128;
        const __nv_bfloat16* k_ptr = row_qkv + 2048 + hk * 128;
        const __nv_bfloat16* v_ptr = row_qkv + 4096 + hv * 128;

        // Cooperative L2-norm of Q and K (4 elements per thread across 32-thread warp)
        float q0 = __bfloat162float(q_ptr[lane]);
        float q1 = __bfloat162float(q_ptr[lane + 32]);
        float q2 = __bfloat162float(q_ptr[lane + 64]);
        float q3 = __bfloat162float(q_ptr[lane + 96]);
        float q_sq = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_sq + 1e-6f) * q_scale;

        smem_q[lane]      = q0 * q_inv;
        smem_q[lane + 32] = q1 * q_inv;
        smem_q[lane + 64] = q2 * q_inv;
        smem_q[lane + 96] = q3 * q_inv;

        float k0 = __bfloat162float(k_ptr[lane]);
        float k1 = __bfloat162float(k_ptr[lane + 32]);
        float k2 = __bfloat162float(k_ptr[lane + 64]);
        float k3 = __bfloat162float(k_ptr[lane + 96]);
        float k_sq = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        float k_inv = rsqrtf(k_sq + 1e-6f);

        smem_k[lane]      = k0 * k_inv;
        smem_k[lane + 32] = k1 * k_inv;
        smem_k[lane + 64] = k2 * k_inv;
        smem_k[lane + 96] = k3 * k_inv;
        __syncwarp();

        // Decay & beta scalars
        const __nv_bfloat16* row_in = in_all + (size_t)t * in_stride;
        float a_val = __bfloat162float(row_in[12288 + hv]);
        float b_val = __bfloat162float(row_in[12320 + hv]) + b_bias;
        float g_val = neg_exp_A * softplus_f(a_val + dt_b);
        float decay = expf(g_val);
        float beta = sigmoid_f(b_val);

        float v_val = __bfloat162float(v_ptr[dv]);

        // 1. Decay state & compute kv_mem = sum_k S[k, dv] * k[k]
        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            float sk = s_col[k] * decay;
            s_col[k] = sk;
            kv_mem = fmaf(sk, smem_k[k], kv_mem);
        }

        // 2. Delta rule update + output readout
        float delta = (v_val - kv_mem) * beta;
        float out_val = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            float sk = fmaf(smem_k[k], delta, s_col[k]);
            s_col[k] = sk;
            out_val = fmaf(sk, smem_q[k], out_val);
        }

        if (core_out != nullptr) {
            core_out[((size_t)t * 32 + hv) * 128 + dv] = __float2bfloat16(out_val);
        }
        __syncwarp();  // TensorLean WAR barrier before next timestep overwrites smem_q / smem_k
    }

    if (write_state) {
        #pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            dn_store_f(&S_head[k * 128 + dv], s_col[k]);
        }
    }
}

// ============================================================================
// 5. Qwen3_5RMSNormGated: [L, 32, 128] + z from in_all[:, 8192:12288] -> [L, 4096]
// ============================================================================

__global__ void rmsnorm_gated_kernel(
    const __nv_bfloat16* __restrict__ core_out,  // [L, 32, 128]
    const __nv_bfloat16* __restrict__ in_all,    // [L, in_stride] (z at offset 8192)
    int in_stride,
    const float* __restrict__ norm_w,            // [128] (1-centered!)
    __nv_bfloat16* __restrict__ out,             // [L, 4096]
    float eps
) {
    int idx_head = blockIdx.x;  // 0 .. L*32 - 1
    int t = idx_head / 32;
    int hv = idx_head % 32;
    int d = threadIdx.x;        // 0..127 (4 warps)

    const __nv_bfloat16* x_ptr = core_out + (size_t)idx_head * 128;
    const __nv_bfloat16* z_ptr = in_all + (size_t)t * in_stride + 8192 + hv * 128;
    __nv_bfloat16* y_ptr = out + (size_t)idx_head * 128;

    float x = __bfloat162float(x_ptr[d]);
    float sq = warp_reduce_sum(x * x);
    __shared__ float smem[4];
    int lane = d & 31;
    int wid = d >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / 128.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float xn = __bfloat162float(__float2bfloat16(x * inv_rms));
    float z = __bfloat162float(z_ptr[d]);
    float res = norm_w[d] * xn * silu_f(z);
    y_ptr[d] = __float2bfloat16(res);
}

// ============================================================================
// 6. Full Attention QKV + Zero-Centered QK-Norm + Partial RoPE + Shared-KV Write
// ============================================================================
// qkv: [L, 10240] -> q_and_gate [L, 16, 512], k [L, 4, 256], v [L, 4, 256]
// Writes:
//   q_out:    [L, 16, 256] BF16
//   gate_out: [L, 16, 256] BF16
//   On write_kv == 1 (Loop 0): writes K/V into kv_cache at [pos..pos+L-1] (BF16 or Q8_0!)
//   On write_kv == 0 (Loop t >= 1): writes MELT-blended K/V tail into melt_k/melt_v [L, 4, 256] BF16!

__global__ void qkv_rope_kvwrite_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [L, 10240]
    const float* __restrict__ q_norm_w,          // [256]
    const float* __restrict__ k_norm_w,          // [256]
    const float* __restrict__ inv_freq,          // [32] (rotary_dim=64 -> 32 pairs)
    const int* __restrict__ pos_ptr,             // GPU scalar starting position
    __nv_bfloat16* __restrict__ q_out,           // [L, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [L, 16, 256]
    __nv_bfloat16* __restrict__ k_cache,         // [max_ctx, 4, 256]
    __nv_bfloat16* __restrict__ v_cache,         // [max_ctx, 4, 256]
    __nv_bfloat16* __restrict__ melt_k_out,      // [L, 4, 256] (used when write_kv==0)
    __nv_bfloat16* __restrict__ melt_v_out,      // [L, 4, 256]
    float melt_g,                                // sigmoid(shared_kv_gate)
    int L,
    int write_kv,
    float eps
) {
    // grid: (L, 20) -> 0..15 = Q heads, 16..19 = KV heads; block: 256 threads (head_dim=256)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;  // 0..255
    int pos = (*pos_ptr) + t;

    const __nv_bfloat16* row = qkv + (size_t)t * 10240;

    __shared__ float smem_x[256];
    __shared__ float smem_red[8];

    if (h < 16) {
        // Interleaved per head: q is [0..255], gate is [256..511]
        const __nv_bfloat16* qg_ptr = row + (size_t)h * 512;
        float qv = __bfloat162float(qg_ptr[d]);
        gate_out[((size_t)t * 16 + h) * 256 + d] = qg_ptr[256 + d];

        float sq = warp_reduce_sum(qv * qv);
        int lane = d & 31, wid = d >> 5;
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float qn = qv * smem_red[0] * (1.0f + q_norm_w[d]);
        // Truncate through bf16 to match HF Qwen3_5RMSNorm exact dtype before RoPE
        qn = __bfloat162float(__float2bfloat16(qn));
        smem_x[d] = qn;
        __syncthreads();

        float q_final = qn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang);
            float sn = sinf(ang);
            if (d < 32) {
                q_final = smem_x[d] * cs - smem_x[d + 32] * sn;
            } else {
                q_final = smem_x[d] * cs + smem_x[d - 32] * sn;
            }
        }
        q_out[((size_t)t * 16 + h) * 256 + d] = __float2bfloat16(q_final);
    } else {
        int kv_h = h - 16;  // 0..3
        const __nv_bfloat16* k_ptr = row + 8192 + kv_h * 256;
        const __nv_bfloat16* v_ptr = row + 9216 + kv_h * 256;

        float kv = __bfloat162float(k_ptr[d]);
        float sq = warp_reduce_sum(kv * kv);
        int lane = d & 31, wid = d >> 5;
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float kn = kv * smem_red[0] * (1.0f + k_norm_w[d]);
        kn = __bfloat162float(__float2bfloat16(kn));
        smem_x[d] = kn;
        __syncthreads();

        float k_final = kn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang);
            float sn = sinf(ang);
            if (d < 32) {
                k_final = smem_x[d] * cs - smem_x[d + 32] * sn;
            } else {
                k_final = smem_x[d] * cs + smem_x[d - 32] * sn;
            }
        }
        __nv_bfloat16 k_bf16 = __float2bfloat16(k_final);
        __nv_bfloat16 v_bf16 = v_ptr[d];

        size_t cache_idx = ((size_t)pos * 4 + kv_h) * 256 + d;
        if (write_kv) {
            k_cache[cache_idx] = k_bf16;
            v_cache[cache_idx] = v_bf16;
        } else {
            float k_sh = __bfloat162float(k_cache[cache_idx]);
            float v_sh = __bfloat162float(v_cache[cache_idx]);
            float k_m = (1.0f - melt_g) * k_sh + melt_g * __bfloat162float(k_bf16);
            float v_m = (1.0f - melt_g) * v_sh + melt_g * __bfloat162float(v_bf16);
            size_t tail_idx = ((size_t)t * 4 + kv_h) * 256 + d;
            melt_k_out[tail_idx] = __float2bfloat16(k_m);
            melt_v_out[tail_idx] = __float2bfloat16(v_m);
        }
    }
}

// Q8_0 per-head Shared-KV version (1 byte/elem + 1 fp16/fp32 scale per 256-dim head -> 4.55 GB @ 256K!)
__global__ void qkv_rope_kvwrite_q8_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [L, 10240]
    const float* __restrict__ q_norm_w,          // [256]
    const float* __restrict__ k_norm_w,          // [256]
    const float* __restrict__ inv_freq,          // [32]
    const int* __restrict__ pos_ptr,
    __nv_bfloat16* __restrict__ q_out,           // [L, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [L, 16, 256]
    int8_t* __restrict__ k_cache_q8,             // [max_ctx, 4, 256]
    float* __restrict__ k_scale,                 // [max_ctx, 4]
    int8_t* __restrict__ v_cache_q8,             // [max_ctx, 4, 256]
    float* __restrict__ v_scale,                 // [max_ctx, 4]
    __nv_bfloat16* __restrict__ melt_k_out,      // [L, 4, 256]
    __nv_bfloat16* __restrict__ melt_v_out,      // [L, 4, 256]
    float melt_g,
    int L,
    int write_kv,
    float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = (*pos_ptr) + t;
    const __nv_bfloat16* row = qkv + (size_t)t * 10240;

    __shared__ float smem_x[256];
    __shared__ float smem_red[8];

    if (h < 16) {
        const __nv_bfloat16* qg_ptr = row + (size_t)h * 512;
        float qv = __bfloat162float(qg_ptr[d]);
        gate_out[((size_t)t * 16 + h) * 256 + d] = qg_ptr[256 + d];

        float sq = warp_reduce_sum(qv * qv);
        int lane = d & 31, wid = d >> 5;
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float qn = __bfloat162float(__float2bfloat16(qv * smem_red[0] * (1.0f + q_norm_w[d])));
        smem_x[d] = qn;
        __syncthreads();

        float q_final = qn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang), sn = sinf(ang);
            q_final = (d < 32) ? (smem_x[d] * cs - smem_x[d + 32] * sn)
                               : (smem_x[d] * cs + smem_x[d - 32] * sn);
        }
        q_out[((size_t)t * 16 + h) * 256 + d] = __float2bfloat16(q_final);
    } else {
        int kv_h = h - 16;
        const __nv_bfloat16* k_ptr = row + 8192 + kv_h * 256;
        const __nv_bfloat16* v_ptr = row + 9216 + kv_h * 256;

        float kv = __bfloat162float(k_ptr[d]);
        float sq = warp_reduce_sum(kv * kv);
        int lane = d & 31, wid = d >> 5;
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float kn = __bfloat162float(__float2bfloat16(kv * smem_red[0] * (1.0f + k_norm_w[d])));
        smem_x[d] = kn;
        __syncthreads();

        float k_final = kn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang), sn = sinf(ang);
            k_final = (d < 32) ? (smem_x[d] * cs - smem_x[d + 32] * sn)
                               : (smem_x[d] * cs + smem_x[d - 32] * sn);
        }
        float v_final = __bfloat162float(v_ptr[d]);

        size_t sc_idx = (size_t)pos * 4 + kv_h;
        size_t cache_idx = sc_idx * 256 + d;
        if (write_kv) {
            // Compute per-head maxabs for K and V
            float mk = warp_reduce_max(fabsf(k_final));
            if (lane == 0) smem_red[wid] = mk;
            __syncthreads();
            if (wid == 0) {
                float m = (lane < 8) ? smem_red[lane] : 0.0f;
                m = warp_reduce_max(m);
                if (lane == 0) smem_red[0] = fmaxf(m / 127.0f, 1e-8f);
            }
            __syncthreads();
            float sk = smem_red[0];
            k_cache_q8[cache_idx] = (int8_t)llrintf(fminf(fmaxf(k_final / sk, -127.0f), 127.0f));
            if (d == 0) k_scale[sc_idx] = sk;

            float mv = warp_reduce_max(fabsf(v_final));
            if (lane == 0) smem_red[wid] = mv;
            __syncthreads();
            if (wid == 0) {
                float m = (lane < 8) ? smem_red[lane] : 0.0f;
                m = warp_reduce_max(m);
                if (lane == 0) smem_red[0] = fmaxf(m / 127.0f, 1e-8f);
            }
            __syncthreads();
            float sv = smem_red[0];
            v_cache_q8[cache_idx] = (int8_t)llrintf(fminf(fmaxf(v_final / sv, -127.0f), 127.0f));
            if (d == 0) v_scale[sc_idx] = sv;
        } else {
            float k_sh = (float)k_cache_q8[cache_idx] * k_scale[sc_idx];
            float v_sh = (float)v_cache_q8[cache_idx] * v_scale[sc_idx];
            size_t tail_idx = ((size_t)t * 4 + kv_h) * 256 + d;
            melt_k_out[tail_idx] = __float2bfloat16((1.0f - melt_g) * k_sh + melt_g * k_final);
            melt_v_out[tail_idx] = __float2bfloat16((1.0f - melt_g) * v_sh + melt_g * v_final);
        }
    }
}

// ============================================================================
// 6b. 4-Bit TurboQuant-KVarN KV-Cache (Hadamard Rotation + RMS Variance Norm + Lloyd-Max)
// ============================================================================
__device__ __constant__ float c_lm_cent[16] = {
    -2.732589f, -2.069016f, -1.618048f, -1.256157f,
    -0.942343f, -0.656761f, -0.388048f, -0.128397f,
     0.128397f,  0.388048f,  0.656761f,  0.942343f,
     1.256157f,  1.618048f,  2.069016f,  2.732589f
};

__device__ __constant__ float c_lm_thresh[15] = {
    -2.4008025f, -1.8435320f, -1.4371025f, -1.0992500f,
    -0.7995520f, -0.5224045f, -0.2582225f,  0.0000000f,
     0.2582225f,  0.5224045f,  0.7995520f,  1.0992500f,
     1.4371025f,  1.8435320f,  2.4008025f
};

__device__ __forceinline__ int quant_lloyd_max_4bit(float x) {
    int lo = 0, hi = 15;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int mid = (lo + hi) >> 1;
        if (x >= c_lm_thresh[mid]) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ float fwht_256_smem(float* smem, int d) {
    // 8-stage normalized Fast Walsh-Hadamard Transform across 256 threads in shared memory
    #pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        float a = smem[d];
        float b = smem[d ^ stride];
        __syncthreads();
        smem[d] = (d & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    return smem[d] * 0.0625f;  // 1 / sqrt(256)
}

__global__ void qkv_rope_kvwrite_q4_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [L, 10240]
    const float* __restrict__ q_norm_w,          // [256]
    const float* __restrict__ k_norm_w,          // [256]
    const float* __restrict__ inv_freq,          // [32]
    const float* __restrict__ signs,             // [256] +/-1 Rademacher signs
    const int* __restrict__ pos_ptr,
    __nv_bfloat16* __restrict__ q_out,           // [L, 16, 256] (rotated basis R(q)!)
    __nv_bfloat16* __restrict__ gate_out,        // [L, 16, 256]
    uint8_t* __restrict__ k_cache_q4,            // [max_ctx, 4, 128] packed 4-bit
    float* __restrict__ k_scale,                 // [max_ctx, 4]
    uint8_t* __restrict__ v_cache_q4,            // [max_ctx, 4, 128] packed 4-bit
    float* __restrict__ v_scale,                 // [max_ctx, 4]
    __nv_bfloat16* __restrict__ melt_k_out,      // [L, 4, 256] (rotated basis R(k)!)
    __nv_bfloat16* __restrict__ melt_v_out,      // [L, 4, 256] (rotated basis R(v)!)
    float melt_g,
    int L,
    int write_kv,
    float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31, wid = d >> 5;
    int pos = (*pos_ptr) + t;
    const __nv_bfloat16* row = qkv + (size_t)t * 10240;
    float sgn = signs[d];

    __shared__ float smem_x[256];
    __shared__ float smem_red[8];

    if (h < 16) {
        const __nv_bfloat16* qg_ptr = row + (size_t)h * 512;
        float qv = __bfloat162float(qg_ptr[d]);
        gate_out[((size_t)t * 16 + h) * 256 + d] = qg_ptr[256 + d];

        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float qn = __bfloat162float(__float2bfloat16(qv * smem_red[0] * (1.0f + q_norm_w[d])));
        smem_x[d] = qn;
        __syncthreads();

        float q_final = qn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang), sn = sinf(ang);
            q_final = (d < 32) ? (smem_x[d] * cs - smem_x[d + 32] * sn)
                               : (smem_x[d] * cs + smem_x[d - 32] * sn);
        }
        __syncthreads();
        smem_x[d] = q_final * sgn;
        __syncthreads();
        float q_rot = fwht_256_smem(smem_x, d);
        q_out[((size_t)t * 16 + h) * 256 + d] = __float2bfloat16(q_rot);
    } else {
        int kv_h = h - 16;
        const __nv_bfloat16* k_ptr = row + 8192 + kv_h * 256;
        const __nv_bfloat16* v_ptr = row + 9216 + kv_h * 256;

        float kv = __bfloat162float(k_ptr[d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float kn = __bfloat162float(__float2bfloat16(kv * smem_red[0] * (1.0f + k_norm_w[d])));
        smem_x[d] = kn;
        __syncthreads();

        float k_final = kn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang), sn = sinf(ang);
            k_final = (d < 32) ? (smem_x[d] * cs - smem_x[d + 32] * sn)
                               : (smem_x[d] * cs + smem_x[d - 32] * sn);
        }
        __syncthreads();
        smem_x[d] = k_final * sgn;
        __syncthreads();
        float k_rot = fwht_256_smem(smem_x, d);

        float v_final = __bfloat162float(v_ptr[d]);
        smem_x[d] = v_final * sgn;
        __syncthreads();
        float v_rot = fwht_256_smem(smem_x, d);

        size_t sc_idx = (size_t)pos * 4 + kv_h;
        size_t pack_idx = sc_idx * 128 + (d >> 1);
        if (write_kv) {
            // Exact KVarN RMS variance scale + 16-level Lloyd-Max TurboQuant for K
            float ks2 = warp_reduce_sum(k_rot * k_rot);
            if (lane == 0) smem_red[wid] = ks2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            float sig_k = smem_red[0];
            int qk_i = quant_lloyd_max_4bit(k_rot / sig_k);
            float c_k = c_lm_cent[qk_i];
            float ck2 = warp_reduce_sum(c_k * c_k);
            if (lane == 0) smem_red[wid] = ck2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sig_k / sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            int qk_peer = __shfl_xor_sync(0xffffffff, qk_i, 1);
            if ((d & 1) == 0) k_cache_q4[pack_idx] = (uint8_t)((qk_i & 0xF) | ((qk_peer & 0xF) << 4));
            if (d == 0) k_scale[sc_idx] = smem_red[0];

            // Exact KVarN RMS variance scale + 16-level Lloyd-Max TurboQuant for V
            float vs2 = warp_reduce_sum(v_rot * v_rot);
            if (lane == 0) smem_red[wid] = vs2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            float sig_v = smem_red[0];
            int qv_i = quant_lloyd_max_4bit(v_rot / sig_v);
            float c_v = c_lm_cent[qv_i];
            float cv2 = warp_reduce_sum(c_v * c_v);
            if (lane == 0) smem_red[wid] = cv2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sig_v / sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            int qv_peer = __shfl_xor_sync(0xffffffff, qv_i, 1);
            if ((d & 1) == 0) v_cache_q4[pack_idx] = (uint8_t)((qv_i & 0xF) | ((qv_peer & 0xF) << 4));
            if (d == 0) v_scale[sc_idx] = smem_red[0];
        } else {
            uint8_t kb = k_cache_q4[pack_idx];
            uint8_t vb = v_cache_q4[pack_idx];
            int ki = (d & 1) ? ((kb >> 4) & 0xF) : (kb & 0xF);
            int vi = (d & 1) ? ((vb >> 4) & 0xF) : (vb & 0xF);
            float k_sh = c_lm_cent[ki] * k_scale[sc_idx];
            float v_sh = c_lm_cent[vi] * v_scale[sc_idx];
            size_t tail_idx = ((size_t)t * 4 + kv_h) * 256 + d;
            melt_k_out[tail_idx] = __float2bfloat16((1.0f - melt_g) * k_sh + melt_g * k_rot);
            melt_v_out[tail_idx] = __float2bfloat16((1.0f - melt_g) * v_sh + melt_g * v_rot);
        }
    }
}

// ============================================================================
// 7. Zero-Barrier 1-Warp Vectorized Split-KV FlashDecoding (BF16, Q8_0, or Q4 TurboQuant-KVarN) + Gate
// ============================================================================
// ============================================================================
// 7. GQA-Packed 4-Head-Sharing Split-KV FlashDecode (M=1) & Multi-Token FlashVerify (M=2..16)
// ============================================================================
// Qwen3.5 has 16 Q heads sharing 4 KV heads (4:1 GQA) with head_dim = 256.
// Sharing ONE coalesced int8/BF16 KV load across all 4 GQA heads cuts long-context HBM KV traffic 4x (M=1)
// and 16x-64x (M=4..16 MMFlash verify via cooperative 16-token shared-memory KV tiling)!

template <bool IS_Q8>
__global__ void flash_decode_gqa_m1_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,          // [1, 16, 256]
    const void* __restrict__ k_cache_v,           // BF16 or int8 [max_ctx, 4, 256]
    const float* __restrict__ k_scale,            // [max_ctx, 4] (Q8 only)
    const void* __restrict__ v_cache_v,           // BF16 or int8 [max_ctx, 4, 256]
    const float* __restrict__ v_scale,            // [max_ctx, 4] (Q8 only)
    const __nv_bfloat16* __restrict__ melt_k,     // [1, 4, 256]
    const __nv_bfloat16* __restrict__ melt_v,     // [1, 4, 256]
    const int* __restrict__ pos_ptr,
    float* __restrict__ partial_o,                // [1, 16, num_splits, 256]
    float* __restrict__ partial_m,                // [1, 16, num_splits]
    float* __restrict__ partial_l,                // [1, 16, num_splits]
    int num_splits,
    int use_melt
) {
    // Grid: (4 KV heads, num_splits), Block: 128 threads (4 warps striding j += 4, ZERO barriers in KV loop!)
    int kvh = blockIdx.x;        // 0..3
    int sp = blockIdx.y;         // 0..num_splits-1
    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31; // 0..31
    int d_base = lane * 8;

    int base_pos = *pos_ptr;
    int kv_total = base_pos + 1;
    int chunk = (kv_total + num_splits - 1) / num_splits;
    int start = sp * chunk;
    int end = min(start + chunk, kv_total);

    if (start >= end) {
        if (wid == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int qh = kvh * 4 + g;
                size_t meta_idx = (size_t)qh * num_splits + sp;
                size_t out_base = meta_idx * 256 + d_base;
                if (lane == 0) {
                    partial_m[meta_idx] = -1e30f;
                    partial_l[meta_idx] = 0.0f;
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial_o[out_base + i] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = 0.0625f * 1.4426950408889634f;
    float q_reg[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int qh = kvh * 4 + g;
        uint4 q_raw = *reinterpret_cast<const uint4*>(q + (size_t)qh * 256 + d_base);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q_reg[g][i * 2 + 0] = f.x * scale_log2;
            q_reg[g][i * 2 + 1] = f.y * scale_log2;
        }
    }

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    // Main loop: each warp streams every 4th token, loading K & V ONCE for all 4 GQA Q-heads!
    for (int j = start + wid; j < end; j += 4) {
        float kv[8], vv[8];
        float sk = 1.0f, sv = 1.0f;
        if (use_melt && j >= base_pos) {
            size_t ti = (size_t)kvh * 256 + d_base;
            uint4 kr = *reinterpret_cast<const uint4*>(melt_k + ti);
            uint4 vr = *reinterpret_cast<const uint4*>(melt_v + ti);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fk = __bfloat1622float2(k2[i]);
                float2 fv = __bfloat1622float2(v2[i]);
                kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
            }
        } else if constexpr (IS_Q8) {
            size_t si = (size_t)j * 4 + kvh;
            size_t ci = si * 256 + d_base;
            sk = __ldg(k_scale + si);
            sv = __ldg(v_scale + si);
            int2 kr = __ldg(reinterpret_cast<const int2*>(((const int8_t*)k_cache_v) + ci));
            int2 vr = __ldg(reinterpret_cast<const int2*>(((const int8_t*)v_cache_v) + ci));
            const int8_t* kp = reinterpret_cast<const int8_t*>(&kr);
            const int8_t* vp = reinterpret_cast<const int8_t*>(&vr);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = (float)kp[i];
                vv[i] = (float)vp[i];
            }
        } else {
            size_t ci = ((size_t)j * 4 + kvh) * 256 + d_base;
            uint4 kr = __ldg(reinterpret_cast<const uint4*>(((const __nv_bfloat16*)k_cache_v) + ci));
            uint4 vr = __ldg(reinterpret_cast<const uint4*>(((const __nv_bfloat16*)v_cache_v) + ci));
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fk = __bfloat1622float2(k2[i]);
                float2 fv = __bfloat1622float2(v2[i]);
                kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
            }
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
            float score = warp_reduce_sum(dot) * sk;
            if (score > m_max[g]) {
                float alpha = fast_exp2_neg_fma(m_max[g] - score);
                l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                m_max[g] = score;
            } else {
                float p = fast_exp2_neg_fma(score - m_max[g]);
                l_sum[g] += p;
                float p_sv = p * sv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
            }
        }
    }

    // Merge the 4 striding warps inside this CTA once at the end (only 4.1 KB shared mem!)
    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][256];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            sm_m[wid][g] = m_max[g];
            sm_l[wid][g] = l_sum[g];
        }
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) sm_o[wid][d_base + i] = acc[g][i];
        __syncthreads();
        if (wid == 0) {
            float mb = fmaxf(fmaxf(sm_m[0][g], sm_m[1][g]), fmaxf(sm_m[2][g], sm_m[3][g]));
            float lb = 0.0f;
            float ob[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float lw = sm_l[w][g];
                if (lw > 0.0f) {
                    float wt = fast_exp2_neg_fma(sm_m[w][g] - mb);
                    lb += lw * wt;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ob[i] = fmaf(sm_o[w][d_base + i], wt, ob[i]);
                }
            }
            int qh = kvh * 4 + g;
            size_t meta_idx = (size_t)qh * num_splits + sp;
            size_t out_base = meta_idx * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) partial_o[out_base + i] = ob[i];
            if (lane == 0) {
                partial_m[meta_idx] = mb;
                partial_l[meta_idx] = lb;
            }
        }
    }
}

// Multi-token (2 <= L <= 16) GQA-Packed + 4-Token Cooperative Shared-Memory KV Verify Kernel!
// 1 CTA (4 warps = 4 query tokens x 4 GQA heads = 16 Q vectors!) shares ONE 16-token KV tile from HBM -> 16x less KV traffic!
template <bool IS_Q8>
__global__ void flash_verify_gqa_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,          // [L, 16, 256]
    const void* __restrict__ k_cache_v,           // BF16 or int8 [max_ctx, 4, 256]
    const float* __restrict__ k_scale,            // [max_ctx, 4] (Q8 only)
    const void* __restrict__ v_cache_v,           // BF16 or int8 [max_ctx, 4, 256]
    const float* __restrict__ v_scale,            // [max_ctx, 4] (Q8 only)
    const __nv_bfloat16* __restrict__ melt_k,     // [L, 4, 256]
    const __nv_bfloat16* __restrict__ melt_v,     // [L, 4, 256]
    const int* __restrict__ pos_ptr,
    float* __restrict__ partial_o,                // [L, 16, num_splits, 256]
    float* __restrict__ partial_m,                // [L, 16, num_splits]
    float* __restrict__ partial_l,                // [L, 16, num_splits]
    int L,
    int num_splits,
    int use_melt
) {
    int q_grp = blockIdx.x;      // 0 .. (L+3)/4 - 1
    int kvh = blockIdx.y;        // 0..3
    int sp = blockIdx.z;         // 0..num_splits-1
    int wid = threadIdx.x >> 5;  // 0..3 (query token offset within group)
    int lane = threadIdx.x & 31; // 0..31
    int d_base = lane * 8;
    int qi = q_grp * 4 + wid;

    int base_pos = *pos_ptr;
    int kv_max = base_pos + min(q_grp * 4 + 4, L);
    int chunk = (kv_max + num_splits - 1) / num_splits;
    int start = sp * chunk;
    int end = min(start + chunk, kv_max);

    if (start >= end) {
        if (qi < L) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int qh = kvh * 4 + g;
                size_t meta_idx = ((size_t)qi * 16 + qh) * num_splits + sp;
                size_t out_base = meta_idx * 256 + d_base;
                if (lane == 0) {
                    partial_m[meta_idx] = -1e30f;
                    partial_l[meta_idx] = 0.0f;
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial_o[out_base + i] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = 0.0625f * 1.4426950408889634f;
    float q_reg[4][8];
    if (qi < L) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int qh = kvh * 4 + g;
            uint4 q_raw = *reinterpret_cast<const uint4*>(q + ((size_t)qi * 16 + qh) * 256 + d_base);
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(q2[i]);
                q_reg[g][i * 2 + 0] = f.x * scale_log2;
                q_reg[g][i * 2 + 1] = f.y * scale_log2;
            }
        }
    }

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    // 1. Cooperative 16-token tiled scan over pure cached prefix [start .. min(end, base_pos)) (ZERO causal mask!)
    int pre_end = min(end, base_pos);
    if constexpr (IS_Q8) {
        __shared__ int8_t sm_k[16][256];
        __shared__ int8_t sm_v[16][256];
        __shared__ float sm_ks[16];
        __shared__ float sm_vs[16];
        for (int t0 = start; t0 < pre_end; t0 += 16) {
            int tile_n = min(16, pre_end - t0);
            for (int dt = wid; dt < tile_n; dt += 4) {
                size_t si = (size_t)(t0 + dt) * 4 + kvh;
                size_t ci = si * 256 + d_base;
                *reinterpret_cast<int2*>(&sm_k[dt][d_base]) = *reinterpret_cast<const int2*>(((const int8_t*)k_cache_v) + ci);
                *reinterpret_cast<int2*>(&sm_v[dt][d_base]) = *reinterpret_cast<const int2*>(((const int8_t*)v_cache_v) + ci);
                if (lane == 0) {
                    sm_ks[dt] = __ldg(k_scale + si);
                    sm_vs[dt] = __ldg(v_scale + si);
                }
            }
            __syncthreads();
            if (qi < L) {
                for (int dt = 0; dt < tile_n; ++dt) {
                    int2 kr = *reinterpret_cast<const int2*>(&sm_k[dt][d_base]);
                    int2 vr = *reinterpret_cast<const int2*>(&sm_v[dt][d_base]);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&kr);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vr);
                    float kv[8], vv[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kv[i] = (float)kp[i];
                        vv[i] = (float)vp[i];
                    }
                    float sk = sm_ks[dt];
                    float sv = sm_vs[dt];
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
                        float score = warp_reduce_sum(dot) * sk;
                        if (score > m_max[g]) {
                            float alpha = fast_exp2_neg_fma(m_max[g] - score);
                            l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                            m_max[g] = score;
                        } else {
                            float p = fast_exp2_neg_fma(score - m_max[g]);
                            l_sum[g] += p;
                            float p_sv = p * sv;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        __shared__ __nv_bfloat16 sm_k[16][256];
        __shared__ __nv_bfloat16 sm_v[16][256];
        for (int t0 = start; t0 < pre_end; t0 += 16) {
            int tile_n = min(16, pre_end - t0);
            for (int dt = wid; dt < tile_n; dt += 4) {
                size_t ci = ((size_t)(t0 + dt) * 4 + kvh) * 256 + d_base;
                *reinterpret_cast<uint4*>(&sm_k[dt][d_base]) = *reinterpret_cast<const uint4*>(((const __nv_bfloat16*)k_cache_v) + ci);
                *reinterpret_cast<uint4*>(&sm_v[dt][d_base]) = *reinterpret_cast<const uint4*>(((const __nv_bfloat16*)v_cache_v) + ci);
            }
            __syncthreads();
            if (qi < L) {
                for (int dt = 0; dt < tile_n; ++dt) {
                    uint4 kr = *reinterpret_cast<const uint4*>(&sm_k[dt][d_base]);
                    uint4 vr = *reinterpret_cast<const uint4*>(&sm_v[dt][d_base]);
                    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
                    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
                    float kv[8], vv[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 fk = __bfloat1622float2(k2[i]);
                        float2 fv = __bfloat1622float2(v2[i]);
                        kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                        vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
                    }
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
                        float score = warp_reduce_sum(dot);
                        if (score > m_max[g]) {
                            float alpha = fast_exp2_neg_fma(m_max[g] - score);
                            l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, vv[i]);
                            m_max[g] = score;
                        } else {
                            float p = fast_exp2_neg_fma(score - m_max[g]);
                            l_sum[g] += p;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p, vv[i], acc[g][i]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // 2. Causal local tail [max(start, base_pos) .. min(end, base_pos + qi + 1)) (at most 16 tokens!)
    if (qi < L) {
        int tail_start = max(start, base_pos);
        int tail_end = min(end, base_pos + qi + 1);
        for (int j = tail_start; j < tail_end; ++j) {
            float kv[8], vv[8];
            float sk = 1.0f, sv = 1.0f;
            if (use_melt) {
                size_t ti = ((size_t)(j - base_pos) * 4 + kvh) * 256 + d_base;
                uint4 kr = *reinterpret_cast<const uint4*>(melt_k + ti);
                uint4 vr = *reinterpret_cast<const uint4*>(melt_v + ti);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fk = __bfloat1622float2(k2[i]);
                    float2 fv = __bfloat1622float2(v2[i]);
                    kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                    vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
                }
            } else if constexpr (IS_Q8) {
                size_t si = (size_t)j * 4 + kvh;
                size_t ci = si * 256 + d_base;
                sk = __ldg(k_scale + si);
                sv = __ldg(v_scale + si);
                int2 kr = *reinterpret_cast<const int2*>(((const int8_t*)k_cache_v) + ci);
                int2 vr = *reinterpret_cast<const int2*>(((const int8_t*)v_cache_v) + ci);
                const int8_t* kp = reinterpret_cast<const int8_t*>(&kr);
                const int8_t* vp = reinterpret_cast<const int8_t*>(&vr);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kv[i] = (float)kp[i];
                    vv[i] = (float)vp[i];
                }
            } else {
                size_t ci = ((size_t)j * 4 + kvh) * 256 + d_base;
                uint4 kr = *reinterpret_cast<const uint4*>(((const __nv_bfloat16*)k_cache_v) + ci);
                uint4 vr = *reinterpret_cast<const uint4*>(((const __nv_bfloat16*)v_cache_v) + ci);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fk = __bfloat1622float2(k2[i]);
                    float2 fv = __bfloat1622float2(v2[i]);
                    kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                    vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
                }
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
                float score = warp_reduce_sum(dot) * sk;
                if (score > m_max[g]) {
                    float alpha = fast_exp2_neg_fma(m_max[g] - score);
                    l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                    m_max[g] = score;
                } else {
                    float p = fast_exp2_neg_fma(score - m_max[g]);
                    l_sum[g] += p;
                    float p_sv = p * sv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
                }
            }
        }

        // Write partial outputs for all 4 GQA heads of token qi
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int qh = kvh * 4 + g;
            size_t meta_idx = ((size_t)qi * 16 + qh) * num_splits + sp;
            size_t out_base = meta_idx * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) partial_o[out_base + i] = acc[g][i];
            if (lane == 0) {
                partial_m[meta_idx] = m_max[g];
                partial_l[meta_idx] = l_sum[g];
            }
        }
    }
}

__global__ void flash_decode_split_stage2_kernel(
    const float* __restrict__ partial_o,          // [L, 16, num_splits, 256]
    const float* __restrict__ partial_m,          // [L, 16, num_splits]
    const float* __restrict__ partial_l,          // [L, 16, num_splits]
    const __nv_bfloat16* __restrict__ gate,       // [L, 16, 256]
    __nv_bfloat16* __restrict__ out,              // [L, 16, 256]
    int num_splits
) {
    int qi = blockIdx.x;
    int qh = blockIdx.y;
    int lane = threadIdx.x;
    int d_base = lane * 8;

    size_t head_meta = ((size_t)qi * 16 + qh) * num_splits;
    float m_global = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_global = fmaxf(m_global, partial_m[head_meta + sp]);
    }
    float l_global = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < num_splits; ++sp) {
        float ls = partial_l[head_meta + sp];
        if (ls > 0.0f) {
            float w = fast_exp2_neg_fma(partial_m[head_meta + sp] - m_global);
            l_global += ls * w;
            const float* po = partial_o + (head_meta + sp) * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(po[i], w, acc[i]);
        }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    size_t o_idx = ((size_t)qi * 16 + qh) * 256 + d_base;
    uint4 g_raw = *reinterpret_cast<const uint4*>(gate + o_idx);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(g2[i]);
        o2[i] = __floats2bfloat162_rn(
            acc[i * 2 + 0] * inv_l * sigmoid_f(fg.x),
            acc[i * 2 + 1] * inv_l * sigmoid_f(fg.y));
    }
    *reinterpret_cast<uint4*>(out + o_idx) = *reinterpret_cast<const uint4*>(o2);
}

// 4-Bit TurboQuant-KVarN GQA-Packed Split-KV Decode (M=1): 2.0x fewer KV bytes/token from HBM!
__global__ void flash_decode_gqa_m1_stage1_q4_kernel(
    const __nv_bfloat16* __restrict__ q,          // [1, 16, 256] (rotated R(q))
    const uint8_t* __restrict__ k_cache_q4,       // [max_ctx, 4, 128] packed 4-bit
    const float* __restrict__ k_scale,            // [max_ctx, 4]
    const uint8_t* __restrict__ v_cache_q4,       // [max_ctx, 4, 128] packed 4-bit
    const float* __restrict__ v_scale,            // [max_ctx, 4]
    const __nv_bfloat16* __restrict__ melt_k,     // [1, 4, 256] (rotated R(k))
    const __nv_bfloat16* __restrict__ melt_v,     // [1, 4, 256] (rotated R(v))
    const int* __restrict__ pos_ptr,
    float* __restrict__ partial_o,                // [1, 16, num_splits, 256]
    float* __restrict__ partial_m,                // [1, 16, num_splits]
    float* __restrict__ partial_l,                // [1, 16, num_splits]
    int num_splits,
    int use_melt
) {
    int kvh = blockIdx.x;
    int sp = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d_base = lane * 8;

    int base_pos = *pos_ptr;
    int kv_total = base_pos + 1;
    int chunk = (kv_total + num_splits - 1) / num_splits;
    int start = sp * chunk;
    int end = min(start + chunk, kv_total);

    if (start >= end) {
        if (wid == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int qh = kvh * 4 + g;
                size_t meta_idx = (size_t)qh * num_splits + sp;
                size_t out_base = meta_idx * 256 + d_base;
                if (lane == 0) { partial_m[meta_idx] = -1e30f; partial_l[meta_idx] = 0.0f; }
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial_o[out_base + i] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = 0.0625f * 1.4426950408889634f;
    float q_reg[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int qh = kvh * 4 + g;
        uint4 q_raw = *reinterpret_cast<const uint4*>(q + (size_t)qh * 256 + d_base);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q_reg[g][i * 2 + 0] = f.x * scale_log2;
            q_reg[g][i * 2 + 1] = f.y * scale_log2;
        }
    }

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    const float my_cent = c_lm_cent[lane & 15];  // 1-cycle zero-serialization warp-register 4-bit codebook LUT!

    for (int j = start + wid; j < end; j += 4) {
        float kv[8], vv[8];
        float sk = 1.0f, sv = 1.0f;
        if (use_melt && j >= base_pos) {
            size_t ti = (size_t)kvh * 256 + d_base;
            uint4 kr = *reinterpret_cast<const uint4*>(melt_k + ti);
            uint4 vr = *reinterpret_cast<const uint4*>(melt_v + ti);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fk = __bfloat1622float2(k2[i]);
                float2 fv = __bfloat1622float2(v2[i]);
                kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
            }
        } else {
            size_t si = (size_t)j * 4 + kvh;
            size_t pi = si * 128 + (lane << 2);
            sk = __ldg(k_scale + si);
            sv = __ldg(v_scale + si);
            uint32_t kr = __ldg(reinterpret_cast<const uint32_t*>(k_cache_q4 + pi));
            uint32_t vr = __ldg(reinterpret_cast<const uint32_t*>(v_cache_q4 + pi));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = __shfl_sync(0xffffffff, my_cent, (kr >> (i * 4)) & 0xF);
                vv[i] = __shfl_sync(0xffffffff, my_cent, (vr >> (i * 4)) & 0xF);
            }
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
            float score = warp_reduce_sum(dot) * sk;
            if (score > m_max[g]) {
                float alpha = fast_exp2_neg_fma(m_max[g] - score);
                l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                m_max[g] = score;
            } else {
                float p = fast_exp2_neg_fma(score - m_max[g]);
                l_sum[g] += p;
                float p_sv = p * sv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
            }
        }
    }

    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][256];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) { sm_m[wid][g] = m_max[g]; sm_l[wid][g] = l_sum[g]; }
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) sm_o[wid][d_base + i] = acc[g][i];
        __syncthreads();
        if (wid == 0) {
            float mb = fmaxf(fmaxf(sm_m[0][g], sm_m[1][g]), fmaxf(sm_m[2][g], sm_m[3][g]));
            float lb = 0.0f;
            float ob[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float lw = sm_l[w][g];
                if (lw > 0.0f) {
                    float wt = fast_exp2_neg_fma(sm_m[w][g] - mb);
                    lb += lw * wt;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ob[i] = fmaf(sm_o[w][d_base + i], wt, ob[i]);
                }
            }
            int qh = kvh * 4 + g;
            size_t meta_idx = (size_t)qh * num_splits + sp;
            size_t out_base = meta_idx * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) partial_o[out_base + i] = ob[i];
            if (lane == 0) { partial_m[meta_idx] = mb; partial_l[meta_idx] = lb; }
        }
    }
}

// 4-Bit TurboQuant-KVarN Cooperative-Tiled Speculative Verify (L > 1, 100% lossless vs M=1!)
__global__ void flash_verify_gqa_stage1_q4_kernel(
    const __nv_bfloat16* __restrict__ q,          // [L, 16, 256] (rotated R(q))
    const uint8_t* __restrict__ k_cache_q4,       // [max_ctx, 4, 128]
    const float* __restrict__ k_scale,            // [max_ctx, 4]
    const uint8_t* __restrict__ v_cache_q4,       // [max_ctx, 4, 128]
    const float* __restrict__ v_scale,            // [max_ctx, 4]
    const __nv_bfloat16* __restrict__ melt_k,     // [L, 4, 256]
    const __nv_bfloat16* __restrict__ melt_v,     // [L, 4, 256]
    const int* __restrict__ pos_ptr,
    float* __restrict__ partial_o,                // [L, 16, num_splits, 256]
    float* __restrict__ partial_m,                // [L, 16, num_splits]
    float* __restrict__ partial_l,                // [L, 16, num_splits]
    int L,
    int num_splits,
    int use_melt
) {
    int q_group = blockIdx.x;
    int kvh = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d_base = lane << 3;
    int qi = q_group * 4 + wid;

    int base_pos = *pos_ptr;
    int kv_max = base_pos + min(q_group * 4 + 4, L);
    int chunk = (kv_max + num_splits - 1) / num_splits;
    int start = sp * chunk;
    int end = min(start + chunk, kv_max);

    if (start >= end) {
        if (qi < L) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int qh = kvh * 4 + g;
                size_t meta_idx = ((size_t)qi * 16 + qh) * num_splits + sp;
                size_t out_base = meta_idx * 256 + d_base;
                if (lane == 0) { partial_m[meta_idx] = -1e30f; partial_l[meta_idx] = 0.0f; }
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial_o[out_base + i] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = 0.0625f * 1.4426950408889634f;
    float q_reg[4][8];
    if (qi < L) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int qh = kvh * 4 + g;
            uint4 q_raw = *reinterpret_cast<const uint4*>(q + ((size_t)qi * 16 + qh) * 256 + d_base);
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(q2[i]);
                q_reg[g][i * 2 + 0] = f.x * scale_log2;
                q_reg[g][i * 2 + 1] = f.y * scale_log2;
            }
        }
    }

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    const float my_cent = c_lm_cent[lane & 15];

    // 1. Cooperative 16-token tiled scan over cached Q4 prefix [start .. min(end, base_pos))
    int pre_end = min(end, base_pos);
    __shared__ uint32_t sm_k4[16][32];
    __shared__ uint32_t sm_v4[16][32];
    __shared__ float sm_ks[16];
    __shared__ float sm_vs[16];
    for (int t0 = start; t0 < pre_end; t0 += 16) {
        int tile_n = min(16, pre_end - t0);
        for (int dt = wid; dt < tile_n; dt += 4) {
            size_t si = (size_t)(t0 + dt) * 4 + kvh;
            size_t pi = si * 128 + (lane << 2);
            sm_k4[dt][lane] = __ldg(reinterpret_cast<const uint32_t*>(k_cache_q4 + pi));
            sm_v4[dt][lane] = __ldg(reinterpret_cast<const uint32_t*>(v_cache_q4 + pi));
            if (lane == 0) {
                sm_ks[dt] = __ldg(k_scale + si);
                sm_vs[dt] = __ldg(v_scale + si);
            }
        }
        __syncthreads();
        if (qi < L) {
            for (int dt = 0; dt < tile_n; ++dt) {
                uint32_t kr = sm_k4[dt][lane];
                uint32_t vr = sm_v4[dt][lane];
                float kv[8], vv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kv[i] = __shfl_sync(0xffffffff, my_cent, (kr >> (i * 4)) & 0xF);
                    vv[i] = __shfl_sync(0xffffffff, my_cent, (vr >> (i * 4)) & 0xF);
                }
                float sk = sm_ks[dt];
                float sv = sm_vs[dt];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
                    float score = warp_reduce_sum(dot) * sk;
                    if (score > m_max[g]) {
                        float alpha = fast_exp2_neg_fma(m_max[g] - score);
                        l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                        m_max[g] = score;
                    } else {
                        float p = fast_exp2_neg_fma(score - m_max[g]);
                        l_sum[g] += p;
                        float p_sv = p * sv;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 2. Causal local tail [max(start, base_pos) .. min(end, base_pos + qi + 1))
    if (qi < L) {
        int tail_start = max(start, base_pos);
        int tail_end = min(end, base_pos + qi + 1);
        for (int j = tail_start; j < tail_end; ++j) {
            float kv[8], vv[8];
            float sk = 1.0f, sv = 1.0f;
            if (use_melt) {
                size_t ti = ((size_t)(j - base_pos) * 4 + kvh) * 256 + d_base;
                uint4 kr = *reinterpret_cast<const uint4*>(melt_k + ti);
                uint4 vr = *reinterpret_cast<const uint4*>(melt_v + ti);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fk = __bfloat1622float2(k2[i]);
                    float2 fv = __bfloat1622float2(v2[i]);
                    kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                    vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
                }
            } else {
                size_t si = (size_t)j * 4 + kvh;
                size_t pi = si * 128 + (lane << 2);
                sk = __ldg(k_scale + si);
                sv = __ldg(v_scale + si);
                uint32_t kr = __ldg(reinterpret_cast<const uint32_t*>(k_cache_q4 + pi));
                uint32_t vr = __ldg(reinterpret_cast<const uint32_t*>(v_cache_q4 + pi));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kv[i] = __shfl_sync(0xffffffff, my_cent, (kr >> (i * 4)) & 0xF);
                    vv[i] = __shfl_sync(0xffffffff, my_cent, (vr >> (i * 4)) & 0xF);
                }
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
                float score = warp_reduce_sum(dot) * sk;
                if (score > m_max[g]) {
                    float alpha = fast_exp2_neg_fma(m_max[g] - score);
                    l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                    m_max[g] = score;
                } else {
                    float p = fast_exp2_neg_fma(score - m_max[g]);
                    l_sum[g] += p;
                    float p_sv = p * sv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int qh = kvh * 4 + g;
            size_t meta_idx = ((size_t)qi * 16 + qh) * num_splits + sp;
            size_t out_base = meta_idx * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) partial_o[out_base + i] = acc[g][i];
            if (lane == 0) { partial_m[meta_idx] = m_max[g]; partial_l[meta_idx] = l_sum[g]; }
        }
    }
}

// Stage 2 for Q4 TurboQuant-KVarN: exact Split-KV reduction + ONE inverse FWHT-256 + Rademacher sign + sigmoid gate!
__global__ void flash_decode_split_stage2_q4_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ gate,
    const float* __restrict__ signs,
    __nv_bfloat16* __restrict__ out,
    int num_splits
) {
    int qi = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;  // 0..255
    size_t head_meta = ((size_t)qi * 16 + qh) * num_splits;

    float m_global = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) m_global = fmaxf(m_global, partial_m[head_meta + sp]);
    float l_global = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ls = partial_l[head_meta + sp];
        if (ls > 0.0f) {
            float w = fast_exp2_neg_fma(partial_m[head_meta + sp] - m_global);
            l_global += ls * w;
            acc = fmaf(partial_o[(head_meta + sp) * 256 + d], w, acc);
        }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    __shared__ float smem_o[256];
    smem_o[d] = acc * inv_l;
    __syncthreads();
    float o_unrot = fwht_256_smem(smem_o, d) * signs[d];
    size_t o_idx = ((size_t)qi * 16 + qh) * 256 + d;
    float fg = __bfloat162float(gate[o_idx]);
    out[o_idx] = __float2bfloat16(o_unrot * sigmoid_f(fg));
}

// ============================================================================
// 8. Zero-Barrier Dual-Row FP8 W8A16 GEMV (M=1) + WMMA 16x16x16 Tensor Core (M=2..16)
// ============================================================================

__global__ void fp8_w8a16_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    // 4 warps/block, 2 output rows per warp = 8 rows/block. ZERO smem, ZERO __syncthreads()!
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * WARPS + wid) * 2;
    int n1 = n0 + 1;
    if (n0 >= N) return;

    const uint8_t* w0_base = w_fp8 + (size_t)n0 * K;
    const uint8_t* w1_base = (n1 < N) ? (w_fp8 + (size_t)n1 * K) : w0_base;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // Each warp covers 32 * 16 = 512 K-elements per iteration via 128-bit uint4 loads!
    for (int k = lane * 16; k < K; k += 512) {
        // Load 16 BF16 activations via two 128-bit float4 L1-cached loads!
        const uint4 x_raw0 = __ldg(reinterpret_cast<const uint4*>(x + k));
        const uint4 x_raw1 = __ldg(reinterpret_cast<const uint4*>(x + k + 8));
        const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&x_raw0);
        const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&x_raw1);
        float2 xf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xf[i]     = __bfloat1622float2(x2_0[i]);
            xf[i + 4] = __bfloat1622float2(x2_1[i]);
        }

        // Row 0: 128-bit FP8 load + hardware FP8x2 -> FP16x2 conversion!
        uint4 raw0 = *reinterpret_cast<const uint4*>(w0_base + k);
        const __nv_fp8x2_storage_t* p0 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(p0[i], __NV_E4M3));
            float2 wf = __half22float2(h2);
            acc0 = fmaf(wf.x, xf[i].x, acc0);
            acc0 = fmaf(wf.y, xf[i].y, acc0);
        }

        // Row 1: reuses xf[0..7] directly from registers!
        if (n1 < N) {
            uint4 raw1 = *reinterpret_cast<const uint4*>(w1_base + k);
            const __nv_fp8x2_storage_t* p1 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(p1[i], __NV_E4M3));
                float2 wf = __half22float2(h2);
                acc1 = fmaf(wf.x, xf[i].x, acc1);
                acc1 = fmaf(wf.y, xf[i].y, acc1);
            }
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) out[n0] = __float2bfloat16(acc0 * scale[n0]);
    if (n1 < N) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) out[n1] = __float2bfloat16(acc1 * scale[n1]);
    }
}

// WMMA 16x16x16 Tensor Core FP8 W8A16 GEMM for 2 <= M <= 16 (zero tile padding at M=16!)
__global__ void fp8_w8a16_wmma_m16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K]
    const float* __restrict__ scale,          // [N]
    __nv_bfloat16* __restrict__ out,          // [M, N]
    int M,
    int N,
    int K
) {
    // 4 warps/block -> 64 output cols (16 cols/warp), K tiled in chunks of 64 (4 wmma steps/tile)
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_base = (blockIdx.x * WARPS + wid) * 16;

    __shared__ __half smem_A[16][64];
    __shared__ __half smem_B[WARPS][16][64];  // [16 N-rows, 64 K-cols] row-major => col-major B[64, 16]!
    __shared__ float smem_C[WARPS][16][16];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 64) {
        // Cooperatively load A[0..15, k0..k0+63] (1024 halfs / 128 threads = 8 elems/thread)
        #pragma unroll
        for (int idx = threadIdx.x; idx < 16 * 64; idx += 128) {
            int m = idx >> 6;
            int kk = idx & 63;
            __half v = __float2half(0.0f);
            if (m < M && (k0 + kk) < K) {
                v = __float2half(__bfloat162float(x[(size_t)m * K + k0 + kk]));
            }
            smem_A[m][kk] = v;
        }

        // Each warp loads its 16x64 FP8 tile -> 1024 FP8 bytes = 64 uint4 -> 2 uint4/thread!
        // Lane mapping: r_pair = lane >> 2 (0..7 -> rows r0=2*r_pair, r1=2*r_pair+1), k_chunk = (lane & 3) * 16!
        int row0 = (lane >> 2) * 2;
        int row1 = row0 + 1;
        int k_off = (lane & 3) * 16;
        if (n_base + row0 < N && (k0 + k_off + 16) <= K) {
            uint4 raw = *reinterpret_cast<const uint4*>(w_fp8 + (size_t)(n_base + row0) * K + k0 + k_off);
            const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw);
            __half2* dst = reinterpret_cast<__half2*>(&smem_B[wid][row0][k_off]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[i] = __half2(__nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) smem_B[wid][row0][k_off + i] = __float2half(0.0f);
        }
        if (n_base + row1 < N && (k0 + k_off + 16) <= K) {
            uint4 raw = *reinterpret_cast<const uint4*>(w_fp8 + (size_t)(n_base + row1) * K + k0 + k_off);
            const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw);
            __half2* dst = reinterpret_cast<__half2*>(&smem_B[wid][row1][k_off]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[i] = __half2(__nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) smem_B[wid][row1][k_off + i] = __float2half(0.0f);
        }
        __syncthreads();

        if (n_base < N) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &smem_A[0][ks], 64);
                wmma::load_matrix_sync(b_frag, &smem_B[wid][0][ks], 64);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
        }
        __syncthreads();
    }

    if (n_base < N) {
        wmma::store_matrix_sync(&smem_C[wid][0][0], c_frag, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int idx = lane; idx < M * 16; idx += 32) {
            int m = idx >> 4;
            int col = idx & 15;
            int gn = n_base + col;
            if (gn < N) {
                out[(size_t)m * N + gn] = __float2bfloat16(smem_C[wid][m][col] * scale[gn]);
            }
        }
    }
}

// ============================================================================
// 9. Zero-Barrier Dual-Row W4A16 GEMV (M=1) + WMMA 16x16x16 Tensor Core (M=2..16)
// ============================================================================

__global__ void w4a16_g128_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    // 4 warps/block, 2 output rows/warp = 8 rows/block. ZERO smem, ZERO __syncthreads()!
    // Each thread loads 1 uint4 = 32 INT4 weights (1 single scale per thread since 32 | 128!).
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * WARPS + wid) * 2;
    int n1 = n0 + 1;
    if (n0 >= N) return;

    int num_groups = K >> 7;
    int half_K = K >> 1;
    const uint8_t* w0_base = w_packed + (size_t)n0 * half_K;
    const uint8_t* w1_base = (n1 < N) ? (w_packed + (size_t)n1 * half_K) : w0_base;
    const __nv_bfloat16* s0_base = scales + (size_t)n0 * num_groups;
    const __nv_bfloat16* s1_base = (n1 < N) ? (scales + (size_t)n1 * num_groups) : s0_base;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // 32 threads * 32 weights = 1024 K-elements per iteration!
    for (int k = lane * 32; k < K; k += 1024) {
        int g = k >> 7;
        // Load 32 BF16 activations via 4 x 128-bit float4 L1-cached loads
        float2 xf[16];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + k + c * 8));
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xf[c * 4 + i] = __bfloat1622float2(x2[i]);
            }
        }

        // Row 0: 128-bit load of 32 nibbles, multiply by group scale ONCE at end of 32-elem chunk!
        float sc0 = __bfloat162float(s0_base[g]);
        uint4 raw0 = *reinterpret_cast<const uint4*>(w0_base + (k >> 1));
        uint32_t words0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        float p0 = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t wd = words0[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                float2 xv = xf[wi * 4 + b];
                p0 = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, p0);
                p0 = fmaf((float)((int)(bv >> 4) - 8), xv.y, p0);
            }
        }
        acc0 = fmaf(p0, sc0, acc0);

        if (n1 < N) {
            float sc1 = __bfloat162float(s1_base[g]);
            uint4 raw1 = *reinterpret_cast<const uint4*>(w1_base + (k >> 1));
            uint32_t words1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
            float p1 = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wd = words1[wi];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                    float2 xv = xf[wi * 4 + b];
                    p1 = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, p1);
                    p1 = fmaf((float)((int)(bv >> 4) - 8), xv.y, p1);
                }
            }
            acc1 = fmaf(p1, sc1, acc1);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) out[n0] = __float2bfloat16(acc0);
    if (n1 < N) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) out[n1] = __float2bfloat16(acc1);
    }
}

// WMMA 16x16x16 BF16 Tensor Core W4A16 Group-128 GEMM for 2 <= M <= 16 (ZERO global dequant buffer, ZERO FP16 overflow!)
__global__ void w4a16_g128_wmma_m16_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, K]
    const uint8_t* __restrict__ w_packed,      // [N, K/2]
    const __nv_bfloat16* __restrict__ scales,  // [N, K/128]
    __nv_bfloat16* __restrict__ out,           // [M, N]
    int M,
    int N,
    int K
) {
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_base = (blockIdx.x * WARPS + wid) * 16;
    int num_groups = K >> 7;
    int half_K = K >> 1;

    __shared__ __nv_bfloat16 smem_A[16][64];
    __shared__ __nv_bfloat16 smem_B[WARPS][16][64];
    __shared__ float smem_C[WARPS][16][16];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 64) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < 16 * 64; idx += 128) {
            int m = idx >> 6;
            int kk = idx & 63;
            __nv_bfloat16 v = __float2bfloat16(0.0f);
            if (m < M && (k0 + kk) < K) {
                v = x[(size_t)m * K + k0 + kk];
            }
            smem_A[m][kk] = v;
        }

        // Each warp loads 16x64 INT4 weights = 512 bytes = 32 uint4 -> EXACTLY 1 uint4 per lane!
        int row = lane >> 1;
        int k_off = (lane & 1) * 32;
        int gn = n_base + row;
        if (gn < N && (k0 + k_off + 32) <= K) {
            int g = (k0 + k_off) >> 7;
            float sc = __bfloat162float(scales[(size_t)gn * num_groups + g]);
            uint4 raw = *reinterpret_cast<const uint4*>(w_packed + (size_t)gn * half_K + ((k0 + k_off) >> 1));
            uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            __nv_bfloat16* dst = &smem_B[wid][row][k_off];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wd = words[wi];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                    dst[wi * 8 + b * 2 + 0] = __float2bfloat16(((float)((int)(bv & 0xFu) - 8)) * sc);
                    dst[wi * 8 + b * 2 + 1] = __float2bfloat16(((float)((int)(bv >> 4) - 8)) * sc);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) smem_B[wid][row][k_off + i] = __float2bfloat16(0.0f);
        }
        __syncthreads();

        if (n_base < N) {
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &smem_A[0][ks], 64);
                wmma::load_matrix_sync(b_frag, &smem_B[wid][0][ks], 64);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
        }
        __syncthreads();
    }

    if (n_base < N) {
        wmma::store_matrix_sync(&smem_C[wid][0][0], c_frag, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int idx = lane; idx < M * 16; idx += 32) {
            int m = idx >> 4;
            int col = idx & 15;
            int gn = n_base + col;
            if (gn < N) {
                out[(size_t)m * N + gn] = __float2bfloat16(smem_C[wid][m][col]);
            }
        }
    }
}

// High-Occupancy Zero-Barrier Register-Only W4A16 Group-128 Small-M GEMM (M = 2..16)!
// Reads W4A16 weights ONCE per batch (exact same HBM traffic as M=1!), ZERO shared memory,
// ZERO __syncthreads(), ZERO global dequant buffer, 100% SM occupancy even on N=2560 (down_proj)!
template <int MAX_M>
__global__ void w4a16_g128_gemm_reg_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, K]
    const uint8_t* __restrict__ w_packed,      // [N, K/2]
    const __nv_bfloat16* __restrict__ scales,  // [N, K/128]
    __nv_bfloat16* __restrict__ out,           // [M, N]
    int M,
    int N,
    int K
) {
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS + wid;
    if (n >= N) return;

    int num_groups = K >> 7;
    int num_u4 = K >> 5;  // 32 int4 weights = 16 bytes = 1 uint4
    const uint4* w_row = reinterpret_cast<const uint4*>(w_packed + (size_t)n * (K >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)n * num_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int ch = lane; ch < num_u4; ch += 32) {
        int k = ch << 5;
        int g = ch >> 2;  // 4 uint4s = 128 weights per scale group
        float sc = __bfloat162float(__ldg(s_row + g));
        uint4 raw = __ldg(w_row + ch);
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};

        // Unpack 32 weights into registers ONCE and reuse across all M batch tokens!
        float wf[32];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t wd = words[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                wf[wi * 8 + b * 2 + 0] = ((float)((int)(bv & 0xFu) - 8)) * sc;
                wf[wi * 8 + b * 2 + 1] = ((float)((int)(bv >> 4) - 8)) * sc;
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* x_ptr = reinterpret_cast<const uint4*>(x + (size_t)m * K + k);
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xr = __ldg(x_ptr + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 xf = __bfloat1622float2(x2[i]);
                        dot = fmaf(wf[c * 8 + i * 2 + 0], xf.x, dot);
                        dot = fmaf(wf[c * 8 + i * 2 + 1], xf.y, dot);
                    }
                }
                acc[m] += dot;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) out[(size_t)m * N + n] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// 9b. Batched All-Slot DeltaNet + Conv1d Rollback Commit (144 kernels -> 2!)
// ============================================================================

__global__ void causal_conv1d_commit_batched_kernel(
    const __nv_bfloat16* __restrict__ saved_pre_conv,  // [num_slots, K_max, 8192]
    __nv_bfloat16* __restrict__ conv_states,           // [num_slots, 8192, 4]
    const int* __restrict__ active_slots,              // [n_active]
    const int* __restrict__ n_acc_ptr,
    int K_max
) {
    int slot = active_slots[blockIdx.y];
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    int n_acc = *n_acc_ptr;
    __nv_bfloat16* st = conv_states + ((size_t)slot * 8192 + c) * 4;
    const __nv_bfloat16* src = saved_pre_conv + (size_t)slot * K_max * 8192 + c;
    __nv_bfloat16 b0 = st[0], b1 = st[1], b2 = st[2], b3 = st[3];
    for (int t = 0; t < n_acc; ++t) {
        b0 = b1; b1 = b2; b2 = b3; b3 = src[(size_t)t * 8192];
    }
    st[0] = b0; st[1] = b1; st[2] = b2; st[3] = b3;
}

__global__ void deltanet_commit_batched_kernel(
    const __nv_bfloat16* __restrict__ saved_qkv_silu,  // [num_slots, K_max, 8192]
    const __nv_bfloat16* __restrict__ saved_ab,        // [num_slots, K_max, 64]
    const float* __restrict__ all_beta_bias,           // [num_slots, 32]
    const float* __restrict__ all_A_log,               // [num_slots, 32]
    const float* __restrict__ all_dt_bias,             // [num_slots, 32]
    float* __restrict__ dn_states,                     // [num_slots, 32, 128, 128]
    const int* __restrict__ active_slots,              // [n_active]
    const int* __restrict__ n_acc_ptr,
    int K_max
) {
    int slot = active_slots[blockIdx.z];
    int hv = blockIdx.x;
    int dv_tile = blockIdx.y;
    int lane = threadIdx.x;
    int dv = dv_tile * 32 + lane;
    int hk = hv >> 1;
    int steps = *n_acc_ptr;
    if (steps <= 0) return;

    float* S_head = dn_states + ((size_t)slot * 32 + hv) * (128 * 128);
    float s_col[128];
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) s_col[k] = S_head[k * 128 + dv];

    __shared__ float smem_k[128];
    const float neg_exp_A = -expf(all_A_log[slot * 32 + hv]);
    const float dt_b = all_dt_bias[slot * 32 + hv];
    const float b_bias = all_beta_bias[slot * 32 + hv];

    const __nv_bfloat16* qkv_base = saved_qkv_silu + (size_t)slot * K_max * 8192;
    const __nv_bfloat16* ab_base = saved_ab + (size_t)slot * K_max * 64;

    for (int t = 0; t < steps; ++t) {
        const __nv_bfloat16* row_qkv = qkv_base + (size_t)t * 8192;
        const __nv_bfloat16* k_ptr = row_qkv + 2048 + hk * 128;
        const __nv_bfloat16* v_ptr = row_qkv + 4096 + hv * 128;

        float k0 = __bfloat162float(k_ptr[lane]);
        float k1 = __bfloat162float(k_ptr[lane + 32]);
        float k2 = __bfloat162float(k_ptr[lane + 64]);
        float k3 = __bfloat162float(k_ptr[lane + 96]);
        float k_inv = rsqrtf(warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + 1e-6f);
        smem_k[lane]      = k0 * k_inv;
        smem_k[lane + 32] = k1 * k_inv;
        smem_k[lane + 64] = k2 * k_inv;
        smem_k[lane + 96] = k3 * k_inv;
        __syncwarp();

        const __nv_bfloat16* ab = ab_base + (size_t)t * 64;
        float decay = expf(neg_exp_A * softplus_f(__bfloat162float(ab[hv]) + dt_b));
        float beta = sigmoid_f(__bfloat162float(ab[32 + hv]) + b_bias);
        float v_val = __bfloat162float(v_ptr[dv]);

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            float sk = s_col[k] * decay;
            s_col[k] = sk;
            kv_mem = fmaf(sk, smem_k[k], kv_mem);
        }
        float delta = (v_val - kv_mem) * beta;
        #pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            s_col[k] = fmaf(smem_k[k], delta, s_col[k]);
        }
        __syncwarp();  // TensorLean WAR barrier before next timestep overwrites smem_k
    }
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) S_head[k * 128 + dv] = s_col[k];
}

// ============================================================================
// 10. OverRefusalOrthogonalizer Fused Projection: h <- h - strength * (h.u)*u
// ============================================================================

__global__ void overrefusal_project_kernel(
    __nv_bfloat16* __restrict__ h,   // [M, D]
    const float* __restrict__ u,     // [D]
    float strength,
    int D
) {
    int row = blockIdx.x;
    __nv_bfloat16* hr = h + (size_t)row * D;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dot += __bfloat162float(hr[i]) * u[i];
    }
    dot = warp_reduce_sum(dot);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v * strength;
    }
    __syncthreads();
    float coeff = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(hr[i]) - coeff * u[i];
        hr[i] = __float2bfloat16(v);
    }
}

// ============================================================================
// 11. GPU-Side Greedy Speculative Verification (Zero CPU Syncs!)
// ============================================================================
// draft_ids: [K] int64 (draft_ids[0] = anchor, draft_ids[1..K-1] = proposed tokens)
// target_pred_ids: [K] int64 (argmax of target logits at positions 0..K-1)
// Outputs:
//   n_acc_out[0]: number of accepted tokens in [1..K] (1 = anchor only + bonus, K = all K-1 drafts + bonus!)
//   out_tokens[0..K]: accepted tokens + bonus token
//   pos_ptr[0] += n_acc

__global__ void gpu_greedy_verify_kernel(
    const int64_t* __restrict__ draft_ids,
    const int64_t* __restrict__ target_pred_ids,
    int* __restrict__ n_acc_out,
    int64_t* __restrict__ out_tokens,
    int* __restrict__ pos_ptr,
    int K
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n_match = 0;
    for (int i = 0; i < K - 1; ++i) {
        if (target_pred_ids[i] == draft_ids[i + 1]) {
            out_tokens[i] = draft_ids[i + 1];
            n_match++;
        } else {
            out_tokens[i] = target_pred_ids[i];
            break;
        }
    }
    if (n_match == K - 1) {
        out_tokens[K - 1] = target_pred_ids[K - 1];
    }
    int n_commit = n_match + 1;  // number of input verify positions committed (anchor + n_match accepted drafts)
    n_acc_out[0] = n_commit;
    pos_ptr[0] += n_commit;
}

// ============================================================================
// 12. Fused Dynamic Rowwise BF16 -> FP8 E4M3 Activation Quantizer (for _scaled_mm)
// ============================================================================

__global__ void quant_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ scale_out,
    int K
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * K;
    __nv_fp8_e4m3* yr = reinterpret_cast<__nv_fp8_e4m3*>(out_fp8 + (size_t)row * K);

    float m_val = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        m_val = fmaxf(m_val, fabsf(__bfloat162float(xr[i])));
    }
    m_val = warp_reduce_max(m_val);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = m_val;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = fmaxf(v / 448.0f, 1e-8f);
    }
    __syncthreads();
    float sc = smem[0];
    float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) scale_out[row] = sc;

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = fminf(fmaxf(__bfloat162float(xr[i]) * inv_sc, -448.0f), 448.0f);
        yr[i] = __nv_fp8_e4m3(v);
    }
}

// Vectorized 2D FP32-precision row*col scale epilogue for scalar-scale _scaled_mm (avoids sm_89 side-stream CUTLASS deadlock!)
__global__ void scale_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,  // [M, N]
    const float* __restrict__ row_scale,    // [M]
    const float* __restrict__ col_scale,    // [N]
    __nv_bfloat16* __restrict__ dst,        // [M, N] (may alias src)
    int M,
    int N
) {
    size_t vec_idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;  // index of 8-element BF16 vector
    size_t n_vec = (size_t)(N >> 3);
    size_t total_vec = (size_t)M * n_vec;
    if (vec_idx >= total_vec) return;
    int m = (int)(vec_idx / n_vec);
    int n0 = (int)(vec_idx - (size_t)m * n_vec) << 3;
    float rs = row_scale[m];
    size_t off = (size_t)m * N + n0;
    uint4 raw = *reinterpret_cast<const uint4*>(src + off);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float4 c0 = *reinterpret_cast<const float4*>(col_scale + n0);
    const float4 c1 = *reinterpret_cast<const float4*>(col_scale + n0 + 4);
    float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(s2[i]);
        o2[i] = __floats2bfloat162_rn(f.x * rs * cs[i * 2], f.y * rs * cs[i * 2 + 1]);
    }
    *reinterpret_cast<uint4*>(dst + off) = *reinterpret_cast<const uint4*>(o2);
}

// ============================================================================
// 13. Fast W4A16 Group-128 -> BF16 Dequantizer (for M>=8 prefill/verify via cuBLAS)
// ============================================================================

__global__ void w4a16_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_packed,    // [N, K/2]
    const __nv_bfloat16* __restrict__ scales,// [N, K/128]
    __nv_bfloat16* __restrict__ out_bf16,    // [N, K]
    int N,
    int K
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;  // index in uint8 (2 weights)
    size_t half_K = (size_t)(K >> 1);
    size_t total = (size_t)N * half_K;
    if (idx >= total) return;
    int n = (int)(idx / half_K);
    int k2 = (int)(idx - (size_t)n * half_K);
    int g = (k2 << 1) >> 7;
    float sc = __bfloat162float(scales[(size_t)n * (K >> 7) + g]);
    uint8_t pv = w_packed[idx];
    float v0 = ((float)((int)(pv & 0xFu) - 8)) * sc;
    float v1 = ((float)((int)(pv >> 4) - 8)) * sc;
    size_t o_idx = (size_t)n * K + ((size_t)k2 << 1);
    out_bf16[o_idx]     = __float2bfloat16(v0);
    out_bf16[o_idx + 1] = __float2bfloat16(v1);
}

}  // namespace

// ============================================================================
// Pure CUDA extern "C" Launchers (Zero PyTorch headers -> 4s nvcc compile!)
// ============================================================================

extern "C" {

void launch_rmsnorm_zero(const void* x, const float* w, void* out, int M, int D, float eps, cudaStream_t stream) {
    int threads = (D >= 1024) ? 256 : 128;
    rmsnorm_kernel<true><<<M, threads, 0, stream>>>((const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, D, eps);
}

void launch_rmsnorm_std(const void* x, const float* w, void* out, int M, int D, float eps, cudaStream_t stream) {
    int threads = (D >= 1024) ? 256 : 128;
    rmsnorm_kernel<false><<<M, threads, 0, stream>>>((const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, D, eps);
}

void launch_add_rmsnorm_zero(const void* x, void* res, const float* w, void* out_norm, int M, int D, float eps, cudaStream_t stream) {
    add_rmsnorm_zero_kernel<<<M, 256, 0, stream>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)res, w, (__nv_bfloat16*)out_norm, D, eps);
}

void launch_swiglu(const void* gate_up, void* out, int M, int I, cudaStream_t stream) {
    size_t total = (size_t)M * I;
    int blocks = (int)((total + 255) / 256);
    swiglu_kernel<<<blocks, 256, 0, stream>>>((const __nv_bfloat16*)gate_up, (__nv_bfloat16*)out, M, I);
}

void launch_causal_conv1d_silu_step(const void* in_all, int in_stride, void* conv_state, const void* conv_w, void* qkv_out, int L, int C, int update_state, cudaStream_t stream) {
    int blocks = (C + 255) / 256;
    causal_conv1d_silu_step_kernel<<<blocks, 256, 0, stream>>>((const __nv_bfloat16*)in_all, in_stride, (__nv_bfloat16*)conv_state, (const __nv_bfloat16*)conv_w, (__nv_bfloat16*)qkv_out, L, C, update_state);
}

void launch_causal_conv1d_commit(const void* saved_in, void* conv_state, const int* n_acc_ptr, int C, cudaStream_t stream) {
    int blocks = (C + 255) / 256;
    causal_conv1d_commit_kernel<<<blocks, 256, 0, stream>>>((const __nv_bfloat16*)saved_in, (__nv_bfloat16*)conv_state, n_acc_ptr, C);
}

void launch_deltanet_recurrent_step(const void* qkv_silu, const void* in_all, int in_stride, const float* beta_bias, const float* A_log, const float* dt_bias, float* state, void* core_out, int L, int write_state, cudaStream_t stream) {
    dim3 grid(32, 4);
    deltanet_recurrent_step_kernel<float><<<grid, 32, 0, stream>>>((const __nv_bfloat16*)qkv_silu, (const __nv_bfloat16*)in_all, in_stride, beta_bias, A_log, dt_bias, state, (__nv_bfloat16*)core_out, L, nullptr, write_state);
}

void launch_deltanet_recurrent_step_bf16(const void* qkv_silu, const void* in_all, int in_stride, const float* beta_bias, const float* A_log, const float* dt_bias, void* state, void* core_out, int L, int write_state, cudaStream_t stream) {
    dim3 grid(32, 4);
    deltanet_recurrent_step_kernel<__nv_bfloat16><<<grid, 32, 0, stream>>>((const __nv_bfloat16*)qkv_silu, (const __nv_bfloat16*)in_all, in_stride, beta_bias, A_log, dt_bias, (__nv_bfloat16*)state, (__nv_bfloat16*)core_out, L, nullptr, write_state);
}

void launch_deltanet_commit_step(const void* qkv_silu, const void* in_all, int in_stride, const float* beta_bias, const float* A_log, const float* dt_bias, float* state, const int* n_acc_ptr, cudaStream_t stream) {
    dim3 grid(32, 4);
    deltanet_recurrent_step_kernel<float><<<grid, 32, 0, stream>>>((const __nv_bfloat16*)qkv_silu, (const __nv_bfloat16*)in_all, in_stride, beta_bias, A_log, dt_bias, state, nullptr, 0, n_acc_ptr, 1);
}

void launch_rmsnorm_gated(const void* core_out, const void* in_all, int in_stride, const float* norm_w, void* out, int L, float eps, cudaStream_t stream) {
    rmsnorm_gated_kernel<<<L * 32, 128, 0, stream>>>((const __nv_bfloat16*)core_out, (const __nv_bfloat16*)in_all, in_stride, norm_w, (__nv_bfloat16*)out, eps);
}

void launch_qkv_rope_kvwrite_bf16(const void* qkv, const float* q_norm_w, const float* k_norm_w, const float* inv_freq, const int* pos_ptr, void* q_out, void* gate_out, void* k_cache, void* v_cache, void* melt_k, void* melt_v, float melt_g, int L, int write_kv, float eps, cudaStream_t stream) {
    dim3 grid(L, 20);
    qkv_rope_kvwrite_bf16_kernel<<<grid, 256, 0, stream>>>((const __nv_bfloat16*)qkv, q_norm_w, k_norm_w, inv_freq, pos_ptr, (__nv_bfloat16*)q_out, (__nv_bfloat16*)gate_out, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, (__nv_bfloat16*)melt_k, (__nv_bfloat16*)melt_v, melt_g, L, write_kv, eps);
}

void launch_qkv_rope_kvwrite_q8(const void* qkv, const float* q_norm_w, const float* k_norm_w, const float* inv_freq, const int* pos_ptr, void* q_out, void* gate_out, int8_t* k_cache_q8, float* k_scale, int8_t* v_cache_q8, float* v_scale, void* melt_k, void* melt_v, float melt_g, int L, int write_kv, float eps, cudaStream_t stream) {
    dim3 grid(L, 20);
    qkv_rope_kvwrite_q8_kernel<<<grid, 256, 0, stream>>>((const __nv_bfloat16*)qkv, q_norm_w, k_norm_w, inv_freq, pos_ptr, (__nv_bfloat16*)q_out, (__nv_bfloat16*)gate_out, k_cache_q8, k_scale, v_cache_q8, v_scale, (__nv_bfloat16*)melt_k, (__nv_bfloat16*)melt_v, melt_g, L, write_kv, eps);
}

void launch_qkv_rope_kvwrite_q4(const void* qkv, const float* q_norm_w, const float* k_norm_w, const float* inv_freq, const float* signs, const int* pos_ptr, void* q_out, void* gate_out, uint8_t* k_cache_q4, float* k_scale, uint8_t* v_cache_q4, float* v_scale, void* melt_k, void* melt_v, float melt_g, int L, int write_kv, float eps, cudaStream_t stream) {
    dim3 grid(L, 20);
    qkv_rope_kvwrite_q4_kernel<<<grid, 256, 0, stream>>>((const __nv_bfloat16*)qkv, q_norm_w, k_norm_w, inv_freq, signs, pos_ptr, (__nv_bfloat16*)q_out, (__nv_bfloat16*)gate_out, k_cache_q4, k_scale, v_cache_q4, v_scale, (__nv_bfloat16*)melt_k, (__nv_bfloat16*)melt_v, melt_g, L, write_kv, eps);
}

void launch_flash_decode_q4(const void* q, const uint8_t* k_cache_q4, const float* k_scale, const uint8_t* v_cache_q4, const float* v_scale, const void* melt_k, const void* melt_v, const void* gate, const float* signs, const int* pos_ptr, float* partial_o, float* partial_m, float* partial_l, void* out, int L, int num_splits, int use_melt, cudaStream_t stream) {
    if (L == 1) {
        dim3 g1(4, num_splits);
        flash_decode_gqa_m1_stage1_q4_kernel<<<g1, 128, 0, stream>>>((const __nv_bfloat16*)q, k_cache_q4, k_scale, v_cache_q4, v_scale, (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v, pos_ptr, partial_o, partial_m, partial_l, num_splits, use_melt);
    } else {
        dim3 g1((L + 3) / 4, 4, num_splits);
        flash_verify_gqa_stage1_q4_kernel<<<g1, 128, 0, stream>>>((const __nv_bfloat16*)q, k_cache_q4, k_scale, v_cache_q4, v_scale, (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v, pos_ptr, partial_o, partial_m, partial_l, L, num_splits, use_melt);
    }
    dim3 g2(L, 16);
    flash_decode_split_stage2_q4_kernel<<<g2, 256, 0, stream>>>(partial_o, partial_m, partial_l, (const __nv_bfloat16*)gate, signs, (__nv_bfloat16*)out, num_splits);
}

void launch_flash_decode_bf16(const void* q, const void* k_cache, const void* v_cache, const void* melt_k, const void* melt_v, const void* gate, const int* pos_ptr, float* partial_o, float* partial_m, float* partial_l, void* out, int L, int num_splits, int use_melt, cudaStream_t stream) {
    if (L == 1) {
        dim3 g1(4, num_splits);
        flash_decode_gqa_m1_stage1_kernel<false><<<g1, 128, 0, stream>>>((const __nv_bfloat16*)q, k_cache, nullptr, v_cache, nullptr, (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v, pos_ptr, partial_o, partial_m, partial_l, num_splits, use_melt);
    } else {
        dim3 g1((L + 3) / 4, 4, num_splits);
        flash_verify_gqa_stage1_kernel<false><<<g1, 128, 0, stream>>>((const __nv_bfloat16*)q, k_cache, nullptr, v_cache, nullptr, (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v, pos_ptr, partial_o, partial_m, partial_l, L, num_splits, use_melt);
    }
    dim3 g2(L, 16);
    flash_decode_split_stage2_kernel<<<g2, 32, 0, stream>>>(partial_o, partial_m, partial_l, (const __nv_bfloat16*)gate, (__nv_bfloat16*)out, num_splits);
}

void launch_flash_decode_q8(const void* q, const int8_t* k_cache_q8, const float* k_scale, const int8_t* v_cache_q8, const float* v_scale, const void* melt_k, const void* melt_v, const void* gate, const int* pos_ptr, float* partial_o, float* partial_m, float* partial_l, void* out, int L, int num_splits, int use_melt, cudaStream_t stream) {
    if (L == 1) {
        dim3 g1(4, num_splits);
        flash_decode_gqa_m1_stage1_kernel<true><<<g1, 128, 0, stream>>>((const __nv_bfloat16*)q, k_cache_q8, k_scale, v_cache_q8, v_scale, (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v, pos_ptr, partial_o, partial_m, partial_l, num_splits, use_melt);
    } else {
        dim3 g1((L + 3) / 4, 4, num_splits);
        flash_verify_gqa_stage1_kernel<true><<<g1, 128, 0, stream>>>((const __nv_bfloat16*)q, k_cache_q8, k_scale, v_cache_q8, v_scale, (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v, pos_ptr, partial_o, partial_m, partial_l, L, num_splits, use_melt);
    }
    dim3 g2(L, 16);
    flash_decode_split_stage2_kernel<<<g2, 32, 0, stream>>>(partial_o, partial_m, partial_l, (const __nv_bfloat16*)gate, (__nv_bfloat16*)out, num_splits);
}

void launch_fp8_gemv(const void* x, const uint8_t* w_fp8, const float* scale, void* out, int M, int N, int K, cudaStream_t stream) {
    if (M == 1) {
        fp8_w8a16_gemv_m1_kernel<<<(N + 7) / 8, 128, 0, stream>>>((const __nv_bfloat16*)x, w_fp8, scale, (__nv_bfloat16*)out, N, K);
    } else {
        fp8_w8a16_wmma_m16_kernel<<<(N + 63) / 64, 128, 0, stream>>>((const __nv_bfloat16*)x, w_fp8, scale, (__nv_bfloat16*)out, M, N, K);
    }
}

void launch_w4a16_gemv(const void* x, const uint8_t* w_packed, const void* scales, void* out, int M, int N, int K, cudaStream_t stream) {
    if (M == 1) {
        w4a16_g128_gemv_m1_kernel<<<(N + 7) / 8, 128, 0, stream>>>((const __nv_bfloat16*)x, w_packed, (const __nv_bfloat16*)scales, (__nv_bfloat16*)out, N, K);
    } else if (M <= 4) {
        w4a16_g128_gemm_reg_kernel<4><<<(N + 3) / 4, 128, 0, stream>>>((const __nv_bfloat16*)x, w_packed, (const __nv_bfloat16*)scales, (__nv_bfloat16*)out, M, N, K);
    } else if (M <= 8) {
        w4a16_g128_gemm_reg_kernel<8><<<(N + 3) / 4, 128, 0, stream>>>((const __nv_bfloat16*)x, w_packed, (const __nv_bfloat16*)scales, (__nv_bfloat16*)out, M, N, K);
    } else {
        w4a16_g128_gemm_reg_kernel<16><<<(N + 3) / 4, 128, 0, stream>>>((const __nv_bfloat16*)x, w_packed, (const __nv_bfloat16*)scales, (__nv_bfloat16*)out, M, N, K);
    }
}

void launch_commit_deltanet_batched(const void* saved_pre_conv, void* conv_states, const void* saved_qkv_silu, const void* saved_ab, const float* all_beta_bias, const float* all_A_log, const float* all_dt_bias, float* dn_states, const int* active_slots, const int* n_acc_ptr, int n_active, int K_max, cudaStream_t stream) {
    dim3 g_conv((8192 + 255) / 256, n_active);
    causal_conv1d_commit_batched_kernel<<<g_conv, 256, 0, stream>>>((const __nv_bfloat16*)saved_pre_conv, (__nv_bfloat16*)conv_states, active_slots, n_acc_ptr, K_max);
    dim3 g_dn(32, 4, n_active);
    deltanet_commit_batched_kernel<<<g_dn, 32, 0, stream>>>((const __nv_bfloat16*)saved_qkv_silu, (const __nv_bfloat16*)saved_ab, all_beta_bias, all_A_log, all_dt_bias, dn_states, active_slots, n_acc_ptr, K_max);
}

void launch_overrefusal_project(void* h, const float* u, float strength, int M, int D, cudaStream_t stream) {
    overrefusal_project_kernel<<<M, 256, 0, stream>>>((__nv_bfloat16*)h, u, strength, D);
}

void launch_gpu_greedy_verify(const int64_t* draft_ids, const int64_t* target_pred_ids, int* n_acc_out, int64_t* out_tokens, int* pos_ptr, int K, cudaStream_t stream) {
    gpu_greedy_verify_kernel<<<1, 1, 0, stream>>>(draft_ids, target_pred_ids, n_acc_out, out_tokens, pos_ptr, K);
}

void launch_quant_fp8_rowwise(const void* x, uint8_t* out_fp8, float* scale_out, int M, int K, cudaStream_t stream) {
    quant_fp8_rowwise_kernel<<<M, 256, 0, stream>>>((const __nv_bfloat16*)x, out_fp8, scale_out, K);
}

void launch_scale_2d_bf16(const void* src, const float* row_scale, const float* col_scale, void* dst, int M, int N, cudaStream_t stream) {
    size_t total_vec = (size_t)M * (size_t)(N >> 3);
    int blocks = (int)((total_vec + 255) / 256);
    scale_2d_bf16_kernel<<<blocks, 256, 0, stream>>>((const __nv_bfloat16*)src, row_scale, col_scale, (__nv_bfloat16*)dst, M, N);
}

// ============================================================================
// 12. Fused LoRA-FA M=1 Epilogue + Persistent Cooperative W4A16 MLP Megakernel
// ============================================================================

// Single-block 2us fused LoRA-FA residual add for M=1 decode (replaces 2 cuBLAS launches!):
//   res[n] += scale * sum_{r=0..R-1} (dot(x, A[:, r])) * B[r, n]
// Supports any rank R <= 16 (default R=8 in LaptopContinualLearner).
__global__ void lora_fa_add_m1_kernel(
    const __nv_bfloat16* __restrict__ x,       // [K]
    const __nv_bfloat16* __restrict__ lora_a,  // [K, R] row-major
    const __nv_bfloat16* __restrict__ lora_b,  // [R, N] row-major
    __nv_bfloat16* __restrict__ res,           // [N] in-place +=
    float scale,
    int K,
    int N,
    int R
) {
    int tid = threadIdx.x;  // 0..255 (8 warps)
    int lane = tid & 31;
    int wid = tid >> 5;

    float h_loc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) h_loc[r] = 0.0f;

    for (int k = tid; k < K; k += 256) {
        float xv = __bfloat162float(__ldg(x + k));
        const __nv_bfloat16* a_row = lora_a + (size_t)k * R;
        for (int r = 0; r < R; ++r) {
            h_loc[r] = fmaf(xv, __bfloat162float(a_row[r]), h_loc[r]);
        }
    }

    __shared__ float sm_warp[8][16];
    __shared__ float sm_h[16];
    for (int r = 0; r < R; ++r) {
        float v = warp_reduce_sum(h_loc[r]);
        if (lane == 0) sm_warp[wid][r] = v;
    }
    __syncthreads();
    if (tid < R) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_warp[w][tid];
        sm_h[tid] = s * scale;
    }
    __syncthreads();

    for (int n = tid; n < N; n += 256) {
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) {
            acc = fmaf(sm_h[r], __bfloat162float(lora_b[(size_t)r * N + n]), acc);
        }
        res[n] = __float2bfloat16(__bfloat162float(res[n]) + acc);
    }
}

__device__ __forceinline__ void mega_grid_sync(int* bar, int slot, int clear_slot, int num_blocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&bar[slot], 1);
        volatile int* vbar = (volatile int*)bar;
        while (vbar[slot] < num_blocks) {}
        if (blockIdx.x == 0) {
            vbar[clear_slot] = 0;
            __threadfence();
        }
    }
    __syncthreads();
}

// Persistent Single-Grid W4A16 MLP Megakernel for M=1 Decode!
// Collapses 5 kernels (add_rmsnorm_zero -> gate_up GEMV -> swiglu -> down GEMV -> residual add)
// into ONE persistent resident grid using a mathematically race-free 3-slot cyclic L2 barrier:
//   - Eliminates 4 kernel launches + 4 grid drains per layer (-256 launches/token at T=3!)
//   - Eliminates 36 KB gate_up buffer & 5 KB proj_out round-trip (computes silu(gate)*up in registers!)
//   - 100% CUDA-Graph captureable & replay-safe across infinite tokens!
__global__ void w4a16_mlp_megakernel_m1_kernel(
    const __nv_bfloat16* __restrict__ attn_out,     // [D]
    __nv_bfloat16* __restrict__ cur_h,              // [D] in-place updated twice!
    const float* __restrict__ post_norm_w,          // [D]
    const uint8_t* __restrict__ w_gate_up,          // [2*I, D/2]
    const __nv_bfloat16* __restrict__ s_gate_up,    // [2*I, D/128]
    const uint8_t* __restrict__ w_down,             // [D, I/2]
    const __nv_bfloat16* __restrict__ s_down,       // [D, I/128]
    __nv_bfloat16* __restrict__ norm_buf,           // [D] L2 scratch
    __nv_bfloat16* __restrict__ swiglu_buf,         // [I] L2 scratch
    int* __restrict__ bar,                          // [4] cyclic barrier (init 0)
    int D,
    int I,
    float eps
) {
    constexpr int WARPS = 4;  // 128 threads/block
    int num_blocks = gridDim.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int global_wid = blockIdx.x * WARPS + wid;
    int total_warps = num_blocks * WARPS;

    // ------------------------------------------------------------------
    // Stage 1: Block 0 runs fused cur_h += attn_out + RMSNormZero -> norm_buf
    // ------------------------------------------------------------------
    if (blockIdx.x == 0) {
        float sum_sq = 0.0f;
        for (int i = tid; i < D; i += 128) {
            float v = __bfloat162float(cur_h[i]) + __bfloat162float(attn_out[i]);
            __nv_bfloat16 vb = __float2bfloat16(v);
            cur_h[i] = vb;
            float vr = __bfloat162float(vb);
            sum_sq = fmaf(vr, vr, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        __shared__ float sm_rms[4];
        if (lane == 0) sm_rms[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 4) ? sm_rms[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) sm_rms[0] = rsqrtf(v / (float)D + eps);
        }
        __syncthreads();
        float inv_rms = sm_rms[0];
        for (int i = tid; i < D; i += 128) {
            float v = __bfloat162float(cur_h[i]) * inv_rms * (1.0f + post_norm_w[i]);
            norm_buf[i] = __float2bfloat16(v);
        }
    }
    // Barrier A: slot 0 waits for all blocks; block 0 clears slot 2
    mega_grid_sync(bar, 0, 2, num_blocks);

    // ------------------------------------------------------------------
    // Stage 2: Persistent Fused Gate+Up W4A16 GEMV + Register SwiGLU -> swiglu_buf
    // Each warp computes BOTH gate[row] AND up[row] reusing norm_buf in registers!
    // ------------------------------------------------------------------
    int half_D = D >> 1;
    int groups_D = D >> 7;
    for (int row = global_wid; row < I; row += total_warps) {
        const uint8_t* wg_base = w_gate_up + (size_t)row * half_D;
        const uint8_t* wu_base = w_gate_up + (size_t)(row + I) * half_D;
        const __nv_bfloat16* sg_base = s_gate_up + (size_t)row * groups_D;
        const __nv_bfloat16* su_base = s_gate_up + (size_t)(row + I) * groups_D;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int k = lane * 32; k < D; k += 1024) {
            int g = k >> 7;
            float2 xf[16];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 xr = __ldg(reinterpret_cast<const uint4*>(norm_buf + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) xf[c * 4 + i] = __bfloat1622float2(x2[i]);
            }

            float sc_g = __bfloat162float(sg_base[g]);
            uint4 rg = *reinterpret_cast<const uint4*>(wg_base + (k >> 1));
            uint32_t wg[4] = {rg.x, rg.y, rg.z, rg.w};
            float pg = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wd = wg[wi];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                    float2 xv = xf[wi * 4 + b];
                    pg = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, pg);
                    pg = fmaf((float)((int)(bv >> 4) - 8), xv.y, pg);
                }
            }
            acc_g = fmaf(pg, sc_g, acc_g);

            float sc_u = __bfloat162float(su_base[g]);
            uint4 ru = *reinterpret_cast<const uint4*>(wu_base + (k >> 1));
            uint32_t wu[4] = {ru.x, ru.y, ru.z, ru.w};
            float pu = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wd = wu[wi];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                    float2 xv = xf[wi * 4 + b];
                    pu = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, pu);
                    pu = fmaf((float)((int)(bv >> 4) - 8), xv.y, pu);
                }
            }
            acc_u = fmaf(pu, sc_u, acc_u);
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
        if (lane == 0) {
            swiglu_buf[row] = __float2bfloat16(silu_f(acc_g) * acc_u);
        }
    }
    // Barrier B: slot 1 waits for all blocks; block 0 clears slot 0
    mega_grid_sync(bar, 1, 0, num_blocks);

    // ------------------------------------------------------------------
    // Stage 3: Persistent Dual-Row Down W4A16 GEMV + In-Place cur_h += out!
    // ------------------------------------------------------------------
    int half_I = I >> 1;
    int groups_I = I >> 7;
    for (int n0 = global_wid * 2; n0 < D; n0 += total_warps * 2) {
        int n1 = n0 + 1;
        const uint8_t* w0_base = w_down + (size_t)n0 * half_I;
        const uint8_t* w1_base = (n1 < D) ? (w_down + (size_t)n1 * half_I) : w0_base;
        const __nv_bfloat16* s0_base = s_down + (size_t)n0 * groups_I;
        const __nv_bfloat16* s1_base = (n1 < D) ? (s_down + (size_t)n1 * groups_I) : s0_base;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int k = lane * 32; k < I; k += 1024) {
            int g = k >> 7;
            float2 xf[16];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 xr = __ldg(reinterpret_cast<const uint4*>(swiglu_buf + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) xf[c * 4 + i] = __bfloat1622float2(x2[i]);
            }

            float sc0 = __bfloat162float(s0_base[g]);
            uint4 r0 = *reinterpret_cast<const uint4*>(w0_base + (k >> 1));
            uint32_t w0[4] = {r0.x, r0.y, r0.z, r0.w};
            float p0 = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wd = w0[wi];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                    float2 xv = xf[wi * 4 + b];
                    p0 = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, p0);
                    p0 = fmaf((float)((int)(bv >> 4) - 8), xv.y, p0);
                }
            }
            acc0 = fmaf(p0, sc0, acc0);

            if (n1 < D) {
                float sc1 = __bfloat162float(s1_base[g]);
                uint4 r1 = *reinterpret_cast<const uint4*>(w1_base + (k >> 1));
                uint32_t w1[4] = {r1.x, r1.y, r1.z, r1.w};
                float p1 = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t wd = w1[wi];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                        float2 xv = xf[wi * 4 + b];
                        p1 = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, p1);
                        p1 = fmaf((float)((int)(bv >> 4) - 8), xv.y, p1);
                    }
                }
                acc1 = fmaf(p1, sc1, acc1);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (lane == 0) cur_h[n0] = __float2bfloat16(__bfloat162float(cur_h[n0]) + acc0);
        if (n1 < D) {
            acc1 = warp_reduce_sum(acc1);
            if (lane == 0) cur_h[n1] = __float2bfloat16(__bfloat162float(cur_h[n1]) + acc1);
        }
    }
    // Barrier C: slot 2 waits for all blocks; block 0 clears slot 1 (100% ready for next replay!)
    mega_grid_sync(bar, 2, 1, num_blocks);
}

void launch_w4a16_dequant_bf16(const uint8_t* w_packed, const void* scales, void* out_bf16, int N, int K, cudaStream_t stream) {
    size_t total = (size_t)N * (K >> 1);
    int blocks = (int)((total + 255) / 256);
    w4a16_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(w_packed, (const __nv_bfloat16*)scales, (__nv_bfloat16*)out_bf16, N, K);
}

void launch_lora_fa_add_m1(const void* x, const void* lora_a, const void* lora_b, void* res, float scale, int K, int N, int R, cudaStream_t stream) {
    lora_fa_add_m1_kernel<<<1, 256, 0, stream>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)lora_a, (const __nv_bfloat16*)lora_b, (__nv_bfloat16*)res, scale, K, N, R);
}

// High-occupancy zero-barrier fused Gate+Up W4A16 GEMV + register SwiGLU (eliminates 36KB gate_up & swiglu kernel!)
__global__ void w4a16_gate_up_swiglu_m1_kernel(
    const __nv_bfloat16* __restrict__ norm_buf,     // [D]
    const uint8_t* __restrict__ w_gate_up,          // [2*I, D/2]
    const __nv_bfloat16* __restrict__ s_gate_up,    // [2*I, D/128]
    __nv_bfloat16* __restrict__ swiglu_buf,         // [I]
    int D,
    int I
) {
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + wid;
    if (row >= I) return;

    int half_D = D >> 1;
    int groups_D = D >> 7;
    const uint8_t* wg_base = w_gate_up + (size_t)row * half_D;
    const uint8_t* wu_base = w_gate_up + (size_t)(row + I) * half_D;
    const __nv_bfloat16* sg_base = s_gate_up + (size_t)row * groups_D;
    const __nv_bfloat16* su_base = s_gate_up + (size_t)(row + I) * groups_D;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int k = lane * 32; k < D; k += 1024) {
        int g = k >> 7;
        float2 xf[16];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xr = __ldg(reinterpret_cast<const uint4*>(norm_buf + k + c * 8));
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) xf[c * 4 + i] = __bfloat1622float2(x2[i]);
        }

        float sc_g = __bfloat162float(sg_base[g]);
        uint4 rg = *reinterpret_cast<const uint4*>(wg_base + (k >> 1));
        uint32_t wg[4] = {rg.x, rg.y, rg.z, rg.w};
        float pg = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t wd = wg[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                float2 xv = xf[wi * 4 + b];
                pg = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, pg);
                pg = fmaf((float)((int)(bv >> 4) - 8), xv.y, pg);
            }
        }
        acc_g = fmaf(pg, sc_g, acc_g);

        float sc_u = __bfloat162float(su_base[g]);
        uint4 ru = *reinterpret_cast<const uint4*>(wu_base + (k >> 1));
        uint32_t wu[4] = {ru.x, ru.y, ru.z, ru.w};
        float pu = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t wd = wu[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                float2 xv = xf[wi * 4 + b];
                pu = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, pu);
                pu = fmaf((float)((int)(bv >> 4) - 8), xv.y, pu);
            }
        }
        acc_u = fmaf(pu, sc_u, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) swiglu_buf[row] = __float2bfloat16(silu_f(acc_g) * acc_u);
}

// High-occupancy zero-barrier fused Down W4A16 GEMV + in-place residual add cur_h += out!
__global__ void w4a16_down_add_m1_kernel(
    const __nv_bfloat16* __restrict__ swiglu_buf,   // [I]
    const uint8_t* __restrict__ w_down,             // [D, I/2]
    const __nv_bfloat16* __restrict__ s_down,       // [D, I/128]
    __nv_bfloat16* __restrict__ cur_h,              // [D] in-place +=
    int D,
    int I
) {
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * WARPS + wid) * 2;
    int n1 = n0 + 1;
    if (n0 >= D) return;

    int half_I = I >> 1;
    int groups_I = I >> 7;
    const uint8_t* w0_base = w_down + (size_t)n0 * half_I;
    const uint8_t* w1_base = (n1 < D) ? (w_down + (size_t)n1 * half_I) : w0_base;
    const __nv_bfloat16* s0_base = s_down + (size_t)n0 * groups_I;
    const __nv_bfloat16* s1_base = (n1 < D) ? (s_down + (size_t)n1 * groups_I) : s0_base;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int k = lane * 32; k < I; k += 1024) {
        int g = k >> 7;
        float2 xf[16];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xr = __ldg(reinterpret_cast<const uint4*>(swiglu_buf + k + c * 8));
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) xf[c * 4 + i] = __bfloat1622float2(x2[i]);
        }

        float sc0 = __bfloat162float(s0_base[g]);
        uint4 r0 = *reinterpret_cast<const uint4*>(w0_base + (k >> 1));
        uint32_t w0[4] = {r0.x, r0.y, r0.z, r0.w};
        float p0 = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t wd = w0[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                float2 xv = xf[wi * 4 + b];
                p0 = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, p0);
                p0 = fmaf((float)((int)(bv >> 4) - 8), xv.y, p0);
            }
        }
        acc0 = fmaf(p0, sc0, acc0);

        if (n1 < D) {
            float sc1 = __bfloat162float(s1_base[g]);
            uint4 r1 = *reinterpret_cast<const uint4*>(w1_base + (k >> 1));
            uint32_t w1[4] = {r1.x, r1.y, r1.z, r1.w};
            float p1 = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t wd = w1[wi];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t bv = (wd >> (b * 8)) & 0xFFu;
                    float2 xv = xf[wi * 4 + b];
                    p1 = fmaf((float)((int)(bv & 0xFu) - 8), xv.x, p1);
                    p1 = fmaf((float)((int)(bv >> 4) - 8), xv.y, p1);
                }
            }
            acc1 = fmaf(p1, sc1, acc1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) cur_h[n0] = __float2bfloat16(__bfloat162float(cur_h[n0]) + acc0);
    if (n1 < D) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) cur_h[n1] = __float2bfloat16(__bfloat162float(cur_h[n1]) + acc1);
    }
}

void launch_w4a16_mlp_fused_m1(
    const void* attn_out, void* cur_h, const float* post_norm_w,
    const uint8_t* w_gate_up, const void* s_gate_up,
    const uint8_t* w_down, const void* s_down,
    void* norm_buf, void* swiglu_buf,
    int D, int I, float eps, cudaStream_t stream
) {
    add_rmsnorm_zero_kernel<<<1, 256, 0, stream>>>((const __nv_bfloat16*)attn_out, (__nv_bfloat16*)cur_h, post_norm_w, (__nv_bfloat16*)norm_buf, D, eps);
    w4a16_gate_up_swiglu_m1_kernel<<<(I + 3) / 4, 128, 0, stream>>>((const __nv_bfloat16*)norm_buf, w_gate_up, (const __nv_bfloat16*)s_gate_up, (__nv_bfloat16*)swiglu_buf, D, I);
    w4a16_down_add_m1_kernel<<<(D + 7) / 8, 128, 0, stream>>>((const __nv_bfloat16*)swiglu_buf, w_down, (const __nv_bfloat16*)s_down, (__nv_bfloat16*)cur_h, D, I);
}

void launch_w4a16_mlp_megakernel_m1(
    const void* attn_out, void* cur_h, const float* post_norm_w,
    const uint8_t* w_gate_up, const void* s_gate_up,
    const uint8_t* w_down, const void* s_down,
    void* norm_buf, void* swiglu_buf, int* bar,
    int D, int I, float eps, cudaStream_t stream
) {
    static int cached_blocks = 0;
    if (cached_blocks == 0) {
        int dev = 0, sms = 0, max_b = 1;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_b, w4a16_mlp_megakernel_m1_kernel, 128, 0);
        // Use FULL resident SM occupancy (sms * max_b -> maximum latency hiding, still 100% deadlock-free!)
        cached_blocks = sms * max_b;
        if (cached_blocks < 1) cached_blocks = 1;
    }
    w4a16_mlp_megakernel_m1_kernel<<<cached_blocks, 128, 0, stream>>>(
        (const __nv_bfloat16*)attn_out, (__nv_bfloat16*)cur_h, post_norm_w,
        w_gate_up, (const __nv_bfloat16*)s_gate_up,
        w_down, (const __nv_bfloat16*)s_down,
        (__nv_bfloat16*)norm_buf, (__nv_bfloat16*)swiglu_buf, bar,
        D, I, eps
    );
}

// ============================================================================
// 13. 128-Bit Coalesced `Q3.2` (10x 3-Bit/uint32 = 40 Weights/uint4, Group-80!)
// ============================================================================
// - ONE single 128-bit uint4 load fetches 40 weights (20.0% fewer HBM loads than W4A16's 32/uint4!)
// - ZERO bit-plane ORs, ZERO __shfl_sync, ZERO col_scale loads (SINQ col_scale folded offline!)
// - Group-80 scales (higher precision than Group-128, exact `g = ch >> 1`!)
// - Exact inner loop: `q = (int)(wd & 7u) - 4; wd >>= 3;` (same 2 ops/weight as W4A16!)

__device__ __forceinline__ float dot40_q32_u4(uint4 raw, const float2* xf) {
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float p = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t wd = words[wi];
        int base = wi * 5;
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            float2 xv = xf[base + j];
            p = fmaf((float)((int)(wd & 7u) - 4), xv.x, p);
            wd >>= 3;
            p = fmaf((float)((int)(wd & 7u) - 4), xv.y, p);
            wd >>= 3;
        }
    }
    return p;
}

__global__ void w3a16_g128_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,          // [K]
    const uint32_t* __restrict__ w_packed,        // [N, n_u4, 4] uint32 (each uint4 = 40 weights!)
    const __nv_bfloat16* __restrict__ scales,     // [N, n_groups] (group=80 -> n_u4/2)
    const __nv_bfloat16* __restrict__ col_scale,  // unused (kept for ABI compat; folded offline!)
    __nv_bfloat16* __restrict__ out,              // [N]
    int N,
    int K
) {
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * WARPS + wid) * 2;
    int n1 = n0 + 1;
    if (n0 >= N) return;

    int n_u4 = (K + 39) / 40;
    int n_grp = (n_u4 + 1) >> 1;
    const uint4* w0_base = reinterpret_cast<const uint4*>(w_packed) + (size_t)n0 * n_u4;
    const uint4* w1_base = (n1 < N) ? (reinterpret_cast<const uint4*>(w_packed) + (size_t)n1 * n_u4) : w0_base;
    const __nv_bfloat16* s0_base = scales + (size_t)n0 * n_grp;
    const __nv_bfloat16* s1_base = (n1 < N) ? (scales + (size_t)n1 * n_grp) : s0_base;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int ch = lane; ch < n_u4; ch += 32) {
        int k = ch * 40;
        int g = ch >> 1;
        float2 xf[20];
        if (k + 40 <= K) {
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) xf[c * 4 + i] = __bfloat1622float2(x2[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 20; ++i) {
                int k0 = k + i * 2;
                float v0 = (k0 < K) ? __bfloat162float(__ldg(x + k0)) : 0.0f;
                float v1 = (k0 + 1 < K) ? __bfloat162float(__ldg(x + k0 + 1)) : 0.0f;
                xf[i] = make_float2(v0, v1);
            }
        }
        acc0 = fmaf(dot40_q32_u4(w0_base[ch], xf), __bfloat162float(s0_base[g]), acc0);
        if (n1 < N) {
            acc1 = fmaf(dot40_q32_u4(w1_base[ch], xf), __bfloat162float(s1_base[g]), acc1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) out[n0] = __float2bfloat16(acc0);
    if (n1 < N) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) out[n1] = __float2bfloat16(acc1);
    }
}

__global__ void w3a16_gate_up_swiglu_m1_kernel(
    const __nv_bfloat16* __restrict__ norm_buf,     // [D]
    const uint32_t* __restrict__ w_gate_up,         // [2*I, n_u4, 4]
    const __nv_bfloat16* __restrict__ s_gate_up,    // [2*I, n_grp]
    const __nv_bfloat16* __restrict__ cs_gate_up,   // unused
    __nv_bfloat16* __restrict__ swiglu_buf,         // [I]
    int D,
    int I
) {
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS + wid;
    if (row >= I) return;

    int n_u4 = (D + 39) / 40;  // 2560 / 40 = 64 exact!
    int n_grp = (n_u4 + 1) >> 1;
    const uint4* wg_base = reinterpret_cast<const uint4*>(w_gate_up) + (size_t)row * n_u4;
    const uint4* wu_base = reinterpret_cast<const uint4*>(w_gate_up) + (size_t)(row + I) * n_u4;
    const __nv_bfloat16* sg_base = s_gate_up + (size_t)row * n_grp;
    const __nv_bfloat16* su_base = s_gate_up + (size_t)(row + I) * n_grp;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int ch = lane; ch < n_u4; ch += 32) {
        int k = ch * 40;
        int g = ch >> 1;
        float2 xf[20];
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            uint4 xr = __ldg(reinterpret_cast<const uint4*>(norm_buf + k + c * 8));
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) xf[c * 4 + i] = __bfloat1622float2(x2[i]);
        }
        acc_g = fmaf(dot40_q32_u4(wg_base[ch], xf), __bfloat162float(sg_base[g]), acc_g);
        acc_u = fmaf(dot40_q32_u4(wu_base[ch], xf), __bfloat162float(su_base[g]), acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) swiglu_buf[row] = __float2bfloat16(silu_f(acc_g) * acc_u);
}

__global__ void w3a16_down_add_m1_kernel(
    const __nv_bfloat16* __restrict__ swiglu_buf,   // [I]
    const uint32_t* __restrict__ w_down,            // [D, n_u4, 4]
    const __nv_bfloat16* __restrict__ s_down,       // [D, n_grp]
    const __nv_bfloat16* __restrict__ cs_down,      // unused
    __nv_bfloat16* __restrict__ cur_h,              // [D] in-place +=
    int D,
    int I
) {
    constexpr int WARPS = 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * WARPS + wid) * 2;
    int n1 = n0 + 1;
    if (n0 >= D) return;

    int n_u4 = (I + 39) / 40;  // 9216 -> 231 uint4s
    int n_grp = (n_u4 + 1) >> 1;
    const uint4* w0_base = reinterpret_cast<const uint4*>(w_down) + (size_t)n0 * n_u4;
    const uint4* w1_base = (n1 < D) ? (reinterpret_cast<const uint4*>(w_down) + (size_t)n1 * n_u4) : w0_base;
    const __nv_bfloat16* s0_base = s_down + (size_t)n0 * n_grp;
    const __nv_bfloat16* s1_base = (n1 < D) ? (s_down + (size_t)n1 * n_grp) : s0_base;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int ch = lane; ch < n_u4; ch += 32) {
        int k = ch * 40;
        int g = ch >> 1;
        float2 xf[20];
        if (k + 40 <= I) {
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                uint4 xr = __ldg(reinterpret_cast<const uint4*>(swiglu_buf + k + c * 8));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) xf[c * 4 + i] = __bfloat1622float2(x2[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 20; ++i) {
                int k0 = k + i * 2;
                float v0 = (k0 < I) ? __bfloat162float(__ldg(swiglu_buf + k0)) : 0.0f;
                float v1 = (k0 + 1 < I) ? __bfloat162float(__ldg(swiglu_buf + k0 + 1)) : 0.0f;
                xf[i] = make_float2(v0, v1);
            }
        }
        acc0 = fmaf(dot40_q32_u4(w0_base[ch], xf), __bfloat162float(s0_base[g]), acc0);
        if (n1 < D) {
            acc1 = fmaf(dot40_q32_u4(w1_base[ch], xf), __bfloat162float(s1_base[g]), acc1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) cur_h[n0] = __float2bfloat16(__bfloat162float(cur_h[n0]) + acc0);
    if (n1 < D) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) cur_h[n1] = __float2bfloat16(__bfloat162float(cur_h[n1]) + acc1);
    }
}

__global__ void w3a16_dequant_bf16_kernel(
    const uint32_t* __restrict__ w_packed,        // [N, n_u4, 4]
    const __nv_bfloat16* __restrict__ scales,     // [N, n_grp]
    const __nv_bfloat16* __restrict__ col_scale,  // unused
    __nv_bfloat16* __restrict__ out_bf16,         // [N, K]
    int N,
    int K
) {
    int n_u4 = (K + 39) / 40;
    int n_grp = (n_u4 + 1) >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_words = (size_t)N * n_u4 * 4;
    if (idx >= total_words) return;

    int row = (int)(idx / ((size_t)n_u4 * 4));
    int rem = (int)(idx % ((size_t)n_u4 * 4));
    int ch = rem >> 2;
    int wi = rem & 3;
    int k0 = ch * 40 + wi * 10;
    float sc = __bfloat162float(scales[(size_t)row * n_grp + (ch >> 1)]);
    uint32_t wd = w_packed[idx];
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        int kk = k0 + j;
        if (kk < K) {
            out_bf16[(size_t)row * K + kk] = __float2bfloat16(((float)((int)(wd & 7u) - 4)) * sc);
        }
        wd >>= 3;
    }
}

void launch_w3a16_gemv_m1(const void* x, const uint32_t* w_packed, const void* scales, const void* col_scale, void* out, int N, int K, cudaStream_t stream) {
    w3a16_g128_gemv_m1_kernel<<<(N + 7) / 8, 128, 0, stream>>>((const __nv_bfloat16*)x, w_packed, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)col_scale, (__nv_bfloat16*)out, N, K);
}

void launch_w3a16_dequant_bf16(const uint32_t* w_packed, const void* scales, const void* col_scale, void* out_bf16, int N, int K, cudaStream_t stream) {
    int n_u4 = (K + 39) / 40;
    size_t total_words = (size_t)N * n_u4 * 4;
    int blocks = (int)((total_words + 255) / 256);
    w3a16_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(w_packed, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)col_scale, (__nv_bfloat16*)out_bf16, N, K);
}

void launch_w3a16_mlp_fused_m1(
    const void* attn_out, void* cur_h, const float* post_norm_w,
    const uint32_t* w_gate_up, const void* s_gate_up, const void* cs_gate_up,
    const uint32_t* w_down, const void* s_down, const void* cs_down,
    void* norm_buf, void* swiglu_buf,
    int D, int I, float eps, cudaStream_t stream
) {
    add_rmsnorm_zero_kernel<<<1, 256, 0, stream>>>((const __nv_bfloat16*)attn_out, (__nv_bfloat16*)cur_h, post_norm_w, (__nv_bfloat16*)norm_buf, D, eps);
    w3a16_gate_up_swiglu_m1_kernel<<<(I + 3) / 4, 128, 0, stream>>>((const __nv_bfloat16*)norm_buf, w_gate_up, (const __nv_bfloat16*)s_gate_up, (const __nv_bfloat16*)cs_gate_up, (__nv_bfloat16*)swiglu_buf, D, I);
    w3a16_down_add_m1_kernel<<<(D + 7) / 8, 128, 0, stream>>>((const __nv_bfloat16*)swiglu_buf, w_down, (const __nv_bfloat16*)s_down, (const __nv_bfloat16*)cs_down, (__nv_bfloat16*)cur_h, D, I);
}

}  // extern "C"

// ============================================================================
// 16. WARP-Swarm Continuous-Batching Kernels (C=1..16, Paged Q4 TurboQuant-KVarN)
// ============================================================================

// 16a. Batched Causal Conv1d (kernel=4) + SiLU for B independent sequences
__global__ void causal_conv1d_silu_batch_kernel(
    const __nv_bfloat16* __restrict__ in_all,      // [B, in_stride]
    int in_stride,
    __nv_bfloat16* __restrict__ conv_pool,         // [max_seqs, num_dn_slots, C, 4]
    const int* __restrict__ slot_ids,              // [B]
    int num_dn_slots,
    int dn_slot_idx,
    const __nv_bfloat16* __restrict__ conv_w,      // [C, 4]
    __nv_bfloat16* __restrict__ qkv_out,           // [B, C]
    int B,
    int C,
    int update_state
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    int seq = slot_ids[b];
    const __nv_bfloat16* w = conv_w + (size_t)c * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    size_t st_base = (((size_t)seq * num_dn_slots + dn_slot_idx) * C + c) * 4;
    __nv_bfloat16* st = conv_pool + st_base;
    __nv_bfloat16 b1 = st[1], b2 = st[2], b3 = st[3];
    __nv_bfloat16 xt_b = in_all[(size_t)b * in_stride + c];
    float acc = w0 * __bfloat162float(b1) + w1 * __bfloat162float(b2) + w2 * __bfloat162float(b3) + w3 * __bfloat162float(xt_b);
    qkv_out[(size_t)b * C + c] = __float2bfloat16(silu_f(acc));
    if (update_state) {
        st[0] = b1; st[1] = b2; st[2] = b3; st[3] = xt_b;
    }
}

// 16b. Batched Register-Resident Gated DeltaNet Recurrent Step for B independent sequences
// Grid: (32 heads, 4 dv tiles, B seqs); Block: 32 threads (1 warp)
template <typename StateT>
__global__ void deltanet_recurrent_batch_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu,    // [B, 8192]
    const __nv_bfloat16* __restrict__ in_all,      // [B, in_stride]
    int in_stride,
    const float* __restrict__ beta_bias,           // [32]
    const float* __restrict__ A_log,               // [32]
    const float* __restrict__ dt_bias,             // [32]
    StateT* __restrict__ dn_pool,                  // [max_seqs, num_dn_slots, 32, 128, 128] FP32 or BF16
    const int* __restrict__ slot_ids,              // [B]
    int num_dn_slots,
    int dn_slot_idx,
    __nv_bfloat16* __restrict__ core_out,          // [B, 32, 128]
    int write_state
) {
    const int hv = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int b = blockIdx.z;
    const int lane = threadIdx.x;
    const int dv = dv_tile * 32 + lane;
    const int hk = hv >> 1;
    const int seq = slot_ids[b];

    StateT* S_head = dn_pool + ((((size_t)seq * num_dn_slots + dn_slot_idx) * 32 + hv) * 128 * 128);

    float s_col[128];
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        s_col[k] = dn_load_f(&S_head[k * 128 + dv]);
    }

    __shared__ float smem_q[128];
    __shared__ float smem_k[128];

    const float neg_exp_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv];
    const float b_bias = beta_bias[hv];
    const float q_scale = 0.08838834764831845f;

    const __nv_bfloat16* row_qkv = qkv_silu + (size_t)b * 8192;
    const __nv_bfloat16* q_ptr = row_qkv + hk * 128;
    const __nv_bfloat16* k_ptr = row_qkv + 2048 + hk * 128;
    const __nv_bfloat16* v_ptr = row_qkv + 4096 + hv * 128;

    float q0 = __bfloat162float(q_ptr[lane]);
    float q1 = __bfloat162float(q_ptr[lane + 32]);
    float q2 = __bfloat162float(q_ptr[lane + 64]);
    float q3 = __bfloat162float(q_ptr[lane + 96]);
    float q_inv = rsqrtf(warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-6f) * q_scale;
    smem_q[lane] = q0 * q_inv; smem_q[lane + 32] = q1 * q_inv; smem_q[lane + 64] = q2 * q_inv; smem_q[lane + 96] = q3 * q_inv;

    float k0 = __bfloat162float(k_ptr[lane]);
    float k1 = __bfloat162float(k_ptr[lane + 32]);
    float k2 = __bfloat162float(k_ptr[lane + 64]);
    float k3 = __bfloat162float(k_ptr[lane + 96]);
    float k_inv = rsqrtf(warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + 1e-6f);
    smem_k[lane] = k0 * k_inv; smem_k[lane + 32] = k1 * k_inv; smem_k[lane + 64] = k2 * k_inv; smem_k[lane + 96] = k3 * k_inv;
    __syncwarp();

    const __nv_bfloat16* row_in = in_all + (size_t)b * in_stride;
    float a_val = __bfloat162float(row_in[12288 + hv]);
    float b_val = __bfloat162float(row_in[12320 + hv]) + b_bias;
    float decay = expf(neg_exp_A * softplus_f(a_val + dt_b));
    float beta = sigmoid_f(b_val);
    float v_val = __bfloat162float(v_ptr[dv]);

    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        float sk = s_col[k] * decay;
        s_col[k] = sk;
        kv_mem = fmaf(sk, smem_k[k], kv_mem);
    }
    float delta = (v_val - kv_mem) * beta;
    float out_val = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        float sk = fmaf(smem_k[k], delta, s_col[k]);
        s_col[k] = sk;
        out_val = fmaf(sk, smem_q[k], out_val);
    }

    core_out[((size_t)b * 32 + hv) * 128 + dv] = __float2bfloat16(out_val);
    if (write_state) {
        #pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            dn_store_f(&S_head[k * 128 + dv], s_col[k]);
        }
    }
}

// 16c. Batched QKV + QK-Norm + Partial RoPE + Paged Q4 TurboQuant-KVarN KV Write / MELT Readback
// Pool layout: [num_blocks, 8 (f_slot), 16 (blk_off), 4 (kv_h), 128] uint8 + [num_blocks, 8, 16, 4] float32 scales
// Works for BOTH batched decode (L=B, is_seq_prefill=0 -> seq=slot_ids[t], pos=pos_arr[t])
// AND single-sequence chunked prefill (L=chunk, is_seq_prefill=1 -> seq=slot_ids[0], pos=pos_arr[0]+t)!
__global__ void qkv_rope_kvwrite_paged_q4_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [L, 10240]
    const float* __restrict__ q_norm_w,            // [256]
    const float* __restrict__ k_norm_w,            // [256]
    const float* __restrict__ inv_freq,            // [32]
    const float* __restrict__ signs,               // [256]
    const int* __restrict__ pos_arr,               // [B] or [1]
    const int* __restrict__ slot_ids,              // [B] or [1]
    const int* __restrict__ block_tables,          // [max_seqs, max_blocks]
    int max_blocks,
    int f_slot,                                    // 0..7
    __nv_bfloat16* __restrict__ q_out,             // [L, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,          // [L, 16, 256]
    uint8_t* __restrict__ k_pool_q4,               // [num_blocks, 8, 16, 4, 128]
    float* __restrict__ k_scale_pool,              // [num_blocks, 8, 16, 4]
    uint8_t* __restrict__ v_pool_q4,               // [num_blocks, 8, 16, 4, 128]
    float* __restrict__ v_scale_pool,              // [num_blocks, 8, 16, 4]
    __nv_bfloat16* __restrict__ melt_k_out,        // [L, 4, 256]
    __nv_bfloat16* __restrict__ melt_v_out,        // [L, 4, 256]
    float melt_g,
    int write_kv,
    int is_seq_prefill,
    float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31, wid = d >> 5;
    int seq = is_seq_prefill ? slot_ids[0] : slot_ids[t];
    int pos = is_seq_prefill ? (pos_arr[0] + t) : pos_arr[t];
    const __nv_bfloat16* row = qkv + (size_t)t * 10240;
    float sgn = signs[d];

    __shared__ float smem_x[256];
    __shared__ float smem_red[8];

    if (h < 16) {
        const __nv_bfloat16* qg_ptr = row + (size_t)h * 512;
        float qv = __bfloat162float(qg_ptr[d]);
        gate_out[((size_t)t * 16 + h) * 256 + d] = qg_ptr[256 + d];

        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float qn = __bfloat162float(__float2bfloat16(qv * smem_red[0] * (1.0f + q_norm_w[d])));
        smem_x[d] = qn;
        __syncthreads();

        float q_final = qn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang), sn = sinf(ang);
            q_final = (d < 32) ? (smem_x[d] * cs - smem_x[d + 32] * sn)
                               : (smem_x[d] * cs + smem_x[d - 32] * sn);
        }
        __syncthreads();
        smem_x[d] = q_final * sgn;
        __syncthreads();
        float q_rot = fwht_256_smem(smem_x, d);
        q_out[((size_t)t * 16 + h) * 256 + d] = __float2bfloat16(q_rot);
    } else {
        int kv_h = h - 16;
        const __nv_bfloat16* k_ptr = row + 8192 + kv_h * 256;
        const __nv_bfloat16* v_ptr = row + 9216 + kv_h * 256;

        float kv = __bfloat162float(k_ptr[d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) smem_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem_red[0] = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float kn = __bfloat162float(__float2bfloat16(kv * smem_red[0] * (1.0f + k_norm_w[d])));
        smem_x[d] = kn;
        __syncthreads();

        float k_final = kn;
        if (d < 64) {
            int pair = (d < 32) ? d : (d - 32);
            float ang = (float)pos * inv_freq[pair];
            float cs = cosf(ang), sn = sinf(ang);
            k_final = (d < 32) ? (smem_x[d] * cs - smem_x[d + 32] * sn)
                               : (smem_x[d] * cs + smem_x[d - 32] * sn);
        }
        __syncthreads();
        smem_x[d] = k_final * sgn;
        __syncthreads();
        float k_rot = fwht_256_smem(smem_x, d);

        float v_final = __bfloat162float(v_ptr[d]);
        smem_x[d] = v_final * sgn;
        __syncthreads();
        float v_rot = fwht_256_smem(smem_x, d);

        int phys_blk = block_tables[(size_t)seq * max_blocks + (pos >> 4)];
        int blk_off = pos & 15;
        size_t sc_idx = (((size_t)phys_blk * 8 + f_slot) * 16 + blk_off) * 4 + kv_h;
        size_t pack_idx = sc_idx * 128 + (d >> 1);

        if (write_kv) {
            float ks2 = warp_reduce_sum(k_rot * k_rot);
            if (lane == 0) smem_red[wid] = ks2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            float sig_k = smem_red[0];
            int qk_i = quant_lloyd_max_4bit(k_rot / sig_k);
            float c_k = c_lm_cent[qk_i];
            float ck2 = warp_reduce_sum(c_k * c_k);
            if (lane == 0) smem_red[wid] = ck2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sig_k / sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            int qk_peer = __shfl_xor_sync(0xffffffff, qk_i, 1);
            if ((d & 1) == 0) k_pool_q4[pack_idx] = (uint8_t)((qk_i & 0xF) | ((qk_peer & 0xF) << 4));
            if (d == 0) k_scale_pool[sc_idx] = smem_red[0];

            float vs2 = warp_reduce_sum(v_rot * v_rot);
            if (lane == 0) smem_red[wid] = vs2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            float sig_v = smem_red[0];
            int qv_i = quant_lloyd_max_4bit(v_rot / sig_v);
            float c_v = c_lm_cent[qv_i];
            float cv2 = warp_reduce_sum(c_v * c_v);
            if (lane == 0) smem_red[wid] = cv2;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = warp_reduce_sum(s);
                if (lane == 0) smem_red[0] = sig_v / sqrtf(fmaxf(s / 256.0f, 1e-12f));
            }
            __syncthreads();
            int qv_peer = __shfl_xor_sync(0xffffffff, qv_i, 1);
            if ((d & 1) == 0) v_pool_q4[pack_idx] = (uint8_t)((qv_i & 0xF) | ((qv_peer & 0xF) << 4));
            if (d == 0) v_scale_pool[sc_idx] = smem_red[0];
        } else {
            uint8_t kb = k_pool_q4[pack_idx];
            uint8_t vb = v_pool_q4[pack_idx];
            int ki = (d & 1) ? ((kb >> 4) & 0xF) : (kb & 0xF);
            int vi = (d & 1) ? ((vb >> 4) & 0xF) : (vb & 0xF);
            float k_sh = c_lm_cent[ki] * k_scale_pool[sc_idx];
            float v_sh = c_lm_cent[vi] * v_scale_pool[sc_idx];
            size_t tail_idx = ((size_t)t * 4 + kv_h) * 256 + d;
            melt_k_out[tail_idx] = __float2bfloat16((1.0f - melt_g) * k_sh + melt_g * k_rot);
            melt_v_out[tail_idx] = __float2bfloat16((1.0f - melt_g) * v_sh + melt_g * v_rot);
        }
    }
}

// 16d. Batched GQA-Packed Split-KV Paged Q4 FlashDecode Stage 1 (B independent sequences, 100% lossless vs C=1!)
// Grid: (4 kv_heads, num_splits, B seqs); Block: 128 threads (4 warps)
__global__ void flash_decode_paged_q4_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,           // [B, 16, 256]
    const uint8_t* __restrict__ k_pool_q4,         // [num_blocks, 8, 16, 4, 128]
    const float* __restrict__ k_scale_pool,        // [num_blocks, 8, 16, 4]
    const uint8_t* __restrict__ v_pool_q4,         // [num_blocks, 8, 16, 4, 128]
    const float* __restrict__ v_scale_pool,        // [num_blocks, 8, 16, 4]
    const __nv_bfloat16* __restrict__ melt_k,      // [B, 4, 256]
    const __nv_bfloat16* __restrict__ melt_v,      // [B, 4, 256]
    const int* __restrict__ pos_arr,               // [B]
    const int* __restrict__ slot_ids,              // [B]
    const int* __restrict__ block_tables,          // [max_seqs, max_blocks]
    int max_blocks,
    int f_slot,
    float* __restrict__ partial_o,                 // [B, 16, num_splits, 256]
    float* __restrict__ partial_m,                 // [B, 16, num_splits]
    float* __restrict__ partial_l,                 // [B, 16, num_splits]
    int num_splits,
    int use_melt
) {
    int kvh = blockIdx.x;
    int sp = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d_base = lane << 3;

    int seq = slot_ids[b];
    const int* btab = block_tables + (size_t)seq * max_blocks;
    int base_pos = pos_arr[b];
    int kv_total = base_pos + 1;
    int chunk = (kv_total + num_splits - 1) / num_splits;
    int start = sp * chunk;
    int end = min(start + chunk, kv_total);

    if (start >= end) {
        if (wid == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int qh = kvh * 4 + g;
                size_t meta_idx = ((size_t)b * 16 + qh) * num_splits + sp;
                size_t out_base = meta_idx * 256 + d_base;
                if (lane == 0) { partial_m[meta_idx] = -1e30f; partial_l[meta_idx] = 0.0f; }
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial_o[out_base + i] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = 0.0625f * 1.4426950408889634f;
    float q_reg[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int qh = kvh * 4 + g;
        uint4 q_raw = *reinterpret_cast<const uint4*>(q + ((size_t)b * 16 + qh) * 256 + d_base);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q_reg[g][i * 2 + 0] = f.x * scale_log2;
            q_reg[g][i * 2 + 1] = f.y * scale_log2;
        }
    }

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    const float my_cent = c_lm_cent[lane & 15];

    for (int j = start + wid; j < end; j += 4) {
        float kv[8], vv[8];
        float sk = 1.0f, sv = 1.0f;
        if (use_melt && j == base_pos) {
            size_t ti = ((size_t)b * 4 + kvh) * 256 + d_base;
            uint4 kr = *reinterpret_cast<const uint4*>(melt_k + ti);
            uint4 vr = *reinterpret_cast<const uint4*>(melt_v + ti);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fk = __bfloat1622float2(k2[i]);
                float2 fv = __bfloat1622float2(v2[i]);
                kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
            }
        } else {
            int phys_blk = btab[j >> 4];
            int blk_off = j & 15;
            size_t si = (((size_t)phys_blk * 8 + f_slot) * 16 + blk_off) * 4 + kvh;
            size_t pi = si * 128 + (lane << 2);
            sk = __ldg(k_scale_pool + si);
            sv = __ldg(v_scale_pool + si);
            uint32_t kr = __ldg(reinterpret_cast<const uint32_t*>(k_pool_q4 + pi));
            uint32_t vr = __ldg(reinterpret_cast<const uint32_t*>(v_pool_q4 + pi));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = __shfl_sync(0xffffffff, my_cent, (kr >> (i * 4)) & 0xF);
                vv[i] = __shfl_sync(0xffffffff, my_cent, (vr >> (i * 4)) & 0xF);
            }
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
            float score = warp_reduce_sum(dot) * sk;
            if (score > m_max[g]) {
                float alpha = fast_exp2_neg_fma(m_max[g] - score);
                l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                m_max[g] = score;
            } else {
                float p = fast_exp2_neg_fma(score - m_max[g]);
                l_sum[g] += p;
                float p_sv = p * sv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
            }
        }
    }

    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][256];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) { sm_m[wid][g] = m_max[g]; sm_l[wid][g] = l_sum[g]; }
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) sm_o[wid][d_base + i] = acc[g][i];
        __syncthreads();
        if (wid == 0) {
            float mb = fmaxf(fmaxf(sm_m[0][g], sm_m[1][g]), fmaxf(sm_m[2][g], sm_m[3][g]));
            float lb = 0.0f;
            float ob[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float lw = sm_l[w][g];
                if (lw > 0.0f) {
                    float wt = fast_exp2_neg_fma(sm_m[w][g] - mb);
                    lb += lw * wt;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ob[i] = fmaf(sm_o[w][d_base + i], wt, ob[i]);
                }
            }
            int qh = kvh * 4 + g;
            size_t meta_idx = ((size_t)b * 16 + qh) * num_splits + sp;
            size_t out_base = meta_idx * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) partial_o[out_base + i] = ob[i];
            if (lane == 0) { partial_m[meta_idx] = mb; partial_l[meta_idx] = lb; }
        }
    }
}

// 16e. Dequant a single sequence's paged Q4 prefix [0..L-1] (rotated basis) into contiguous BF16 [L, 4, 256] for warm chunked prefill SDPA!
__global__ void dequant_paged_q4_prefix_kernel(
    const uint8_t* __restrict__ k_pool_q4,
    const float* __restrict__ k_scale_pool,
    const uint8_t* __restrict__ v_pool_q4,
    const float* __restrict__ v_scale_pool,
    const int* __restrict__ block_tables,
    int seq,
    int max_blocks,
    int f_slot,
    __nv_bfloat16* __restrict__ k_out,             // [L, 4, 256] rotated basis
    __nv_bfloat16* __restrict__ v_out,             // [L, 4, 256] rotated basis
    int L
) {
    int pos = blockIdx.x;
    int kvh = blockIdx.y;
    int d = threadIdx.x;  // 0..255
    if (pos >= L) return;
    int phys_blk = block_tables[(size_t)seq * max_blocks + (pos >> 4)];
    int blk_off = pos & 15;
    size_t sc_idx = (((size_t)phys_blk * 8 + f_slot) * 16 + blk_off) * 4 + kvh;
    size_t pack_idx = sc_idx * 128 + (d >> 1);
    uint8_t kb = k_pool_q4[pack_idx];
    uint8_t vb = v_pool_q4[pack_idx];
    int ki = (d & 1) ? ((kb >> 4) & 0xF) : (kb & 0xF);
    int vi = (d & 1) ? ((vb >> 4) & 0xF) : (vb & 0xF);
    size_t out_idx = ((size_t)pos * 4 + kvh) * 256 + d;
    k_out[out_idx] = __float2bfloat16(c_lm_cent[ki] * k_scale_pool[sc_idx]);
    v_out[out_idx] = __float2bfloat16(c_lm_cent[vi] * v_scale_pool[sc_idx]);
}
// ============================================================================
// 17. Hua-GQA-QSA-v13 Fused Paged Micro-Block (B=4) Indexer & Sparse Q4 Decode
// ============================================================================

// 17a. Fused QSA Q-prep (RMSNorm + 64-dim RoPE + head weights softplus) & MFlashKV 4x Softmax Pool Paged INT8 K-write
// Grid: (B,); Block: 256 threads
__global__ void qsa_prep_and_kvwrite_paged_q8_kernel(
    const __nv_bfloat16* __restrict__ q_idx_raw,   // [B, 4, 64]
    const __nv_bfloat16* __restrict__ k_idx_raw,   // [B, 64]
    const __nv_bfloat16* __restrict__ hw_raw,      // [B, 4]
    const float* __restrict__ hw_bias,             // [4]
    const __nv_bfloat16* __restrict__ q_norm_w,    // [64]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [64]
    const float* __restrict__ q_pool,              // [64]
    const float* __restrict__ inv_freq,            // [32]
    const int* __restrict__ pos_arr,               // [B]
    const int* __restrict__ slot_ids,              // [B]
    const int* __restrict__ block_tables,          // [max_seqs, max_blocks]
    int max_blocks,
    int f_slot,
    __nv_bfloat16* __restrict__ q_idx_out,         // [B, 4, 64]
    float* __restrict__ hw_out,                    // [B, 4]
    __nv_bfloat16* __restrict__ k_idx_cur,         // [max_seqs, 8, 4, 64]
    int8_t* __restrict__ k_idx_pool,               // [num_blocks, 8, 4, 64]
    float* __restrict__ k_idx_scale_pool,          // [num_blocks, 8, 4]
    int write_kv,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int pos = pos_arr[b];
    int seq = slot_ids[b];

    __shared__ float sm_qred[8];
    __shared__ float sm_q[4][64];
    __shared__ float sm_kred[2];
    __shared__ float sm_pool_dot[4][2];
    __shared__ float sm_kp[64];

    // Part 1: Q_idx zero-centered RMSNorm + 64-dim RoPE + head weights softplus
    {
        int h = tid >> 6;
        int d = tid & 63;
        int hw_half = (tid >> 5) & 1;
        float qv = __bfloat162float(q_idx_raw[((size_t)b * 4 + h) * 64 + d]);
        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) sm_qred[h * 2 + hw_half] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((sm_qred[h * 2] + sm_qred[h * 2 + 1]) / 64.0f + eps);
        float qn = __bfloat162float(__float2bfloat16(qv * inv_rms * (1.0f + __bfloat162float(q_norm_w[d]))));
        sm_q[h][d] = qn;
        __syncthreads();
        int pair = (d < 32) ? d : (d - 32);
        float ang = (float)pos * inv_freq[pair];
        float cs = cosf(ang), sn = sinf(ang);
        float qr = (d < 32) ? (sm_q[h][d] * cs - sm_q[h][d + 32] * sn)
                            : (sm_q[h][d] * cs + sm_q[h][d - 32] * sn);
        q_idx_out[((size_t)b * 4 + h) * 64 + d] = __float2bfloat16(qr);
        if (tid < 4) {
            hw_out[(size_t)b * 4 + tid] = softplus_f(__bfloat162float(hw_raw[(size_t)b * 4 + tid]) + hw_bias[tid]);
        }
    }

    if (!write_kv) return;

    // Part 2: K_idx zero-centered RMSNorm + MFlashKV 4x Softmax Pool + 64-dim RoPE + INT8 Paged Write
    int d = tid;
    float kv = 0.0f;
    if (tid < 64) {
        kv = __bfloat162float(k_idx_raw[(size_t)b * 64 + d]);
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sm_kred[wid] = sq;
    }
    __syncthreads();

    int sub_pos = pos & 3;
    float kt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < 64) {
        float inv_rms_k = rsqrtf((sm_kred[0] + sm_kred[1]) / 64.0f + eps);
        float kn = __bfloat162float(__float2bfloat16(kv * inv_rms_k * (1.0f + __bfloat162float(k_norm_w[d]))));
        size_t cur_base = (((size_t)seq * 8 + f_slot) * 4) * 64;
        k_idx_cur[cur_base + (size_t)sub_pos * 64 + d] = __float2bfloat16(kn);

        float qp = q_pool[d];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v_t = (t < sub_pos) ? __bfloat162float(k_idx_cur[cur_base + (size_t)t * 64 + d])
                                      : ((t == sub_pos) ? kn : 0.0f);
            kt[t] = v_t;
            float dot = warp_reduce_sum(v_t * qp);
            if (lane == 0) sm_pool_dot[t][wid] = dot;
        }
    }
    __syncthreads();

    if (tid < 64) {
        float logits[4];
        float m_val = -1e30f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t <= sub_pos) {
                logits[t] = (sm_pool_dot[t][0] + sm_pool_dot[t][1]) * 0.125f;
                m_val = fmaxf(m_val, logits[t]);
            } else {
                logits[t] = -1e30f;
            }
        }
        float w[4];
        float w_sum = 0.0f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            w[t] = (t <= sub_pos) ? expf(logits[t] - m_val) : 0.0f;
            w_sum += w[t];
        }
        float inv_w = 1.0f / fmaxf(w_sum, 1e-12f);
        float kp = 0.0f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) kp = fmaf(w[t] * inv_w, kt[t], kp);
        sm_kp[d] = __bfloat162float(__float2bfloat16(kp));
    }
    __syncthreads();

    float kr = 0.0f;
    if (tid < 64) {
        int blk_pos = pos & ~3;
        int pair = (d < 32) ? d : (d - 32);
        float ang = (float)blk_pos * inv_freq[pair];
        float cs = cosf(ang), sn = sinf(ang);
        kr = (d < 32) ? (sm_kp[d] * cs - sm_kp[d + 32] * sn)
                      : (sm_kp[d] * cs + sm_kp[d - 32] * sn);
        float am = warp_reduce_max(fabsf(kr));
        if (lane == 0) sm_kred[wid] = am;
    }
    __syncthreads();

    if (tid < 64) {
        float amax = fmaxf(sm_kred[0], sm_kred[1]);
        float sc = fmaxf(amax / 127.0f, 1e-8f);
        int qv_i = (int)lrintf(fmaxf(-127.0f, fminf(127.0f, kr / sc)));
        int phys_blk = block_tables[(size_t)seq * max_blocks + (pos >> 4)];
        int sub_mb = (pos >> 2) & 3;
        size_t mb_idx = ((size_t)phys_blk * 8 + f_slot) * 4 + sub_mb;
        k_idx_pool[mb_idx * 64 + d] = (int8_t)qv_i;
        if (d == 0) k_idx_scale_pool[mb_idx] = sc;
    }
}

// 17b. Subwarp-Coalesced Paged INT8 QSA Micro-Block Indexer Scorer
// Grid: ((cap_mblocks + 15) / 16, B); Block: 128 threads (16 micro-blocks/CTA, 8 lanes/micro-block)
__global__ void qsa_indexer_score_paged_q8_kernel(
    const __nv_bfloat16* __restrict__ q_idx,       // [B, 4, 64]
    const float* __restrict__ hw,                  // [B, 4]
    const int8_t* __restrict__ k_idx_pool,         // [num_blocks, 8, 4, 64]
    const float* __restrict__ k_idx_scale_pool,    // [num_blocks, 8, 4]
    const int* __restrict__ pos_arr,               // [B]
    const int* __restrict__ slot_ids,              // [B]
    const int* __restrict__ block_tables,          // [max_seqs, max_blocks]
    int max_blocks,
    int f_slot,
    float* __restrict__ scores_out,                // [B, cap_mblocks]
    int cap_mblocks,
    int sink_mblocks,
    int local_mblocks
) {
    int b = blockIdx.y;
    int tid = threadIdx.x;
    __shared__ float sm_q[4][64];
    __shared__ float sm_hw[4];

    {
        int i0 = tid;
        int i1 = tid + 128;
        sm_q[i0 >> 6][i0 & 63] = __bfloat162float(q_idx[(size_t)b * 256 + i0]) * 0.125f;
        sm_q[i1 >> 6][i1 & 63] = __bfloat162float(q_idx[(size_t)b * 256 + i1]) * 0.125f;
        if (tid < 4) sm_hw[tid] = hw[(size_t)b * 4 + tid];
    }
    __syncthreads();

    int mb = blockIdx.x * 16 + (tid >> 3);
    int lane8 = tid & 7;
    if (mb >= cap_mblocks) return;

    int base_pos = pos_arr[b];
    int n_valid_mb = (base_pos + 4) >> 2;
    if (mb >= n_valid_mb) {
        if (lane8 == 0) scores_out[(size_t)b * cap_mblocks + mb] = -1e30f;
        return;
    }
    if (mb < sink_mblocks || mb >= (n_valid_mb - local_mblocks)) {
        if (lane8 == 0) scores_out[(size_t)b * cap_mblocks + mb] = 1e9f;
        return;
    }

    int seq = slot_ids[b];
    int phys_blk = __ldg(block_tables + (size_t)seq * max_blocks + (mb >> 2));
    int sub_mb = mb & 3;
    size_t mb_idx = ((size_t)phys_blk * 8 + f_slot) * 4 + sub_mb;
    float sc = __ldg(k_idx_scale_pool + mb_idx);

    int d0 = lane8 << 3;
    uint2 packed = __ldg(reinterpret_cast<const uint2*>(k_idx_pool + mb_idx * 64 + d0));
    const int8_t* kb = reinterpret_cast<const int8_t*>(&packed);
    float kf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) kf[i] = (float)kb[i];

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(sm_q[h][d0 + i], kf[i], dot);
        dot += __shfl_xor_sync(0xffffffff, dot, 4);
        dot += __shfl_xor_sync(0xffffffff, dot, 2);
        dot += __shfl_xor_sync(0xffffffff, dot, 1);
        float d_sc = dot * sc;
        if (d_sc > 0.0f) total = fmaf(sm_hw[h], d_sc, total);
    }
    if (lane8 == 0) scores_out[(size_t)b * cap_mblocks + mb] = total;
}

// 17c. Batched GQA-Packed Split-KV Sparse Paged Q4 FlashDecode Stage 1 (attends ONLY over Top-K QSA micro-blocks!)
// Grid: (4 kv_heads, num_splits, B seqs); Block: 128 threads (4 warps)
__global__ void flash_decode_paged_q4_sparse_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,           // [B, 16, 256]
    const uint8_t* __restrict__ k_pool_q4,         // [num_blocks, 8, 16, 4, 128]
    const float* __restrict__ k_scale_pool,        // [num_blocks, 8, 16, 4]
    const uint8_t* __restrict__ v_pool_q4,         // [num_blocks, 8, 16, 4, 128]
    const float* __restrict__ v_scale_pool,        // [num_blocks, 8, 16, 4]
    const __nv_bfloat16* __restrict__ melt_k,      // [B, 4, 256]
    const __nv_bfloat16* __restrict__ melt_v,      // [B, 4, 256]
    const int* __restrict__ pos_arr,               // [B]
    const int* __restrict__ slot_ids,              // [B]
    const int* __restrict__ block_tables,          // [max_seqs, max_blocks]
    int max_blocks,
    int f_slot,
    const int* __restrict__ sel_mblocks,           // [B, K_sel]
    int K_sel,
    float* __restrict__ partial_o,                 // [B, 16, num_splits, 256]
    float* __restrict__ partial_m,                 // [B, 16, num_splits]
    float* __restrict__ partial_l,                 // [B, 16, num_splits]
    int num_splits,
    int use_melt
) {
    int kvh = blockIdx.x;
    int sp = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d_base = lane << 3;

    int seq = slot_ids[b];
    const int* btab = block_tables + (size_t)seq * max_blocks;
    const int* smb = sel_mblocks + (size_t)b * K_sel;
    int base_pos = pos_arr[b];
    int total_cand = K_sel << 2;
    int chunk = (total_cand + num_splits - 1) / num_splits;
    int start = sp * chunk;
    int end = min(start + chunk, total_cand);

    if (start >= end) {
        if (wid == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int qh = kvh * 4 + g;
                size_t meta_idx = ((size_t)b * 16 + qh) * num_splits + sp;
                size_t out_base = meta_idx * 256 + d_base;
                if (lane == 0) { partial_m[meta_idx] = -1e30f; partial_l[meta_idx] = 0.0f; }
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial_o[out_base + i] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = 0.0625f * 1.4426950408889634f;
    float q_reg[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int qh = kvh * 4 + g;
        uint4 q_raw = *reinterpret_cast<const uint4*>(q + ((size_t)b * 16 + qh) * 256 + d_base);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q_reg[g][i * 2 + 0] = f.x * scale_log2;
            q_reg[g][i * 2 + 1] = f.y * scale_log2;
        }
    }

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    const float my_cent = c_lm_cent[lane & 15];

    for (int idx = start + wid; idx < end; idx += 4) {
        int mb = __ldg(smb + (idx >> 2));
        int j = (mb << 2) | (idx & 3);
        if (mb < 0 || j > base_pos) continue;

        float kv[8], vv[8];
        float sk = 1.0f, sv = 1.0f;
        if (use_melt && j == base_pos) {
            size_t ti = ((size_t)b * 4 + kvh) * 256 + d_base;
            uint4 kr = *reinterpret_cast<const uint4*>(melt_k + ti);
            uint4 vr = *reinterpret_cast<const uint4*>(melt_v + ti);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fk = __bfloat1622float2(k2[i]);
                float2 fv = __bfloat1622float2(v2[i]);
                kv[i * 2 + 0] = fk.x; kv[i * 2 + 1] = fk.y;
                vv[i * 2 + 0] = fv.x; vv[i * 2 + 1] = fv.y;
            }
        } else {
            int phys_blk = btab[j >> 4];
            int blk_off = j & 15;
            size_t si = (((size_t)phys_blk * 8 + f_slot) * 16 + blk_off) * 4 + kvh;
            size_t pi = si * 128 + (lane << 2);
            sk = __ldg(k_scale_pool + si);
            sv = __ldg(v_scale_pool + si);
            uint32_t kr = __ldg(reinterpret_cast<const uint32_t*>(k_pool_q4 + pi));
            uint32_t vr = __ldg(reinterpret_cast<const uint32_t*>(v_pool_q4 + pi));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = __shfl_sync(0xffffffff, my_cent, (kr >> (i * 4)) & 0xF);
                vv[i] = __shfl_sync(0xffffffff, my_cent, (vr >> (i * 4)) & 0xF);
            }
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[g][i], kv[i], dot);
            float score = warp_reduce_sum(dot) * sk;
            if (score > m_max[g]) {
                float alpha = fast_exp2_neg_fma(m_max[g] - score);
                l_sum[g] = fmaf(l_sum[g], alpha, 1.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(acc[g][i], alpha, sv * vv[i]);
                m_max[g] = score;
            } else {
                float p = fast_exp2_neg_fma(score - m_max[g]);
                l_sum[g] += p;
                float p_sv = p * sv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p_sv, vv[i], acc[g][i]);
            }
        }
    }

    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][256];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) { sm_m[wid][g] = m_max[g]; sm_l[wid][g] = l_sum[g]; }
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) sm_o[wid][d_base + i] = acc[g][i];
        __syncthreads();
        if (wid == 0) {
            float mb = fmaxf(fmaxf(sm_m[0][g], sm_m[1][g]), fmaxf(sm_m[2][g], sm_m[3][g]));
            float lb = 0.0f;
            float ob[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float lw = sm_l[w][g];
                if (lw > 0.0f) {
                    float wt = fast_exp2_neg_fma(sm_m[w][g] - mb);
                    lb += lw * wt;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ob[i] = fmaf(sm_o[w][d_base + i], wt, ob[i]);
                }
            }
            int qh = kvh * 4 + g;
            size_t meta_idx = ((size_t)b * 16 + qh) * num_splits + sp;
            size_t out_base = meta_idx * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) partial_o[out_base + i] = ob[i];
            if (lane == 0) { partial_m[meta_idx] = mb; partial_l[meta_idx] = lb; }
        }
    }
}

extern "C" {

void launch_causal_conv1d_silu_batch(
    const void* in_all, int in_stride, void* conv_pool, const int* slot_ids,
    int num_dn_slots, int dn_slot_idx, const void* conv_w, void* qkv_out,
    int B, int C, int update_state, cudaStream_t stream
) {
    dim3 g((C + 255) / 256, B);
    causal_conv1d_silu_batch_kernel<<<g, 256, 0, stream>>>(
        (const __nv_bfloat16*)in_all, in_stride, (__nv_bfloat16*)conv_pool, slot_ids,
        num_dn_slots, dn_slot_idx, (const __nv_bfloat16*)conv_w, (__nv_bfloat16*)qkv_out,
        B, C, update_state
    );
}

void launch_deltanet_recurrent_batch(
    const void* qkv_silu, const void* in_all, int in_stride,
    const float* beta_bias, const float* A_log, const float* dt_bias,
    float* dn_pool, const int* slot_ids, int num_dn_slots, int dn_slot_idx,
    void* core_out, int B, int write_state, cudaStream_t stream
) {
    dim3 g(32, 4, B);
    deltanet_recurrent_batch_kernel<float><<<g, 32, 0, stream>>>(
        (const __nv_bfloat16*)qkv_silu, (const __nv_bfloat16*)in_all, in_stride,
        beta_bias, A_log, dt_bias, dn_pool, slot_ids, num_dn_slots, dn_slot_idx,
        (__nv_bfloat16*)core_out, write_state
    );
}

void launch_deltanet_recurrent_batch_bf16(
    const void* qkv_silu, const void* in_all, int in_stride,
    const float* beta_bias, const float* A_log, const float* dt_bias,
    void* dn_pool, const int* slot_ids, int num_dn_slots, int dn_slot_idx,
    void* core_out, int B, int write_state, cudaStream_t stream
) {
    dim3 g(32, 4, B);
    deltanet_recurrent_batch_kernel<__nv_bfloat16><<<g, 32, 0, stream>>>(
        (const __nv_bfloat16*)qkv_silu, (const __nv_bfloat16*)in_all, in_stride,
        beta_bias, A_log, dt_bias, (__nv_bfloat16*)dn_pool, slot_ids, num_dn_slots, dn_slot_idx,
        (__nv_bfloat16*)core_out, write_state
    );
}

void launch_qkv_rope_kvwrite_paged_q4(
    const void* qkv, const float* q_norm_w, const float* k_norm_w,
    const float* inv_freq, const float* signs, const int* pos_arr, const int* slot_ids,
    const int* block_tables, int max_blocks, int f_slot,
    void* q_out, void* gate_out,
    uint8_t* k_pool_q4, float* k_scale_pool, uint8_t* v_pool_q4, float* v_scale_pool,
    void* melt_k, void* melt_v, float melt_g, int L, int write_kv, int is_seq_prefill,
    float eps, cudaStream_t stream
) {
    dim3 g(L, 20);
    qkv_rope_kvwrite_paged_q4_kernel<<<g, 256, 0, stream>>>(
        (const __nv_bfloat16*)qkv, q_norm_w, k_norm_w, inv_freq, signs, pos_arr, slot_ids,
        block_tables, max_blocks, f_slot, (__nv_bfloat16*)q_out, (__nv_bfloat16*)gate_out,
        k_pool_q4, k_scale_pool, v_pool_q4, v_scale_pool,
        (__nv_bfloat16*)melt_k, (__nv_bfloat16*)melt_v, melt_g, write_kv, is_seq_prefill, eps
    );
}

void launch_flash_decode_paged_q4(
    const void* q, const uint8_t* k_pool_q4, const float* k_scale_pool,
    const uint8_t* v_pool_q4, const float* v_scale_pool,
    const void* melt_k, const void* melt_v, const void* gate, const float* signs,
    const int* pos_arr, const int* slot_ids, const int* block_tables,
    int max_blocks, int f_slot,
    float* partial_o, float* partial_m, float* partial_l, void* out,
    int B, int num_splits, int use_melt, cudaStream_t stream
) {
    dim3 g1(4, num_splits, B);
    flash_decode_paged_q4_stage1_kernel<<<g1, 128, 0, stream>>>(
        (const __nv_bfloat16*)q, k_pool_q4, k_scale_pool, v_pool_q4, v_scale_pool,
        (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v,
        pos_arr, slot_ids, block_tables, max_blocks, f_slot,
        partial_o, partial_m, partial_l, num_splits, use_melt
    );
    dim3 g2(B, 16);
    flash_decode_split_stage2_q4_kernel<<<g2, 256, 0, stream>>>(
        partial_o, partial_m, partial_l, (const __nv_bfloat16*)gate, signs, (__nv_bfloat16*)out, num_splits
    );
}

void launch_dequant_paged_q4_prefix(
    const uint8_t* k_pool_q4, const float* k_scale_pool,
    const uint8_t* v_pool_q4, const float* v_scale_pool,
    const int* block_tables, int seq, int max_blocks, int f_slot,
    void* k_out, void* v_out, int L, cudaStream_t stream
) {
    if (L <= 0) return;
    dim3 g(L, 4);
    dequant_paged_q4_prefix_kernel<<<g, 256, 0, stream>>>(
        k_pool_q4, k_scale_pool, v_pool_q4, v_scale_pool,
        block_tables, seq, max_blocks, f_slot,
        (__nv_bfloat16*)k_out, (__nv_bfloat16*)v_out, L
    );
}
void launch_qsa_prep_and_kvwrite_paged_q8(
    const void* q_idx_raw, const void* k_idx_raw, const void* hw_raw, const float* hw_bias,
    const void* q_norm_w, const void* k_norm_w, const float* q_pool, const float* inv_freq,
    const int* pos_arr, const int* slot_ids, const int* block_tables, int max_blocks, int f_slot,
    void* q_idx_out, float* hw_out, void* k_idx_cur, int8_t* k_idx_pool, float* k_idx_scale_pool,
    int B, int write_kv, float eps, cudaStream_t stream
) {
    qsa_prep_and_kvwrite_paged_q8_kernel<<<B, 256, 0, stream>>>(
        (const __nv_bfloat16*)q_idx_raw, (const __nv_bfloat16*)k_idx_raw,
        (const __nv_bfloat16*)hw_raw, hw_bias,
        (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)k_norm_w,
        q_pool, inv_freq, pos_arr, slot_ids, block_tables, max_blocks, f_slot,
        (__nv_bfloat16*)q_idx_out, hw_out, (__nv_bfloat16*)k_idx_cur,
        k_idx_pool, k_idx_scale_pool, write_kv, eps
    );
}

void launch_qsa_indexer_score_paged_q8(
    const void* q_idx, const float* hw, const int8_t* k_idx_pool, const float* k_idx_scale_pool,
    const int* pos_arr, const int* slot_ids, const int* block_tables, int max_blocks, int f_slot,
    float* scores_out, int B, int cap_mblocks, int sink_mblocks, int local_mblocks, cudaStream_t stream
) {
    dim3 g((cap_mblocks + 15) / 16, B);
    qsa_indexer_score_paged_q8_kernel<<<g, 128, 0, stream>>>(
        (const __nv_bfloat16*)q_idx, hw, k_idx_pool, k_idx_scale_pool,
        pos_arr, slot_ids, block_tables, max_blocks, f_slot,
        scores_out, cap_mblocks, sink_mblocks, local_mblocks
    );
}

void launch_flash_decode_paged_q4_sparse(
    const void* q, const uint8_t* k_pool_q4, const float* k_scale_pool,
    const uint8_t* v_pool_q4, const float* v_scale_pool,
    const void* melt_k, const void* melt_v, const void* gate, const float* signs,
    const int* pos_arr, const int* slot_ids, const int* block_tables, int max_blocks, int f_slot,
    const int* sel_mblocks, int K_sel,
    float* partial_o, float* partial_m, float* partial_l, void* out,
    int B, int num_splits, int use_melt, cudaStream_t stream
) {
    dim3 g1(4, num_splits, B);
    flash_decode_paged_q4_sparse_stage1_kernel<<<g1, 128, 0, stream>>>(
        (const __nv_bfloat16*)q, k_pool_q4, k_scale_pool, v_pool_q4, v_scale_pool,
        (const __nv_bfloat16*)melt_k, (const __nv_bfloat16*)melt_v,
        pos_arr, slot_ids, block_tables, max_blocks, f_slot,
        sel_mblocks, K_sel, partial_o, partial_m, partial_l, num_splits, use_melt
    );
    dim3 g2(B, 16);
    flash_decode_split_stage2_q4_kernel<<<g2, 256, 0, stream>>>(
        partial_o, partial_m, partial_l, (const __nv_bfloat16*)gate, signs, (__nv_bfloat16*)out, num_splits
    );
}

}  // extern "C"
