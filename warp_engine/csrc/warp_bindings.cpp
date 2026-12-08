#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "warp_launchers.h"

void warp_rmsnorm_zero(torch::Tensor x, torch::Tensor w, torch::Tensor out, double eps) {
    launch_rmsnorm_zero(x.data_ptr(), w.data_ptr<float>(), out.data_ptr(),
                        x.numel() / x.size(-1), x.size(-1), (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_rmsnorm_std(torch::Tensor x, torch::Tensor w, torch::Tensor out, double eps) {
    launch_rmsnorm_std(x.data_ptr(), w.data_ptr<float>(), out.data_ptr(),
                       x.numel() / x.size(-1), x.size(-1), (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_add_rmsnorm_zero(torch::Tensor x, torch::Tensor res, torch::Tensor w, torch::Tensor out_norm, double eps) {
    launch_add_rmsnorm_zero(x.data_ptr(), res.data_ptr(), w.data_ptr<float>(), out_norm.data_ptr(),
                            x.numel() / x.size(-1), x.size(-1), (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_swiglu(torch::Tensor gate_up, torch::Tensor out) {
    launch_swiglu(gate_up.data_ptr(), out.data_ptr(), gate_up.size(0), out.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_causal_conv1d_silu_step(torch::Tensor in_all, torch::Tensor conv_state, torch::Tensor conv_w, torch::Tensor qkv_out, bool update_state) {
    launch_causal_conv1d_silu_step(in_all.data_ptr(), in_all.size(1), conv_state.data_ptr(), conv_w.data_ptr(),
                                   qkv_out.data_ptr(), in_all.size(0), conv_state.size(0), update_state ? 1 : 0,
                                   at::cuda::getCurrentCUDAStream());
}

void warp_causal_conv1d_commit(torch::Tensor saved_in, torch::Tensor conv_state, torch::Tensor n_acc_gpu) {
    launch_causal_conv1d_commit(saved_in.data_ptr(), conv_state.data_ptr(), n_acc_gpu.data_ptr<int>(),
                                conv_state.size(0), at::cuda::getCurrentCUDAStream());
}

void warp_deltanet_recurrent_step(torch::Tensor qkv_silu, torch::Tensor in_all, torch::Tensor beta_bias, torch::Tensor A_log,
                                  torch::Tensor dt_bias, torch::Tensor state, torch::Tensor core_out, bool write_state) {
    if (state.scalar_type() == torch::kBFloat16) {
        launch_deltanet_recurrent_step_bf16(qkv_silu.data_ptr(), in_all.data_ptr(), in_all.size(1),
                                            beta_bias.data_ptr<float>(), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
                                            state.data_ptr(), core_out.data_ptr(), qkv_silu.size(0), write_state ? 1 : 0,
                                            at::cuda::getCurrentCUDAStream());
    } else {
        launch_deltanet_recurrent_step(qkv_silu.data_ptr(), in_all.data_ptr(), in_all.size(1),
                                       beta_bias.data_ptr<float>(), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
                                       state.data_ptr<float>(), core_out.data_ptr(), qkv_silu.size(0), write_state ? 1 : 0,
                                       at::cuda::getCurrentCUDAStream());
    }
}

void warp_deltanet_commit_step(torch::Tensor qkv_silu, torch::Tensor in_all, torch::Tensor beta_bias, torch::Tensor A_log,
                               torch::Tensor dt_bias, torch::Tensor state, torch::Tensor n_acc_gpu) {
    launch_deltanet_commit_step(qkv_silu.data_ptr(), in_all.data_ptr(), in_all.size(1),
                                beta_bias.data_ptr<float>(), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
                                state.data_ptr<float>(), n_acc_gpu.data_ptr<int>(), at::cuda::getCurrentCUDAStream());
}

void warp_rmsnorm_gated(torch::Tensor core_out, torch::Tensor in_all, torch::Tensor norm_w, torch::Tensor out, double eps) {
    launch_rmsnorm_gated(core_out.data_ptr(), in_all.data_ptr(), in_all.size(1), norm_w.data_ptr<float>(),
                         out.data_ptr(), core_out.size(0), (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_qkv_rope_kvwrite_bf16(torch::Tensor qkv, torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor inv_freq,
                                torch::Tensor pos_gpu, torch::Tensor q_out, torch::Tensor gate_out, torch::Tensor k_cache,
                                torch::Tensor v_cache, torch::Tensor melt_k, torch::Tensor melt_v, double melt_g,
                                bool write_kv, double eps) {
    launch_qkv_rope_kvwrite_bf16(qkv.data_ptr(), q_norm_w.data_ptr<float>(), k_norm_w.data_ptr<float>(),
                                 inv_freq.data_ptr<float>(), pos_gpu.data_ptr<int>(), q_out.data_ptr(), gate_out.data_ptr(),
                                 k_cache.data_ptr(), v_cache.data_ptr(), melt_k.data_ptr(), melt_v.data_ptr(),
                                 (float)melt_g, qkv.size(0), write_kv ? 1 : 0, (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_qkv_rope_kvwrite_q8(torch::Tensor qkv, torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor inv_freq,
                              torch::Tensor pos_gpu, torch::Tensor q_out, torch::Tensor gate_out, torch::Tensor k_cache_q8,
                              torch::Tensor k_scale, torch::Tensor v_cache_q8, torch::Tensor v_scale, torch::Tensor melt_k,
                              torch::Tensor melt_v, double melt_g, bool write_kv, double eps) {
    launch_qkv_rope_kvwrite_q8(qkv.data_ptr(), q_norm_w.data_ptr<float>(), k_norm_w.data_ptr<float>(),
                               inv_freq.data_ptr<float>(), pos_gpu.data_ptr<int>(), q_out.data_ptr(), gate_out.data_ptr(),
                               k_cache_q8.data_ptr<int8_t>(), k_scale.data_ptr<float>(),
                               v_cache_q8.data_ptr<int8_t>(), v_scale.data_ptr<float>(),
                               melt_k.data_ptr(), melt_v.data_ptr(), (float)melt_g, qkv.size(0),
                               write_kv ? 1 : 0, (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_flash_decode_bf16(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor melt_k,
                            torch::Tensor melt_v, torch::Tensor gate, torch::Tensor pos_gpu, torch::Tensor partial_o,
                            torch::Tensor partial_m, torch::Tensor partial_l, torch::Tensor out, bool use_melt) {
    launch_flash_decode_bf16(q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), melt_k.data_ptr(), melt_v.data_ptr(),
                             gate.data_ptr(), pos_gpu.data_ptr<int>(), partial_o.data_ptr<float>(),
                             partial_m.data_ptr<float>(), partial_l.data_ptr<float>(), out.data_ptr(),
                             q.size(0), partial_m.size(2), use_melt ? 1 : 0, at::cuda::getCurrentCUDAStream());
}

void warp_flash_decode_q8(torch::Tensor q, torch::Tensor k_cache_q8, torch::Tensor k_scale, torch::Tensor v_cache_q8,
                          torch::Tensor v_scale, torch::Tensor melt_k, torch::Tensor melt_v, torch::Tensor gate,
                          torch::Tensor pos_gpu, torch::Tensor partial_o, torch::Tensor partial_m,
                          torch::Tensor partial_l, torch::Tensor out, bool use_melt) {
    launch_flash_decode_q8(q.data_ptr(), k_cache_q8.data_ptr<int8_t>(), k_scale.data_ptr<float>(),
                           v_cache_q8.data_ptr<int8_t>(), v_scale.data_ptr<float>(), melt_k.data_ptr(), melt_v.data_ptr(),
                           gate.data_ptr(), pos_gpu.data_ptr<int>(), partial_o.data_ptr<float>(),
                           partial_m.data_ptr<float>(), partial_l.data_ptr<float>(), out.data_ptr(),
                           q.size(0), partial_m.size(2), use_melt ? 1 : 0, at::cuda::getCurrentCUDAStream());
}

void warp_qkv_rope_kvwrite_q4(torch::Tensor qkv, torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor inv_freq,
                              torch::Tensor signs, torch::Tensor pos_gpu, torch::Tensor q_out, torch::Tensor gate_out,
                              torch::Tensor k_cache_q4, torch::Tensor k_scale, torch::Tensor v_cache_q4, torch::Tensor v_scale,
                              torch::Tensor melt_k, torch::Tensor melt_v, double melt_g, bool write_kv, double eps) {
    launch_qkv_rope_kvwrite_q4(qkv.data_ptr(), q_norm_w.data_ptr<float>(), k_norm_w.data_ptr<float>(),
                               inv_freq.data_ptr<float>(), signs.data_ptr<float>(), pos_gpu.data_ptr<int>(),
                               q_out.data_ptr(), gate_out.data_ptr(),
                               k_cache_q4.data_ptr<uint8_t>(), k_scale.data_ptr<float>(),
                               v_cache_q4.data_ptr<uint8_t>(), v_scale.data_ptr<float>(),
                               melt_k.data_ptr(), melt_v.data_ptr(), (float)melt_g, qkv.size(0),
                               write_kv ? 1 : 0, (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_flash_decode_q4(torch::Tensor q, torch::Tensor k_cache_q4, torch::Tensor k_scale, torch::Tensor v_cache_q4,
                          torch::Tensor v_scale, torch::Tensor melt_k, torch::Tensor melt_v, torch::Tensor gate,
                          torch::Tensor signs, torch::Tensor pos_gpu, torch::Tensor partial_o, torch::Tensor partial_m,
                          torch::Tensor partial_l, torch::Tensor out, bool use_melt) {
    launch_flash_decode_q4(q.data_ptr(), k_cache_q4.data_ptr<uint8_t>(), k_scale.data_ptr<float>(),
                           v_cache_q4.data_ptr<uint8_t>(), v_scale.data_ptr<float>(), melt_k.data_ptr(), melt_v.data_ptr(),
                           gate.data_ptr(), signs.data_ptr<float>(), pos_gpu.data_ptr<int>(), partial_o.data_ptr<float>(),
                           partial_m.data_ptr<float>(), partial_l.data_ptr<float>(), out.data_ptr(),
                           q.size(0), partial_m.size(2), use_melt ? 1 : 0, at::cuda::getCurrentCUDAStream());
}

void warp_fp8_gemv(torch::Tensor x, torch::Tensor w_fp8, torch::Tensor scale, torch::Tensor out) {
    launch_fp8_gemv(x.data_ptr(), (const uint8_t*)w_fp8.data_ptr(), scale.data_ptr<float>(), out.data_ptr(),
                    x.size(0), w_fp8.size(0), x.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_w4a16_gemv(torch::Tensor x, torch::Tensor w_packed, torch::Tensor scales, torch::Tensor out) {
    launch_w4a16_gemv(x.data_ptr(), w_packed.data_ptr<uint8_t>(), scales.data_ptr(), out.data_ptr(),
                      x.size(0), w_packed.size(0), x.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_commit_deltanet_batched(torch::Tensor saved_pre_conv, torch::Tensor conv_states, torch::Tensor saved_qkv_silu,
                                  torch::Tensor saved_ab, torch::Tensor all_beta_bias, torch::Tensor all_A_log,
                                  torch::Tensor all_dt_bias, torch::Tensor dn_states, torch::Tensor active_slots,
                                  torch::Tensor n_acc_gpu) {
    launch_commit_deltanet_batched(saved_pre_conv.data_ptr(), conv_states.data_ptr(), saved_qkv_silu.data_ptr(),
                                   saved_ab.data_ptr(), all_beta_bias.data_ptr<float>(), all_A_log.data_ptr<float>(),
                                   all_dt_bias.data_ptr<float>(), dn_states.data_ptr<float>(),
                                   active_slots.data_ptr<int>(), n_acc_gpu.data_ptr<int>(),
                                   active_slots.size(0), saved_pre_conv.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_overrefusal_project(torch::Tensor h, torch::Tensor u, double strength) {
    launch_overrefusal_project(h.data_ptr(), u.data_ptr<float>(), (float)strength,
                               h.numel() / h.size(-1), h.size(-1), at::cuda::getCurrentCUDAStream());
}

void warp_gpu_greedy_verify(torch::Tensor draft_ids, torch::Tensor target_pred_ids, torch::Tensor n_acc_out,
                            torch::Tensor out_tokens, torch::Tensor pos_gpu) {
    launch_gpu_greedy_verify(draft_ids.data_ptr<int64_t>(), target_pred_ids.data_ptr<int64_t>(),
                             n_acc_out.data_ptr<int>(), out_tokens.data_ptr<int64_t>(),
                             pos_gpu.data_ptr<int>(), draft_ids.size(0), at::cuda::getCurrentCUDAStream());
}

void warp_quant_fp8_rowwise(torch::Tensor x, torch::Tensor out_fp8, torch::Tensor scale_out) {
    launch_quant_fp8_rowwise(x.data_ptr(), (uint8_t*)out_fp8.data_ptr(), scale_out.data_ptr<float>(),
                             x.size(0), x.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_scale_2d_bf16(torch::Tensor src, torch::Tensor row_scale, torch::Tensor col_scale, torch::Tensor dst) {
    launch_scale_2d_bf16(src.data_ptr(), row_scale.data_ptr<float>(), col_scale.data_ptr<float>(), dst.data_ptr(),
                         src.size(0), src.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_w4a16_dequant_bf16(torch::Tensor w_packed, torch::Tensor scales, torch::Tensor out_bf16) {
    launch_w4a16_dequant_bf16(w_packed.data_ptr<uint8_t>(), scales.data_ptr(), out_bf16.data_ptr(),
                              w_packed.size(0), out_bf16.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_lora_fa_add_m1(torch::Tensor x, torch::Tensor lora_a, torch::Tensor lora_b, torch::Tensor res, double scale) {
    launch_lora_fa_add_m1(x.data_ptr(), lora_a.data_ptr(), lora_b.data_ptr(), res.data_ptr(), (float)scale,
                          (int)lora_a.size(0), (int)lora_b.size(1), (int)lora_a.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_w4a16_mlp_megakernel_m1(torch::Tensor attn_out, torch::Tensor cur_h, torch::Tensor post_norm_w,
                                  torch::Tensor w_gate_up, torch::Tensor s_gate_up,
                                  torch::Tensor w_down, torch::Tensor s_down,
                                  torch::Tensor norm_buf, torch::Tensor swiglu_buf, torch::Tensor bar, double eps) {
    launch_w4a16_mlp_megakernel_m1(
        attn_out.data_ptr(), cur_h.data_ptr(), post_norm_w.data_ptr<float>(),
        w_gate_up.data_ptr<uint8_t>(), s_gate_up.data_ptr(),
        w_down.data_ptr<uint8_t>(), s_down.data_ptr(),
        norm_buf.data_ptr(), swiglu_buf.data_ptr(), bar.data_ptr<int>(),
        (int)cur_h.size(-1), (int)swiglu_buf.size(-1), (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_w4a16_mlp_fused_m1(torch::Tensor attn_out, torch::Tensor cur_h, torch::Tensor post_norm_w,
                             torch::Tensor w_gate_up, torch::Tensor s_gate_up,
                             torch::Tensor w_down, torch::Tensor s_down,
                             torch::Tensor norm_buf, torch::Tensor swiglu_buf, double eps) {
    launch_w4a16_mlp_fused_m1(
        attn_out.data_ptr(), cur_h.data_ptr(), post_norm_w.data_ptr<float>(),
        w_gate_up.data_ptr<uint8_t>(), s_gate_up.data_ptr(),
        w_down.data_ptr<uint8_t>(), s_down.data_ptr(),
        norm_buf.data_ptr(), swiglu_buf.data_ptr(),
        (int)cur_h.size(-1), (int)swiglu_buf.size(-1), (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_w3a16_gemv_m1(torch::Tensor x, torch::Tensor w_packed, torch::Tensor scales, torch::Tensor col_scale, torch::Tensor out) {
    launch_w3a16_gemv_m1(x.data_ptr(), (const uint32_t*)w_packed.data_ptr(), scales.data_ptr(), col_scale.data_ptr(),
                         out.data_ptr(), (int)w_packed.size(0), (int)x.size(-1), at::cuda::getCurrentCUDAStream());
}

void warp_w3a16_dequant_bf16(torch::Tensor w_packed, torch::Tensor scales, torch::Tensor col_scale, torch::Tensor out_bf16) {
    launch_w3a16_dequant_bf16((const uint32_t*)w_packed.data_ptr(), scales.data_ptr(), col_scale.data_ptr(),
                              out_bf16.data_ptr(), (int)w_packed.size(0), (int)out_bf16.size(1), at::cuda::getCurrentCUDAStream());
}

void warp_w3a16_mlp_fused_m1(torch::Tensor attn_out, torch::Tensor cur_h, torch::Tensor post_norm_w,
                             torch::Tensor w_gate_up, torch::Tensor s_gate_up, torch::Tensor cs_gate_up,
                             torch::Tensor w_down, torch::Tensor s_down, torch::Tensor cs_down,
                             torch::Tensor norm_buf, torch::Tensor swiglu_buf, double eps) {
    launch_w3a16_mlp_fused_m1(
        attn_out.data_ptr(), cur_h.data_ptr(), post_norm_w.data_ptr<float>(),
        (const uint32_t*)w_gate_up.data_ptr(), s_gate_up.data_ptr(), cs_gate_up.data_ptr(),
        (const uint32_t*)w_down.data_ptr(), s_down.data_ptr(), cs_down.data_ptr(),
        norm_buf.data_ptr(), swiglu_buf.data_ptr(),
        (int)cur_h.size(-1), (int)swiglu_buf.size(-1), (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_causal_conv1d_silu_batch(torch::Tensor in_all, torch::Tensor conv_pool, torch::Tensor slot_ids,
                                   int dn_slot_idx, torch::Tensor conv_w, torch::Tensor qkv_out, bool update_state) {
    launch_causal_conv1d_silu_batch(
        in_all.data_ptr(), (int)in_all.size(1), conv_pool.data_ptr(), slot_ids.data_ptr<int>(),
        (int)conv_pool.size(1), dn_slot_idx, conv_w.data_ptr(), qkv_out.data_ptr(),
        (int)in_all.size(0), (int)conv_pool.size(2), update_state ? 1 : 0, at::cuda::getCurrentCUDAStream());
}

void warp_deltanet_recurrent_batch(torch::Tensor qkv_silu, torch::Tensor in_all,
                                   torch::Tensor beta_bias, torch::Tensor A_log, torch::Tensor dt_bias,
                                   torch::Tensor dn_pool, torch::Tensor slot_ids, int dn_slot_idx,
                                   torch::Tensor core_out, bool write_state) {
    if (dn_pool.scalar_type() == torch::kBFloat16) {
        launch_deltanet_recurrent_batch_bf16(
            qkv_silu.data_ptr(), in_all.data_ptr(), (int)in_all.size(1),
            beta_bias.data_ptr<float>(), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
            dn_pool.data_ptr(), slot_ids.data_ptr<int>(), (int)dn_pool.size(1), dn_slot_idx,
            core_out.data_ptr(), (int)qkv_silu.size(0), write_state ? 1 : 0, at::cuda::getCurrentCUDAStream());
    } else {
        launch_deltanet_recurrent_batch(
            qkv_silu.data_ptr(), in_all.data_ptr(), (int)in_all.size(1),
            beta_bias.data_ptr<float>(), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
            dn_pool.data_ptr<float>(), slot_ids.data_ptr<int>(), (int)dn_pool.size(1), dn_slot_idx,
            core_out.data_ptr(), (int)qkv_silu.size(0), write_state ? 1 : 0, at::cuda::getCurrentCUDAStream());
    }
}

void warp_qkv_rope_kvwrite_paged_q4(torch::Tensor qkv, torch::Tensor q_norm_w, torch::Tensor k_norm_w,
                                    torch::Tensor inv_freq, torch::Tensor signs, torch::Tensor pos_arr,
                                    torch::Tensor slot_ids, torch::Tensor block_tables, int f_slot,
                                    torch::Tensor q_out, torch::Tensor gate_out,
                                    torch::Tensor k_pool_q4, torch::Tensor k_scale_pool,
                                    torch::Tensor v_pool_q4, torch::Tensor v_scale_pool,
                                    torch::Tensor melt_k, torch::Tensor melt_v, double melt_g,
                                    bool write_kv, bool is_seq_prefill, double eps) {
    launch_qkv_rope_kvwrite_paged_q4(
        qkv.data_ptr(), q_norm_w.data_ptr<float>(), k_norm_w.data_ptr<float>(),
        inv_freq.data_ptr<float>(), signs.data_ptr<float>(), pos_arr.data_ptr<int>(),
        slot_ids.data_ptr<int>(), block_tables.data_ptr<int>(), (int)block_tables.size(1), f_slot,
        q_out.data_ptr(), gate_out.data_ptr(),
        k_pool_q4.data_ptr<uint8_t>(), k_scale_pool.data_ptr<float>(),
        v_pool_q4.data_ptr<uint8_t>(), v_scale_pool.data_ptr<float>(),
        melt_k.data_ptr(), melt_v.data_ptr(), (float)melt_g,
        (int)qkv.size(0), write_kv ? 1 : 0, is_seq_prefill ? 1 : 0, (float)eps,
        at::cuda::getCurrentCUDAStream());
}

void warp_flash_decode_paged_q4(torch::Tensor q, torch::Tensor k_pool_q4, torch::Tensor k_scale_pool,
                                torch::Tensor v_pool_q4, torch::Tensor v_scale_pool,
                                torch::Tensor melt_k, torch::Tensor melt_v, torch::Tensor gate,
                                torch::Tensor signs, torch::Tensor pos_arr, torch::Tensor slot_ids,
                                torch::Tensor block_tables, int f_slot,
                                torch::Tensor partial_o, torch::Tensor partial_m, torch::Tensor partial_l,
                                torch::Tensor out, bool use_melt) {
    launch_flash_decode_paged_q4(
        q.data_ptr(), k_pool_q4.data_ptr<uint8_t>(), k_scale_pool.data_ptr<float>(),
        v_pool_q4.data_ptr<uint8_t>(), v_scale_pool.data_ptr<float>(),
        melt_k.data_ptr(), melt_v.data_ptr(), gate.data_ptr(), signs.data_ptr<float>(),
        pos_arr.data_ptr<int>(), slot_ids.data_ptr<int>(), block_tables.data_ptr<int>(),
        (int)block_tables.size(1), f_slot,
        partial_o.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
        out.data_ptr(), (int)q.size(0), (int)partial_m.size(2), use_melt ? 1 : 0,
        at::cuda::getCurrentCUDAStream());
}

void warp_dequant_paged_q4_prefix(torch::Tensor k_pool_q4, torch::Tensor k_scale_pool,
                                  torch::Tensor v_pool_q4, torch::Tensor v_scale_pool,
                                  torch::Tensor block_tables, int seq, int f_slot,
                                  torch::Tensor k_out, torch::Tensor v_out) {
    launch_dequant_paged_q4_prefix(
        k_pool_q4.data_ptr<uint8_t>(), k_scale_pool.data_ptr<float>(),
        v_pool_q4.data_ptr<uint8_t>(), v_scale_pool.data_ptr<float>(),
        block_tables.data_ptr<int>(), seq, (int)block_tables.size(1), f_slot,
        k_out.data_ptr(), v_out.data_ptr(), (int)k_out.size(0), at::cuda::getCurrentCUDAStream());
}
void warp_qsa_prep_and_kvwrite_paged_q8(
    torch::Tensor q_idx_raw, torch::Tensor k_idx_raw, torch::Tensor hw_raw, torch::Tensor hw_bias,
    torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor q_pool, torch::Tensor inv_freq,
    torch::Tensor pos_arr, torch::Tensor slot_ids, torch::Tensor block_tables, int f_slot,
    torch::Tensor q_idx_out, torch::Tensor hw_out, torch::Tensor k_idx_cur,
    torch::Tensor k_idx_pool, torch::Tensor k_idx_scale_pool, bool write_kv, double eps
) {
    launch_qsa_prep_and_kvwrite_paged_q8(
        q_idx_raw.data_ptr(), k_idx_raw.data_ptr(), hw_raw.data_ptr(), hw_bias.data_ptr<float>(),
        q_norm_w.data_ptr(), k_norm_w.data_ptr(), q_pool.data_ptr<float>(), inv_freq.data_ptr<float>(),
        pos_arr.data_ptr<int>(), slot_ids.data_ptr<int>(), block_tables.data_ptr<int>(),
        (int)block_tables.size(1), f_slot,
        q_idx_out.data_ptr(), hw_out.data_ptr<float>(), k_idx_cur.data_ptr(),
        k_idx_pool.data_ptr<int8_t>(), k_idx_scale_pool.data_ptr<float>(),
        (int)q_idx_raw.size(0), write_kv ? 1 : 0, (float)eps, at::cuda::getCurrentCUDAStream());
}

void warp_qsa_indexer_score_paged_q8(
    torch::Tensor q_idx, torch::Tensor hw, torch::Tensor k_idx_pool, torch::Tensor k_idx_scale_pool,
    torch::Tensor pos_arr, torch::Tensor slot_ids, torch::Tensor block_tables, int f_slot,
    torch::Tensor scores_out, int sink_mblocks, int local_mblocks
) {
    launch_qsa_indexer_score_paged_q8(
        q_idx.data_ptr(), hw.data_ptr<float>(),
        k_idx_pool.data_ptr<int8_t>(), k_idx_scale_pool.data_ptr<float>(),
        pos_arr.data_ptr<int>(), slot_ids.data_ptr<int>(), block_tables.data_ptr<int>(),
        (int)block_tables.size(1), f_slot,
        scores_out.data_ptr<float>(), (int)q_idx.size(0), (int)scores_out.size(1),
        sink_mblocks, local_mblocks, at::cuda::getCurrentCUDAStream());
}

void warp_flash_decode_paged_q4_sparse(
    torch::Tensor q, torch::Tensor k_pool_q4, torch::Tensor k_scale_pool,
    torch::Tensor v_pool_q4, torch::Tensor v_scale_pool,
    torch::Tensor melt_k, torch::Tensor melt_v, torch::Tensor gate, torch::Tensor signs,
    torch::Tensor pos_arr, torch::Tensor slot_ids, torch::Tensor block_tables, int f_slot,
    torch::Tensor sel_mblocks,
    torch::Tensor partial_o, torch::Tensor partial_m, torch::Tensor partial_l,
    torch::Tensor out, bool use_melt
) {
    launch_flash_decode_paged_q4_sparse(
        q.data_ptr(), k_pool_q4.data_ptr<uint8_t>(), k_scale_pool.data_ptr<float>(),
        v_pool_q4.data_ptr<uint8_t>(), v_scale_pool.data_ptr<float>(),
        melt_k.data_ptr(), melt_v.data_ptr(), gate.data_ptr(), signs.data_ptr<float>(),
        pos_arr.data_ptr<int>(), slot_ids.data_ptr<int>(), block_tables.data_ptr<int>(),
        (int)block_tables.size(1), f_slot,
        sel_mblocks.data_ptr<int>(), (int)sel_mblocks.size(1),
        partial_o.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
        out.data_ptr(), (int)q.size(0), (int)partial_m.size(2), use_melt ? 1 : 0,
        at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_zero", &warp_rmsnorm_zero);
    m.def("rmsnorm_std", &warp_rmsnorm_std);
    m.def("add_rmsnorm_zero", &warp_add_rmsnorm_zero);
    m.def("swiglu", &warp_swiglu);
    m.def("causal_conv1d_silu_step", &warp_causal_conv1d_silu_step);
    m.def("causal_conv1d_commit", &warp_causal_conv1d_commit);
    m.def("deltanet_recurrent_step", &warp_deltanet_recurrent_step);
    m.def("deltanet_commit_step", &warp_deltanet_commit_step);
    m.def("rmsnorm_gated", &warp_rmsnorm_gated);
    m.def("qkv_rope_kvwrite_bf16", &warp_qkv_rope_kvwrite_bf16);
    m.def("qkv_rope_kvwrite_q8", &warp_qkv_rope_kvwrite_q8);
    m.def("qkv_rope_kvwrite_q4", &warp_qkv_rope_kvwrite_q4);
    m.def("flash_decode_bf16", &warp_flash_decode_bf16);
    m.def("flash_decode_q8", &warp_flash_decode_q8);
    m.def("flash_decode_q4", &warp_flash_decode_q4);
    m.def("fp8_gemv", &warp_fp8_gemv);
    m.def("w4a16_gemv", &warp_w4a16_gemv);
    m.def("overrefusal_project", &warp_overrefusal_project);
    m.def("gpu_greedy_verify", &warp_gpu_greedy_verify);
    m.def("quant_fp8_rowwise", &warp_quant_fp8_rowwise);
    m.def("scale_2d_bf16", &warp_scale_2d_bf16);
    m.def("w4a16_dequant_bf16", &warp_w4a16_dequant_bf16);
    m.def("commit_deltanet_batched", &warp_commit_deltanet_batched);
    m.def("lora_fa_add_m1", &warp_lora_fa_add_m1);
    m.def("w4a16_mlp_megakernel_m1", &warp_w4a16_mlp_megakernel_m1);
    m.def("w4a16_mlp_fused_m1", &warp_w4a16_mlp_fused_m1);
    m.def("w3a16_gemv_m1", &warp_w3a16_gemv_m1);
    m.def("w3a16_dequant_bf16", &warp_w3a16_dequant_bf16);
    m.def("w3a16_mlp_fused_m1", &warp_w3a16_mlp_fused_m1);
    m.def("causal_conv1d_silu_batch", &warp_causal_conv1d_silu_batch);
    m.def("deltanet_recurrent_batch", &warp_deltanet_recurrent_batch);
    m.def("qkv_rope_kvwrite_paged_q4", &warp_qkv_rope_kvwrite_paged_q4);
    m.def("flash_decode_paged_q4", &warp_flash_decode_paged_q4);
    m.def("dequant_paged_q4_prefix", &warp_dequant_paged_q4_prefix);
    m.def("qsa_prep_and_kvwrite_paged_q8", &warp_qsa_prep_and_kvwrite_paged_q8);
    m.def("qsa_indexer_score_paged_q8", &warp_qsa_indexer_score_paged_q8);
    m.def("flash_decode_paged_q4_sparse", &warp_flash_decode_paged_q4_sparse);
}
