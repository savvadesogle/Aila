#include "MuseGlimmerBnb4Backend.hpp"
#include "../ops/MuseGlimmerL0Ops.hpp"
#include "../utils/EnvUtils.hpp"

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

inline void l0_check(ze_result_t res, const char* what) {
    if (res != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string("MuseGlimmer L0Decode error at ") + what +
                                 " (ze_result=" + std::to_string(static_cast<int>(res)) + ")");
    }
}

inline void l0_barrier(ze_command_list_handle_t cl, ze_event_handle_t signal_ev = nullptr) {
    l0_check(zeCommandListAppendBarrier(cl, signal_ev, 0, nullptr), "zeCommandListAppendBarrier");
}

bool bnb4_proj_l0_eligible(const Projection& proj) {
    if (!proj.Valid() || proj.HasLora() || !proj.IsNf4()) return false;
    const Bnb4BitLinear* lin = proj.AsNf4();
    if (!lin || !lin->supports_decode_graph()) return false;
    if (!lin->packed_weight_tensor() || !lin->packed_weight_tensor()->valid()) return false;
    if (!lin->has_valid_absmax()) return false;
    if (lin->blocksize() != 64 || lin->in_features() <= 0 || (lin->in_features() % 64) != 0) return false;
    if (!lin->is_standard_nf4_qmap() &&
        (!lin->quant_map_tensor() || !lin->quant_map_tensor()->valid())) {
        return false;
    }
    return true;
}

bool int4_proj_l0_eligible(const MuseGlimmerLayer::Int4SymProj& p) {
    if (!p.valid()) return false;
    if (p.group_size != 64 || p.in_features <= 0 || (p.in_features % 256) != 0) return false;
    return true;
}

// Resolve the dense BF16 lm_head weight the same way Linear::forward's GEMV
// fast path does: the pre-transposed gemv_weight_ when valid, otherwise the
// zero-copy NT weight_ when the Linear was not preprocessed. Null when the
// bf16 GEMV path is unavailable (disabled, shape/dtype mismatch, or the
// in_features % 8 == 0 precondition of Linear::forward is not met).
const Tensor* dense_lm_head_gemv_weight(const Linear& lm_head, int vocab_size,
                                        int hidden_size) {
    if (!lm_head.enable_bf16_gemv() || (hidden_size % 8) != 0) return nullptr;
    if (lm_head.gemv_weight().valid()) return &lm_head.gemv_weight();
    if (lm_head.preprocessed()) return nullptr;
    const Tensor* weight = lm_head.weight();
    if (weight && weight->valid() && weight->dtype() == aila::DType::bf16 &&
        weight->ndim() == 2 && weight->shape(0) == vocab_size &&
        weight->shape(1) == hidden_size) {
        return weight;
    }
    return nullptr;
}

void append_int4_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                         const MuseGlimmerLayer::Int4SymProj& p, void* x_ptr, void* y_ptr) {
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
        p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, p.in_features, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, p.out_features, aurex::DType::BF16);
    aurex::detail::append_gemv_int4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, p.group_size);
}

void append_int4_gate_up_swiglu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   const MuseGlimmerLayer::Int4SymProj& p, void* x_ptr,
                                   void* y_ptr, int ff_dim) {
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
        p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, p.in_features, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16);
    aurex::detail::append_gemv_int4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, p.group_size);
}

void append_bnb4_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                         const Bnb4BitLinear& lin, void* x_ptr, void* y_ptr) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.blocksize();
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.active_absmax_data()), N, K / gs,
        lin.has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, N, aurex::DType::BF16);
    if (lin.is_standard_nf4_qmap()) {
        aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

void append_bnb4_gate_up_swiglu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   const Bnb4BitLinear& lin, void* x_ptr, void* y_ptr,
                                   int ff_dim) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.blocksize();
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.active_absmax_data()), N, K / gs,
        lin.has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16);
    if (lin.is_standard_nf4_qmap()) {
        aurex::detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

} // namespace

struct MuseGlimmerBnb4Backend::L0DecodePlan {
    aurex::Context* actx = nullptr;
    ze_command_list_handle_t cl = nullptr;
    ze_event_pool_handle_t ev_pool = nullptr;
    ze_event_handle_t ev_done = nullptr;

    aurex::GraphControl* d_ctrl = nullptr;
    aurex::GraphControl* h_ctrl = nullptr;
    bf16* h_embed_row = nullptr;
    int32_t* d_token_id = nullptr;
    int32_t* h_token_id = nullptr;
    float* attn_partials = nullptr;
    int32_t* d_argmax_scratch = nullptr;
    aurex::ArgmaxMarginResult* d_argmax_out = nullptr;
    aurex::ArgmaxMarginResult* h_argmax_out = nullptr;
    bool head_argmax_enabled = false;
    void* relay_in_host = nullptr;
    void* relay_out_host = nullptr;
    void* relay_in_dev = nullptr;
    void* relay_out_dev = nullptr;
    std::size_t relay_bytes = 0;

    bool input_is_hidden = false;
    bool emit_logits = false;
    bool host_embed = false;
    size_t embed_row_bytes = 0;
    // Backend policy epoch this command list was compiled under. The closed
    // list bakes in the per-projection kernel form picked from the execution
    // policy, so a policy change must retire it instead of replaying it.
    uint64_t policy_epoch = 0;

    // Key pointers used to detect reallocation / invalidation.
    const void* key_hidden = nullptr;
    const void* key_normed = nullptr;
    const void* key_qkv = nullptr;
    const void* key_attn_gate = nullptr;
    const void* key_attn_out = nullptr;
    const void* key_proj_out = nullptr;
    const void* key_gate = nullptr;
    const void* key_logits = nullptr;
    const void* key_k0 = nullptr;
    const void* key_v0 = nullptr;

    ~L0DecodePlan() {
        if (actx && actx->ze_compute_queue() && ev_done) {
            try {
                (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
            } catch (...) {}
        }
        if (cl) { zeCommandListDestroy(cl); cl = nullptr; }
        if (ev_done) { zeEventDestroy(ev_done); ev_done = nullptr; }
        if (ev_pool) { zeEventPoolDestroy(ev_pool); ev_pool = nullptr; }
        if (actx && actx->ze_context()) {
            auto zctx = actx->ze_context();
            if (d_ctrl) { zeMemFree(zctx, d_ctrl); d_ctrl = nullptr; }
            if (h_ctrl) { zeMemFree(zctx, h_ctrl); h_ctrl = nullptr; }
            if (h_embed_row) { zeMemFree(zctx, h_embed_row); h_embed_row = nullptr; }
            if (d_token_id) { zeMemFree(zctx, d_token_id); d_token_id = nullptr; }
            if (h_token_id) { zeMemFree(zctx, h_token_id); h_token_id = nullptr; }
            if (attn_partials) { zeMemFree(zctx, attn_partials); attn_partials = nullptr; }
            if (d_argmax_scratch) { zeMemFree(zctx, d_argmax_scratch); d_argmax_scratch = nullptr; }
            if (d_argmax_out) { zeMemFree(zctx, d_argmax_out); d_argmax_out = nullptr; }
            if (h_argmax_out) { zeMemFree(zctx, h_argmax_out); h_argmax_out = nullptr; }
        }
    }
};

void MuseGlimmerBnb4Backend::L0DecodePlanDeleter::operator()(L0DecodePlan* p) const noexcept {
    delete p;
}

void MuseGlimmerBnb4Backend::InvalidateL0DecodePlan(Session& session) noexcept {
    session.l0_plan_.reset();
}

void MuseGlimmerBnb4Backend::Session::DestroyL0Plan() noexcept {
    l0_plan_.reset();
}

bool MuseGlimmerBnb4Backend::CanUseL0DecodeStage(bool input_is_hidden, bool emit_logits) const {
    static const bool s_enabled = aila::env::read_flag("AILA_MUSE_DECODE_GRAPH", true);
    if (!s_enabled) return false;
    const int head_dim = cfg_.head_dim;
    if (head_dim != 32 && head_dim != 64 && head_dim != 128 && head_dim != 256) return false;
    if (cfg_.num_attention_heads <= 0 || cfg_.num_key_value_heads <= 0 ||
        (cfg_.num_attention_heads % cfg_.num_key_value_heads) != 0) {
        return false;
    }
    if (!input_is_hidden) {
        if (!stage_cfg_.is_first_stage()) return false;
        if (!embed_host_.valid() && !embed_weight_) return false;
        if (embed_host_.valid() && !embed_host_ids_) return false;
    }
    const bool want_head = stage_cfg_.is_last_stage() && emit_logits;
    if (want_head) {
        if (!final_norm_weight_) return false;
        if (lm_head_nf4_enabled_) {
            if (!lm_head_nf4_weight_.valid() || !lm_head_nf4_absmax_.valid()) return false;
        } else if (lm_head_q8_enabled_) {
            if (!lm_head_q8_weight_.valid() || !lm_head_q8_scale_.valid()) return false;
        } else {
            if (!dense_lm_head_gemv_weight(lm_head_, cfg_.vocab_size, hidden_size_)) return false;
        }
    }
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    if (l_end <= l_begin) return false;
    for (int i = l_begin; i < l_end; ++i) {
        const auto& layer = layers_[static_cast<size_t>(i)];
        if (!layer.input_ln_weight || !layer.pre_ff_ln_weight ||
            !layer.post_attn_ln_weight || !layer.post_ff_ln_weight ||
            !layer.q_norm_weight || !layer.k_norm_weight) {
            return false;
        }
        if (is_int4sym_) {
            if (!int4_proj_l0_eligible(layer.int4_qkv_proj) ||
                !int4_proj_l0_eligible(layer.int4_attn_gate_proj) ||
                !int4_proj_l0_eligible(layer.int4_o_proj) ||
                !int4_proj_l0_eligible(layer.int4_gate_up_proj) ||
                !int4_proj_l0_eligible(layer.int4_down_proj)) {
                return false;
            }
        } else if (!bnb4_proj_l0_eligible(layer.qkv_proj) ||
                   !bnb4_proj_l0_eligible(layer.attn_gate_proj) ||
                   !bnb4_proj_l0_eligible(layer.o_proj) ||
                   !bnb4_proj_l0_eligible(layer.gate_up_proj) ||
                   !bnb4_proj_l0_eligible(layer.down_proj)) {
            return false;
        }
    }
    return true;
}

bool MuseGlimmerBnb4Backend::BuildL0DecodePlan(Context& ctx, Session& session,
                                               bool input_is_hidden, bool emit_logits,
                                               const L0DecodeRelay* relay) {
    auto& actx = ctx.aurex();
    if (!actx.ze_compute_queue() || !actx.ze_context() || !actx.ze_device()) return false;

    auto plan = std::unique_ptr<L0DecodePlan, L0DecodePlanDeleter>(new L0DecodePlan());
    plan->actx = &actx;
    plan->input_is_hidden = input_is_hidden;
    plan->emit_logits = emit_logits;
    plan->policy_epoch = policy_epoch_;
    plan->host_embed = (!input_is_hidden && embed_host_.valid());
    plan->embed_row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);

    auto zctx = actx.ze_context();
    auto zdev = actx.ze_device();

    auto alloc_dev = [&](size_t bytes) -> void* {
        ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        void* p = nullptr;
        l0_check(zeMemAllocDevice(zctx, &dd, bytes, 64, zdev, &p), "zeMemAllocDevice");
        return p;
    };
    auto alloc_host = [&](size_t bytes) -> void* {
        ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        void* p = nullptr;
        l0_check(zeMemAllocHost(zctx, &hd, bytes, 64, &p), "zeMemAllocHost");
        return p;
    };

    plan->d_ctrl = static_cast<aurex::GraphControl*>(alloc_dev(sizeof(aurex::GraphControl)));
    plan->h_ctrl = static_cast<aurex::GraphControl*>(alloc_host(sizeof(aurex::GraphControl)));
    std::memset(plan->h_ctrl, 0, sizeof(aurex::GraphControl));

    if (!input_is_hidden) {
        if (plan->host_embed) {
            plan->h_embed_row = static_cast<bf16*>(alloc_host(plan->embed_row_bytes));
        } else {
            plan->d_token_id = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
            plan->h_token_id = static_cast<int32_t*>(alloc_host(sizeof(int32_t)));
            *plan->h_token_id = 0;
        }
    }

    ze_event_pool_desc_t epd{
        ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
    l0_check(zeEventPoolCreate(zctx, &epd, 1, &zdev, &plan->ev_pool), "zeEventPoolCreate");
    ze_event_desc_t ed{
        ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
    l0_check(zeEventCreate(plan->ev_pool, &ed, &plan->ev_done), "zeEventCreate");

    ze_command_list_desc_t cld{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
    l0_check(zeCommandListCreate(zctx, zdev, &cld, &plan->cl), "zeCommandListCreate");
    ze_command_list_handle_t cl = plan->cl;

    const int H = hidden_size_;
    const int FF = ff_dim_;
    const int V = cfg_.vocab_size;
    const int headDim = cfg_.head_dim;
    const int nHeads = cfg_.num_attention_heads;
    const int nKv = cfg_.num_key_value_heads;
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    const bool want_head = stage_cfg_.is_last_stage() && emit_logits;
    const bool attn_split = aila::env::read_flag("AILA_MUSE_ATTN_GQA_SPLIT", true);
    if (attn_split && headDim == 128 && nKv > 0 && (nHeads % nKv) == 0 &&
        (nHeads / nKv) == ops::kMuseAttnGqaSplitK) {
        plan->attn_partials = static_cast<float*>(
            alloc_dev(ops::muse_attn_ring_split_partials_bytes(nHeads, headDim)));
    }

    bf16* hidden_ptr = buf_.hidden.data_as<bf16>();
    bf16* normed_ptr = buf_.normed.data_as<bf16>();
    bf16* qkv_ptr = buf_.qkv.data_as<bf16>();
    bf16* q_ptr = qkv_ptr;
    bf16* k_ptr = qkv_ptr + q_dim_;
    bf16* v_ptr = qkv_ptr + q_dim_ + kv_dim_;
    bf16* attn_gate_ptr = buf_.attn_gate.data_as<bf16>();
    bf16* attn_out_ptr = buf_.attn_out.data_as<bf16>();
    bf16* proj_out_ptr = buf_.proj_out.data_as<bf16>();
    bf16* gate_ptr = buf_.gate.data_as<bf16>();
    bf16* logits_ptr = buf_.logits.data_as<bf16>();

    plan->key_hidden = hidden_ptr;
    plan->key_normed = normed_ptr;
    plan->key_qkv = qkv_ptr;
    plan->key_attn_gate = attn_gate_ptr;
    plan->key_attn_out = attn_out_ptr;
    plan->key_proj_out = proj_out_ptr;
    plan->key_gate = gate_ptr;
    plan->key_logits = logits_ptr;
    plan->key_k0 = session.kv(0).k.data();
    plan->key_v0 = session.kv(0).v.data();
    plan->relay_in_host = (relay && relay->in_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    plan->relay_out_host = (relay && relay->out_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    plan->relay_in_dev = plan->relay_in_host ? relay->in_hidden_dev : nullptr;
    plan->relay_out_dev = plan->relay_out_host ? relay->out_hidden_dev : nullptr;
    plan->relay_bytes = (plan->relay_in_host || plan->relay_out_host) ? relay->bytes : 0;

    // 0. Optional baked PP relay H2D (follower stage) + per-step control block.
    if (plan->relay_in_host && plan->relay_in_dev && plan->relay_bytes > 0) {
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->relay_in_dev, plan->relay_in_host, plan->relay_bytes,
                     nullptr, 0, nullptr),
                 "relay H2D");
    }
    l0_check(zeCommandListAppendMemoryCopy(
                 cl, plan->d_ctrl, plan->h_ctrl, sizeof(aurex::GraphControl), nullptr, 0, nullptr),
             "copy d_ctrl");
    if (!input_is_hidden) {
        if (plan->host_embed) {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, normed_ptr, plan->h_embed_row, plan->embed_row_bytes, nullptr, 0, nullptr),
                     "copy h_embed_row");
            l0_barrier(cl);
        } else {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan->d_token_id, plan->h_token_id, sizeof(int32_t), nullptr, 0, nullptr),
                     "copy d_token_id");
            l0_barrier(cl);
            ops::append_muse_embed_lookup_bf16_l0(
                actx, cl, embed_weight_->data_as<bf16>(), plan->d_token_id, normed_ptr, V, H);
            l0_barrier(cl);
        }
        ops::append_muse_rms_norm_bf16_l0(
            actx, cl, normed_ptr, nullptr, hidden_ptr, H, cfg_.rms_norm_eps);
    }
    l0_barrier(cl);

    // 1. All owned decoder layers in one closed command list.
    //    Fuse post_norm_residual + the next RMSNorm across every sublayer and
    //    layer boundary (saves ~102 launches + barriers per token on 52 layers).
    const auto& first_layer = layers_[static_cast<size_t>(l_begin)];
    ops::append_muse_rms_norm_bf16_l0(
        actx, cl, hidden_ptr, first_layer.input_ln_weight->data_as<bf16>(),
        normed_ptr, H, cfg_.rms_norm_eps);
    l0_barrier(cl);

    for (int i = l_begin; i < l_end; ++i) {
        const auto& layer = layers_[static_cast<size_t>(i)];
        const int local_idx = i - l_begin;
        auto& kvLayer = session.kv(static_cast<std::size_t>(local_idx));
        bf16* k_cache = kvLayer.k.data_as<bf16>();
        bf16* v_cache = kvLayer.v.data_as<bf16>();
        const int ring_rows = kvLayer.rows;
        const int window = layer.sliding ? cfg_.sliding_window : 0;

        // QKV and attention output gate share the same normalized input — no barrier between them!
        if (layer.int4_qkv_proj.valid()) {
            append_int4_gemv_l0(actx, cl, layer.int4_qkv_proj, normed_ptr, qkv_ptr);
            append_int4_gemv_l0(actx, cl, layer.int4_attn_gate_proj, normed_ptr, attn_gate_ptr);
        } else {
            append_bnb4_gemv_l0(actx, cl, *layer.qkv_proj.AsNf4(), normed_ptr, qkv_ptr);
            append_bnb4_gemv_l0(actx, cl, *layer.attn_gate_proj.AsNf4(), normed_ptr, attn_gate_ptr);
        }
        l0_barrier(cl);

        // Weightless QK norm (q_norm already folds 3.87) + optional RoPE + KV cache write.
        ops::append_muse_decode_prepare_qkv_ctrl_l0(
            actx, cl, q_ptr, k_ptr, v_ptr,
            layer.q_norm_weight->data_as<bf16>(),
            layer.k_norm_weight->data_as<bf16>(),
            k_cache, v_cache, plan->d_ctrl,
            nHeads, nKv, headDim, ring_rows, kvLayer.ring,
            cfg_.rms_norm_eps, layer.ropeTheta);
        l0_barrier(cl);

        // Barrier-free 32xSG16 direct ring/linear SDPA with fused sigmoid gate.
        ops::append_muse_attention_decode_ring_ctrl_l0(
            actx, cl, q_ptr, k_cache, v_cache, attn_out_ptr, attn_gate_ptr,
            plan->attn_partials, plan->d_ctrl, nHeads, nKv, headDim, ring_rows, window);
        l0_barrier(cl);

        // o_proj + fused (post-attention norm residual + pre-FFN RMSNorm).
        if (layer.int4_o_proj.valid()) {
            append_int4_gemv_l0(actx, cl, layer.int4_o_proj, attn_out_ptr, proj_out_ptr);
        } else {
            append_bnb4_gemv_l0(actx, cl, *layer.o_proj.AsNf4(), attn_out_ptr, proj_out_ptr);
        }
        l0_barrier(cl);
        ops::append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
            actx, cl, hidden_ptr, proj_out_ptr,
            layer.post_attn_ln_weight->data_as<bf16>(),
            layer.pre_ff_ln_weight->data_as<bf16>(),
            normed_ptr, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
        l0_barrier(cl);

        // Fused gate_up+SwiGLU -> down_proj -> fused post-FFN norm residual (+ next norm).
        if (layer.int4_gate_up_proj.valid()) {
            append_int4_gate_up_swiglu_l0(actx, cl, layer.int4_gate_up_proj, normed_ptr, gate_ptr, FF);
        } else {
            append_bnb4_gate_up_swiglu_l0(actx, cl, *layer.gate_up_proj.AsNf4(), normed_ptr, gate_ptr, FF);
        }
        l0_barrier(cl);
        if (layer.int4_down_proj.valid()) {
            append_int4_gemv_l0(actx, cl, layer.int4_down_proj, gate_ptr, proj_out_ptr);
        } else {
            append_bnb4_gemv_l0(actx, cl, *layer.down_proj.AsNf4(), gate_ptr, proj_out_ptr);
        }
        l0_barrier(cl);
        if (i + 1 < l_end) {
            const auto& next_layer = layers_[static_cast<size_t>(i + 1)];
            ops::append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
                actx, cl, hidden_ptr, proj_out_ptr,
                layer.post_ff_ln_weight->data_as<bf16>(),
                next_layer.input_ln_weight->data_as<bf16>(),
                normed_ptr, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
            l0_barrier(cl);
        } else if (want_head) {
            ops::append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
                actx, cl, hidden_ptr, proj_out_ptr,
                layer.post_ff_ln_weight->data_as<bf16>(),
                final_norm_weight_->data_as<bf16>(),
                normed_ptr, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
            l0_barrier(cl);
        } else {
            ops::append_muse_post_norm_residual_bf16_l0(
                actx, cl, hidden_ptr, proj_out_ptr,
                layer.post_ff_ln_weight->data_as<bf16>(), H, cfg_.post_norm_eps);
        }
    }

    // 2. Last-stage LM Head + fused BF16 logits epilogue (final RMSNorm already fused above).
    if (want_head) {
        if (lm_head_nf4_enabled_) {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_nf4_weight_.data(), V, H / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_nf4_absmax_.data(), V, H / 64,
                lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_1d(normed_ptr, H, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_1d(logits_ptr, V, aurex::DType::BF16);
            aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
        } else if (lm_head_q8_enabled_) {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_q8_weight_.data(), V, H, aurex::DType::I8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_q8_scale_.data(), V, H / 64,
                lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(normed_ptr, 1, H, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(logits_ptr, 1, V, aurex::DType::BF16);
            aurex::detail::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64);
        } else {
            const Tensor* lm_head_weight =
                dense_lm_head_gemv_weight(lm_head_, V, H);
            if (!lm_head_weight) return false;
            const auto w_v = aurex::TensorView::make_2d(
                const_cast<void*>(lm_head_weight->data()), V, H, aurex::DType::BF16);
            const auto x_v = aurex::TensorView::make_1d(normed_ptr, H, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_1d(logits_ptr, V, aurex::DType::BF16);
            aurex::detail::append_gemv_bf16_l0(actx, cl, w_v, x_v, y_v);
        }
        l0_barrier(cl);
        ops::append_muse_logits_scale_softcap_bf16_l0(
            actx, cl, logits_ptr, static_cast<int64_t>(V),
            cfg_.output_multiplier, cfg_.final_logit_softcapping);
        const bool want_argmax = aila::env::read_flag("AILA_MUSE_L0_HEAD_ARGMAX", true);
        if (want_argmax) {
            // 5 * kArgmaxGroups (5 * 64 = 320 int32s) in Aurex hybrid_decode_ops.cpp.
            plan->d_argmax_scratch = static_cast<int32_t*>(alloc_dev(320 * sizeof(int32_t)));
            plan->d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
                alloc_dev(sizeof(aurex::ArgmaxMarginResult)));
            plan->h_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
                alloc_host(sizeof(aurex::ArgmaxMarginResult)));
            std::memset(plan->h_argmax_out, 0, sizeof(aurex::ArgmaxMarginResult));
            plan->head_argmax_enabled = true;
            l0_barrier(cl);
            aurex::detail::append_argmax_margin_rows_bf16_l0(
                actx, cl, logits_ptr, plan->d_argmax_scratch,
                plan->d_argmax_out, plan->h_argmax_out, /*rows=*/1, V);
        }
    }

    if (plan->relay_out_host && plan->relay_out_dev && plan->relay_bytes > 0) {
        l0_barrier(cl);
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->relay_out_host, plan->relay_out_dev, plan->relay_bytes,
                     nullptr, 0, nullptr),
                 "relay D2H");
    }

    l0_barrier(cl, plan->ev_done);
    l0_check(zeCommandListClose(cl), "zeCommandListClose");
    session.l0_plan_ = std::move(plan);
    ++session.l0PlanCompileCount_;

    AILA_LOG_INFO("[MuseGlimmer L0Decode] compiled stage layers=[%d,%d) input_hidden=%d emit_logits=%d "
                   "host_embed=%d head=%s relay_in=%d relay_out=%d argmax=%d",
                   l_begin, l_end, input_is_hidden ? 1 : 0, emit_logits ? 1 : 0,
                   (!input_is_hidden && embed_host_.valid()) ? 1 : 0,
                   lm_head_nf4_enabled_ ? "nf4" : (lm_head_q8_enabled_ ? "q8" : "bf16"),
                   session.l0_plan_->relay_in_host ? 1 : 0,
                   session.l0_plan_->relay_out_host ? 1 : 0,
                   session.l0_plan_->head_argmax_enabled ? 1 : 0);
    return true;
}

bool MuseGlimmerBnb4Backend::TryForwardL0DecodeStage(Context& ctx, Session& session,
                                                     const int* token_ids_device,
                                                     bool input_is_hidden, bool emit_logits,
                                                     int start_pos,
                                                     const int* host_token_ids,
                                                     const L0DecodeRelay* relay) {
    if (!CanUseL0DecodeStage(input_is_hidden, emit_logits)) return false;

    void* const want_relay_in_host = (relay && relay->in_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    void* const want_relay_out_host = (relay && relay->out_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    void* const want_relay_in_dev = want_relay_in_host ? relay->in_hidden_dev : nullptr;
    void* const want_relay_out_dev = want_relay_out_host ? relay->out_hidden_dev : nullptr;
    const std::size_t want_relay_bytes = (want_relay_in_host || want_relay_out_host) ? relay->bytes : 0;

    const bool want_head_argmax =
        emit_logits && stage_cfg_.is_last_stage() &&
        aila::env::read_flag("AILA_MUSE_L0_HEAD_ARGMAX", true);

    auto& actx = ctx.aurex();
    const bool need_rebuild =
        !session.l0_plan_ ||
        session.l0_plan_->actx != &actx ||
        session.l0_plan_->input_is_hidden != input_is_hidden ||
        session.l0_plan_->emit_logits != emit_logits ||
        session.l0_plan_->head_argmax_enabled != want_head_argmax ||
        session.l0_plan_->policy_epoch != policy_epoch_ ||
        session.l0_plan_->key_hidden != buf_.hidden.data() ||
        session.l0_plan_->key_normed != buf_.normed.data() ||
        session.l0_plan_->key_qkv != buf_.qkv.data() ||
        session.l0_plan_->key_attn_gate != buf_.attn_gate.data() ||
        session.l0_plan_->key_attn_out != buf_.attn_out.data() ||
        session.l0_plan_->key_proj_out != buf_.proj_out.data() ||
        session.l0_plan_->key_gate != buf_.gate.data() ||
        session.l0_plan_->key_logits != buf_.logits.data() ||
        session.l0_plan_->key_k0 != session.kv(0).k.data() ||
        session.l0_plan_->key_v0 != session.kv(0).v.data() ||
        session.l0_plan_->relay_in_host != want_relay_in_host ||
        session.l0_plan_->relay_out_host != want_relay_out_host ||
        session.l0_plan_->relay_in_dev != want_relay_in_dev ||
        session.l0_plan_->relay_out_dev != want_relay_out_dev ||
        session.l0_plan_->relay_bytes != want_relay_bytes;

    if (need_rebuild) {
        session.l0_plan_.reset();
        try {
            if (!BuildL0DecodePlan(ctx, session, input_is_hidden, emit_logits, relay)) {
                return false;
            }
        } catch (const std::exception& e) {
            AILA_LOG_WARN("[MuseGlimmer L0Decode] build failed; falling back to eager: %s", e.what());
            session.l0_plan_.reset();
            return false;
        }
    }

    auto& plan = *session.l0_plan_;
    plan.h_ctrl->step = start_pos;
    plan.h_ctrl->seq_len = start_pos + 1;

    bool drained_sycl = false;
    if (!input_is_hidden) {
        int32_t tok = 0;
        if (host_token_ids != nullptr) {
            tok = host_token_ids[0];
            ctx.clear_cached_device_token();
        } else if (!ctx.consume_cached_device_token(token_ids_device, &tok)) {
            ctx.memcpy_d2h(&tok, token_ids_device, sizeof(int32_t));
            drained_sycl = true;
        }
        if (plan.host_embed) {
            const int64_t vocab_rows = embed_host_.shape[0];
            if (tok < 0 || tok >= vocab_rows) {
                throw std::runtime_error("MuseGlimmerBnb4Backend: token id " +
                                         std::to_string(tok) + " outside embedding table");
            }
            std::memcpy(plan.h_embed_row,
                        embed_host_.ptr + static_cast<size_t>(tok) * plan.embed_row_bytes,
                        plan.embed_row_bytes);
        } else {
            *plan.h_token_id = tok;
        }
    }

    // Context::synchronize() drains only ctx.queue(), never ze_compute_queue;
    // drain once whenever SYCL work touched this backend since the last L0 replay.
    if (sycl_dirty_ && !drained_sycl) {
        ctx.synchronize();
    }
    sycl_dirty_ = false;

    l0_check(zeEventHostReset(plan.ev_done), "zeEventHostReset");
    ze_command_queue_handle_t comp_q = actx.ze_compute_queue();
    l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.cl, nullptr),
             "zeCommandQueueExecuteCommandLists");
    l0_check(zeEventHostSynchronize(plan.ev_done, UINT64_MAX), "zeEventHostSynchronize");
    if (plan.head_argmax_enabled && plan.h_argmax_out) {
        last_l0_argmax_[0] = plan.h_argmax_out[0];
        last_l0_argmax_rows_ = 1;
    } else {
        last_l0_argmax_rows_ = 0;
    }
    return true;
}
