#pragma once

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"

namespace aila::muse {

// Returns true if oneDNN bf16 x s4 g64 prefill is compiled in, enabled by
// AILA_MUSE_ONEDNN_PREFILL=1, and eligible for this shape/dtype.
bool try_onednn_int4sym_prefill(
    Context& ctx,
    const Tensor& in_bf16,
    const Tensor& w_packed_aurex,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size);

bool onednn_int4sym_prefill_enabled() noexcept;

} // namespace aila::muse
