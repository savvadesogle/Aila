#include "MuseGlimmerL0Ops.hpp"
#include "../utils/EnvUtils.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdint>

namespace ops {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr auto kA16 = esimd::properties{esimd::alignment<16>};

// Transpose [8 keys, 4 VNNI bf16 pairs] -> [4 VNNI bf16 pairs, 8 keys] for DG2 xmx::dpas B operand.
// Same layout verified in Aurex EsimdSdpaPrefillQsaD256Kernel.
SYCL_ESIMD_FUNCTION inline esimd::simd<uint32_t, 32> muse_transpose_8x4_u32_reg(
    esimd::simd<uint32_t, 4> r0, esimd::simd<uint32_t, 4> r1,
    esimd::simd<uint32_t, 4> r2, esimd::simd<uint32_t, 4> r3,
    esimd::simd<uint32_t, 4> r4, esimd::simd<uint32_t, 4> r5,
    esimd::simd<uint32_t, 4> r6, esimd::simd<uint32_t, 4> r7) {
    esimd::simd<uint32_t, 8> t0, t1, t2, t3;
    t0.select<4, 2>(0) = r0; t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2; t1.select<4, 2>(1) = r3;
    t2.select<4, 2>(0) = r4; t2.select<4, 2>(1) = r5;
    t3.select<4, 2>(0) = r6; t3.select<4, 2>(1) = r7;

    auto q0 = t0.bit_cast_view<uint64_t>();
    auto q1 = t1.bit_cast_view<uint64_t>();
    auto q2 = t2.bit_cast_view<uint64_t>();
    auto q3 = t3.bit_cast_view<uint64_t>();

    esimd::simd<uint64_t, 8> u_lo, u_hi;
    u_lo.select<4, 2>(0) = q0; u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2; u_hi.select<4, 2>(1) = q3;
    auto lo32 = u_lo.bit_cast_view<uint32_t>();
    auto hi32 = u_hi.bit_cast_view<uint32_t>();

    esimd::simd<uint32_t, 32> out;
    out.select<4, 1>(0)  = lo32.select<4, 1>(0);
    out.select<4, 1>(4)  = hi32.select<4, 1>(0);
    out.select<4, 1>(8)  = lo32.select<4, 1>(4);
    out.select<4, 1>(12) = hi32.select<4, 1>(4);
    out.select<4, 1>(16) = lo32.select<4, 1>(8);
    out.select<4, 1>(20) = hi32.select<4, 1>(8);
    out.select<4, 1>(24) = lo32.select<4, 1>(12);
    out.select<4, 1>(28) = hi32.select<4, 1>(12);
    return out;
}

template <bool Pow2Ring, bool IsRing, bool HasGate>
struct MuseAttnPrefillGqa16XmxKernel {
    static constexpr int kWg = 2;              // 2 threads split head_dim=128 (64 dims each)
    static constexpr int kD = 128;
    static constexpr int kDSlice = 64;
    static constexpr int kGTile = 8;           // 8 Q heads per WG (2 WGs share 1 KV head in L1)
    static constexpr int kAccElems = kGTile * 8;   // 64 floats
    static constexpr int kAElems = kGTile * 16;    // 128 bf16
    static constexpr int kThreadFloats = 2 * kAccElems; // 128 floats (two 8-key halves)
    static constexpr int kBankBytes = kWg * kThreadFloats * 4; // 1024 B
    static constexpr int kSlmBytes = 2 * kBankBytes;           // 2048 B double-buffered

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0 or 1
        const int groups_per_row = num_heads / kGTile;
        // Heavy-first dispatch: longest causal rows launch first to avoid tail waves.
        const int row = (rows - 1) - (group_id / groups_per_row);
        const int g_idx = group_id % groups_per_row;
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;
        const int d_base = tid * kDSlice;
        const int mask = cache_rows - 1;

        const int abs_q = start_pos + row;
        const int key_lo = (window > 0 && abs_q - window + 1 > 0) ? (abs_q - window + 1) : 0;
        const int key_hi = abs_q;
        const int total_toks = key_hi + 1 - key_lo;

        // Load Q[8, 64] -> 4 x dpas A-operand tiles [8, 16] BF16 (32 GRFs persistent).
        esimd::simd<bf16, kAElems> Q_reg[4];
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(num_heads) +
                                  static_cast<size_t>(h0 + q)) * kD + d_base;
            esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off, kA16);
            Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
            Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
            Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
            Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
        }

        // Persistent O accumulators: 8 x [8, 8] FP32 (64 GRFs persistent).
        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) * kD;
        const bf16* k_head = K + kv_base + d_base;
        const bf16* v_head = V + kv_base + d_base;

        const esimd::simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t0 = 0; t0 < total_toks; t0 += 16) {
            const int valid_n = (total_toks - t0) < 16 ? (total_toks - t0) : 16;
            int slots[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i < valid_n) {
                    const int abs_k = key_lo + t0 + i;
                    if constexpr (IsRing) {
                        if constexpr (Pow2Ring) {
                            slots[i] = abs_k & mask;
                        } else {
                            slots[i] = abs_k % cache_rows;
                        }
                    } else {
                        slots[i] = abs_k;
                    }
                } else {
                    slots[i] = 0; // safe readable slot; masked out via invalid_mask
                }
            }

            const int bank_off = parity * kBankBytes;

            // Phase 1: Q * K^T for keys [0..7] and [8..15] via XMX dpas<8, 8, float>.
#pragma unroll
            for (int th = 0; th < 2; ++th) {
                esimd::simd<uint32_t, 32> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                        k_head + static_cast<size_t>(slots[th * 8 + j]) * kD);
                    kr[j] = esimd::block_load<uint32_t, 32>(kp, kA16);
                }
                esimd::simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u0 = ks * 8;
                    esimd::simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(),
                        kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(),
                        kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(),
                        kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(),
                        kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(),
                        kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(),
                        kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(),
                        kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(),
                        kr[7].template select<4, 1>(u0 + 4).read());
                    esimd::simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                    s_part = esimd::xmx::dpas<8, kGTile, float>(s_part, B_bf, Q_reg[ks]);
                }
                esimd::slm_block_store<float, kAccElems>(
                    static_cast<uint32_t>(bank_off + (tid * kThreadFloats + th * kAccElems) * 4),
                    s_part);
            }

            // Single WG barrier per 16 tokens (double-buffered SLM reduces the 2 d_halves).
            esimd::barrier();

            const uint32_t s_stride_bytes = static_cast<uint32_t>(kThreadFloats * 4);
            const uint32_t h1_off_bytes = static_cast<uint32_t>(kAccElems * 4);
            esimd::simd<float, kAccElems> s0 =
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off)) +
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off) + s_stride_bytes);
            esimd::simd<float, kAccElems> s1 =
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off) + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off) + s_stride_bytes + h1_off_bytes);

            // Phase 2: Online softmax (base-2) with exact hi+lo BF16 P split (~15-bit P*V accuracy).
            esimd::simd<bf16, kAElems> P_hi;
            esimd::simd<bf16, kAElems> P_lo;
            const esimd::simd_mask<16> invalid_mask = (iota16 >= valid_n);
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                esimd::simd<float, 16> sc;
                sc.template select<8, 1>(0) = s0.template select<8, 1>(q * 8) * scale_log2e;
                sc.template select<8, 1>(8) = s1.template select<8, 1>(q * 8) * scale_log2e;
                if (valid_n < 16) {
                    sc.merge(-1.0e30f, invalid_mask);
                }
                const float tile_max = esimd::hmax<float>(sc);
                const float prev_max = float(running_max[q]);
                const float new_max = (t0 == 0) ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                const float rescale = (t0 == 0) ? 0.0f : esimd::exp2(prev_max - new_max);
                esimd::simd<float, 16> diff = sc - new_max;
                diff = esimd::max<float>(diff, -126.0f);
                esimd::simd<float, 16> pf = esimd::exp2(diff);
                if (valid_n < 16) {
                    pf.merge(0.0f, invalid_mask);
                }
                running_sum[q] = float(running_sum[q]) * rescale + esimd::reduce<float>(pf, std::plus<>{});
                running_max[q] = new_max;
                esimd::simd<bf16, 16> phi = esimd::convert<bf16>(pf);
                esimd::simd<bf16, 16> plo = esimd::convert<bf16>(pf - esimd::convert<float>(phi));
                P_hi.template select<16, 1>(q * 16) = phi;
                P_lo.template select<16, 1>(q * 16) = plo;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                }
            }

            // Phase 3: P * V via hi+lo XMX dpas<8, 8, float>.
            esimd::simd<bf16, 128> B_v[8];
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd::simd<bf16, 64> ve = esimd::block_load<bf16, 64>(
                    v_head + static_cast<size_t>(slots[kp * 2 + 0]) * kD, kA16);
                esimd::simd<bf16, 64> vo = esimd::block_load<bf16, 64>(
                    v_head + static_cast<size_t>(slots[kp * 2 + 1]) * kD, kA16);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    B_v[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                    B_v[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_hi);
                O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_lo);
            }

            parity ^= 1;
        }

        // Write normalized (+ optional fused sigmoid gate) BF16 output.
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-gv));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

template <bool Pow2Ring, bool IsRing, bool HasGate>
void launch_xmx(
    sycl::queue& q,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    const bf16* gate_ptr, bf16* out_ptr,
    int rows, int start_pos, int num_heads, int num_kv_heads,
    int cache_rows, int window, float scale_log2e) {
    using KT = MuseAttnPrefillGqa16XmxKernel<Pow2Ring, IsRing, HasGate>;
    const int groups_per_row = num_heads / KT::kGTile;
    const size_t total_wgs = static_cast<size_t>(rows) * static_cast<size_t>(groups_per_row);
    const sycl::ext::oneapi::experimental::properties props{
        sycl::ext::intel::experimental::grf_size<256>};
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_wgs * KT::kWg), sycl::range<1>(KT::kWg)),
        props,
        KT{q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
           rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
}

} // namespace

bool attention_prefill_gqa16_xmx_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int cache_rows,
    int window,
    bool is_ring) {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_XMX_PREFILL_ATTN", true);
    if (!s_en) return false;
    if (!q_ptr || !k_cache || !v_cache || !out_ptr) return false;
    if (rows < 1 || head_dim != 128 || num_kv_heads <= 0) return false;
    if (num_heads != num_kv_heads * 16) return false;
    if (cache_rows <= 0 || start_pos < 0) return false;
    if (!is_ring && start_pos + rows > cache_rows) return false;
    if (is_ring && window > 0 && window + rows > cache_rows) return false;
    if (((reinterpret_cast<std::uintptr_t>(q_ptr) |
          reinterpret_cast<std::uintptr_t>(k_cache) |
          reinterpret_cast<std::uintptr_t>(v_cache) |
          reinterpret_cast<std::uintptr_t>(out_ptr) |
          reinterpret_cast<std::uintptr_t>(gate_ptr)) & 15u) != 0) {
        return false;
    }

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const bool pow2 = is_ring && ((cache_rows & (cache_rows - 1)) == 0);
    const bool has_gate = (gate_ptr != nullptr);
    if (is_ring) {
        if (pow2) {
            if (has_gate) launch_xmx<true, true, true>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
            else          launch_xmx<true, true, false>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        } else {
            if (has_gate) launch_xmx<false, true, true>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
            else          launch_xmx<false, true, false>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        }
    } else {
        if (has_gate) launch_xmx<false, false, true>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        else          launch_xmx<false, false, false>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
    }
    return true;
}

} // namespace ops
