#include "MuseGlimmerOneDnnPrefill.hpp"
#include "../utils/EnvUtils.hpp"

#ifdef AILA_HAS_ONEDNN_PREFILL
#include <aurex/context.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace aila::muse {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

// Vectorized (16-byte) repack Aurex INT4Sym W[N, K/2] (hi = q_even+8, lo = q_odd+8)
// into oneDNN s4 format_tag::ba {K, N} (lo = q_even, hi = q_odd, two's complement [-8..7]).
// Exact identity: v = (((u >> 4) & 0x0F0F0F0Fu) | ((u << 4) & 0xF0F0F0F0u)) ^ 0x88888888u.
struct RepackAurexToOneDnnS4Vec4Kernel {
    const sycl::uint4* src;
    sycl::uint4* dst;
    size_t n_u4;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = static_cast<size_t>(it.get_global_id(0));
        if (idx >= n_u4) return;
        const sycl::uint4 u = src[idx];
        dst[idx] = (((u >> 4u) & 0x0F0F0F0Fu) | ((u << 4u) & 0xF0F0F0F0u)) ^ 0x88888888u;
    }
};

struct RepackAurexToOneDnnS4Kernel {
    const uint32_t* src;
    uint32_t* dst;
    size_t n_u32;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = static_cast<size_t>(it.get_global_id(0));
        if (idx >= n_u32) return;
        const uint32_t u = src[idx];
        dst[idx] = (((u >> 4) & 0x0F0F0F0Fu) | ((u << 4) & 0xF0F0F0F0u)) ^ 0x88888888u;
    }
};

// Transpose scales S[N, G] BF16 -> S_ab[G, N] BF16 (oneDNN format_tag::ab {K/64, N}).
struct TransposeScalesBf16Kernel {
    const bf16* src;
    bf16* dst;
    int N;
    int G;
    void operator()(sycl::nd_item<2> it) const {
        const int g = static_cast<int>(it.get_global_id(0));
        const int n = static_cast<int>(it.get_global_id(1));
        if (g >= G || n >= N) return;
        dst[static_cast<size_t>(g) * N + n] = src[static_cast<size_t>(n) * G + g];
    }
};

struct MatmulKey {
    int M, N, K, G;
    bool operator==(const MatmulKey& o) const noexcept {
        return M == o.M && N == o.N && K == o.K && G == o.G;
    }
};

struct MatmulKeyHash {
    size_t operator()(const MatmulKey& k) const noexcept {
        size_t h = std::hash<int>{}(k.M);
        h ^= std::hash<int>{}(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.G) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedMatmul {
    dnnl::matmul mm;
    dnnl::memory::desc sp_desc;
};

struct DeviceState {
    std::mutex mu;
    sycl::queue q;
    dnnl::engine eng;
    dnnl::stream strm;
    uint8_t* w_s4_scratch = nullptr;
    size_t w_s4_cap = 0;
    bf16* s_ab_scratch = nullptr;
    size_t s_ab_cap = 0;
    uint8_t* dnnl_scratch = nullptr;
    size_t dnnl_scratch_cap = 0;
    // Cached pre-transposed BF16 scale tables [G, N] keyed by immutable weight
    // scale pointer (~148 MiB total for 30 layers of 30B INT4Sym).
    std::unordered_map<const void*, bf16*> scale_cache;
    std::unordered_map<MatmulKey, CachedMatmul, MatmulKeyHash> cache;

    explicit DeviceState(sycl::queue queue)
        : q(std::move(queue)),
          eng(dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())),
          strm(dnnl::sycl_interop::make_stream(eng, q)) {}

    ~DeviceState() {
        try {
            if (w_s4_scratch || s_ab_scratch || dnnl_scratch || !scale_cache.empty()) q.wait();
        } catch (...) {}
        if (w_s4_scratch) sycl::free(w_s4_scratch, q);
        if (s_ab_scratch) sycl::free(s_ab_scratch, q);
        if (dnnl_scratch) sycl::free(dnnl_scratch, q);
        for (auto& kv : scale_cache) sycl::free(kv.second, q);
    }

    bf16* get_or_transpose_scales(const void* src_ptr, int N, int G) {
        auto it = scale_cache.find(src_ptr);
        if (it != scale_cache.end()) return it->second;
        const size_t s_elems = static_cast<size_t>(N) * static_cast<size_t>(G);
        bf16* dst = sycl::aligned_alloc_device<bf16>(64, s_elems, q);
        const size_t gg = static_cast<size_t>((G + 15) / 16) * 16;
        const size_t nn = static_cast<size_t>((N + 15) / 16) * 16;
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(gg, nn), sycl::range<2>(16, 16)),
                       TransposeScalesBf16Kernel{
                           reinterpret_cast<const bf16*>(src_ptr), dst, N, G});
        scale_cache.emplace(src_ptr, dst);
        return dst;
    }

    void ensure_scratch(size_t w_bytes, size_t s_elems, size_t sp_bytes = 0) {
        if (w_bytes <= w_s4_cap && s_elems <= s_ab_cap && sp_bytes <= dnnl_scratch_cap) return;
        // Never free USM scratch while async Repack/Transpose/matmul kernels
        // submitted earlier on this queue may still reference it (causes WDDM
        // GPU page fault / TDR / display reset).
        q.wait();
        if (w_bytes > w_s4_cap) {
            if (w_s4_scratch) sycl::free(w_s4_scratch, q);
            w_s4_scratch = nullptr;
            w_s4_cap = 0;
            w_s4_scratch = sycl::aligned_alloc_device<uint8_t>(64, w_bytes, q);
            w_s4_cap = w_bytes;
        }
        if (s_elems > s_ab_cap) {
            if (s_ab_scratch) sycl::free(s_ab_scratch, q);
            s_ab_scratch = nullptr;
            s_ab_cap = 0;
            s_ab_scratch = sycl::aligned_alloc_device<bf16>(64, s_elems, q);
            s_ab_cap = s_elems;
        }
        if (sp_bytes > dnnl_scratch_cap) {
            if (dnnl_scratch) sycl::free(dnnl_scratch, q);
            dnnl_scratch = nullptr;
            dnnl_scratch_cap = 0;
            dnnl_scratch = sycl::aligned_alloc_device<uint8_t>(64, sp_bytes, q);
            dnnl_scratch_cap = sp_bytes;
        }
    }

    CachedMatmul& get_matmul(int M, int N, int K, int G) {
        const MatmulKey key{M, N, K, G};
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        auto src_md = dnnl::memory::desc({M, K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        auto wei_md = dnnl::memory::desc({K, N}, dnnl::memory::data_type::s4, dnnl::memory::format_tag::ba);
        auto dst_md = dnnl::memory::desc({M, N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {G, 1}, dnnl::memory::data_type::bf16);
        attr.set_fpmath_mode(dnnl::fpmath_mode::bf16, true);
        auto pd = dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
        CachedMatmul entry{dnnl::matmul(pd), pd.scratchpad_desc()};
        return cache.emplace(key, std::move(entry)).first->second;
    }
};

std::mutex g_onednn_mu;
std::unordered_map<ze_device_handle_t, std::unique_ptr<DeviceState>> g_states;

DeviceState& get_state(Context& ctx) {
    const ze_device_handle_t dev = ctx.aurex().ze_device();
    const sycl::queue& q = ctx.queue();
    std::lock_guard<std::mutex> lk(g_onednn_mu);
    auto it = g_states.find(dev);
    if (it != g_states.end()) {
        if (it->second->q == q) return *it->second;
        // Queue/context changed (e.g. reload or new shared_ctx): drain old
        // queue before replacing engine/stream/scratch bound to it.
        std::lock_guard<std::mutex> slk(it->second->mu);
        try { it->second->q.wait(); } catch (...) {}
        it->second = std::make_unique<DeviceState>(q);
        return *it->second;
    }
    auto st = std::make_unique<DeviceState>(q);
    DeviceState& ref = *st;
    g_states.emplace(dev, std::move(st));
    return ref;
}

} // namespace

bool onednn_int4sym_prefill_enabled() noexcept {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_ONEDNN_PREFILL", false);
    return s_en;
}

bool onednn_s4_inplace_enabled() noexcept {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_ONEDNN_S4_INPLACE", true);
    return onednn_int4sym_prefill_enabled() && s_en;
}

bool repack_aurex_to_onednn_s4_inplace(
    Context& ctx,
    Tensor& w_packed,
    int out_features,
    int in_features) {
    if (!w_packed.valid() || (in_features & 1) != 0 || out_features <= 0 || in_features <= 0) {
        return false;
    }
    const size_t w_bytes = static_cast<size_t>(out_features) * static_cast<size_t>(in_features / 2);
    if (w_bytes == 0 || (w_bytes & 3u) != 0) return false;
    auto& q = ctx.queue();
    void* ptr = w_packed.data();
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    if ((w_bytes & 15u) == 0 && (addr & 15u) == 0) {
        const size_t n_u4 = w_bytes >> 4;
        const size_t wg1 = 256;
        const size_t g1 = ((n_u4 + wg1 - 1) / wg1) * wg1;
        q.parallel_for(sycl::nd_range<1>(g1, wg1),
                       RepackAurexToOneDnnS4Vec4Kernel{
                           reinterpret_cast<const sycl::uint4*>(ptr),
                           reinterpret_cast<sycl::uint4*>(ptr),
                           n_u4});
    } else {
        const size_t n_u32 = w_bytes >> 2;
        const size_t wg1 = 256;
        const size_t g1 = ((n_u32 + wg1 - 1) / wg1) * wg1;
        q.parallel_for(sycl::nd_range<1>(g1, wg1),
                       RepackAurexToOneDnnS4Kernel{
                           reinterpret_cast<const uint32_t*>(ptr),
                           reinterpret_cast<uint32_t*>(ptr),
                           n_u32});
    }
    return true;
}

bool try_onednn_int4sym_prefill(
    Context& ctx,
    const Tensor& in_bf16,
    const Tensor& w_packed_aurex,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size,
    bool w_is_s4_ba) {
    if (!onednn_int4sym_prefill_enabled()) return false;
    if (rows < 64 || group_size != 64) return false;
    if ((in_features % 64) != 0 || (out_features % 16) != 0) return false;
    if (in_bf16.dtype() != aila::DType::bf16 || out_bf16.dtype() != aila::DType::bf16) return false;
    if (scales_bf16.dtype() != aila::DType::bf16) return false;

    const int M = rows;
    const int N = out_features;
    const int K = in_features;
    const int G = K / group_size;
    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
    const size_t s_elems = static_cast<size_t>(N) * static_cast<size_t>(G);
    if ((w_bytes & 3u) != 0) return false;

    auto& st = get_state(ctx);
    std::lock_guard<std::mutex> slk(st.mu);
    auto& entry = st.get_matmul(M, N, K, group_size);
    const size_t sp_bytes = entry.sp_desc.get_size();
    st.ensure_scratch(w_is_s4_ba ? 0u : w_bytes, s_elems, sp_bytes);
    auto& q = ctx.queue();

    static const bool s_prof = aila::env::read_flag("AILA_MUSE_PROFILE_VERIFY", false);
    using ProfClock = std::chrono::steady_clock;
    static double s_repack_ms = 0.0, s_trans_ms = 0.0, s_mm_ms = 0.0;
    static int s_calls = 0;
    ProfClock::time_point t0, t1, t2, t3;
    if (s_prof) { q.wait(); t0 = ProfClock::now(); }

    // 1. Repack Aurex INT4Sym -> oneDNN s4 (skipped completely when already s4_ba!).
    void* wei_ptr = const_cast<void*>(w_packed_aurex.data());
    if (!w_is_s4_ba) {
        wei_ptr = st.w_s4_scratch;
        const auto w_addr = reinterpret_cast<std::uintptr_t>(w_packed_aurex.data());
        if ((w_bytes & 15u) == 0 && (w_addr & 15u) == 0) {
            const size_t n_u4 = w_bytes >> 4;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u4 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Vec4Kernel{
                               reinterpret_cast<const sycl::uint4*>(w_packed_aurex.data()),
                               reinterpret_cast<sycl::uint4*>(st.w_s4_scratch),
                               n_u4});
        } else {
            const size_t n_u32 = w_bytes >> 2;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u32 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Kernel{
                               reinterpret_cast<const uint32_t*>(w_packed_aurex.data()),
                               reinterpret_cast<uint32_t*>(st.w_s4_scratch),
                               n_u32});
        }
    }
    if (s_prof) { q.wait(); t1 = ProfClock::now(); }

    // 2. Cached pre-transposed scales [N, G] -> [G, N] BF16 (oneDNN ab).
    bf16* scales_ab_ptr = st.get_or_transpose_scales(scales_bf16.data(), N, G);
    if (s_prof) { q.wait(); t2 = ProfClock::now(); }

    // 3. Execute native oneDNN bf16 x s4 g64 matmul on the same in-order SYCL stream.
    auto src_md = dnnl::memory::desc({M, K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
    auto wei_md = dnnl::memory::desc({K, N}, dnnl::memory::data_type::s4, dnnl::memory::format_tag::ba);
    auto dst_md = dnnl::memory::desc({M, N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
    auto ws_md  = dnnl::memory::desc({G, N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
    dnnl::memory sm(src_md, st.eng, const_cast<void*>(in_bf16.data()));
    dnnl::memory wm(wei_md, st.eng, wei_ptr);
    dnnl::memory dm(dst_md, st.eng, out_bf16.data());
    dnnl::memory wsm(ws_md, st.eng, scales_ab_ptr);
    if (sp_bytes > 0) {
        dnnl::memory spm(entry.sp_desc, st.eng, st.dnnl_scratch);
        entry.mm.execute(st.strm, {
            {DNNL_ARG_SRC, sm},
            {DNNL_ARG_WEIGHTS, wm},
            {DNNL_ARG_DST, dm},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wsm},
            {DNNL_ARG_SCRATCHPAD, spm}
        });
    } else {
        entry.mm.execute(st.strm, {
            {DNNL_ARG_SRC, sm},
            {DNNL_ARG_WEIGHTS, wm},
            {DNNL_ARG_DST, dm},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wsm}
        });
    }
    if (s_prof) {
        q.wait(); t3 = ProfClock::now();
        s_repack_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        s_trans_ms  += std::chrono::duration<double, std::milli>(t2 - t1).count();
        s_mm_ms     += std::chrono::duration<double, std::milli>(t3 - t2).count();
        if (++s_calls % 260 == 0) {
            std::fprintf(stderr, "[OneDnnProf] calls=%d repack=%.2fms transpose=%.2fms matmul=%.2fms sum=%.2fms\n",
                         s_calls, s_repack_ms, s_trans_ms, s_mm_ms, s_repack_ms + s_trans_ms + s_mm_ms);
            std::fflush(stderr);
            s_repack_ms = s_trans_ms = s_mm_ms = 0.0;
        }
    }
    return true;
}

} // namespace aila::muse

#else

namespace aila::muse {

bool onednn_int4sym_prefill_enabled() noexcept { return false; }
bool onednn_s4_inplace_enabled() noexcept { return false; }
bool repack_aurex_to_onednn_s4_inplace(Context&, Tensor&, int, int) { return false; }

bool try_onednn_int4sym_prefill(
    Context&, const Tensor&, const Tensor&, const Tensor&, Tensor&, int, int, int, int, bool) {
    return false;
}

} // namespace aila::muse

#endif
