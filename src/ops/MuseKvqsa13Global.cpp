// Clean-room Apache-2.0 Muse Glimmer 1.5-30B 13-Global-Layer KVQSA Sparse Attention
// adapter for Intel Arc A770 (DG2, SYCL). Reuses exact 4x128 block-size-4 math
// (rope_theta=0, rms_eps=1e-5, ReLU-sum block score, 1024-bin deterministic cutoff).
#include "MuseKvqsa13Global.hpp"
#include "../profile/Profiling.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ops {
namespace {

constexpr int kProjQDim = MuseKvqsa13Global::kHeads * MuseKvqsa13Global::kDim; // 512
constexpr int kProjKDim = MuseKvqsa13Global::kDim;                              // 128
constexpr int kProjQKDim = kProjQDim + kProjKDim;                              // 640
constexpr int kBlockSize = MuseKvqsa13Global::kBlockSize;                       // 4
constexpr int kPageSize = MuseKvqsa13Global::kPageSize;                         // 64
constexpr int kRawRing = MuseKvqsa13Global::kRawRing;                           // 64
constexpr int kHistBins = MuseKvqsa13Global::kHistBins;                         // 1024
constexpr uint32_t kBinBaseBits = 0x3D000000u;                                 // 0.03125f
constexpr uint32_t kBinShift = 17u;                                            // 64 bins/octave
constexpr float kLog2e = 1.4426950408889634f;
constexpr std::array<int, 13> kMuseGlobalLayers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51};

inline uint32_t qsa_score_bin(float sv) {
    const float s = (sv > 0.0f) ? sv : 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &s, sizeof(u));
    if (u <= kBinBaseBits) return 0u;
    const uint32_t d = (u - kBinBaseBits) >> kBinShift;
    return (d >= static_cast<uint32_t>(kHistBins)) ? static_cast<uint32_t>(kHistBins - 1) : d;
}

inline float qsa_hist_cutoff(const uint32_t* hist, int top_k) {
    if (top_k <= 0) {
        uint32_t inf_b = 0x7F800000u;
        float inf_f = 0.0f;
        std::memcpy(&inf_f, &inf_b, sizeof(inf_f));
        return inf_f;
    }
    uint32_t cum = 0u, th = 0u, bin_cnt = 0u, tie_budget = 0u;
    const uint32_t target = static_cast<uint32_t>(top_k);
    for (int bin = kHistBins - 1; bin >= 0; --bin) {
        const uint32_t c = hist[bin];
        if (cum + c >= target) {
            th = static_cast<uint32_t>(bin);
            bin_cnt = c;
            tie_budget = target - cum;
            break;
        }
        cum += c;
    }
    if (bin_cnt == 0u) return 0.0f;
    uint32_t lo_b = (th == 0u) ? 0u : (kBinBaseBits + (th << kBinShift));
    float lo_f = 0.0f;
    std::memcpy(&lo_f, &lo_b, sizeof(lo_f));
    if (tie_budget >= bin_cnt || th == static_cast<uint32_t>(kHistBins - 1)) return lo_f;
    uint32_t hi_b = kBinBaseBits + ((th + 1u) << kBinShift);
    float hi_f = 0.0f;
    std::memcpy(&hi_f, &hi_b, sizeof(hi_f));
    const float drop_frac = static_cast<float>(bin_cnt - tie_budget) / static_cast<float>(bin_cnt);
    return lo_f + drop_frac * (hi_f - lo_f);
}

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

// Minimal JSON parser tailored to safetensors header object:
// { "__metadata__": {...}, "name": {"dtype":"F32","shape":[...],"data_offsets":[a,b]}, ... }
void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}
std::string parse_str(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("KVQSA safetensors: expected string");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
        else out.push_back(s[i++]);
    }
    if (i >= s.size()) throw std::runtime_error("KVQSA safetensors: unterminated string");
    ++i;
    return out;
}
void skip_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { (void)parse_str(s, i); return; }
    if (s[i] == '{') {
        ++i; int depth = 1;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') (void)parse_str(s, i);
            else if (s[i] == '{') { ++depth; ++i; }
            else if (s[i] == '}') { --depth; ++i; }
            else ++i;
        }
        return;
    }
    if (s[i] == '[') {
        ++i; int depth = 1;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') (void)parse_str(s, i);
            else if (s[i] == '[') { ++depth; ++i; }
            else if (s[i] == ']') { --depth; ++i; }
            else ++i;
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
}
uint64_t parse_u64(const std::string& s, size_t& i) {
    skip_ws(s, i);
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10u + static_cast<uint64_t>(s[i++] - '0');
    }
    return v;
}

std::unordered_map<std::string, TensorEntry> parse_st_header(const std::string& hdr) {
    std::unordered_map<std::string, TensorEntry> out;
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("KVQSA safetensors: invalid header");
    ++i;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') break;
        std::string key = parse_str(hdr, i);
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ':') ++i;
        if (key == "__metadata__") {
            skip_value(hdr, i);
        } else {
            TensorEntry e;
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("KVQSA safetensors: expected obj");
            ++i;
            while (i < hdr.size()) {
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
                std::string fk = parse_str(hdr, i);
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ':') ++i;
                if (fk == "dtype") {
                    e.dtype = parse_str(hdr, i);
                } else if (fk == "shape") {
                    skip_ws(hdr, i); if (hdr[i] == '[') ++i;
                    while (i < hdr.size()) {
                        skip_ws(hdr, i);
                        if (hdr[i] == ']') { ++i; break; }
                        e.shape.push_back(static_cast<int64_t>(parse_u64(hdr, i)));
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (fk == "data_offsets") {
                    skip_ws(hdr, i); if (hdr[i] == '[') ++i;
                    e.off0 = parse_u64(hdr, i);
                    skip_ws(hdr, i); if (hdr[i] == ',') ++i;
                    e.off1 = parse_u64(hdr, i);
                    skip_ws(hdr, i); if (hdr[i] == ']') ++i;
                } else {
                    skip_value(hdr, i);
                }
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            out.emplace(std::move(key), std::move(e));
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return out;
}

std::vector<float> read_f32_tensor(std::ifstream& ifs, uint64_t data_base,
                                   const TensorEntry& e, const std::string& name,
                                   const std::vector<int64_t>& expect_shape) {
    if (e.dtype != "F32") throw std::runtime_error("KVQSA: expected F32 for " + name);
    if (e.shape != expect_shape) throw std::runtime_error("KVQSA: shape mismatch for " + name);
    size_t elems = 1;
    for (int64_t d : expect_shape) elems *= static_cast<size_t>(d);
    const size_t bytes = elems * sizeof(float);
    if (e.off1 - e.off0 != bytes) throw std::runtime_error("KVQSA: byte size mismatch for " + name);
    std::vector<float> buf(elems);
    ifs.seekg(static_cast<std::streamoff>(data_base + e.off0));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("KVQSA: read failed for " + name);
    }
    return buf;
}

} // namespace

MuseKvqsa13Global::SessionState::~SessionState() {
    if (!q) return;
    for (auto* p : k_blk) if (p) sycl::free(p, *q);
    for (auto* p : k_raw_ring) if (p) sycl::free(p, *q);
    if (proj_f) sycl::free(proj_f, *q);
    if (q_h) sycl::free(q_h, *q);
    if (scores) sycl::free(scores, *q);
    if (hist) sycl::free(hist, *q);
    if (active_blocks) sycl::free(active_blocks, *q);
    if (active_count) sycl::free(active_count, *q);
}

MuseKvqsa13Global::SessionState::SessionState(SessionState&& o) noexcept
    : max_blocks(o.max_blocks), n_global(o.n_global), max_pages(o.max_pages),
      k_blk(std::move(o.k_blk)), k_raw_ring(std::move(o.k_raw_ring)),
      proj_f(o.proj_f), proj_rows_cap(o.proj_rows_cap), q_h(o.q_h),
      scores(o.scores), hist(o.hist), active_blocks(o.active_blocks),
      active_count(o.active_count), active_cap(o.active_cap), q(o.q) {
    o.q = nullptr; o.proj_f = nullptr; o.q_h = nullptr; o.scores = nullptr;
    o.hist = nullptr; o.active_blocks = nullptr; o.active_count = nullptr;
}

MuseKvqsa13Global::SessionState& MuseKvqsa13Global::SessionState::operator=(SessionState&& o) noexcept {
    if (this != &o) {
        this->~SessionState();
        new (this) SessionState(std::move(o));
    }
    return *this;
}

MuseKvqsa13Global::~MuseKvqsa13Global() {
    if (!q_) return;
    for (auto* p : w_qk_) if (p) sycl::free(p, *q_);
    for (auto* p : norms_) if (p) sycl::free(p, *q_);
}

int MuseKvqsa13Global::GlobalIndex(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(layer_to_global_.size())) return -1;
    return layer_to_global_[static_cast<size_t>(layer)];
}

std::unique_ptr<MuseKvqsa13Global> MuseKvqsa13Global::Load(
    sycl::queue& q,
    const std::string& path,
    int hidden_size,
    int layer_begin,
    int layer_end,
    int top_k_blocks,
    int min_sparse_pos,
    int sink_pages,
    int recent_pages) {
    if (path.empty()) return nullptr;
    std::filesystem::path fp(path);
    if (std::filesystem::is_directory(fp)) {
        fp /= "muse_kvqsa_13global.safetensors";
    }
    std::ifstream ifs(fp, std::ios::binary);
    if (!ifs) throw std::runtime_error("KVQSA: cannot open " + fp.string());
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (hdr_len == 0 || hdr_len > (64ull << 20)) {
        throw std::runtime_error("KVQSA: invalid safetensors header length");
    }
    std::string hdr_str(hdr_len, '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    const uint64_t data_base = 8u + hdr_len;
    const auto entries = parse_st_header(hdr_str);

    std::unique_ptr<MuseKvqsa13Global> self(new MuseKvqsa13Global());
    self->q_ = &q;
    self->hidden_ = hidden_size;
    self->layer_begin_ = layer_begin;
    self->layer_end_ = layer_end;
    self->top_k_blocks_ = std::clamp(top_k_blocks, 16, 8192);
    self->min_sparse_pos_ = std::max(512, min_sparse_pos);
    self->sink_pages_ = std::max(0, sink_pages);
    self->recent_pages_ = std::max(0, recent_pages);
    self->layer_to_global_.assign(52, -1);

    size_t vram = 0;
    for (int l : kMuseGlobalLayers) {
        if (l < layer_begin || l >= layer_end) continue;
        const int gi = self->n_global_++;
        self->layer_to_global_[static_cast<size_t>(l)] = gi;

        const std::string pfx = "model.language_model.layers." + std::to_string(l) +
                                ".self_attn._qsa_indexer.";
        auto get_e = [&](const std::string& suf) -> const TensorEntry& {
            auto it = entries.find(pfx + suf);
            if (it == entries.end()) throw std::runtime_error("KVQSA: missing tensor " + pfx + suf);
            return it->second;
        };
        auto qp = read_f32_tensor(ifs, data_base, get_e("q_proj.weight"), pfx + "q_proj.weight", {kProjQDim, hidden_size});
        auto kp = read_f32_tensor(ifs, data_base, get_e("k_proj.weight"), pfx + "k_proj.weight", {kProjKDim, hidden_size});
        auto qn = read_f32_tensor(ifs, data_base, get_e("q_norm"), pfx + "q_norm", {kDim});
        auto kn = read_f32_tensor(ifs, data_base, get_e("k_norm"), pfx + "k_norm", {kDim});
        auto bn = read_f32_tensor(ifs, data_base, get_e("k_block_norm"), pfx + "k_block_norm", {kDim});

        std::vector<bf16> w_qk_host(static_cast<size_t>(kProjQKDim) * static_cast<size_t>(hidden_size));
        for (size_t i = 0; i < qp.size(); ++i) w_qk_host[i] = bf16(qp[i]);
        for (size_t i = 0; i < kp.size(); ++i) w_qk_host[qp.size() + i] = bf16(kp[i]);

        bf16* w_dev = sycl::malloc_device<bf16>(w_qk_host.size(), q);
        float* n_dev = sycl::malloc_device<float>(3 * kDim, q);
        if (!w_dev || !n_dev) throw std::runtime_error("KVQSA: device alloc failed");
        q.memcpy(w_dev, w_qk_host.data(), w_qk_host.size() * sizeof(bf16));
        q.memcpy(n_dev + 0 * kDim, qn.data(), kDim * sizeof(float));
        q.memcpy(n_dev + 1 * kDim, kn.data(), kDim * sizeof(float));
        q.memcpy(n_dev + 2 * kDim, bn.data(), kDim * sizeof(float));
        q.wait();
        self->w_qk_.push_back(w_dev);
        self->norms_.push_back(n_dev);
        vram += w_qk_host.size() * sizeof(bf16) + 3 * kDim * sizeof(float);
    }
    self->weight_vram_bytes_ = vram;
    AILA_LOG_INFO("[KVQSA-13Global] Loaded %d global layers in [%d,%d) from %s (top_k=%d min_pos=%d sink_p=%d recent_p=%d vram=%.1f MiB)",
                  self->n_global_, layer_begin, layer_end, fp.string().c_str(),
                  self->top_k_blocks_, self->min_sparse_pos_,
                  self->sink_pages_, self->recent_pages_,
                  static_cast<double>(vram) / (1024.0 * 1024.0));
    return self;
}

std::unique_ptr<MuseKvqsa13Global::SessionState> MuseKvqsa13Global::CreateSessionState(
    sycl::queue& q, int max_seq_len) const {
    auto st = std::make_unique<SessionState>();
    st->q = &q;
    st->n_global = n_global_;
    st->max_blocks = (max_seq_len + kBlockSize - 1) / kBlockSize + 4;
    st->max_pages = (max_seq_len + kPageSize - 1) / kPageSize + 2;
    st->proj_rows_cap = 1024;
    st->active_cap = top_k_blocks_ + (sink_pages_ + recent_pages_) * (kPageSize / kBlockSize) + 128;

    st->k_blk.resize(static_cast<size_t>(n_global_), nullptr);
    st->k_raw_ring.resize(static_cast<size_t>(n_global_), nullptr);
    for (int gi = 0; gi < n_global_; ++gi) {
        st->k_blk[static_cast<size_t>(gi)] =
            sycl::malloc_device<sycl::half>(static_cast<size_t>(st->max_blocks) * kDim, q);
        st->k_raw_ring[static_cast<size_t>(gi)] =
            sycl::malloc_device<float>(static_cast<size_t>(kRawRing) * kDim, q);
        q.memset(st->k_raw_ring[static_cast<size_t>(gi)], 0, static_cast<size_t>(kRawRing) * kDim * sizeof(float));
    }
    st->proj_f = sycl::malloc_device<float>(static_cast<size_t>(st->proj_rows_cap) * kProjQKDim, q);
    st->q_h = sycl::malloc_device<sycl::half>(kHeads * kDim, q);
    st->scores = sycl::malloc_device<float>(static_cast<size_t>(st->max_blocks), q);
    st->hist = sycl::malloc_device<uint32_t>(kHistBins, q);
    st->active_blocks = sycl::malloc_device<int32_t>(static_cast<size_t>(st->active_cap), q);
    st->active_count = sycl::malloc_device<int32_t>(1, q);
    q.wait();
    return st;
}

void MuseKvqsa13Global::PrefillKeys(sycl::queue& q, SessionState& st, int gi,
                                    int start_pos, int rows, const bf16* normed_x) {
    if (gi < 0 || gi >= n_global_ || rows <= 0) return;
    if (rows > st.proj_rows_cap) {
        q.wait();
        if (st.proj_f) sycl::free(st.proj_f, q);
        st.proj_rows_cap = rows;
        st.proj_f = sycl::malloc_device<float>(static_cast<size_t>(rows) * kProjQKDim, q);
    }
    const bf16* wk = w_qk_[static_cast<size_t>(gi)] + static_cast<size_t>(kProjQDim) * static_cast<size_t>(hidden_);
    const float* k_norm = norms_[static_cast<size_t>(gi)] + kDim;
    const float* b_norm = norms_[static_cast<size_t>(gi)] + 2 * kDim;
    float* proj_k = st.proj_f;
    float* k_ring = st.k_raw_ring[static_cast<size_t>(gi)];
    sycl::half* k_blk = st.k_blk[static_cast<size_t>(gi)];
    const int H = hidden_;
    const float eps = eps_;
    const int max_b = st.max_blocks;

    // 1. proj_k[r, d] = sum_h normed_x[r, h] * wk[d, h] -> FP32 (1 SG per (r, d))
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * kDim * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int gid = static_cast<int>(it.get_group(0));
            const int r = gid / kDim;
            const int d = gid % kDim;
            const int lane = static_cast<int>(it.get_local_id(0));
            const bf16* xr = normed_x + static_cast<size_t>(r) * static_cast<size_t>(H);
            const bf16* wd = wk + static_cast<size_t>(d) * static_cast<size_t>(H);
            float acc = 0.0f;
            for (int h = lane; h < H; h += 16) acc += float(xr[h]) * float(wd[h]);
            acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
            if (lane == 0) proj_k[static_cast<size_t>(r) * kDim + d] = acc;
        });

    // 2. RMSNorm proj_k with k_norm (1 SG=16 per row)
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int r = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            float* row = proj_k + static_cast<size_t>(r) * kDim;
            float v[8], ss = 0.0f;
            for (int i = 0; i < 8; ++i) { v[i] = row[lane + i * 16]; ss += v[i] * v[i]; }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 16;
                row[d] = (v[i] * inv) * k_norm[d];
            }
        });

    // 3. Mean-pool & RMSNorm (k_block_norm) closed 4-token blocks into k_blk
    const int b_first = start_pos / kBlockSize;
    const int b_last = (start_pos + rows) / kBlockSize;
    const int n_closed = std::max(0, b_last - b_first);
    if (n_closed > 0) {
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_closed) * 16u, 16u),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int b = b_first + static_cast<int>(it.get_group(0));
                if (b < 0 || b >= max_b) return;
                const int lane = static_cast<int>(it.get_local_id(0));
                float m[8]{};
                for (int o = 0; o < kBlockSize; ++o) {
                    const int t = b * kBlockSize + o;
                    const float* src = (t >= start_pos)
                        ? (proj_k + static_cast<size_t>(t - start_pos) * kDim)
                        : (k_ring + static_cast<size_t>(t & (kRawRing - 1)) * kDim);
                    for (int i = 0; i < 8; ++i) m[i] += src[lane + i * 16];
                }
                float ss = 0.0f;
                for (int i = 0; i < 8; ++i) { m[i] *= 0.25f; ss += m[i] * m[i]; }
                const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
                sycl::half* dst = k_blk + static_cast<size_t>(b) * kDim;
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
                }
            });
    }

    // 4. Write tail (up to kRawRing) normed K rows into k_raw_ring
    const int n_keep = std::min(rows, kRawRing);
    const int r_beg = rows - n_keep;
    q.parallel_for(
        sycl::range<1>(static_cast<size_t>(n_keep) * kDim),
        [=](sycl::id<1> idx) {
            const int i = static_cast<int>(idx[0]);
            const int rr = i / kDim;
            const int d = i % kDim;
            const int r = r_beg + rr;
            const int t = start_pos + r;
            k_ring[static_cast<size_t>(t & (kRawRing - 1)) * kDim + d] = proj_k[static_cast<size_t>(r) * kDim + d];
        });
}

bool MuseKvqsa13Global::DecodeUpdateAndSelect(sycl::queue& q, SessionState& st, int gi,
                                              int pos, const bf16* normed_x,
                                              int* out_num_cand_blocks) {
    if (gi < 0 || gi >= n_global_) return false;
    const bf16* wqk = w_qk_[static_cast<size_t>(gi)];
    const float* q_norm = norms_[static_cast<size_t>(gi)];
    const float* k_norm = q_norm + kDim;
    const float* b_norm = q_norm + 2 * kDim;
    float* proj = st.proj_f;
    sycl::half* q_h = st.q_h;
    float* k_ring = st.k_raw_ring[static_cast<size_t>(gi)];
    sycl::half* k_blk = st.k_blk[static_cast<size_t>(gi)];
    const int H = hidden_;
    const float eps = eps_;
    const int max_b = st.max_blocks;

    // 1. Project [Q(512) | K(128)] for 1 decode row (640 SGs of 16)
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(kProjQKDim) * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int o = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            const bf16* wo = wqk + static_cast<size_t>(o) * static_cast<size_t>(H);
            float acc = 0.0f;
            for (int h = lane; h < H; h += 16) acc += float(normed_x[h]) * float(wo[h]);
            acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
            if (lane == 0) proj[o] = acc;
        });

    // 2. RMSNorm 4 Q heads + 1 K head, write K to seam ring, close block if (pos&3)==3
    q.parallel_for(
        sycl::nd_range<1>(5u * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int h = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            const float* src = proj + h * kDim;
            float v[8], ss = 0.0f;
            for (int i = 0; i < 8; ++i) { v[i] = src[lane + i * 16]; ss += v[i] * v[i]; }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
            if (h < kHeads) {
                sycl::half* dst = q_h + h * kDim;
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    dst[d] = static_cast<sycl::half>((v[i] * inv) * q_norm[d]);
                }
            } else {
                float* rdst = k_ring + static_cast<size_t>(pos & (kRawRing - 1)) * kDim;
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    rdst[d] = (v[i] * inv) * k_norm[d];
                }
            }
        });

    if ((pos & (kBlockSize - 1)) == (kBlockSize - 1)) {
        const int b = pos / kBlockSize;
        if (b >= 0 && b < max_b) {
            q.parallel_for(
                sycl::nd_range<1>(16u, 16u),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const int lane = static_cast<int>(it.get_local_id(0));
                    float m[8]{};
                    for (int o = 0; o < kBlockSize; ++o) {
                        const int t = b * kBlockSize + o;
                        const float* src = k_ring + static_cast<size_t>(t & (kRawRing - 1)) * kDim;
                        for (int i = 0; i < 8; ++i) m[i] += src[lane + i * 16];
                    }
                    float ss = 0.0f;
                    for (int i = 0; i < 8; ++i) { m[i] *= 0.25f; ss += m[i] * m[i]; }
                    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
                    sycl::half* dst = k_blk + static_cast<size_t>(b) * kDim;
                    for (int i = 0; i < 8; ++i) {
                        const int d = lane + i * 16;
                        dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
                    }
                });
        }
    }

    if (pos < min_sparse_pos_) return false;
    const int seam_page = (pos + 1) / kPageSize;
    const int sk = std::min(sink_pages_, seam_page);
    const int rc = std::max(sk, seam_page - recent_pages_);
    const int b_lo = sk * (kPageSize / kBlockSize);
    const int b_hi = std::min(max_b, rc * (kPageSize / kBlockSize));
    const int n_cand = b_hi - b_lo;
    if (out_num_cand_blocks) *out_num_cand_blocks = n_cand;
    if (n_cand <= top_k_blocks_) return false;

    float* scores = st.scores;
    uint32_t* hist = st.hist;
    int32_t* active_blocks = st.active_blocks;
    int32_t* active_count = st.active_count;
    const int top_k = top_k_blocks_;
    const int active_cap = st.active_cap;

    q.memset(hist, 0, kHistBins * sizeof(uint32_t));

    // 3. Score candidate blocks [b_lo, b_hi) + 1024-bin histogram (32 WGs x 256 threads = 512 SGs)
    constexpr int kWgThreads = 256;
    constexpr int kSgsPerWg = kWgThreads / 16;
    constexpr int kWgs = 32;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint32_t, 1> wg_hist(kHistBins, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(kWgs * kWgThreads, kWgThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = static_cast<int>(it.get_local_id(0));
                const int wg = static_cast<int>(it.get_group(0));
                for (int i = lid; i < kHistBins; i += kWgThreads) wg_hist[i] = 0u;
                sycl::group_barrier(it.get_group());

                const int sg_id = wg * kSgsPerWg + (lid >> 4);
                const int tot_sg = kWgs * kSgsPerWg;
                const int lane = lid & 15;
                auto sg = it.get_sub_group();

                float q0[8], q1[8], q2[8], q3[8];
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    q0[i] = static_cast<float>(q_h[0 * kDim + d]);
                    q1[i] = static_cast<float>(q_h[1 * kDim + d]);
                    q2[i] = static_cast<float>(q_h[2 * kDim + d]);
                    q3[i] = static_cast<float>(q_h[3 * kDim + d]);
                }
                for (int b = b_lo + sg_id; b < b_hi; b += tot_sg) {
                    const sycl::half* kb = k_blk + static_cast<size_t>(b) * kDim;
                    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int i = 0; i < 8; ++i) {
                        const float kv = static_cast<float>(kb[lane + i * 16]);
                        d0 += q0[i] * kv; d1 += q1[i] * kv;
                        d2 += q2[i] * kv; d3 += q3[i] * kv;
                    }
                    d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>());
                    d1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>());
                    d2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>());
                    d3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>());
                    if (lane == 0) {
                        const float sc = sycl::fmax(0.0f, d0) + sycl::fmax(0.0f, d1) +
                                         sycl::fmax(0.0f, d2) + sycl::fmax(0.0f, d3);
                        scores[b] = sc;
                        const uint32_t bin = qsa_score_bin(sc);
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(wg_hist[bin]).fetch_add(1u);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int i = lid; i < kHistBins; i += kWgThreads) {
                    const uint32_t c = wg_hist[i];
                    if (c > 0u) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(hist[i]).fetch_add(c);
                    }
                }
            });
    });

    // 4. Compact pinned sink + top-K middle + pinned recent + tail-page blocks
    const int n_full_blocks_to_seam = seam_page * (kPageSize / kBlockSize);
    const int total_full_blocks = (pos + 1) / kBlockSize;
    q.single_task([=]() {
        const float cutoff = qsa_hist_cutoff(hist, top_k);
        int out_n = 0;
        for (int b = 0; b < b_lo && out_n < active_cap; ++b) active_blocks[out_n++] = b;
        int picked = 0;
        for (int b = b_lo; b < b_hi && picked < top_k && out_n < active_cap; ++b) {
            if (scores[b] >= cutoff) {
                active_blocks[out_n++] = b;
                ++picked;
            }
        }
        for (int b = b_hi; b < n_full_blocks_to_seam && out_n < active_cap; ++b) active_blocks[out_n++] = b;
        for (int b = n_full_blocks_to_seam; b < total_full_blocks && out_n < active_cap; ++b) active_blocks[out_n++] = b;
        *active_count = out_n;
    });
    return true;
}

bool MuseKvqsa13Global::SparseAttentionDecodeInt8D128(
    sycl::queue& q,
    const SessionState& st,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int pos,
    int num_heads,
    int num_kv_heads,
    int cache_rows) const {
    if (num_heads != num_kv_heads * 16) return false;
    const int32_t* active_blocks = st.active_blocks;
    const int32_t* active_count = st.active_count;
    const int tail_start = ((pos + 1) / kBlockSize) * kBlockSize;
    const int tail_end = pos + 1;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;

    // 1 WG = 16 SGs (16 Q heads sharing 1 KV head), 1 SG = 16 lanes (8 dims/lane)
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_kv_heads) * 256u, 256u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int kv_h = static_cast<int>(it.get_group(0));
            const auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int head = kv_h * 16 + sg_id;
            const int d_base = lane * 8;

            const size_t q_off = static_cast<size_t>(head) * kDim + d_base;
            float qf[8], acc[8]{};
            for (int e = 0; e < 8; ++e) qf[e] = static_cast<float>(q_ptr[q_off + e]) * scale_log2e;

            const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
            const int8_t* k_h = k_i8 + kv_base * kDim + d_base;
            const int8_t* v_h = v_i8 + kv_base * kDim + d_base;
            const float* ks_h = k_scale + kv_base;
            const float* vs_h = v_scale + kv_base;

            float m = -1.0e30f;
            float l = 0.0f;

            auto visit_tok = [&](int t) {
                const size_t toff = static_cast<size_t>(t) * kDim;
                const float ks = ks_h[t];
                const float vs = vs_h[t];
                float dot = 0.0f;
                for (int e = 0; e < 8; ++e) dot += qf[e] * static_cast<float>(k_h[toff + e]);
                dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * ks;
                const float new_m = sycl::fmax(m, dot);
                const float alpha = sycl::native::exp2(m - new_m);
                const float p = sycl::native::exp2(dot - new_m);
                l = l * alpha + p;
                const float pv = p * vs;
                for (int e = 0; e < 8; ++e) acc[e] = acc[e] * alpha + pv * static_cast<float>(v_h[toff + e]);
                m = new_m;
            };

            const int nb = *active_count;
            for (int i = 0; i < nb; ++i) {
                const int b0 = active_blocks[i] * kBlockSize;
                for (int o = 0; o < kBlockSize; ++o) visit_tok(b0 + o);
            }
            for (int t = tail_start; t < tail_end; ++t) visit_tok(t);

            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int e = 0; e < 8; ++e) {
                float ov = acc[e] * inv_l;
                if (gate_ptr) {
                    const float g = static_cast<float>(gate_ptr[q_off + e]);
                    ov *= 1.0f / (1.0f + sycl::native::exp2(-g * kLog2e));
                }
                out_ptr[q_off + e] = bf16(ov);
            }
        });
    return true;
}

} // namespace ops
