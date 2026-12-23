#include "MuseGlimmerVisionEncoder.hpp"

#include "profile/Profiling.hpp"
#include "vision/ImageDecode.hpp"
#include "simdjson.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace aila {
namespace vision {

namespace {

void set_error(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return "";
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

// ---------------------------------------------------------------------------
// Device kernels (plain SYCL parallel_for; ESIMD kernels live in Aurex)
// ---------------------------------------------------------------------------

// Exact (erf) GELU, matching ACT2FN["gelu"] used by the vision MLP and adapter.
void gelu_exact_inplace(Context& ctx, Tensor& x, int n) {
    if (n <= 0) return;
    bf16* ptr = x.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const float v = static_cast<float>(ptr[id[0]]);
        const float g = 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865475f));
        ptr[id[0]] = bf16(g);
    });
}

// Axial 2D RoPE applied to a [rows, heads * head_dim] tensor in place.
// The first half of each head holds [w-axis freqs (n_freq), h-axis freqs (n_freq)] and the
// second half repeats it; rotate_half pairs dim j with dim j + head_dim / 2.
void axial_rope_inplace(Context& ctx,
                        Tensor& x,
                        int rows,
                        int heads,
                        int head_dim,
                        const int* pos_w_device,
                        const int* pos_h_device,
                        float theta) {
    if (rows <= 0 || heads <= 0 || head_dim <= 0) return;
    const int half = head_dim / 2;
    const int n_freq = head_dim / 4;
    const float inv_log_theta = -std::log(theta);
    bf16* ptr = x.data_as<bf16>();
    const int hidden = heads * head_dim;
    ctx.queue().parallel_for(
        sycl::range<1>(static_cast<size_t>(rows) * static_cast<size_t>(heads)),
        [=](sycl::id<1> id) {
            const int row = static_cast<int>(id[0] / static_cast<size_t>(heads));
            const int head = static_cast<int>(id[0] % static_cast<size_t>(heads));
            bf16* base = ptr + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * head_dim;
            const float pw = static_cast<float>(pos_w_device[row]);
            const float ph = static_cast<float>(pos_h_device[row]);
            for (int j = 0; j < half; ++j) {
                const int freq_idx = j % n_freq;
                const float pos = (j < n_freq) ? pw : ph;
                // inv_freq = theta ^ (-2 * freq_idx / (head_dim / 2))
                const float exponent = inv_log_theta * static_cast<float>(2 * freq_idx) /
                                       static_cast<float>(head_dim / 2);
                const float angle = pos * sycl::exp(exponent);
                const float c = sycl::cos(angle);
                const float s = sycl::sin(angle);
                const float x0 = static_cast<float>(base[j]);
                const float x1 = static_cast<float>(base[j + half]);
                base[j] = bf16(x0 * c - x1 * s);
                base[j + half] = bf16(x1 * c + x0 * s);
            }
        });
}

// Non-causal multi-head attention over per-token segments (window or full image).
// One work item per (token, head); three passes over the segment keep registers only.
void segment_attention(Context& ctx,
                       Tensor& q,
                       Tensor& k,
                       Tensor& v,
                       Tensor& out,
                       int rows,
                       int heads,
                       int head_dim,
                       const int* seg_start_device,
                       const int* seg_end_device,
                       float scale) {
    if (rows <= 0 || heads <= 0 || head_dim <= 0) return;
    const bf16* q_ptr = q.data_as<bf16>();
    const bf16* k_ptr = k.data_as<bf16>();
    const bf16* v_ptr = v.data_as<bf16>();
    bf16* o_ptr = out.data_as<bf16>();
    const int hidden = heads * head_dim;
    ctx.queue().parallel_for(
        sycl::range<1>(static_cast<size_t>(rows) * static_cast<size_t>(heads)),
        [=](sycl::id<1> id) {
            const int row = static_cast<int>(id[0] / static_cast<size_t>(heads));
            const int head = static_cast<int>(id[0] % static_cast<size_t>(heads));
            const int begin = seg_start_device[row];
            const int end = seg_end_device[row];
            const bf16* q_row = q_ptr + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * head_dim;
            if (end <= begin) {
                bf16* o_row = o_ptr + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * head_dim;
                for (int d = 0; d < head_dim; ++d) o_row[d] = bf16(0.0f);
                return;
            }
            float max_score = -3.402823466e38f;
            for (int s = begin; s < end; ++s) {
                const bf16* k_row = k_ptr + static_cast<size_t>(s) * hidden + static_cast<size_t>(head) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<float>(q_row[d]) * static_cast<float>(k_row[d]);
                }
                const float scaled = dot * scale;
                if (scaled > max_score) max_score = scaled;
            }
            float denom = 0.0f;
            for (int s = begin; s < end; ++s) {
                const bf16* k_row = k_ptr + static_cast<size_t>(s) * hidden + static_cast<size_t>(head) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<float>(q_row[d]) * static_cast<float>(k_row[d]);
                }
                denom += sycl::exp(dot * scale - max_score);
            }
            bf16* o_row = o_ptr + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (int s = begin; s < end; ++s) {
                    const bf16* k_row = k_ptr + static_cast<size_t>(s) * hidden + static_cast<size_t>(head) * head_dim;
                    const bf16* v_row = v_ptr + static_cast<size_t>(s) * hidden + static_cast<size_t>(head) * head_dim;
                    float dot = 0.0f;
                    for (int dd = 0; dd < head_dim; ++dd) {
                        dot += static_cast<float>(q_row[dd]) * static_cast<float>(k_row[dd]);
                    }
                    acc += sycl::exp(dot * scale - max_score) * static_cast<float>(v_row[d]);
                }
                o_row[d] = bf16(denom > 0.0f ? acc / denom : 0.0f);
            }
        });
}

void gather_rows(Context& ctx,
                 Tensor& src,
                 Tensor& dst,
                 const int* index_device,
                 int rows,
                 int cols) {
    if (rows <= 0 || cols <= 0) return;
    const bf16* s_ptr = src.data_as<bf16>();
    bf16* d_ptr = dst.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<2>(rows, cols), [=](sycl::id<2> id) {
        const int r = static_cast<int>(id[0]);
        const int c = static_cast<int>(id[1]);
        d_ptr[static_cast<size_t>(r) * cols + c] =
            s_ptr[static_cast<size_t>(index_device[r]) * cols + c];
    });
}

// Pixel shuffle: out[e, d * merge^2 + k] = src[perm[e * merge^2 + k], d].
void merge_pixel_shuffle(Context& ctx,
                         Tensor& src,
                         Tensor& dst,
                         const int* perm_device,
                         int out_tokens,
                         int dim,
                         int merge) {
    const int factor = merge * merge;
    if (out_tokens <= 0 || dim <= 0) return;
    const bf16* s_ptr = src.data_as<bf16>();
    bf16* d_ptr = dst.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<2>(out_tokens, dim), [=](sycl::id<2> id) {
        const int e = static_cast<int>(id[0]);
        const int d = static_cast<int>(id[1]);
        for (int k = 0; k < factor; ++k) {
            const int token = perm_device[e * factor + k];
            d_ptr[static_cast<size_t>(e) * dim * factor + static_cast<size_t>(d) * factor + k] =
                s_ptr[static_cast<size_t>(token) * dim + d];
        }
    });
}

// F32 -> BF16 cast for weights stored as f32.
void cast_f32_to_bf16(Context& ctx, const float* src, bf16* dst, int64_t n) {
    if (n <= 0) return;
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        dst[id[0]] = bf16(src[id[0]]);
    });
}

// ---------------------------------------------------------------------------
// Host helpers: resize / normalize / patchify / plan
// ---------------------------------------------------------------------------

inline float cubic_weight(float x) {
    // Catmull-Rom bicubic (a = -0.5); the processor uses PIL LANCZOS, so only
    // images that actually need resampling see a (small) filter difference.
    const float a = -0.5f;
    x = std::fabs(x);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

void resize_rgb_bicubic(const std::vector<uint8_t>& src,
                        int src_w,
                        int src_h,
                        int dst_w,
                        int dst_h,
                        std::vector<uint8_t>& dst) {
    dst.assign(static_cast<size_t>(dst_w) * dst_h * 3, 0);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    for (int y = 0; y < dst_h; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int y0 = static_cast<int>(std::floor(sy));
        for (int x = 0; x < dst_w; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int x0 = static_cast<int>(std::floor(sx));
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float wsum = 0.0f;
            for (int ky = -1; ky <= 2; ++ky) {
                const float wy = cubic_weight(sy - static_cast<float>(y0 + ky));
                if (wy == 0.0f) continue;
                int yy = y0 + ky;
                yy = std::min(std::max(yy, 0), src_h - 1);
                for (int kx = -1; kx <= 2; ++kx) {
                    const float wx = cubic_weight(sx - static_cast<float>(x0 + kx));
                    if (wx == 0.0f) continue;
                    int xx = x0 + kx;
                    xx = std::min(std::max(xx, 0), src_w - 1);
                    const float w = wx * wy;
                    const uint8_t* p = &src[(static_cast<size_t>(yy) * src_w + xx) * 3];
                    acc[0] += w * p[0];
                    acc[1] += w * p[1];
                    acc[2] += w * p[2];
                    wsum += w;
                }
            }
            uint8_t* o = &dst[(static_cast<size_t>(y) * dst_w + x) * 3];
            for (int c = 0; c < 3; ++c) {
                const float v = wsum > 0.0f ? acc[c] / wsum : 0.0f;
                o[c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(v))));
            }
        }
    }
}

// MuseGlimmerImageProcessor.smart_resize (patch_size fed as patch * merge).
void smart_resize(int height,
                  int width,
                  int align,
                  int max_tokens,
                  int& target_h,
                  int& target_w) {
    const double ideal_h = static_cast<double>(height) / align;
    const double ideal_w = static_cast<double>(width) / align;
    double ih = ideal_h;
    double iw = ideal_w;
    const double ratio = (ih > 0.0) ? (iw / ih) : 1.0;
    if (ih * iw > max_tokens) {
        ih = std::sqrt(static_cast<double>(max_tokens) / ratio);
        iw = ih * ratio;
    }
    const int hf = static_cast<int>(std::floor(ih));
    const int hc = static_cast<int>(std::ceil(ih));
    const int wf = static_cast<int>(std::floor(iw));
    const int wc = static_cast<int>(std::ceil(iw));
    const int hs[2] = {hf, hc};
    const int ws[2] = {wf, wc};
    double best_diff = 1e300;
    int best_h = std::max(1, static_cast<int>(std::lround(ih)));
    int best_w = std::max(1, static_cast<int>(std::lround(iw)));
    bool found = false;
    for (int ai = 0; ai < 2; ++ai) {
        for (int bi = 0; bi < 2; ++bi) {
            const int ph = hs[ai];
            const int pw = ws[bi];
            if (ph < 1 || pw < 1) continue;
            if (static_cast<int64_t>(ph) * pw > max_tokens) continue;
            const double diff = std::fabs(static_cast<double>(ph) / pw -
                                          static_cast<double>(height) / width);
            if (diff < best_diff) {
                best_diff = diff;
                best_h = ph;
                best_w = pw;
                found = true;
            }
        }
    }
    if (!found) {
        best_h = std::max(1, best_h);
        best_w = std::max(1, best_w);
    }
    target_h = best_h * align;
    target_w = best_w * align;
}

} // namespace

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

MuseGlimmerVisionEncoder::MuseGlimmerVisionEncoder() = default;

MuseGlimmerVisionEncoder::~MuseGlimmerVisionEncoder() {
    release();
}

void MuseGlimmerVisionEncoder::release() {
    loaded_ = false;
    layers_.clear();
    pos_table_host_.clear();
    owned_weights_.clear();
    patch_proj_ = Linear();
    adapter_fc1_ = Linear();
    adapter_fc2_ = Linear();
    projection_ = Linear();
    ln_pre_weight_ = nullptr;
    ln_pre_bias_ = nullptr;
    ln_post_weight_ = nullptr;
    ln_post_bias_ = nullptr;
    ctx_ = nullptr;
}

bool MuseGlimmerVisionEncoder::is_window_layer(int layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layers_.size()) return false;
    return layers_[static_cast<size_t>(layer_idx)].window;
}

int MuseGlimmerVisionEncoder::num_image_tokens(int width, int height) const {
    if (width <= 0 || height <= 0 || patch_size_ <= 0 || merge_size_ <= 0) return 0;
    const int align = patch_size_ * merge_size_;
    int th = 0;
    int tw = 0;
    smart_resize(height, width, align, max_image_tokens_, th, tw);
    const int gh = std::max(1, th / patch_size_);
    const int gw = std::max(1, tw / patch_size_);
    return (gh / merge_size_) * (gw / merge_size_);
}

// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------

Tensor* MuseGlimmerVisionEncoder::ensure_bf16(ModelWeights& weights,
                                              const std::string& name,
                                              std::string* error_message) {
    auto locate = [&](bool upload) -> Tensor* {
        if (weights.has(name)) return &weights.get(name);
        if (weights.has_host(name)) {
            if (!upload) return nullptr;
            return &weights.upload(name);
        }
        return nullptr;
    };
    Tensor* src = locate(true);
    if (!src) {
        set_error(error_message, "Missing vision tensor: " + name);
        return nullptr;
    }
    if (src->dtype() == aila::DType::bf16) return src;
    if (src->dtype() != aila::DType::f32) {
        set_error(error_message, "Unsupported dtype for vision tensor " + name + " (expected bf16/f32)");
        return nullptr;
    }
    owned_weights_.emplace_back(Tensor::allocate(*ctx_, src->shape(), aila::DType::bf16));
    Tensor& dst = owned_weights_.back();
    const int64_t n = src->numel();
    cast_f32_to_bf16(*ctx_, src->data_as<float>(), dst.data_as<bf16>(), n);
    return &dst;
}

bool MuseGlimmerVisionEncoder::load_tensor(ModelWeights& weights,
                                           const std::string& name,
                                           Tensor** out,
                                           int64_t expected_numel,
                                           std::string* error_message) {
    Tensor* t = ensure_bf16(weights, name, error_message);
    if (!t) return false;
    if (expected_numel > 0 && t->numel() != expected_numel) {
        std::ostringstream oss;
        oss << "Vision tensor shape mismatch: " << name << " has " << t->numel()
            << " elements, expected " << expected_numel;
        set_error(error_message, oss.str());
        return false;
    }
    *out = t;
    return true;
}

bool MuseGlimmerVisionEncoder::init_linear(ModelWeights& weights,
                                           const std::string& name,
                                           int in_features,
                                           int out_features,
                                           Linear& dst,
                                           std::string* error_message) {
    Tensor* w = ensure_bf16(weights, name, error_message);
    if (!w) return false;
    const int64_t expected = static_cast<int64_t>(in_features) * out_features;
    if (w->numel() != expected) {
        std::ostringstream oss;
        oss << "Vision linear shape mismatch: " << name << " has " << w->numel()
            << " elements, expected " << expected << " (" << out_features << "x" << in_features << ")";
        set_error(error_message, oss.str());
        return false;
    }
    dst = Linear();
    dst.init(*ctx_, *w, in_features, out_features);
    return true;
}

bool MuseGlimmerVisionEncoder::read_pos_table(ModelWeights& weights,
                                              const std::string& name,
                                              int64_t expected_rows,
                                              std::string* error_message) {
    Tensor* t = ensure_bf16(weights, name, error_message);
    if (!t) return false;
    const int64_t rows = hidden_size_ > 0 ? t->numel() / hidden_size_ : 0;
    if (rows != expected_rows) {
        std::ostringstream oss;
        oss << "Vision position embedding table mismatch: " << name << " has " << rows
            << " rows, expected " << expected_rows;
        set_error(error_message, oss.str());
        return false;
    }
    pos_table_host_.assign(static_cast<size_t>(t->numel()), 0.0f);
    if (t->numel() > 0) {
        std::vector<bf16> host(static_cast<size_t>(t->numel()));
        ctx_->memcpy_d2h(host.data(), t->data(), host.size() * sizeof(bf16));
        ctx_->synchronize();
        for (size_t i = 0; i < host.size(); ++i) {
            pos_table_host_[i] = static_cast<float>(host[i]);
        }
    }
    return true;
}

bool MuseGlimmerVisionEncoder::read_preprocessor(const std::string& model_dir) {
    const std::string text = read_text_file(model_dir + "/processor_config.json");
    if (text.empty()) return false;
    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(text);
        simdjson::dom::element ip;
        if (root.at_key("image_processor").get(ip) != simdjson::SUCCESS) return false;
        simdjson::dom::element arr;
        if (ip.at_key("image_mean").get(arr) == simdjson::SUCCESS) {
            int i = 0;
            for (auto v : arr.get_array()) {
                double d = 0.0;
                if (v.get_double().get(d) == simdjson::SUCCESS && i < 3) image_mean_[i++] = static_cast<float>(d);
            }
        }
        if (ip.at_key("image_std").get(arr) == simdjson::SUCCESS) {
            int i = 0;
            for (auto v : arr.get_array()) {
                double d = 0.0;
                if (v.get_double().get(d) == simdjson::SUCCESS && i < 3) image_std_[i++] = static_cast<float>(d);
            }
        }
        int64_t max_tokens = 0;
        if (ip.at_key("max_image_tokens").get(max_tokens) == simdjson::SUCCESS && max_tokens > 0) {
            max_image_tokens_ = static_cast<int>(max_tokens);
        }
        for (int c = 0; c < 3; ++c) {
            if (image_std_[c] == 0.0f) image_std_[c] = 1.0f;
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool MuseGlimmerVisionEncoder::load(Context& ctx,
                                    ModelWeights& weights,
                                    const ModelSpec& spec,
                                    const std::string& model_dir,
                                    std::string* error_message) {
    release();
    ctx_ = &ctx;

    if (!spec.vision.enabled) {
        set_error(error_message, "MuseGlimmerVisionEncoder: vision_config is missing");
        return false;
    }
    const VisionConfig& vc = spec.vision;
    depth_ = vc.depth;
    hidden_size_ = vc.hidden_size;
    intermediate_size_ = vc.intermediate_size;
    num_heads_ = vc.num_heads;
    patch_size_ = vc.patch_size;
    patch_temporal_ = vc.temporal_patch_size > 0 ? vc.temporal_patch_size : 1;
    merge_size_ = std::max(1, vc.spatial_merge_size);
    pos_emb_height_ = vc.pos_emb_height > 0 ? vc.pos_emb_height : 32;
    pos_emb_width_ = vc.pos_emb_width > 0 ? vc.pos_emb_width : 32;
    projector_hidden_ = vc.projector_hidden_size;
    layer_norm_eps_ = vc.layer_norm_eps;
    rope_theta_ = vc.rope_theta > 0.0f ? vc.rope_theta : 10000.0f;
    text_rms_norm_eps_ = spec.muse_glimmer_text.rms_norm_eps;
    max_image_tokens_ = 4096;
    image_mean_[0] = image_mean_[1] = image_mean_[2] = 0.5f;
    image_std_[0] = image_std_[1] = image_std_[2] = 0.5f;
    read_preprocessor(model_dir);

    if (depth_ <= 0 || hidden_size_ <= 0 || intermediate_size_ <= 0 || num_heads_ <= 0 ||
        patch_size_ <= 0 || projector_hidden_ <= 0) {
        set_error(error_message, "MuseGlimmerVisionEncoder: invalid vision config dimensions");
        return false;
    }
    if (hidden_size_ % num_heads_ != 0 || (hidden_size_ / num_heads_) % 4 != 0) {
        set_error(error_message, "MuseGlimmerVisionEncoder: hidden_size / num_heads must be divisible by 4");
        return false;
    }
    head_dim_ = hidden_size_ / num_heads_;
    patch_dim_ = patch_temporal_ * 3 * patch_size_ * patch_size_;
    vision_out_hidden_ = hidden_size_ * merge_size_ * merge_size_;
    if (pos_emb_height_ != pos_emb_width_) {
        set_error(error_message, "MuseGlimmerVisionEncoder: non-square position grid is unsupported (HF FIXME)");
        return false;
    }

    // patch embedder: Linear(vision_input_dim -> hidden, no bias) + bilinear pos table.
    Tensor* patch_w = ensure_bf16(weights, "model.vision_tower.patch_embedder.patch_embedding.weight", error_message);
    if (!patch_w) return false;
    if (patch_w->numel() != static_cast<int64_t>(hidden_size_) * patch_dim_) {
        std::ostringstream oss;
        oss << "patch_embedding.weight has " << patch_w->numel() << " elements, expected "
            << static_cast<int64_t>(hidden_size_) * patch_dim_ << " (hidden x temporal*3*patch^2)";
        set_error(error_message, oss.str());
        return false;
    }
    patch_proj_ = Linear();
    patch_proj_.init(ctx, *patch_w, patch_dim_, hidden_size_);
    if (!read_pos_table(weights, "model.vision_tower.patch_embedder.position_embedding_table.weight",
                        static_cast<int64_t>(pos_emb_height_) * pos_emb_width_, error_message)) {
        return false;
    }

    if (!load_tensor(weights, "model.vision_tower.ln_pre.weight", &ln_pre_weight_, hidden_size_, error_message) ||
        !load_tensor(weights, "model.vision_tower.ln_pre.bias", &ln_pre_bias_, hidden_size_, error_message) ||
        !load_tensor(weights, "model.vision_tower.ln_post.weight", &ln_post_weight_, hidden_size_, error_message) ||
        !load_tensor(weights, "model.vision_tower.ln_post.bias", &ln_post_bias_, hidden_size_, error_message)) {
        return false;
    }

    layers_.resize(static_cast<size_t>(depth_));
    for (int i = 0; i < depth_; ++i) {
        LayerWeights& lw = layers_[static_cast<size_t>(i)];
        const std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        lw.window = vc.is_window_layer(i);
        if (!load_tensor(weights, p + "norm1.weight", &lw.norm1_weight, hidden_size_, error_message) ||
            !load_tensor(weights, p + "norm1.bias", &lw.norm1_bias, hidden_size_, error_message) ||
            !load_tensor(weights, p + "norm2.weight", &lw.norm2_weight, hidden_size_, error_message) ||
            !load_tensor(weights, p + "norm2.bias", &lw.norm2_bias, hidden_size_, error_message) ||
            !load_tensor(weights, p + "attn.q_proj.bias", &lw.q_bias, hidden_size_, error_message) ||
            !load_tensor(weights, p + "attn.k_proj.bias", &lw.k_bias, hidden_size_, error_message) ||
            !load_tensor(weights, p + "attn.v_proj.bias", &lw.v_bias, hidden_size_, error_message) ||
            !load_tensor(weights, p + "attn.proj.bias", &lw.proj_bias, hidden_size_, error_message) ||
            !load_tensor(weights, p + "mlp.fc1.bias", &lw.fc1_bias, intermediate_size_, error_message) ||
            !load_tensor(weights, p + "mlp.fc2.bias", &lw.fc2_bias, hidden_size_, error_message)) {
            return false;
        }
        if (!init_linear(weights, p + "attn.q_proj.weight", hidden_size_, hidden_size_, lw.q_proj, error_message) ||
            !init_linear(weights, p + "attn.k_proj.weight", hidden_size_, hidden_size_, lw.k_proj, error_message) ||
            !init_linear(weights, p + "attn.v_proj.weight", hidden_size_, hidden_size_, lw.v_proj, error_message) ||
            !init_linear(weights, p + "attn.proj.weight", hidden_size_, hidden_size_, lw.proj, error_message) ||
            !init_linear(weights, p + "mlp.fc1.weight", hidden_size_, intermediate_size_, lw.fc1, error_message) ||
            !init_linear(weights, p + "mlp.fc2.weight", intermediate_size_, hidden_size_, lw.fc2, error_message)) {
            return false;
        }
    }

    if (!init_linear(weights, "model.vision_adapter.fc1.weight", vision_out_hidden_, projector_hidden_,
                     adapter_fc1_, error_message) ||
        !init_linear(weights, "model.vision_adapter.fc2.weight", projector_hidden_, projector_hidden_,
                     adapter_fc2_, error_message)) {
        return false;
    }
    Tensor* proj_w = ensure_bf16(weights, "model.vision_projection.weight", error_message);
    if (!proj_w) return false;
    if (proj_w->numel() % projector_hidden_ != 0) {
        set_error(error_message, "vision_projection.weight has incompatible shape");
        return false;
    }
    out_hidden_size_ = static_cast<int>(proj_w->numel() / projector_hidden_);
    if (out_hidden_size_ != spec.muse_glimmer_text.hidden_size) {
        std::ostringstream oss;
        oss << "MuseGlimmerVisionEncoder: vision_projection rows (" << out_hidden_size_
            << ") differ from text_config.hidden_size (" << spec.muse_glimmer_text.hidden_size << ")";
        AILA_LOG_WARN("[Vision] %s", oss.str().c_str());
    }
    projection_ = Linear();
    projection_.init(ctx, *proj_w, projector_hidden_, out_hidden_size_);

    loaded_ = true;
    return true;
}

// ---------------------------------------------------------------------------
// Plan (window order, RoPE coordinates, segments, interpolated pos embeddings)
// ---------------------------------------------------------------------------

bool MuseGlimmerVisionEncoder::build_plan(int width, int height, Plan& plan, std::string* error_message) const {
    const int align = patch_size_ * merge_size_;
    smart_resize(height, width, align, max_image_tokens_, plan.target_h, plan.target_w);
    plan.target_h = std::max(align, (plan.target_h / align) * align);
    plan.target_w = std::max(align, (plan.target_w / align) * align);
    plan.grid_h = plan.target_h / patch_size_;
    plan.grid_w = plan.target_w / patch_size_;
    if (plan.grid_h <= 0 || plan.grid_w <= 0) {
        set_error(error_message, "invalid patch grid after resize");
        return false;
    }
    if (plan.grid_h % merge_size_ != 0 || plan.grid_w % merge_size_ != 0) {
        set_error(error_message, "patch grid is not divisible by merge_size");
        return false;
    }
    if (plan.grid_h != plan.grid_w) {
        set_error(error_message, "non-square patch grid is unsupported by the HF vision code");
        return false;
    }
    plan.patch_tokens = plan.grid_h * plan.grid_w;
    plan.merged_h = plan.grid_h / merge_size_;
    plan.merged_w = plan.grid_w / merge_size_;
    plan.out_tokens = plan.merged_h * plan.merged_w;

    // Window reorder (get_vision_window_index with spatial_merge_size = 1).
    const int win = pos_emb_height_;
    const int pad_h = win - plan.grid_h % win;
    const int pad_w = win - plan.grid_w % win;
    const int n_win_h = (plan.grid_h + pad_h) / win;
    const int n_win_w = (plan.grid_w + pad_w) / win;
    plan.window_index.clear();
    plan.window_index.reserve(static_cast<size_t>(plan.patch_tokens));
    plan.win_seg_start.assign(static_cast<size_t>(plan.patch_tokens), 0);
    plan.win_seg_end.assign(static_cast<size_t>(plan.patch_tokens), 0);
    std::vector<std::pair<int, int>> segments;
    for (int wh = 0; wh < n_win_h; ++wh) {
        for (int ww = 0; ww < n_win_w; ++ww) {
            const int start = static_cast<int>(plan.window_index.size());
            for (int i = 0; i < win; ++i) {
                const int h = wh * win + i;
                if (h >= plan.grid_h) continue;
                for (int j = 0; j < win; ++j) {
                    const int w = ww * win + j;
                    if (w >= plan.grid_w) continue;
                    plan.window_index.push_back(h * plan.grid_w + w);
                }
            }
            const int end = static_cast<int>(plan.window_index.size());
            if (end > start) segments.emplace_back(start, end);
        }
    }
    if (static_cast<int>(plan.window_index.size()) != plan.patch_tokens) {
        set_error(error_message, "window plan produced an incomplete token order");
        return false;
    }
    for (const auto& seg : segments) {
        for (int k = seg.first; k < seg.second; ++k) {
            plan.win_seg_start[static_cast<size_t>(k)] = seg.first;
            plan.win_seg_end[static_cast<size_t>(k)] = seg.second;
        }
    }
    plan.inverse_index.assign(static_cast<size_t>(plan.patch_tokens), 0);
    for (int k = 0; k < plan.patch_tokens; ++k) {
        plan.inverse_index[static_cast<size_t>(plan.window_index[static_cast<size_t>(k)])] = k;
    }

    // Axial RoPE positions in window order: (h, w) -> (w + 1, h + 1).
    plan.pos_w.resize(static_cast<size_t>(plan.patch_tokens));
    plan.pos_h.resize(static_cast<size_t>(plan.patch_tokens));
    for (int k = 0; k < plan.patch_tokens; ++k) {
        const int token = plan.window_index[static_cast<size_t>(k)];
        const int h = token / plan.grid_w;
        const int w = token % plan.grid_w;
        plan.pos_w[static_cast<size_t>(k)] = w + 1;
        plan.pos_h[static_cast<size_t>(k)] = h + 1;
    }

    // Bilinear position-table resampling (get_vision_interpolation_indices_and_weights,
    // align_corners=False, padding="zeros"). HF passes grid_thw[:, [0, 2, 1]], so the helper
    // decodes the raster patch index over (heights=grid_w, widths=grid_h); with square grids
    // this is row = h, col = w and the table index is row_tap * side + col_tap.
    const int side = pos_emb_height_;
    const int heights = plan.grid_w;
    const int widths = plan.grid_h;
    plan.pos_embed.assign(static_cast<size_t>(plan.patch_tokens) * hidden_size_, 0.0f);
    auto axis_taps = [side](int index, int size, int taps[2], float wts[2]) {
        const float src = (static_cast<float>(index) + 0.5f) * static_cast<float>(side) /
                              static_cast<float>(size) - 0.5f;
        const float fl = std::floor(src);
        const int base = static_cast<int>(fl);
        for (int o = 0; o < 2; ++o) {
            const int raw = base + o;
            taps[o] = std::min(std::max(raw, 0), side - 1);
            float w = 1.0f - std::fabs(src - fl - static_cast<float>(o));
            if (w < 0.0f) w = 0.0f;
            if (raw < 0 || raw > side - 1) w = 0.0f;
            wts[o] = w;
        }
    };
    for (int p = 0; p < plan.patch_tokens; ++p) {
        const int row = p / widths;
        const int col = p % widths;
        int r_taps[2], c_taps[2];
        float r_w[2], c_w[2];
        axis_taps(row, heights, r_taps, r_w);
        axis_taps(col, widths, c_taps, c_w);
        float* dst = &plan.pos_embed[static_cast<size_t>(p) * hidden_size_];
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const float w = r_w[i] * c_w[j];
                if (w == 0.0f) continue;
                const int table_row = r_taps[i] * side + c_taps[j];
                const float* src = &pos_table_host_[static_cast<size_t>(table_row) * hidden_size_];
                for (int d = 0; d < hidden_size_; ++d) dst[d] += w * src[d];
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

void MuseGlimmerVisionEncoder::capture_tensor(Context& ctx, Tensor& src, std::vector<float>& dst) {
    const int64_t n = src.numel();
    dst.assign(static_cast<size_t>(n), 0.0f);
    if (n <= 0) return;
    std::vector<bf16> host(static_cast<size_t>(n));
    ctx.memcpy_d2h(host.data(), src.data(), host.size() * sizeof(bf16));
    ctx.synchronize();
    for (size_t i = 0; i < host.size(); ++i) dst[i] = static_cast<float>(host[i]);
}

bool MuseGlimmerVisionEncoder::forward(const uint8_t* rgb,
                                       int width,
                                       int height,
                                       std::vector<bf16>& out,
                                       int* out_tokens,
                                       int* grid_h,
                                       int* grid_w,
                                       std::string* error_message) {
    return forward_impl(rgb, width, height, out, out_tokens, grid_h, grid_w, nullptr, error_message);
}

bool MuseGlimmerVisionEncoder::forward(const uint8_t* rgb,
                                       int width,
                                       int height,
                                       std::vector<bf16>& out,
                                       int* out_tokens,
                                       int* grid_h,
                                       int* grid_w,
                                       MuseGlimmerVisionCapture* capture,
                                       std::string* error_message) {
    return forward_impl(rgb, width, height, out, out_tokens, grid_h, grid_w, capture, error_message);
}

bool MuseGlimmerVisionEncoder::forward_impl(const uint8_t* rgb,
                                           int width,
                                           int height,
                                           std::vector<bf16>& out,
                                           int* out_tokens,
                                           int* grid_h,
                                           int* grid_w,
                                           MuseGlimmerVisionCapture* capture,
                                           std::string* error_message) {
    if (!loaded_ || !ctx_) {
        set_error(error_message, "MuseGlimmerVisionEncoder is not loaded");
        return false;
    }
    if (!rgb || width <= 0 || height <= 0) {
        set_error(error_message, "MuseGlimmerVisionEncoder: empty image");
        return false;
    }
    Context& ctx = *ctx_;

    Plan plan;
    if (!build_plan(width, height, plan, error_message)) return false;
    const int n = plan.patch_tokens;

    // ---- host preprocessing: resize (if needed), normalize, patchify (temporal duplicated) ----
    std::vector<uint8_t> resized;
    const uint8_t* pixels = rgb;
    if (plan.target_w != width || plan.target_h != height) {
        resize_rgb_bicubic(std::vector<uint8_t>(rgb, rgb + static_cast<size_t>(width) * height * 3),
                           width, height, plan.target_w, plan.target_h, resized);
        pixels = resized.data();
    }
    std::vector<bf16> patch_rows_host(static_cast<size_t>(n) * patch_dim_);
    for (int ph = 0; ph < plan.grid_h; ++ph) {
        for (int pw = 0; pw < plan.grid_w; ++pw) {
            bf16* dst = &patch_rows_host[(static_cast<size_t>(ph) * plan.grid_w + pw) * patch_dim_];
            int pos = 0;
            for (int t = 0; t < patch_temporal_; ++t) {
                for (int c = 0; c < 3; ++c) {
                    for (int y = 0; y < patch_size_; ++y) {
                        const int iy = ph * patch_size_ + y;
                        for (int x = 0; x < patch_size_; ++x) {
                            const int ix = pw * patch_size_ + x;
                            const uint8_t v = pixels[(static_cast<size_t>(iy) * plan.target_w + ix) * 3 + c];
                            const float f = (static_cast<float>(v) / 255.0f - image_mean_[c]) / image_std_[c];
                            dst[pos++] = bf16(f);
                        }
                    }
                }
            }
        }
    }
    std::vector<bf16> pos_embed_host(plan.pos_embed.size());
    for (size_t i = 0; i < plan.pos_embed.size(); ++i) pos_embed_host[i] = bf16(plan.pos_embed[i]);

    // ---- device buffers ----
    const int hidden = hidden_size_;
    const int inter = intermediate_size_;
    Tensor patch_in = Tensor::allocate(ctx, {n, patch_dim_}, aila::DType::bf16);
    Tensor h_a = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor h_b = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor normed = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor q = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor k = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor v = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor attn = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor ffn = Tensor::allocate(ctx, {n, inter}, aila::DType::bf16);
    Tensor pos_dev = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor state = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor state_next = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor merged = Tensor::allocate(ctx, {plan.out_tokens, vision_out_hidden_}, aila::DType::bf16);
    Tensor adapter1 = Tensor::allocate(ctx, {plan.out_tokens, projector_hidden_}, aila::DType::bf16);
    Tensor adapter2 = Tensor::allocate(ctx, {plan.out_tokens, projector_hidden_}, aila::DType::bf16);
    Tensor projected = Tensor::allocate(ctx, {plan.out_tokens, out_hidden_size_}, aila::DType::bf16);
    Tensor final_out = Tensor::allocate(ctx, {plan.out_tokens, out_hidden_size_}, aila::DType::bf16);

    auto make_int_tensor = [&](const std::vector<int>& host) -> Tensor {
        Tensor t = Tensor::allocate(ctx, {static_cast<int64_t>(host.size())}, aila::DType::s32);
        if (!host.empty()) {
            ctx.memcpy_h2d(t.data(), host.data(), host.size() * sizeof(int));
        }
        return t;
    };
    const std::vector<int> full_seg_start(static_cast<size_t>(n), 0);
    const std::vector<int> full_seg_end(static_cast<size_t>(n), n);
    Tensor window_index_dev = make_int_tensor(plan.window_index);
    Tensor inverse_index_dev = make_int_tensor(plan.inverse_index);
    Tensor pos_w_dev = make_int_tensor(plan.pos_w);
    Tensor pos_h_dev = make_int_tensor(plan.pos_h);
    Tensor win_seg_start_dev = make_int_tensor(plan.win_seg_start);
    Tensor win_seg_end_dev = make_int_tensor(plan.win_seg_end);
    Tensor full_seg_start_dev = make_int_tensor(full_seg_start);
    Tensor full_seg_end_dev = make_int_tensor(full_seg_end);

    // Pixel-shuffle permutation into merge_size^2 blocks (raster order).
    std::vector<int> perm_host;
    perm_host.reserve(static_cast<size_t>(plan.out_tokens) * merge_size_ * merge_size_);
    for (int bh = 0; bh < plan.merged_h; ++bh) {
        for (int bw = 0; bw < plan.merged_w; ++bw) {
            for (int i = 0; i < merge_size_; ++i) {
                for (int j = 0; j < merge_size_; ++j) {
                    perm_host.push_back((bh * merge_size_ + i) * plan.grid_w + (bw * merge_size_ + j));
                }
            }
        }
    }
    Tensor perm_dev = make_int_tensor(perm_host);

    ctx.memcpy_h2d(patch_in.data(), patch_rows_host.data(), patch_rows_host.size() * sizeof(bf16));
    ctx.memcpy_h2d(pos_dev.data(), pos_embed_host.data(), pos_embed_host.size() * sizeof(bf16));

    const bool capture_on = capture && capture->enabled;
    if (capture_on) {
        capture->patch_tokens = n;
        capture->out_tokens = plan.out_tokens;
        capture->layer_out.clear();
        capture->layer_out.reserve(static_cast<size_t>(depth_) * n * hidden);
    }

    // ---- patch embedder: Linear + bilinear position embedding ----
    patch_proj_.forward(ctx, patch_in, h_a, n);
    ops::residual_add(ctx, h_a, pos_dev, n * hidden);
    if (capture_on) capture_tensor(ctx, h_a, capture->patch_embed);

    ops::layer_norm(ctx, h_a, *ln_pre_weight_, *ln_pre_bias_, layer_norm_eps_, normed, n, hidden);
    if (capture_on) capture_tensor(ctx, normed, capture->ln_pre);

    // Move into window order for every layer (HF keeps the window order through the stack).
    gather_rows(ctx, normed, state, static_cast<const int*>(window_index_dev.data()), n, hidden);

    const int* seg_start_dev = static_cast<const int*>(win_seg_start_dev.data());
    const int* seg_end_dev = static_cast<const int*>(win_seg_end_dev.data());
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    for (int i = 0; i < depth_; ++i) {
        LayerWeights& lw = layers_[static_cast<size_t>(i)];

        ops::layer_norm(ctx, state, *lw.norm1_weight, *lw.norm1_bias, 1e-5f, normed, n, hidden);
        lw.q_proj.forward(ctx, normed, q, n);
        ops::bias_add_inplace(ctx, q, *lw.q_bias, n, hidden);
        lw.k_proj.forward(ctx, normed, k, n);
        ops::bias_add_inplace(ctx, k, *lw.k_bias, n, hidden);
        lw.v_proj.forward(ctx, normed, v, n);
        ops::bias_add_inplace(ctx, v, *lw.v_bias, n, hidden);

        axial_rope_inplace(ctx, q, n, num_heads_, head_dim_,
                           static_cast<const int*>(pos_w_dev.data()),
                           static_cast<const int*>(pos_h_dev.data()), rope_theta_);
        axial_rope_inplace(ctx, k, n, num_heads_, head_dim_,
                           static_cast<const int*>(pos_w_dev.data()),
                           static_cast<const int*>(pos_h_dev.data()), rope_theta_);

        const int* use_start = lw.window ? seg_start_dev : static_cast<const int*>(full_seg_start_dev.data());
        const int* use_end = lw.window ? seg_end_dev : static_cast<const int*>(full_seg_end_dev.data());
        segment_attention(ctx, q, k, v, attn, n, num_heads_, head_dim_, use_start, use_end, attn_scale);

        lw.proj.forward(ctx, attn, state_next, n);
        ops::bias_add_inplace(ctx, state_next, *lw.proj_bias, n, hidden);
        ops::residual_add(ctx, state, state_next, n * hidden);

        ops::layer_norm(ctx, state, *lw.norm2_weight, *lw.norm2_bias, 1e-5f, normed, n, hidden);
        lw.fc1.forward(ctx, normed, ffn, n);
        ops::bias_add_inplace(ctx, ffn, *lw.fc1_bias, n, inter);
        gelu_exact_inplace(ctx, ffn, n * inter);
        lw.fc2.forward(ctx, ffn, state_next, n);
        ops::bias_add_inplace(ctx, state_next, *lw.fc2_bias, n, hidden);
        ops::residual_add(ctx, state, state_next, n * hidden);

        if (capture_on) {
            std::vector<float> layer_win;
            capture_tensor(ctx, state, layer_win);
            capture->layer_out.resize(capture->layer_out.size() + static_cast<size_t>(n) * hidden);
            float* dst = capture->layer_out.data() + (capture->layer_out.size() - static_cast<size_t>(n) * hidden);
            for (int token = 0; token < n; ++token) {
                // state holds window order; inverse_index maps raster token -> window slot.
                const float* src =
                    &layer_win[static_cast<size_t>(plan.inverse_index[static_cast<size_t>(token)]) * hidden];
                std::memcpy(dst + static_cast<size_t>(token) * hidden, src,
                            static_cast<size_t>(hidden) * sizeof(float));
            }
        }
    }

    // Back to raster order, final LayerNorm, pixel shuffle.
    gather_rows(ctx, state, h_a, static_cast<const int*>(inverse_index_dev.data()), n, hidden);
    ops::layer_norm(ctx, h_a, *ln_post_weight_, *ln_post_bias_, layer_norm_eps_, normed, n, hidden);
    if (capture_on) capture_tensor(ctx, normed, capture->ln_post);

    merge_pixel_shuffle(ctx, normed, merged, static_cast<const int*>(perm_dev.data()),
                        plan.out_tokens, hidden, merge_size_);
    if (capture_on) capture_tensor(ctx, merged, capture->merged);

    // Adapter (gelu -> linear -> gelu) and projection (no biases), then weightless RMSNorm.
    const int t = plan.out_tokens;
    adapter_fc1_.forward(ctx, merged, adapter1, t);
    gelu_exact_inplace(ctx, adapter1, t * projector_hidden_);
    if (capture_on) capture_tensor(ctx, adapter1, capture->adapter_fc1_gelu);
    adapter_fc2_.forward(ctx, adapter1, adapter2, t);
    gelu_exact_inplace(ctx, adapter2, t * projector_hidden_);
    if (capture_on) capture_tensor(ctx, adapter2, capture->adapter_fc2_gelu);
    projection_.forward(ctx, adapter2, projected, t);
    if (capture_on) capture_tensor(ctx, projected, capture->projection);
    ops::rms_norm_unweighted(ctx, projected, text_rms_norm_eps_, final_out, t, out_hidden_size_);
    if (capture_on) capture_tensor(ctx, final_out, capture->final_out);

    out.resize(static_cast<size_t>(t) * out_hidden_size_);
    ctx.memcpy_d2h(out.data(), final_out.data(), out.size() * sizeof(bf16));
    ctx.synchronize();

    if (out_tokens) *out_tokens = t;
    if (grid_h) *grid_h = plan.merged_h;
    if (grid_w) *grid_w = plan.merged_w;
    return true;
}

} // namespace vision
} // namespace aila
