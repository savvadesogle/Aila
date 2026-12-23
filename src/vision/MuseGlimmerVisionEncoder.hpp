#pragma once

#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "../ops/Ops.hpp"
#include "engine/Types.hpp"
#include "utils/SafeTensors.hpp"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace aila {
namespace vision {

using bf16 = sycl::ext::oneapi::bfloat16;

// Optional intermediate capture of one forward pass (unit tests / parity checks only).
// Every buffer holds fp32 values converted from the bf16 device activations, in raster
// (patch) order and in the layout documented per field.
struct MuseGlimmerVisionCapture {
    bool enabled = false;

    std::vector<float> patch_embed;      // [patch_tokens, hidden] after patch linear + pos emb
    std::vector<float> ln_pre;           // [patch_tokens, hidden]
    std::vector<float> layer_out;        // [depth, patch_tokens, hidden] after each layer
    std::vector<float> ln_post;          // [patch_tokens, hidden]
    std::vector<float> merged;           // [out_tokens, hidden * merge^2]
    std::vector<float> adapter_fc1_gelu; // [out_tokens, projector_hidden]
    std::vector<float> adapter_fc2_gelu; // [out_tokens, projector_hidden]
    std::vector<float> projection;       // [out_tokens, text_hidden]
    std::vector<float> final_out;        // [out_tokens, text_hidden]

    int patch_tokens = 0;
    int out_tokens = 0;
};

// Muse Glimmer 1.5 vision tower (ViT): patch embedder -> 50 transformer layers with
// window/full attention and axial 2D RoPE -> LayerNorm -> merge_size^2 pixel shuffle
// -> adapter (gelu MLP) -> projection -> weightless RMSNorm.
//
// Standalone module: loads dense BF16 weights by prefix from a ModelWeights container
// (model.vision_tower.*, model.vision_adapter.*, model.vision_projection.*), runs one
// image per forward() call on the SYCL device of the Context, and returns the projected
// token embeddings. Chat/placeholder integration lives in the backend, not here.
//
// Preprocessing follows processor_config.json (MuseGlimmerImageProcessor): aspect-preserving
// resize to a patch*merge grid under the 4096-token cap, rescale 1/255, normalize with
// mean/std 0.5, then patchify with the temporal dimension duplicated (single image).
// The resize filter is a host bicubic, not the exact PIL LANCZOS, so images that need
// resampling do not match the processor bit for bit (aligned images do).
class MuseGlimmerVisionEncoder {
public:
    MuseGlimmerVisionEncoder();
    ~MuseGlimmerVisionEncoder();

    // Resolves every vision tensor from `weights` (uploading host-only tensors through `ctx`).
    // `spec.vision` supplies the dimensions; `model_dir` is only used for the optional
    // processor_config.json (image mean/std).
    bool load(Context& ctx,
              ModelWeights& weights,
              const ModelSpec& spec,
              const std::string& model_dir,
              std::string* error_message);

    bool ready() const { return loaded_; }

    // Final embedding width written to the language model (text_config.hidden_size, e.g. 6656).
    int output_hidden_size() const { return out_hidden_size_; }
    // Width of the vision tower output before the adapter (hidden_size * merge_size^2).
    int vision_hidden_size() const { return vision_out_hidden_; }
    int depth() const { return depth_; }
    // True when layer `layer_idx` uses window attention (otherwise full attention).
    bool is_window_layer(int layer_idx) const;

    // Number of image tokens forward() returns for a width x height RGB image
    // (after smart resize and merge_size^2 pixel shuffle).
    int num_image_tokens(int width, int height) const;

    // Encodes one RGB uint8 HWC image. `out` receives [out_tokens, output_hidden_size_]
    // bf16 embeddings, `grid_h`/`grid_w` the merged token grid, `out_tokens` = grid_h*grid_w.
    bool forward(const uint8_t* rgb,
                 int width,
                 int height,
                 std::vector<bf16>& out,
                 int* out_tokens,
                 int* grid_h,
                 int* grid_w,
                 std::string* error_message);

    // Same as above, optionally filling `capture` with intermediate activations.
    bool forward(const uint8_t* rgb,
                 int width,
                 int height,
                 std::vector<bf16>& out,
                 int* out_tokens,
                 int* grid_h,
                 int* grid_w,
                 MuseGlimmerVisionCapture* capture,
                 std::string* error_message);

    // Releases every device buffer owned by the encoder (weights stay in ModelWeights).
    void release();

private:
    struct LayerWeights {
        Tensor* norm1_weight = nullptr;
        Tensor* norm1_bias = nullptr;
        Tensor* norm2_weight = nullptr;
        Tensor* norm2_bias = nullptr;
        Linear q_proj;
        Tensor* q_bias = nullptr;
        Linear k_proj;
        Tensor* k_bias = nullptr;
        Linear v_proj;
        Tensor* v_bias = nullptr;
        Linear proj;
        Tensor* proj_bias = nullptr;
        Linear fc1;
        Tensor* fc1_bias = nullptr;
        Linear fc2;
        Tensor* fc2_bias = nullptr;
        bool window = false;
    };

    struct Plan {
        int target_w = 0;
        int target_h = 0;
        int grid_h = 0;
        int grid_w = 0;
        int patch_tokens = 0;
        int merged_h = 0;
        int merged_w = 0;
        int out_tokens = 0;
        std::vector<int> window_index;  // [patch_tokens] raster token -> window-order slot
        std::vector<int> inverse_index; // [patch_tokens] window-order slot -> raster token
        std::vector<int> pos_w;         // [patch_tokens] window-ordered RoPE coordinates
        std::vector<int> pos_h;
        std::vector<int> win_seg_start; // [patch_tokens] window attention segment per token
        std::vector<int> win_seg_end;
        std::vector<float> pos_embed;   // [patch_tokens, hidden] bf16-rounded values
    };

    bool load_tensor(ModelWeights& weights,
                     const std::string& name,
                     Tensor** out,
                     int64_t expected_numel,
                     std::string* error_message);
    bool init_linear(ModelWeights& weights,
                     const std::string& name,
                     int in_features,
                     int out_features,
                     Linear& dst,
                     std::string* error_message);
    Tensor* ensure_bf16(ModelWeights& weights,
                        const std::string& name,
                        std::string* error_message);
    bool read_pos_table(ModelWeights& weights,
                        const std::string& name,
                        int64_t expected_rows,
                        std::string* error_message);
    bool read_preprocessor(const std::string& model_dir);

    bool build_plan(int width, int height, Plan& plan, std::string* error_message) const;

    bool forward_impl(const uint8_t* rgb,
                      int width,
                      int height,
                      std::vector<bf16>& out,
                      int* out_tokens,
                      int* grid_h,
                      int* grid_w,
                      MuseGlimmerVisionCapture* capture,
                      std::string* error_message);

    void capture_tensor(Context& ctx, Tensor& src, std::vector<float>& dst);

    bool loaded_ = false;
    Context* ctx_ = nullptr;

    int depth_ = 0;
    int hidden_size_ = 0;
    int intermediate_size_ = 0;
    int num_heads_ = 0;
    int head_dim_ = 0;
    int patch_size_ = 14;
    int patch_temporal_ = 2;
    int merge_size_ = 2;
    int pos_emb_height_ = 32;
    int pos_emb_width_ = 32;
    int projector_hidden_ = 0;
    int vision_out_hidden_ = 0; // hidden_size * merge_size^2
    int out_hidden_size_ = 0;   // text hidden size (vision_projection rows)
    float layer_norm_eps_ = 1e-5f;
    float rope_theta_ = 10000.0f;
    float text_rms_norm_eps_ = 1e-5f;

    float image_mean_[3] = {0.5f, 0.5f, 0.5f};
    float image_std_[3] = {0.5f, 0.5f, 0.5f};
    int max_image_tokens_ = 4096;

    Linear patch_proj_;
    int patch_dim_ = 0;
    std::vector<float> pos_table_host_; // [pos_emb_height*pos_emb_width, hidden] fp32

    Tensor* ln_pre_weight_ = nullptr;
    Tensor* ln_pre_bias_ = nullptr;
    Tensor* ln_post_weight_ = nullptr;
    Tensor* ln_post_bias_ = nullptr;

    std::vector<LayerWeights> layers_;

    Linear adapter_fc1_;
    Linear adapter_fc2_;
    Linear projection_;

    std::deque<Tensor> owned_weights_; // f32 cast copies created at load
};

} // namespace vision
} // namespace aila
