// Parity and behaviour tests for aila::vision::MuseGlimmerVisionEncoder.
//
// Fixtures live outside the repository in _research/mg15_vision (built by
// make_fixture.py + vision_ref.py there):
//   tiny/            root config + BF16 vision weights (hidden 64, 4 layers,
//                    [window, window, window, full], patch 4, temporal 2, merge 2,
//                    adapter 256->96->96, projection 96->128)
//   golden_vision.json  input RGB image + fp32 numpy reference captures
//   tiny_windowonly/  all-window variant used for the local-attention isolation check
//
// The test exits with 77 (ctest SKIP) when the fixture directory or a GPU is absent.
// Env overrides: AILA_MUSEGLIMMER_VISION_MODEL (tiny dir), AILA_MUSEGLIMMER_VISION_GOLDEN,
// AILA_MUSEGLIMMER_VISION_WINDOW_MODEL (tiny_windowonly dir).

#include "vision/MuseGlimmerVisionEncoder.hpp"

#include "core/Context.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"

#include "simdjson.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using aila::vision::MuseGlimmerVisionCapture;
using aila::vision::MuseGlimmerVisionEncoder;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cerr << "[FAIL] " << what << "\n";
    } else {
        std::cout << "[ ok ] " << what << "\n";
    }
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return "";
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string env_or_empty(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

std::filesystem::path find_fixture_root() {
    const std::string env = env_or_empty("AILA_MUSEGLIMMER_VISION_MODEL");
    if (!env.empty()) {
        std::filesystem::path p(env);
        if (std::filesystem::exists(p / "config.json")) return p.parent_path();
    }
    std::vector<std::filesystem::path> candidates;
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    for (const char* rel : {"_research/mg15_vision", "../_research/mg15_vision",
                            "../../_research/mg15_vision", "../../../_research/mg15_vision",
                            "../../../../_research/mg15_vision"}) {
        candidates.push_back(cwd / rel);
    }
    candidates.emplace_back("C:/aila/_research/mg15_vision");
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c / "tiny" / "config.json") &&
            std::filesystem::exists(c / "golden_vision.json")) {
            return c;
        }
    }
    return {};
}

std::vector<uint8_t> base64_decode(const std::string& in) {
    static const int8_t kInvalid = -1;
    int8_t table[256];
    std::fill(std::begin(table), std::end(table), kInvalid);
    const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) table[static_cast<uint8_t>(alphabet[i])] = static_cast<int8_t>(i);
    std::vector<uint8_t> out;
    out.reserve(in.size() * 3 / 4);
    int acc = 0;
    int bits = 0;
    for (char ch : in) {
        const int8_t v = table[static_cast<uint8_t>(ch)];
        if (v < 0) continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

struct Stats {
    double max_abs_diff = 0.0;
    double cosine = 0.0;
    double rel_l2 = 0.0;
    double golden_absmax = 0.0;
};

Stats compare(const float* got, const std::vector<double>& want, int64_t n) {
    Stats s;
    if (n <= 0) return s;
    double dot = 0.0;
    double ng = 0.0;
    double nw = 0.0;
    double diff_sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double g = got[i];
        const double w = want[static_cast<size_t>(i)];
        const double d = std::fabs(g - w);
        if (d > s.max_abs_diff) s.max_abs_diff = d;
        if (std::fabs(w) > s.golden_absmax) s.golden_absmax = std::fabs(w);
        dot += g * w;
        ng += g * g;
        nw += w * w;
        diff_sq += d * d;
    }
    s.cosine = (ng > 0.0 && nw > 0.0) ? dot / std::sqrt(ng * nw) : 1.0;
    s.rel_l2 = nw > 0.0 ? std::sqrt(diff_sq / nw) : 0.0;
    return s;
}

struct GoldenCapture {
    std::vector<int64_t> shape;
    std::vector<double> data;
};

struct Golden {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    int token_count = 0;
    int output_hidden_size = 0;
    std::vector<std::string> order;
    std::vector<GoldenCapture> captures;
};

bool parse_golden(const std::filesystem::path& path, Golden& out, std::string& err) {
    const std::string text = read_text(path);
    if (text.empty()) {
        err = "golden file is empty: " + path.string();
        return false;
    }
    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(text);
        simdjson::dom::element img;
        if (root.at_key("image").get(img) != simdjson::SUCCESS) {
            err = "golden: missing image";
            return false;
        }
        int64_t w = 0;
        int64_t h = 0;
        std::string_view b64;
        (void)img.at_key("width").get(w);
        (void)img.at_key("height").get(h);
        if (img.at_key("rgb_base64").get(b64) != simdjson::SUCCESS) {
            err = "golden: missing rgb_base64";
            return false;
        }
        out.width = static_cast<int>(w);
        out.height = static_cast<int>(h);
        out.rgb = base64_decode(std::string(b64));
        int64_t tokens = 0;
        int64_t hidden = 0;
        (void)root.at_key("token_count").get(tokens);
        (void)root.at_key("output_hidden_size").get(hidden);
        out.token_count = static_cast<int>(tokens);
        out.output_hidden_size = static_cast<int>(hidden);
        simdjson::dom::element caps;
        if (root.at_key("captures").get(caps) != simdjson::SUCCESS) {
            err = "golden: missing captures";
            return false;
        }
        for (auto field : caps.get_object()) {
            GoldenCapture cap;
            simdjson::dom::element shape;
            simdjson::dom::element data;
            if (field.value.at_key("shape").get(shape) != simdjson::SUCCESS ||
                field.value.at_key("data").get(data) != simdjson::SUCCESS) {
                err = "golden: bad capture " + std::string(field.key);
                return false;
            }
            for (auto d : shape.get_array()) {
                int64_t dim = 0;
                if (d.get_int64().get(dim) == simdjson::SUCCESS) cap.shape.push_back(dim);
            }
            for (auto v : data.get_array()) {
                double dv = 0.0;
                if (v.get_double().get(dv) == simdjson::SUCCESS) cap.data.push_back(dv);
            }
            out.order.emplace_back(field.key);
            out.captures.push_back(std::move(cap));
        }
    } catch (const std::exception& e) {
        err = std::string("golden parse failed: ") + e.what();
        return false;
    }
    return !out.captures.empty();
}

const GoldenCapture* find_capture(const Golden& g, const std::string& name) {
    for (size_t i = 0; i < g.order.size(); ++i) {
        if (g.order[i] == name) return &g.captures[i];
    }
    return nullptr;
}

void report_capture(const std::string& name, const float* got, const GoldenCapture& want) {
    const int64_t n = static_cast<int64_t>(want.data.size());
    const Stats s = compare(got, want.data, n);
    std::cout << "  " << name << ": max_abs_diff=" << s.max_abs_diff
              << " rel_l2=" << s.rel_l2 << " cosine=" << s.cosine
              << " golden_absmax=" << s.golden_absmax << "\n";
    const double diff_limit = 0.06 * std::max(1.0, s.golden_absmax);
    const bool ok = s.cosine >= 0.998 && s.max_abs_diff <= diff_limit;
    check(ok, "capture " + name + " within bf16 tolerance (cos>=0.998, max_abs<=6% of absmax)");
}

std::vector<uint8_t> make_image(int width, int height, uint32_t seed) {
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
    uint32_t state = seed;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float base = 127.5f + 80.0f * std::sin(0.4f * x + 0.7f * (c + 1)) *
                                               std::cos(0.3f * y + 0.2f * c);
                const float v = base + 30.0f * next();
                rgb[(static_cast<size_t>(y) * width + x) * 3 + c] =
                    static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(v))));
            }
        }
    }
    return rgb;
}

void test_tiny_parity(Context& ctx, const std::filesystem::path& root) {
    const std::filesystem::path dir = root / "tiny";
    const std::filesystem::path golden_path = root / "golden_vision.json";
    Golden golden;
    std::string err;
    if (!parse_golden(golden_path, golden, err)) {
        check(false, "parse golden_vision.json: " + err);
        return;
    }

    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir.string(), spec, &err)) {
        check(false, "ModelSpec::load_from_dir(tiny): " + err);
        return;
    }
    check(spec.family == ModelFamily::MuseGlimmer, "tiny config parses as ModelFamily::MuseGlimmer");
    check(spec.vision.enabled && spec.vision.depth == 4 && spec.vision.hidden_size == 64 &&
              spec.vision.num_heads == 2 && spec.vision.patch_size == 4 &&
              spec.vision.temporal_patch_size == 2 && spec.vision.spatial_merge_size == 2,
          "vision_config dims parsed from config.json");
    check(spec.vision.is_window_layer(0) && spec.vision.is_window_layer(1) &&
              spec.vision.is_window_layer(2) && !spec.vision.is_window_layer(3),
          "layer_types [window, window, window, full] parsed");

    ModelWeights weights = LoadModelWeightsFromDir(dir.string(), ctx);
    MuseGlimmerVisionEncoder encoder;
    if (!encoder.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny): " + err);
        return;
    }
    check(encoder.ready(), "encoder ready after load");
    check(encoder.output_hidden_size() == golden.output_hidden_size,
          "output_hidden_size matches text hidden size (" +
              std::to_string(encoder.output_hidden_size()) + ")");
    check(encoder.vision_hidden_size() == 256, "vision hidden size is hidden*merge^2 = 256");
    check(encoder.depth() == 4, "depth == 4");
    check(encoder.is_window_layer(0) && !encoder.is_window_layer(3),
          "encoder mirrors window/full layer pattern");

    // Preprocessing geometry on the tiny config (align = patch*merge = 8).
    check(encoder.num_image_tokens(32, 32) == 16, "num_image_tokens(32x32) == 16 (4x4 merged)");
    check(encoder.num_image_tokens(256, 256) == 1024,
          "num_image_tokens(256x256) == 1024 (32x32 aligned blocks -> 64x64 patches -> 32x32 merged)");
    check(encoder.num_image_tokens(512, 512) == 4096,
          "num_image_tokens(512x512) == 4096 (64x64 aligned blocks hit the 4096 token cap exactly)");

    std::vector<bf16> out;
    int tokens = 0;
    int grid_h = 0;
    int grid_w = 0;
    MuseGlimmerVisionCapture cap;
    cap.enabled = true;
    if (!encoder.forward(golden.rgb.data(), golden.width, golden.height, out, &tokens, &grid_h, &grid_w,
                         &cap, &err)) {
        check(false, "forward(tiny): " + err);
        return;
    }
    check(tokens == golden.token_count && grid_h == 4 && grid_w == 4,
          "forward returned " + std::to_string(tokens) + " tokens on a " + std::to_string(grid_w) + "x" +
              std::to_string(grid_h) + " merged grid");
    check(static_cast<int>(out.size()) == tokens * encoder.output_hidden_size(),
          "embedding buffer is [tokens, output_hidden_size]");

    std::cout << "-- tiny fixture parity --\n";
    auto check_named = [&](const std::string& name, const std::vector<float>& got) {
        const GoldenCapture* want = find_capture(golden, name);
        if (!want) {
            check(false, "golden capture missing: " + name);
            return;
        }
        const int64_t expected = static_cast<int64_t>(got.size());
        if (static_cast<int64_t>(want->data.size()) != expected) {
            check(false, "capture " + name + " size mismatch: got " + std::to_string(expected) +
                             ", golden " + std::to_string(want->data.size()));
            return;
        }
        report_capture(name, got.data(), *want);
    };

    check_named("patch_embed", cap.patch_embed);
    check_named("ln_pre", cap.ln_pre);
    const int per_layer = cap.patch_tokens * 64;
    for (int i = 0; i < encoder.depth(); ++i) {
        std::vector<float> layer(cap.layer_out.begin() + static_cast<size_t>(i) * per_layer,
                                 cap.layer_out.begin() + static_cast<size_t>(i + 1) * per_layer);
        check_named("layer_" + std::to_string(i), layer);
    }
    check_named("ln_post", cap.ln_post);
    check_named("merged", cap.merged);
    check_named("adapter_fc1_gelu", cap.adapter_fc1_gelu);
    check_named("adapter_fc2_gelu", cap.adapter_fc2_gelu);
    check_named("projection", cap.projection);
    check_named("final", cap.final_out);

    // Final bf16 embedding vs the fp32 golden final capture.
    const GoldenCapture* want_final = find_capture(golden, "final");
    check(want_final != nullptr, "golden final capture present");
    if (want_final) {
        std::vector<float> got(out.size());
        for (size_t i = 0; i < out.size(); ++i) got[i] = static_cast<float>(out[i]);
        const Stats s = compare(got.data(), want_final->data, static_cast<int64_t>(got.size()));
        std::cout << "  final(bf16 out): max_abs_diff=" << s.max_abs_diff << " rel_l2=" << s.rel_l2
                  << " cosine=" << s.cosine << "\n";
        check(s.cosine >= 0.998 && s.max_abs_diff <= 0.25,
              "final bf16 embeddings match golden (cos>=0.998, max_abs<=0.25)");
    }

    // Determinism: a second run must reproduce the same embeddings bitwise.
    std::vector<bf16> out2;
    if (encoder.forward(golden.rgb.data(), golden.width, golden.height, out2, &tokens, &grid_h, &grid_w,
                        &err)) {
        bool same = out2.size() == out.size();
        for (size_t i = 0; same && i < out.size(); ++i) {
            same = static_cast<float>(out2[i]) == static_cast<float>(out[i]);
        }
        check(same, "repeat forward is bitwise deterministic");
    } else {
        check(false, "repeat forward failed: " + err);
    }

    encoder.release();
    check(!encoder.ready(), "release() clears the loaded state");

    // Multi-window smoke: 64x64 -> 16x16 patches -> 8x8 merged tokens, 4x4 patch windows
    // (16 windows), exercising the window segments and the full-attention layer at scale.
    MuseGlimmerVisionEncoder fresh;
    if (!fresh.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny, second instance): " + err);
        return;
    }
    const std::vector<uint8_t> big = make_image(64, 64, 77u);
    std::vector<bf16> big_out;
    int big_tokens = 0;
    int big_gh = 0;
    int big_gw = 0;
    const bool big_ok = fresh.forward(big.data(), 64, 64, big_out, &big_tokens, &big_gh, &big_gw, &err);
    check(big_ok, "forward(64x64, 16 windows) succeeded" + (big_ok ? std::string() : (": " + err)));
    if (big_ok) {
        check(big_tokens == 64 && big_gh == 8 && big_gw == 8, "64x64 image yields 8x8 merged tokens");
        bool finite = true;
        double max_abs = 0.0;
        for (auto v : big_out) {
            const float f = static_cast<float>(v);
            if (!std::isfinite(f)) finite = false;
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(f)));
        }
        check(finite && max_abs < 20.0, "64x64 embeddings are finite and bounded");
    }
}

// All-window tiny model: perturbing pixels inside one window must leave every other
// window's merged token untouched, which is what window_attention guarantees (a global
// layer would mix the perturbation into every token).
void test_window_isolation(Context& ctx, const std::filesystem::path& root) {
    const std::string env = env_or_empty("AILA_MUSEGLIMMER_VISION_WINDOW_MODEL");
    const std::filesystem::path dir = env.empty() ? (root / "tiny_windowonly") : std::filesystem::path(env);
    if (!std::filesystem::exists(dir / "config.json")) {
        std::cout << "[skip] tiny_windowonly fixture not present\n";
        return;
    }
    std::string err;
    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir.string(), spec, &err)) {
        check(false, "ModelSpec::load_from_dir(tiny_windowonly): " + err);
        return;
    }
    check(spec.vision.depth == 2 && spec.vision.is_window_layer(0) && spec.vision.is_window_layer(1),
          "tiny_windowonly has two window_attention layers");
    ModelWeights weights = LoadModelWeightsFromDir(dir.string(), ctx);
    MuseGlimmerVisionEncoder encoder;
    if (!encoder.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny_windowonly): " + err);
        return;
    }
    // patch 2, merge 2, pos_emb_height 2 patches -> 8x8 image = 4x4 patches = 2x2 windows,
    // 2x2 merged tokens; window (0,0) covers pixels [0,4) x [0,4).
    const int w = 8;
    const int h = 8;
    std::vector<uint8_t> img = make_image(w, h, 1234u);
    std::vector<bf16> base;
    int tokens = 0;
    int gh = 0;
    int gw = 0;
    if (!encoder.forward(img.data(), w, h, base, &tokens, &gh, &gw, &err)) {
        check(false, "forward(tiny_windowonly base): " + err);
        return;
    }
    check(tokens == 4 && gh == 2 && gw == 2, "window fixture produces 2x2 merged tokens");
    std::vector<uint8_t> perturbed = img;
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            for (int c = 0; c < 3; ++c) {
                perturbed[(static_cast<size_t>(y) * w + x) * 3 + c] = static_cast<uint8_t>(255 - img[(static_cast<size_t>(y) * w + x) * 3 + c]);
            }
        }
    }
    std::vector<bf16> moved;
    if (!encoder.forward(perturbed.data(), w, h, moved, &tokens, &gh, &gw, &err)) {
        check(false, "forward(tiny_windowonly perturbed): " + err);
        return;
    }
    const int hidden = encoder.output_hidden_size();
    auto token_differs = [&](int token) {
        for (int d = 0; d < hidden; ++d) {
            const size_t idx = static_cast<size_t>(token) * hidden + d;
            if (static_cast<float>(moved[idx]) != static_cast<float>(base[idx])) return true;
        }
        return false;
    };
    check(token_differs(0), "window (0,0) token changes when pixels inside that window change");
    check(!token_differs(1) && !token_differs(2) && !token_differs(3),
          "tokens of the other three windows are unchanged (window attention is local)");
}

} // namespace

int main() {
    std::cout << "Running AilaMuseGlimmerVisionEncoderTests...\n";
    const std::filesystem::path root = find_fixture_root();
    if (root.empty()) {
        std::cout << "[SKIP] Muse Glimmer vision fixture not found (set AILA_MUSEGLIMMER_VISION_MODEL)\n";
        return 77;
    }
    const std::string golden_env = env_or_empty("AILA_MUSEGLIMMER_VISION_GOLDEN");
    if (!golden_env.empty() && golden_env != (root / "golden_vision.json").string()) {
        std::cout << "[info] AILA_MUSEGLIMMER_VISION_GOLDEN=" << golden_env
                  << " is not used; golden is read from the fixture root\n";
    }
    std::cout << "[info] fixture root: " << root.string() << "\n";

    Context* ctx = nullptr;
    try {
        ctx = new Context();
    } catch (const std::exception& e) {
        std::cout << "[SKIP] no usable SYCL device: " << e.what() << "\n";
        return 77;
    }

    try {
        test_tiny_parity(*ctx, root);
        test_window_isolation(*ctx, root);
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] exception: " << e.what() << "\n";
        ++g_failures;
    }
    delete ctx;

    if (g_failures == 0) {
        std::cout << "AilaMuseGlimmerVisionEncoderTests: all checks passed\n";
        return 0;
    }
    std::cout << "AilaMuseGlimmerVisionEncoderTests: " << g_failures << " check(s) failed\n";
    return 1;
}
