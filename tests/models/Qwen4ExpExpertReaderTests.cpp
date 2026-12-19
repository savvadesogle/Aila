#define _CRT_SECURE_NO_WARNINGS
#include "memory/BlockFile.hpp"
#include "models/Qwen4ExpExpertReader.hpp"
#include "utils/SafeTensors.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Test failure: " + msg);
    }
}

static std::string resolve_qwen4exp_model_dir() {
    const char* env_dir = std::getenv("AILA_QWEN4EXP_MODEL_DIR");
    if (env_dir && fs::exists(env_dir)) return env_dir;
    const std::string candidate_d = "D:/QwenModels/Qwen3.8-Flash-Next-BNB-NF4-v2";
    if (std::filesystem::exists(candidate_d)) return candidate_d;
    const std::string candidate_c = "C:/QwenModels/Qwen3.8-Flash-Next-BNB-NF4-v2";
    if (fs::exists(candidate_c)) return candidate_c;
    const std::string candidate_f = "F:/QwenModels/Qwen3.8-Flash-Next-BNB-NF4-v2";
    if (fs::exists(candidate_f)) return candidate_f;
    return "";
}

// Generates a mock safetensors shard file on disk for isolated testing
struct SyntheticSafetensorsShard {
    fs::path temp_dir;
    fs::path shard_path;
    size_t gu_packed_bytes = 16384;
    size_t gu_absmax_bytes = 512;
    size_t dn_packed_bytes = 8192;
    size_t dn_absmax_bytes = 256;
    size_t slot_bytes = 16384 + 512 + 8192 + 256;
    int num_experts = 4;

    std::vector<uint8_t> gu_packed_data;
    std::vector<uint8_t> gu_absmax_data;
    std::vector<uint8_t> dn_packed_data;
    std::vector<uint8_t> dn_absmax_data;

    SyntheticSafetensorsShard() {
        temp_dir = fs::temp_directory_path() / ("aila_reader_test_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()));
        fs::create_directories(temp_dir);
        shard_path = temp_dir / "model.safetensors";

        gu_packed_data.resize(num_experts * gu_packed_bytes);
        gu_absmax_data.resize(num_experts * gu_absmax_bytes);
        dn_packed_data.resize(num_experts * dn_packed_bytes);
        dn_absmax_data.resize(num_experts * dn_absmax_bytes);

        std::mt19937 rng(1337);
        for (auto& b : gu_packed_data) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& b : gu_absmax_data) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& b : dn_packed_data) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& b : dn_absmax_data) b = static_cast<uint8_t>(rng() & 0xFF);

        // Build safetensors json header
        size_t o0 = 0;
        size_t o1 = o0 + gu_packed_data.size();
        size_t o2 = o1 + gu_absmax_data.size();
        size_t o3 = o2 + dn_packed_data.size();
        size_t o4 = o3 + dn_absmax_data.size();

        std::string json = "{"
            "\"model.layers.0.mlp.experts.gate_up_proj.weight\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(num_experts * 128) + ",128],\"data_offsets\":[" + std::to_string(o0) + "," + std::to_string(o1) + "]},"
            "\"model.layers.0.mlp.experts.gate_up_proj.weight.absmax\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(gu_absmax_data.size()) + "],\"data_offsets\":[" + std::to_string(o1) + "," + std::to_string(o2) + "]},"
            "\"model.layers.0.mlp.experts.down_proj.weight\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(num_experts * 256) + ",32],\"data_offsets\":[" + std::to_string(o2) + "," + std::to_string(o3) + "]},"
            "\"model.layers.0.mlp.experts.down_proj.weight.absmax\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(dn_absmax_data.size()) + "],\"data_offsets\":[" + std::to_string(o3) + "," + std::to_string(o4) + "]}"
            "}";

        uint64_t header_len = json.size();
        std::ofstream out(shard_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&header_len), 8);
        out.write(json.data(), json.size());
        out.write(reinterpret_cast<const char*>(gu_packed_data.data()), gu_packed_data.size());
        out.write(reinterpret_cast<const char*>(gu_absmax_data.data()), gu_absmax_data.size());
        out.write(reinterpret_cast<const char*>(dn_packed_data.data()), dn_packed_data.size());
        out.write(reinterpret_cast<const char*>(dn_absmax_data.data()), dn_absmax_data.size());
        out.close();
    }

    ~SyntheticSafetensorsShard() {
        try {
            fs::remove_all(temp_dir);
        } catch (...) {}
    }
};

void test_filespan_population() {
    std::cout << "[Test 1] Testing FileSpan extraction and validity...\n";
    SyntheticSafetensorsShard fixture;

    ModelWeights weights = LoadModelWeightsLazy(fixture.temp_dir.string());
    expect(weights.has_host("model.layers.0.mlp.experts.gate_up_proj.weight"), "gate_up weight not found");
    HostTensorView view = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight");

    expect(view.valid(), "view is invalid");
    expect(view.file_span.valid(), "file_span is invalid");
    expect(view.file_span.shard_id == 0, "shard_id mismatch");
    expect(view.file_span.bytes == fixture.gu_packed_data.size(), "bytes mismatch");
    expect(view.file_span.absolute_offset >= 8, "absolute_offset too small");

    std::cout << "  FileSpan verified: shard_id=" << view.file_span.shard_id
              << " offset=" << view.file_span.absolute_offset
              << " bytes=" << view.file_span.bytes << " [PASSED]\n";
}

void test_mmap_vs_overlapped_readfile_exact_match() {
    std::cout << "[Test 2] Testing exact byte-for-byte match: Mmap vs Overlapped ReadFile...\n";
    SyntheticSafetensorsShard fixture;

    ModelWeights weights = LoadModelWeightsLazy(fixture.temp_dir.string());

    aila::ExpertSlotGeometry geom;
    geom.gu_packed_bytes = fixture.gu_packed_bytes;
    geom.gu_absmax_count = fixture.gu_absmax_bytes;
    geom.gu_absmax_bytes = fixture.gu_absmax_bytes;
    geom.dn_packed_bytes = fixture.dn_packed_bytes;
    geom.dn_absmax_count = fixture.dn_absmax_bytes;
    geom.dn_absmax_bytes = fixture.dn_absmax_bytes;

    geom.gu_packed_offset = 0;
    geom.gu_absmax_offset = geom.gu_packed_bytes;
    geom.dn_packed_offset = geom.gu_absmax_offset + geom.gu_absmax_bytes;
    geom.dn_absmax_offset = geom.dn_packed_offset + geom.dn_packed_bytes;
    geom.slot_bytes = fixture.slot_bytes;
    geom.compact_nested = true;

    aila::ExpertLayerSource layer_src;
    layer_src.gate_up.packed_weight = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight");
    layer_src.gate_up.absmax = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight.absmax");
    layer_src.down.packed_weight = weights.host_view("model.layers.0.mlp.experts.down_proj.weight");
    layer_src.down.absmax = weights.host_view("model.layers.0.mlp.experts.down_proj.weight.absmax");
    layer_src.valid = true;

    std::vector<aila::ExpertLayerSource> layers = { layer_src };

    auto mmap_reader = aila::CreateMmapExpertReader(geom, layers, false);
    auto readfile_reader = aila::CreateOverlappedReadFileExpertReader(geom, weights.shard_paths(), layers);

    std::vector<uint8_t> mmap_slot(geom.slot_bytes, 0);
    std::vector<uint8_t> readfile_slot(geom.slot_bytes, 0);

    for (int e = 0; e < fixture.num_experts; ++e) {
        std::fill(mmap_slot.begin(), mmap_slot.end(), 0);
        std::fill(readfile_slot.begin(), readfile_slot.end(), 0);

        mmap_reader->read_expert_slice(0, e, mmap_slot.data(), 0, 1);
        readfile_reader->read_expert_slice(0, e, readfile_slot.data(), 0, 1);

        int diff = std::memcmp(mmap_slot.data(), readfile_slot.data(), geom.slot_bytes);
        expect(diff == 0, "mmap vs readfile byte mismatch for expert " + std::to_string(e));
    }

    std::cout << "  All " << fixture.num_experts << " experts match 100% bitwise! [PASSED]\n";
}

void test_sliced_multipart_reads() {
    std::cout << "[Test 3] Testing concurrent sliced reads and exact statistics...\n";
    SyntheticSafetensorsShard fixture;

    ModelWeights weights = LoadModelWeightsLazy(fixture.temp_dir.string());

    aila::ExpertSlotGeometry geom;
    geom.gu_packed_bytes = fixture.gu_packed_bytes;
    geom.gu_absmax_count = fixture.gu_absmax_bytes;
    geom.gu_absmax_bytes = fixture.gu_absmax_bytes;
    geom.dn_packed_bytes = fixture.dn_packed_bytes;
    geom.dn_absmax_count = fixture.dn_absmax_bytes;
    geom.dn_absmax_bytes = fixture.dn_absmax_bytes;

    geom.gu_packed_offset = 0;
    geom.gu_absmax_offset = geom.gu_packed_bytes;
    geom.dn_packed_offset = geom.gu_absmax_offset + geom.gu_absmax_bytes;
    geom.dn_absmax_offset = geom.dn_packed_offset + geom.dn_packed_bytes;
    geom.slot_bytes = fixture.slot_bytes;
    geom.compact_nested = true;

    aila::ExpertLayerSource layer_src;
    layer_src.gate_up.packed_weight = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight");
    layer_src.gate_up.absmax = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight.absmax");
    layer_src.down.packed_weight = weights.host_view("model.layers.0.mlp.experts.down_proj.weight");
    layer_src.down.absmax = weights.host_view("model.layers.0.mlp.experts.down_proj.weight.absmax");
    layer_src.valid = true;

    std::vector<aila::ExpertLayerSource> layers = { layer_src };
    auto readfile_reader = aila::CreateOverlappedReadFileExpertReader(geom, weights.shard_paths(), layers);

    std::vector<uint8_t> full_slot(geom.slot_bytes, 0);
    std::vector<uint8_t> sliced_slot(geom.slot_bytes, 0);

    readfile_reader->read_expert_slice(0, 3, full_slot.data(), 0, 1);
    auto mmap_reader = aila::CreateMmapExpertReader(geom, layers, false);
    constexpr int nparts = 7; // segment sizes are deliberately not divisible by 7
    constexpr int repeats = 32;
    for (auto* reader : {readfile_reader.get(), mmap_reader.get()}) {
        reader->reset_stats();
        std::vector<std::thread> threads;
        for (int p = 0; p < nparts; ++p) {
            threads.emplace_back([&, p] {
                for (int i = 0; i < repeats; ++i) {
                    reader->read_expert_slice(0, i % 4, sliced_slot.data(), p, nparts);
                }
            });
        }
        for (int i = 0; i < repeats; ++i) (void)reader->stats();
        for (auto& thread : threads) thread.join();
        expect(std::memcmp(full_slot.data(), sliced_slot.data(), geom.slot_bytes) == 0,
               "Concurrent sliced read mismatch vs full read");
        const auto stats = reader->stats();
        expect(stats.read_count == nparts * repeats, "concurrent read count lost updates");
        expect(stats.read_bytes == geom.slot_bytes * repeats, "concurrent byte count must be exact");
        expect(stats.read_ns > 0, "read duration must be positive");
        reader->reset_stats();
        expect(reader->stats().read_count == 0 && reader->stats().read_bytes == 0,
               "quiescent reset must clear statistics");
    }

    std::cout << "  Multi-part sliced reads assembled 100% bitwise identical! [PASSED]\n";
}

void test_first_vs_second_read_latency_comparison() {
    std::cout << "[Test 4] Comparing first-read vs second-read latency on real or synthetic weights...\n";
    const std::string real_dir = resolve_qwen4exp_model_dir();

    if (!real_dir.empty()) {
        std::cout << "  Using real Qwen3.8-Flash-Next model at: " << real_dir << "\n";
        ModelWeights weights = LoadModelWeightsLazy(real_dir);

        aila::ExpertSlotGeometry geom;
        geom.gu_packed_bytes = 2 * 640 * (2560 / 2); // 1638400 B
        geom.gu_absmax_count = 2 * 640 * (2560 / 64); // 51200
        geom.gu_absmax_bytes = 51200;
        geom.dn_packed_bytes = 2560 * (640 / 2); // 819200 B
        geom.dn_absmax_count = 2560 * (640 / 64); // 25600
        geom.dn_absmax_bytes = 25600;
        geom.gu_packed_offset = 0;
        geom.gu_absmax_offset = geom.gu_packed_bytes;
        geom.dn_packed_offset = geom.gu_absmax_offset + geom.gu_absmax_bytes;
        geom.dn_absmax_offset = geom.dn_packed_offset + geom.dn_packed_bytes;
        geom.slot_bytes = 2534400;
        geom.compact_nested = true;

        std::vector<aila::ExpertLayerSource> layers(1);
        std::string gu_name = "model.language_model.layers.0.mlp.experts.gate_up_proj.weight";
        std::string gu_absmax = "model.language_model.layers.0.mlp.experts.gate_up_proj.weight.absmax";
        std::string dn_name = "model.language_model.layers.0.mlp.experts.down_proj.weight";
        std::string dn_absmax = "model.language_model.layers.0.mlp.experts.down_proj.weight.absmax";

        if (weights.has_host(gu_name)) {
            layers[0].gate_up.packed_weight = weights.host_view(gu_name);
            layers[0].gate_up.absmax = weights.host_view(gu_absmax);
            layers[0].down.packed_weight = weights.host_view(dn_name);
            layers[0].down.absmax = weights.host_view(dn_absmax);
            layers[0].valid = true;

            auto mmap_reader = aila::CreateMmapExpertReader(geom, layers, false);
            auto rf_reader = aila::CreateOverlappedReadFileExpertReader(geom, weights.shard_paths(), layers);

            std::vector<uint8_t> buf1(geom.slot_bytes, 0);
            std::vector<uint8_t> buf2(geom.slot_bytes, 0);

            // Cold read (expert 10)
            auto t0 = std::chrono::high_resolution_clock::now();
            rf_reader->read_expert_slice(0, 10, buf1.data(), 0, 1);
            auto t1 = std::chrono::high_resolution_clock::now();
            double rf_first_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // Warm read (expert 10 again)
            t0 = std::chrono::high_resolution_clock::now();
            rf_reader->read_expert_slice(0, 10, buf2.data(), 0, 1);
            t1 = std::chrono::high_resolution_clock::now();
            double rf_second_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // Mmap read (expert 10)
            std::vector<uint8_t> buf_mmap(geom.slot_bytes, 0);
            t0 = std::chrono::high_resolution_clock::now();
            mmap_reader->read_expert_slice(0, 10, buf_mmap.data(), 0, 1);
            t1 = std::chrono::high_resolution_clock::now();
            double mmap_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            int diff = std::memcmp(buf1.data(), buf_mmap.data(), geom.slot_bytes);
            expect(diff == 0, "Real model mmap vs readfile byte match failed");

            std::cout << "  Real model expert L0.E10 (2.53 MB):"
                      << " ReadFile 1st=" << rf_first_ms << " ms,"
                      << " ReadFile 2nd=" << rf_second_ms << " ms,"
                      << " Mmap=" << mmap_ms << " ms [PASSED]\n";
        }
    } else {
        std::cout << "  (Real model directory not found, benchmarking on synthetic fixture)\n";
        SyntheticSafetensorsShard synth_fixture;
        ModelWeights synth_weights = LoadModelWeightsLazy(synth_fixture.temp_dir.string());
        aila::ExpertSlotGeometry s_geom;
        s_geom.gu_packed_bytes = synth_fixture.gu_packed_bytes;
        s_geom.gu_absmax_count = synth_fixture.gu_absmax_bytes;
        s_geom.gu_absmax_bytes = synth_fixture.gu_absmax_bytes;
        s_geom.dn_packed_bytes = synth_fixture.dn_packed_bytes;
        s_geom.dn_absmax_count = synth_fixture.dn_absmax_bytes;
        s_geom.dn_absmax_bytes = synth_fixture.dn_absmax_bytes;
        s_geom.gu_packed_offset = 0;
        s_geom.gu_absmax_offset = s_geom.gu_packed_bytes;
        s_geom.dn_packed_offset = s_geom.gu_absmax_offset + s_geom.gu_absmax_bytes;
        s_geom.dn_absmax_offset = s_geom.dn_packed_offset + s_geom.dn_packed_bytes;
        s_geom.slot_bytes = synth_fixture.slot_bytes;
        s_geom.compact_nested = true;

        std::vector<aila::ExpertLayerSource> s_layers(1);
        s_layers[0].gate_up.packed_weight = synth_weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight");
        s_layers[0].gate_up.absmax = synth_weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight.absmax");
        s_layers[0].down.packed_weight = synth_weights.host_view("model.layers.0.mlp.experts.down_proj.weight");
        s_layers[0].down.absmax = synth_weights.host_view("model.layers.0.mlp.experts.down_proj.weight.absmax");
        s_layers[0].valid = true;

        auto s_mmap = aila::CreateMmapExpertReader(s_geom, s_layers, false);
        auto s_rf = aila::CreateOverlappedReadFileExpertReader(s_geom, synth_weights.shard_paths(), s_layers);

        std::vector<uint8_t> b1(s_geom.slot_bytes, 0);
        std::vector<uint8_t> b2(s_geom.slot_bytes, 0);
        std::vector<uint8_t> b_mmap(s_geom.slot_bytes, 0);

        auto t0 = std::chrono::high_resolution_clock::now();
        s_rf->read_expert_slice(0, 0, b1.data(), 0, 1);
        auto t1 = std::chrono::high_resolution_clock::now();
        double rf1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        t0 = std::chrono::high_resolution_clock::now();
        s_rf->read_expert_slice(0, 0, b2.data(), 0, 1);
        t1 = std::chrono::high_resolution_clock::now();
        double rf2_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        t0 = std::chrono::high_resolution_clock::now();
        s_mmap->read_expert_slice(0, 0, b_mmap.data(), 0, 1);
        t1 = std::chrono::high_resolution_clock::now();
        double mmap_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        expect(std::memcmp(b1.data(), b_mmap.data(), s_geom.slot_bytes) == 0, "Synthetic mmap vs readfile byte match failed");
        std::cout << "  Synthetic expert (25 KB):"
                  << " ReadFile 1st=" << rf1_ms << " ms,"
                  << " ReadFile 2nd=" << rf2_ms << " ms,"
                  << " Mmap=" << mmap_ms << " ms [PASSED]\n";
    }
}

void test_cancellation_and_boundaries() {
    std::cout << "[Test 5] Testing cancellation and boundary defenses...\n";
    SyntheticSafetensorsShard fixture;

    ModelWeights weights = LoadModelWeightsLazy(fixture.temp_dir.string());
    aila::ExpertSlotGeometry geom;
    geom.slot_bytes = fixture.slot_bytes;
    std::vector<aila::ExpertLayerSource> layers;
    auto reader = aila::CreateOverlappedReadFileExpertReader(geom, weights.shard_paths(), layers);

    std::vector<uint8_t> buf(geom.slot_bytes, 0xAA);

    // Invalid layer
    reader->read_expert_slice(-1, 0, buf.data(), 0, 1);
    expect(buf[0] == 0, "Invalid layer should zero output");

    // Invalid expert
    std::fill(buf.begin(), buf.end(), 0xAA);
    reader->read_expert_slice(100, 0, buf.data(), 0, 1);
    expect(buf[0] == 0, "Unbound layer should zero output");

    // Cancel calls
    reader->cancel();
    expect(reader->stats().cancel_calls == 1, "cancel_calls count mismatch");
    expect(reader->is_cancelled(), "reader must report is_cancelled == true");

    // After cancel, reads should short-circuit and not write data
    std::fill(buf.begin(), buf.end(), 0xEE);
    reader->read_expert_slice(0, 0, buf.data(), 0, 1);
    expect(buf[0] == 0xEE, "Cancelled reader should return immediately without writing");

    reader->reset_cancelled();
    expect(!reader->is_cancelled(), "reader must report is_cancelled == false after reset");

    std::cout << "  Boundary handling and cancellation safe! [PASSED]\n";
}

void test_non_compact_unnested_float_absmax() {
    std::cout << "[Test 6] Testing non-compact unnested float32 absmax (Issue 1 defense)...\n";
    fs::path temp_dir = fs::temp_directory_path() / ("aila_unnested_test_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()));
    fs::create_directories(temp_dir);
    fs::path shard_path = temp_dir / "model.safetensors";

    const int num_experts = 2;
    const size_t gu_packed_bytes = 8192;
    const size_t gu_absmax_count = 128;
    const size_t gu_absmax_bytes = gu_absmax_count * sizeof(float);
    const size_t dn_packed_bytes = 4096;
    const size_t dn_absmax_count = 64;
    const size_t dn_absmax_bytes = dn_absmax_count * sizeof(float);
    const size_t slot_bytes = gu_packed_bytes + gu_absmax_bytes + dn_packed_bytes + dn_absmax_bytes;

    std::vector<uint8_t> gu_packed(num_experts * gu_packed_bytes, 0x33);
    std::vector<float> gu_absmax(num_experts * gu_absmax_count, 1.5f);
    std::vector<uint8_t> dn_packed(num_experts * dn_packed_bytes, 0x55);
    std::vector<float> dn_absmax(num_experts * dn_absmax_count, 2.5f);

    size_t o0 = 0;
    size_t o1 = o0 + gu_packed.size();
    size_t o2 = o1 + gu_absmax.size() * sizeof(float);
    size_t o3 = o2 + dn_packed.size();
    size_t o4 = o3 + dn_absmax.size() * sizeof(float);

    std::string json = "{"
        "\"model.layers.0.mlp.experts.gate_up_proj.weight\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(num_experts * 64) + ",128],\"data_offsets\":[" + std::to_string(o0) + "," + std::to_string(o1) + "]},"
        "\"model.layers.0.mlp.experts.gate_up_proj.weight.absmax\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(gu_absmax.size()) + "],\"data_offsets\":[" + std::to_string(o1) + "," + std::to_string(o2) + "]},"
        "\"model.layers.0.mlp.experts.down_proj.weight\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(num_experts * 128) + ",32],\"data_offsets\":[" + std::to_string(o2) + "," + std::to_string(o3) + "]},"
        "\"model.layers.0.mlp.experts.down_proj.weight.absmax\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(dn_absmax.size()) + "],\"data_offsets\":[" + std::to_string(o3) + "," + std::to_string(o4) + "]}"
        "}";

    uint64_t header_len = json.size();
    std::ofstream out(shard_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header_len), 8);
    out.write(json.data(), json.size());
    out.write(reinterpret_cast<const char*>(gu_packed.data()), gu_packed.size());
    out.write(reinterpret_cast<const char*>(gu_absmax.data()), gu_absmax.size() * sizeof(float));
    out.write(reinterpret_cast<const char*>(dn_packed.data()), dn_packed.size());
    out.write(reinterpret_cast<const char*>(dn_absmax.data()), dn_absmax.size() * sizeof(float));
    out.close();

    ModelWeights weights = LoadModelWeightsLazy(temp_dir.string());

    aila::ExpertSlotGeometry geom;
    geom.gu_packed_bytes = gu_packed_bytes;
    geom.gu_absmax_count = gu_absmax_count;
    geom.gu_absmax_bytes = gu_absmax_bytes;
    geom.dn_packed_bytes = dn_packed_bytes;
    geom.dn_absmax_count = dn_absmax_count;
    geom.dn_absmax_bytes = dn_absmax_bytes;
    geom.gu_packed_offset = 0;
    geom.gu_absmax_offset = geom.gu_packed_bytes;
    geom.dn_packed_offset = geom.gu_absmax_offset + geom.gu_absmax_bytes;
    geom.dn_absmax_offset = geom.dn_packed_offset + geom.dn_packed_bytes;
    geom.slot_bytes = slot_bytes;
    geom.compact_nested = false;

    aila::ExpertLayerSource layer_src;
    layer_src.gate_up.packed_weight = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight");
    layer_src.gate_up.absmax = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight.absmax");
    layer_src.gate_up.quant_state.nested = false;
    layer_src.down.packed_weight = weights.host_view("model.layers.0.mlp.experts.down_proj.weight");
    layer_src.down.absmax = weights.host_view("model.layers.0.mlp.experts.down_proj.weight.absmax");
    layer_src.down.quant_state.nested = false;
    layer_src.valid = true;

    std::vector<aila::ExpertLayerSource> layers = { layer_src };
    auto mmap_reader = aila::CreateMmapExpertReader(geom, layers, false);
    auto rf_reader = aila::CreateOverlappedReadFileExpertReader(geom, weights.shard_paths(), layers);

    std::vector<uint8_t> mmap_buf(slot_bytes, 0);
    std::vector<uint8_t> rf_buf(slot_bytes, 0);

    for (int e = 0; e < num_experts; ++e) {
        mmap_reader->read_expert_slice(0, e, mmap_buf.data(), 0, 1);
        rf_reader->read_expert_slice(0, e, rf_buf.data(), 0, 1);
        expect(std::memcmp(mmap_buf.data(), rf_buf.data(), slot_bytes) == 0,
               "Unnested float absmax byte mismatch for expert " + std::to_string(e));
    }

    try { fs::remove_all(temp_dir); } catch (...) {}
    std::cout << "  Non-compact unnested float32 absmax reader verified! [PASSED]\n";
}

// Builds the 4 KiB block image + blocks.idx table for the synthetic fixture:
// expert `e` occupies blocks_per_slot consecutive blocks holding its mmap slot.
struct BlockImageFixture {
    fs::path image_path;
    fs::path index_path;
    uint32_t blocks_per_slot = 0;
    std::vector<uint8_t> expert0_slot;

    BlockImageFixture(SyntheticSafetensorsShard& fixture,
                      const aila::ExpertSlotGeometry& geom,
                      aila::IExpertReader& mmap_reader) {
        const uint32_t block = aila::BlockFile::kBlockSize;
        blocks_per_slot = static_cast<uint32_t>((geom.slot_bytes + block - 1) / block);
        image_path = fixture.temp_dir / "blocks.bin";
        index_path = fixture.temp_dir / "blocks.idx";

        std::vector<uint8_t> slot(geom.slot_bytes, 0);
        std::vector<uint8_t> padded(static_cast<size_t>(blocks_per_slot) * block, 0);
        std::ofstream image(image_path, std::ios::binary | std::ios::trunc);
        if (!image) throw std::runtime_error("cannot create block image");
        for (int e = 0; e < fixture.num_experts; ++e) {
            std::fill(slot.begin(), slot.end(), 0);
            mmap_reader.read_expert_slice(0, e, slot.data(), 0, 1);
            if (e == 0) expert0_slot = slot;
            std::fill(padded.begin(), padded.end(), 0);
            std::memcpy(padded.data(), slot.data(), geom.slot_bytes);
            image.write(reinterpret_cast<const char*>(padded.data()),
                        static_cast<std::streamsize>(padded.size()));
        }
        image.close();

        aila::ExpertBlockIndex index;
        index.block_size = block;
        index.slot_bytes = geom.slot_bytes;
        index.blocks_per_slot = blocks_per_slot;
        index.num_layers = 1;
        index.num_experts = static_cast<uint32_t>(fixture.num_experts);
        index.first_block.resize(fixture.num_experts);
        index.block_count.resize(fixture.num_experts);
        for (int e = 0; e < fixture.num_experts; ++e) {
            index.first_block[static_cast<size_t>(e)] = static_cast<uint32_t>(e) * blocks_per_slot;
            index.block_count[static_cast<size_t>(e)] = blocks_per_slot;
        }
        aila::write_expert_block_index(index_path.string(), index);
    }
};

void test_direct_block_file_reader() {
    std::cout << "[Test 7] Testing DirectBlockFile reader against Mmap on a block image...\n";
    SyntheticSafetensorsShard fixture;
    ModelWeights weights = LoadModelWeightsLazy(fixture.temp_dir.string());

    aila::ExpertSlotGeometry geom;
    geom.gu_packed_bytes = fixture.gu_packed_bytes;
    geom.gu_absmax_count = fixture.gu_absmax_bytes;
    geom.gu_absmax_bytes = fixture.gu_absmax_bytes;
    geom.dn_packed_bytes = fixture.dn_packed_bytes;
    geom.dn_absmax_count = fixture.dn_absmax_bytes;
    geom.dn_absmax_bytes = fixture.dn_absmax_bytes;
    geom.gu_packed_offset = 0;
    geom.gu_absmax_offset = geom.gu_packed_bytes;
    geom.dn_packed_offset = geom.gu_absmax_offset + geom.gu_absmax_bytes;
    geom.dn_absmax_offset = geom.dn_packed_offset + geom.dn_packed_bytes;
    geom.slot_bytes = fixture.slot_bytes;
    geom.compact_nested = true;

    aila::ExpertLayerSource layer_src;
    layer_src.gate_up.packed_weight = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight");
    layer_src.gate_up.absmax = weights.host_view("model.layers.0.mlp.experts.gate_up_proj.weight.absmax");
    layer_src.down.packed_weight = weights.host_view("model.layers.0.mlp.experts.down_proj.weight");
    layer_src.down.absmax = weights.host_view("model.layers.0.mlp.experts.down_proj.weight.absmax");
    layer_src.valid = true;
    std::vector<aila::ExpertLayerSource> layers = { layer_src };

    auto mmap_reader = aila::CreateMmapExpertReader(geom, layers, false);
    BlockImageFixture image(fixture, geom, *mmap_reader);

    auto reader = aila::CreateDirectBlockFileExpertReader(
        geom, image.image_path.string(), image.index_path.string(), layers);
    expect(reader->type() == aila::ExpertReaderType::DirectBlockFile, "reader type must be DirectBlockFile");
    expect(std::strcmp(reader->name(), "direct_block_file") == 0, "reader name must be direct_block_file");

    std::vector<uint8_t> ref(geom.slot_bytes, 0);
    std::vector<uint8_t> out(geom.slot_bytes, 0);
    for (int e = 0; e < fixture.num_experts; ++e) {
        mmap_reader->read_expert_slice(0, e, ref.data(), 0, 1);
        std::fill(out.begin(), out.end(), 0xAB);
        reader->read_expert_slice(0, e, out.data(), 0, 1);
        expect(std::memcmp(ref.data(), out.data(), geom.slot_bytes) == 0,
               "DirectBlockFile vs mmap mismatch for expert " + std::to_string(e));
    }

    // Sliced reads land on the same bytes as the whole-slot read.
    constexpr int nparts = 7;
    mmap_reader->read_expert_slice(0, 2, ref.data(), 0, 1);
    std::fill(out.begin(), out.end(), 0xCD);
    for (int p = 0; p < nparts; ++p) {
        reader->read_expert_slice(0, 2, out.data(), p, nparts);
    }
    expect(std::memcmp(ref.data(), out.data(), geom.slot_bytes) == 0,
           "DirectBlockFile sliced read mismatch");
    const auto stats = reader->stats();
    expect(stats.read_count == static_cast<uint64_t>(fixture.num_experts) + nparts,
           "unexpected DirectBlockFile read count");
    expect(stats.read_bytes == geom.slot_bytes * (static_cast<uint64_t>(fixture.num_experts) + 1),
           "unexpected DirectBlockFile read byte count");
    expect(stats.read_ns > 0, "DirectBlockFile read duration must be positive");

    // cancel() stops serving until reset_cancelled().
    reader->cancel();
    expect(reader->is_cancelled(), "cancel() must latch is_cancelled()");
    expect(reader->stats().cancel_calls == 1, "cancel() must be counted");
    std::fill(out.begin(), out.end(), 0);
    reader->read_expert_slice(0, 0, out.data(), 0, 1);
    bool all_zero = true;
    for (uint8_t b : out) all_zero = all_zero && b == 0;
    expect(all_zero, "a cancelled reader must not touch the staging slot");
    reader->reset_cancelled();
    reader->read_expert_slice(0, 0, out.data(), 0, 1);
    expect(std::memcmp(out.data(), image.expert0_slot.data(), geom.slot_bytes) == 0,
           "the reader must resume after reset_cancelled()");

    // prefetch is advisory but must validate the range.
    reader->prefetch_expert(0, 0);
    bool prefetch_threw = false;
    try {
        reader->prefetch_expert(7, 0);
    } catch (...) {
        prefetch_threw = true;
    }
    expect(!prefetch_threw, "prefetch on an unmapped layer must be a no-op, not a throw");

    // An absent slot reads as zeros instead of failing.
    {
        aila::ExpertBlockIndex sparse = aila::load_expert_block_index(image.index_path.string());
        sparse.first_block[fixture.num_experts - 1] = aila::ExpertBlockIndex::kAbsentBlock;
        sparse.block_count[fixture.num_experts - 1] = 0;
        const fs::path sparse_index = fixture.temp_dir / "sparse.idx";
        aila::write_expert_block_index(sparse_index.string(), sparse);
        auto sparse_reader = aila::CreateDirectBlockFileExpertReader(
            geom, image.image_path.string(), sparse_index.string(), layers);
        std::fill(out.begin(), out.end(), 0xEE);
        sparse_reader->read_expert_slice(0, fixture.num_experts - 1, out.data(), 0, 1);
        bool zeroed = true;
        for (uint8_t b : out) zeroed = zeroed && b == 0;
        expect(zeroed, "an absent expert slot must zero the staging slot");
    }

    // A table pointing past the image is rejected at construction.
    {
        aila::ExpertBlockIndex bad_index = aila::load_expert_block_index(image.index_path.string());
        bad_index.first_block[0] = 1u << 20;
        const fs::path bad_path = fixture.temp_dir / "bad.idx";
        aila::write_expert_block_index(bad_path.string(), bad_index);
        bool threw = false;
        try {
            auto bad_reader = aila::CreateDirectBlockFileExpertReader(
                geom, image.image_path.string(), bad_path.string(), layers);
            (void)bad_reader;
        } catch (const std::exception&) {
            threw = true;
        }
        expect(threw, "an index running past the image must be rejected");
    }

    // A missing image file is reported with its path.
    {
        bool threw = false;
        try {
            auto missing = aila::CreateDirectBlockFileExpertReader(
                geom, (fixture.temp_dir / "no_such_image.bin").string(),
                image.index_path.string(), layers);
            (void)missing;
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("no_such_image") != std::string::npos;
        }
        expect(threw, "a missing block image must fail with its path in the message");
    }

    std::cout << "  DirectBlockFile matches mmap bitwise, cancel/stats/sparse slots verified! [PASSED]\n";
}

void test_block_file_primitives() {
    std::cout << "[Test 8] Testing BlockFile batching and a block-aligned slot path...\n";
    const fs::path dir = fs::temp_directory_path() /
        ("aila_blockfile_test_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { try { fs::remove_all(dir); } catch (...) {} }
    } cleanup{dir};

    const uint32_t block = aila::BlockFile::kBlockSize;
    constexpr int kBlocks = 6;
    std::vector<uint8_t> contents(static_cast<size_t>(kBlocks) * block);
    std::mt19937 rng(4242);
    for (auto& b : contents) b = static_cast<uint8_t>(rng() & 0xFF);
    const fs::path image = dir / "blocks.bin";
    {
        std::ofstream out(image, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(contents.data()),
                  static_cast<std::streamsize>(contents.size()));
    }

    aila::BlockFile file(image.string());
    expect(file.block_count() == kBlocks, "block count must be file size / 4096");
    expect(file.size_bytes() == contents.size(), "size_bytes must cover the whole blocks");

    aila::BlockBuffer buffer(static_cast<size_t>(kBlocks) * block);
    std::vector<aila::BlockFile::BlockRef> refs = {{4}, {0}, {5}};
    file.submit_batch(refs.data(), refs.size(), buffer.data());
    expect(file.finish_batch(), "finish_batch must complete the submitted batch");
    expect(std::memcmp(buffer.data(), contents.data() + 4 * block, block) == 0,
           "first block of the batch must land at dst + 0");
    expect(std::memcmp(buffer.data() + block, contents.data(), block) == 0,
           "second block of the batch must land at dst + 4096");
    expect(std::memcmp(buffer.data() + 2 * block, contents.data() + 5 * block, block) == 0,
           "third block of the batch must land at dst + 2*4096");
    expect(file.finish_batch(), "finish_batch without a batch is a no-op success");

    aila::BlockFile::BlockRef out_of_range{static_cast<uint32_t>(kBlocks)};
    bool threw = false;
    try {
        (void)file.read_blocks(&out_of_range, 1, buffer.data());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "a block past the end of the file must be rejected");
    threw = false;
    try {
        (void)file.read_blocks(refs.data(), 1, buffer.data() + 1); // unaligned destination
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "an unaligned destination must be rejected");
    file.prefetch(1, 2);

    // Slot geometry whose size is a whole number of blocks exercises the
    // zero-copy path (the reader stages straight into the aligned slot).
    aila::ExpertSlotGeometry whole{};
    whole.gu_packed_bytes = 4096;
    whole.gu_absmax_count = 0;
    whole.gu_absmax_bytes = 0;
    whole.dn_packed_bytes = 4096;
    whole.dn_absmax_count = 0;
    whole.dn_absmax_bytes = 0;
    whole.gu_packed_offset = 0;
    whole.gu_absmax_offset = 4096;
    whole.dn_packed_offset = 4096;
    whole.dn_absmax_offset = 8192;
    whole.slot_bytes = 8192;
    whole.compact_nested = true;
    aila::ExpertBlockIndex index;
    index.block_size = block;
    index.slot_bytes = whole.slot_bytes;
    index.blocks_per_slot = 2;
    index.num_layers = 1;
    index.num_experts = 2;
    index.first_block = {0, 2};
    index.block_count = {2, 2};
    const fs::path index_path = dir / "blocks.idx";
    aila::write_expert_block_index(index_path.string(), index);

    auto reader = aila::CreateDirectBlockFileExpertReader(whole, image.string(), index_path.string(), {});
    aila::BlockBuffer slot(whole.slot_bytes);
    reader->read_expert_slice(0, 1, slot.data(), 0, 1);
    expect(std::memcmp(slot.data(), contents.data() + 2 * block, block) == 0 &&
               std::memcmp(slot.data() + block, contents.data() + 3 * block, block) == 0,
           "an aligned whole-block slot read must copy both blocks");
    aila::BlockBuffer slice_slot(whole.slot_bytes);
    reader->read_expert_slice(0, 0, slice_slot.data(), 1, 2);
    expect(std::memcmp(slice_slot.data() + block, contents.data() + block, block) == 0,
           "the second half of a block-aligned slot must come from its own block");

    std::cout << "  BlockFile batching, range checks and the aligned slot path verified! [PASSED]\n";
}

// Real-model check of the block reader: byte equality against the mmap reader
// on the deployed shards plus a first/second-read timing table. Enabled only
// when AILA_Q4E_EXPERT_BLOCKS names the packed block image and the model
// directory is available (AILA_QWEN4EXP_MODEL_DIR), so the default ctest run
// without a model stays untouched.
void test_real_model_blockfile_ab() {
    const char* spec_env = std::getenv("AILA_Q4E_EXPERT_BLOCKS");
    const std::string spec = spec_env ? spec_env : "";
    const std::string model_dir = resolve_qwen4exp_model_dir();
    if (spec.empty() || model_dir.empty()) {
        std::cout << "[Test 9] skipped (set AILA_Q4E_EXPERT_BLOCKS and AILA_QWEN4EXP_MODEL_DIR to run)\n";
        return;
    }
    std::cout << "[Test 9] Real-model block reader check: model=" << model_dir
              << " blocks=" << spec << "\n";

    auto ends_with = [](const std::string& text, const char* suffix) {
        const size_t n = std::strlen(suffix);
        return text.size() >= n && text.compare(text.size() - n, n, suffix) == 0;
    };
    std::string image_path, index_path;
    if (ends_with(spec, ".bin")) {
        image_path = spec;
        index_path = spec.substr(0, spec.size() - 4) + ".idx";
    } else if (ends_with(spec, ".idx")) {
        index_path = spec;
        image_path = spec.substr(0, spec.size() - 4) + ".bin";
    } else {
        image_path = spec + ".bin";
        index_path = spec + ".idx";
    }

    const aila::ExpertBlockIndex index = aila::load_expert_block_index(index_path);
    ModelWeights weights = LoadModelWeightsLazy(model_dir);
    const int num_experts = static_cast<int>(index.num_experts);
    const int num_layers = static_cast<int>(index.num_layers);
    const size_t per_expert = static_cast<size_t>(num_experts);

    auto packed_name = [&](int layer, const char* kind) {
        const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                 ".mlp.experts." + kind;
        return weights.has_host(base) ? base : base + ".weight";
    };
    auto absmax_name = [&](int layer, const char* kind) {
        const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                 ".mlp.experts." + kind;
        return weights.has_host(base + ".absmax") ? base + ".absmax" : base + ".weight.absmax";
    };

    std::vector<aila::ExpertLayerSource> layers(static_cast<size_t>(num_layers));
    int mapped_layers = 0;
    for (int l = 0; l < num_layers; ++l) {
        const std::string gu = packed_name(l, "gate_up_proj");
        const std::string dn = packed_name(l, "down_proj");
        const std::string gua = absmax_name(l, "gate_up_proj");
        const std::string dna = absmax_name(l, "down_proj");
        if (!weights.has_host(gu) || !weights.has_host(dn) || !weights.has_host(gua) ||
            !weights.has_host(dna)) {
            continue;
        }
        layers[static_cast<size_t>(l)].gate_up.packed_weight = weights.host_view(gu);
        layers[static_cast<size_t>(l)].gate_up.absmax = weights.host_view(gua);
        layers[static_cast<size_t>(l)].down.packed_weight = weights.host_view(dn);
        layers[static_cast<size_t>(l)].down.absmax = weights.host_view(dna);
        layers[static_cast<size_t>(l)].valid = true;
        ++mapped_layers;
    }
    expect(mapped_layers == num_layers, "every layer of the block image must exist in the model");

    aila::ExpertSlotGeometry geom;
    geom.gu_packed_bytes = weights.host_view(packed_name(0, "gate_up_proj")).bytes / per_expert;
    geom.gu_absmax_bytes = weights.host_view(absmax_name(0, "gate_up_proj")).bytes / per_expert;
    geom.gu_absmax_count = geom.gu_absmax_bytes;
    geom.dn_packed_bytes = weights.host_view(packed_name(0, "down_proj")).bytes / per_expert;
    geom.dn_absmax_bytes = weights.host_view(absmax_name(0, "down_proj")).bytes / per_expert;
    geom.dn_absmax_count = geom.dn_absmax_bytes;
    geom.gu_packed_offset = 0;
    geom.gu_absmax_offset = geom.gu_packed_bytes;
    geom.dn_packed_offset = geom.gu_absmax_offset + geom.gu_absmax_bytes;
    geom.dn_absmax_offset = geom.dn_packed_offset + geom.dn_packed_bytes;
    geom.slot_bytes = geom.dn_absmax_offset + geom.dn_absmax_bytes;
    geom.compact_nested = true;
    expect(geom.slot_bytes == index.slot_bytes,
           "model geometry slot_bytes " + std::to_string(geom.slot_bytes) +
           " does not match the block image index (" + std::to_string(index.slot_bytes) + ")");

    auto mmap_reader = aila::CreateMmapExpertReader(geom, layers, false);
    auto block_reader = aila::CreateDirectBlockFileExpertReader(
        geom, image_path, index_path, layers);
    std::cout << "  geometry: slot_bytes=" << geom.slot_bytes
              << " gu=" << geom.gu_packed_bytes << "+" << geom.gu_absmax_bytes
              << " dn=" << geom.dn_packed_bytes << "+" << geom.dn_absmax_bytes
              << " layers=" << num_layers << " experts=" << num_experts
              << " unbuffered=" << 1 << "\n";

    auto sample = [&](int i) {
        const int layer = (i == 3) ? (num_layers - 1) : (i % std::min(num_layers, 2));
        const int expert = (i == 0) ? 0 : (i == 1) ? 1 : (i == 2) ? (num_experts - 1)
                                                              : ((i * 97) % num_experts);
        return std::make_pair(layer, expert);
    };

    std::vector<uint8_t> ref(geom.slot_bytes, 0);
    std::vector<uint8_t> out(geom.slot_bytes, 0);
    constexpr int kSamples = 8;
    for (int i = 0; i < kSamples; ++i) {
        const auto [layer, expert] = sample(i);
        mmap_reader->read_expert_slice(layer, expert, ref.data(), 0, 1);
        std::fill(out.begin(), out.end(), 0x5A);
        block_reader->read_expert_slice(layer, expert, out.data(), 0, 1);
        expect(std::memcmp(ref.data(), out.data(), geom.slot_bytes) == 0,
               "real model mismatch at layer " + std::to_string(layer) + " expert " +
                   std::to_string(expert));
    }

    auto time_reads = [&](aila::IExpertReader& reader) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kSamples; ++i) {
            const auto [layer, expert] = sample(i);
            reader.read_expert_slice(layer, expert, out.data(), 2, 4); // middle half
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count() /
               kSamples;
    };
    const double mmap_1 = time_reads(*mmap_reader);
    const double mmap_2 = time_reads(*mmap_reader);
    const double block_1 = time_reads(*block_reader);
    const double block_2 = time_reads(*block_reader);
    // time_reads() reads part 2 of 4, i.e. a quarter of the slot (99 blocks on the
    // 40x256 geometry) - print the real slice so the numbers cannot be misread.
    const size_t slice_bytes = geom.slot_bytes / 4;
    std::cout << "  per-expert read of " << slice_bytes << " B ("
              << slice_bytes / aila::BlockFile::kBlockSize << " blocks, part 2/4 of a "
              << geom.slot_bytes << " B slot), ms:"
              << " mmap " << mmap_1 << " / " << mmap_2
              << ", blockfile " << block_1 << " / " << block_2 << "\n";
    std::cout << "  Real-model block reader matches mmap bitwise! [PASSED]\n";
}

} // namespace


int main() {
    try {
        std::cout << "========================================\n";
        std::cout << "  Qwen4Exp ExpertReader Unit Tests (H4) \n";
        std::cout << "========================================\n";

        test_filespan_population();
        test_mmap_vs_overlapped_readfile_exact_match();
        test_sliced_multipart_reads();
        test_first_vs_second_read_latency_comparison();
        test_cancellation_and_boundaries();
        test_non_compact_unnested_float_absmax();
        test_direct_block_file_reader();
        test_block_file_primitives();
        test_real_model_blockfile_ab();

        std::cout << "========================================\n";
        std::cout << "  All H4 ExpertReader Tests PASSED!     \n";
        std::cout << "========================================\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
