#pragma once

// Shared pipeline-parallel (PP) stage primitives used by dense and hybrid
// backends. Qwen4Exp aliases these types so its existing PP code is unchanged;
// MuseGlimmer uses them directly.

#include "../core/Context.hpp"
#include "../core/GpuTopologyGuard.hpp"
#include "../profile/Profiling.hpp"
#include "../utils/EnvUtils.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace aila::pp {

struct PipelineStageConfig {
    int stage_id = 0;
    int stage_count = 1;
    int layer_begin = 0;
    int layer_end = -1; // -1 => all layers
    int vram_share_divisor = 1; // >1 when multiple virtual stages share 1 physical GPU
    bool is_first_stage() const noexcept { return stage_id == 0; }
    bool is_last_stage() const noexcept { return stage_id + 1 >= stage_count; }
    bool is_pipeline() const noexcept { return stage_count > 1; }
};

// One background thread per follower stage. Submit() starts an async stage
// step; Wait() blocks without timeout until it finishes and returns any error.
class StageWorker {
public:
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void()> task;
    std::exception_ptr error;
    bool busy = false;
    bool stop = false;
    std::thread th;

    StageWorker() : th([this] { RunLoop(); }) {}
    StageWorker(const StageWorker&) = delete;
    StageWorker& operator=(const StageWorker&) = delete;
    ~StageWorker() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        cv_work.notify_one();
        if (th.joinable()) th.join();
    }

    void RunLoop() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv_work.wait(lock, [this] { return stop || busy; });
                if (stop && !busy) return;
                fn = std::move(task);
            }
            std::exception_ptr caught;
            try {
                if (fn) fn();
            } catch (...) {
                caught = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mu);
                error = caught;
                busy = false;
            }
            cv_done.notify_one();
        }
    }

    void Submit(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lock(mu);
            task = std::move(fn);
            error = nullptr;
            busy = true;
        }
        cv_work.notify_one();
    }

    std::exception_ptr Wait() {
        std::unique_lock<std::mutex> lock(mu);
        cv_done.wait(lock, [this] { return !busy; });
        std::exception_ptr out = error;
        error = nullptr;
        return out;
    }
};

// Comma/space separated integer list, e.g. "0,1" or "26, 26".
inline std::vector<int> ParseIntList(const std::string& raw) {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t comma = raw.find(',', pos);
        std::string tok = raw.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
        if (!tok.empty()) out.push_back(std::stoi(tok));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

// Stage-plan discovery for the head stage (default stage config). Parses
// AILA_PP_DEVICES / AILA_PP_SPLIT, validates the topology and fills the head
// stage config. Returns true with empty device_indices and a single-stage
// config when AILA_PP_DEVICES names fewer than 2 devices (PP disabled).
inline bool DiscoverStagePlan(int num_hidden_layers, bool heavy_spec_tail, const char* log_tag,
                              std::vector<int>* device_indices,
                              std::vector<int>* layer_splits,
                              PipelineStageConfig* head_cfg,
                              std::string* error_message) {
    device_indices->clear();
    layer_splits->clear();
    const std::string pp_devs_raw = aila::env::read_string("AILA_PP_DEVICES", "");
    if (!pp_devs_raw.empty()) {
        *device_indices = ParseIntList(pp_devs_raw);
        if (device_indices->size() >= 2) {
            const auto all_gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
            const auto all_profiles = Context::to_profiles(all_gpus);
            const auto topo = aila::multigpu::ValidatePpTopology(
                *device_indices, all_profiles,
                aila::env::read_flag("AILA_ALLOW_UNSUPPORTED_GPU", false),
                aila::env::read_flag("AILA_ALLOW_IGPU", false),
                aila::env::read_flag("AILA_ALLOW_VIRTUAL_PP", false));
            if (!topo.ok) {
                if (error_message) *error_message = topo.error;
                return false;
            }
            for (const auto& w : topo.warnings) AILA_LOG_WARN("[%s] %s", log_tag, w.c_str());

            const int stages = static_cast<int>(device_indices->size());
            const std::string pp_split_raw = aila::env::read_string("AILA_PP_SPLIT", "");
            if (!pp_split_raw.empty()) *layer_splits = ParseIntList(pp_split_raw);
            if (static_cast<int>(layer_splits->size()) != stages) {
                std::vector<uint64_t> stage_vram(static_cast<size_t>(stages), 0);
                for (int s = 0; s < stages; ++s) {
                    const int d = (*device_indices)[static_cast<size_t>(s)];
                    if (d >= 0 && static_cast<size_t>(d) < all_profiles.size()) {
                        stage_vram[static_cast<size_t>(s)] = all_profiles[static_cast<size_t>(d)].vram_bytes;
                    }
                }
                bool equal_vram = !stage_vram.empty() && stage_vram[0] != 0;
                for (uint64_t v : stage_vram) {
                    if (v != stage_vram[0]) equal_vram = false;
                }
                if (equal_vram) {
                    // Dense layers all have the same weight cost, so on equal
                    // VRAM devices an even per-layer split is the balance point
                    // (52 layers -> 26/26 instead of the 4-layer-block 28/24).
                    *layer_splits = std::vector<int>(static_cast<size_t>(stages), 0);
                    for (int s = 0; s < stages; ++s) {
                        (*layer_splits)[static_cast<size_t>(s)] =
                            num_hidden_layers / stages +
                            (s < (num_hidden_layers % stages) ? 1 : 0);
                    }
                } else {
                    *layer_splits = aila::multigpu::ComputeVramWeightedPpSplit(
                        num_hidden_layers, stage_vram, heavy_spec_tail);
                }
                std::string split_str;
                for (size_t s = 0; s < layer_splits->size(); ++s) {
                    if (s > 0) split_str += ", ";
                    split_str += std::to_string((*layer_splits)[s]);
                }
                AILA_LOG_INFO("[%s] Auto layer split: [%s]", log_tag, split_str.c_str());
            }
            int sum_layers = 0;
            for (int n : *layer_splits) {
                if (n <= 0) {
                    if (error_message) *error_message = "AILA_PP_SPLIT entries must be positive";
                    return false;
                }
                sum_layers += n;
            }
            if (sum_layers != num_hidden_layers) {
                if (error_message) {
                    *error_message = "AILA_PP_SPLIT sum (" + std::to_string(sum_layers) +
                                     ") does not match num_hidden_layers (" +
                                     std::to_string(num_hidden_layers) + ")";
                }
                return false;
            }
            int share_count_0 = 0;
            for (int d : *device_indices) {
                if (d == (*device_indices)[0]) ++share_count_0;
            }
            head_cfg->stage_id = 0;
            head_cfg->stage_count = stages;
            head_cfg->layer_begin = 0;
            head_cfg->layer_end = (*layer_splits)[0];
            head_cfg->vram_share_divisor = std::max(1, share_count_0);
            AILA_LOG_INFO("[%s] Head Stage 0/%d configured: layers=[%d,%d) dev=%d vram_divisor=%d",
                          log_tag, stages, head_cfg->layer_begin, head_cfg->layer_end,
                          (*device_indices)[0], head_cfg->vram_share_divisor);
        }
    }
    return true;
}

} // namespace aila::pp
