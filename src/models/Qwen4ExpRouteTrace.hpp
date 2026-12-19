#pragma once

#include "utils/EnvUtils.hpp"

#include <cstdio>
#include <mutex>
#include <string>

namespace aila {

// Opt-in routing trace for evaluating a disk-backed expert tier offline.
//
// AILA_Q4E_ROUTE_TRACE=<path> makes every single-token decode step append one
// line per routed layer:
//
//   D <pos> <layer> <expert>:<cold> <expert>:<cold> ...
//
// where <pos> is the decode position in the session context (the step id),
// <cold> is 1 when the routed expert is not resident in the GPU adaptive cache
// at the moment of routing (i.e. it is served by the RAM arena today), and the
// list is the routed top-k in router order. Prefill steps are not traced.
// Unset => disabled, no file is opened.
class RouteTrace {
public:
    static RouteTrace& instance() {
        static RouteTrace trace;
        return trace;
    }

    bool enabled() const noexcept { return enabled_; }

    void record(int pos, int layer, const int* ids, const unsigned char* cold, int count) {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (file_ == nullptr) return;
        std::fprintf(file_, "D %d %d", pos, layer);
        for (int i = 0; i < count; ++i) {
            std::fprintf(file_, " %d:%u", ids[i], static_cast<unsigned>(cold[i] ? 1 : 0));
        }
        std::fputc('\n', file_);
    }

    void flush() {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (file_ != nullptr) std::fflush(file_);
    }

private:
    RouteTrace() {
        const std::string path = aila::env::read_string("AILA_Q4E_ROUTE_TRACE", "");
        if (path.empty()) return;
        file_ = std::fopen(path.c_str(), "w");
        enabled_ = file_ != nullptr;
    }

    ~RouteTrace() {
        if (file_ != nullptr) std::fclose(file_);
    }

    RouteTrace(const RouteTrace&) = delete;
    RouteTrace& operator=(const RouteTrace&) = delete;

    bool enabled_ = false;
    FILE* file_ = nullptr;
    std::mutex mu_;
};

} // namespace aila
