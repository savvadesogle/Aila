#include "inference/Model.hpp"
#include "inference/Request.hpp"
#include "inference/Session.hpp"
#include "utils/EnvUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// End-to-end parity test for the Muse Glimmer 1.5 BNB-NF4 shared-model backend
// against the deterministic tiny fixture in ../_research/mg15_fixture:
//   8 layers, hidden 128, intermediate 256, 4 query / 2 KV heads, head_dim 32,
//   vocab 256, sliding_window 8, layer_types [S,S,S,F,S,S,S,F].
// The golden logits were produced from the dequantized NF4 checkpoint in fp32;
// the tolerance (|dlogit| <= 0.05, same top-1) matches the bf16/fp16 compute
// emulation bound recorded in the fixture README.

namespace {

using namespace aila::inference;
using Tokens = std::vector<int>;

constexpr int kCapacity = 1024;          // Fixture max_position_embeddings.
constexpr int kFixtureVocab = 256;
constexpr int kFixtureHidden = 128;
constexpr int kFixtureLayers = 8;
constexpr int kFixtureSlidingWindow = 8;
constexpr int kPrefillChunkSize = 8;     // Equals sliding_window to cross a chunk boundary.
constexpr int kMaxRequestSteps = 4096;
constexpr float kMaxAbsLogitDelta = 0.05f;
constexpr double kMinCosine = 0.99;
// A bf16 compute path cannot reliably resolve greedy steps whose golden top1-top2
// margin is below its logit noise floor (see bf16_tolerance in golden.json).
// Steps at or above this margin must match the golden token exactly; smaller
// margins are treated as ties that only require the logits to stay consistent.
constexpr float kGreedyMarginThreshold = 0.06f;

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// ---------------------------------------------------------------------------
// Minimal self-contained JSON reader for golden.json. Parsing the fixture must
// not depend on simdjson headers or on a link-time JSON library.
// ---------------------------------------------------------------------------

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> members;

    const JsonValue* Find(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& entry : members) {
            if (entry.first == key) return &entry.second;
        }
        return nullptr;
    }
};

class JsonReader {
public:
    explicit JsonReader(const std::string& text) : source(text) {}

    JsonValue Parse() {
        SkipSpace();
        JsonValue value = ParseValue();
        SkipSpace();
        if (offset != source.size()) Fail("trailing characters after the root value");
        return value;
    }

private:
    const std::string& source;
    size_t offset = 0;

    [[noreturn]] void Fail(const std::string& message) const {
        throw std::runtime_error("golden.json parse error at byte " +
                                 std::to_string(offset) + ": " + message);
    }

    void SkipSpace() {
        while (offset < source.size()) {
            const char c = source[offset];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++offset;
                continue;
            }
            break;
        }
    }

    char Peek() const { return offset < source.size() ? source[offset] : '\0'; }

    void Expect(char expected) {
        if (Peek() != expected) Fail(std::string("expected '") + expected + "'");
        ++offset;
    }

    void ExpectLiteral(const char* literal) {
        const std::string text(literal);
        if (source.compare(offset, text.size(), text) != 0) Fail("expected " + text);
        offset += text.size();
    }

    JsonValue ParseValue() {
        if (offset >= source.size()) Fail("unexpected end of input");
        const char c = source[offset];
        JsonValue value;
        if (c == '{') return ParseObject();
        if (c == '[') return ParseArray();
        if (c == '"') {
            value.kind = JsonValue::Kind::String;
            value.text = ParseString();
            return value;
        }
        if (c == 't') {
            ExpectLiteral("true");
            value.kind = JsonValue::Kind::Bool;
            value.boolean = true;
            return value;
        }
        if (c == 'f') {
            ExpectLiteral("false");
            value.kind = JsonValue::Kind::Bool;
            return value;
        }
        if (c == 'n') {
            ExpectLiteral("null");
            value.kind = JsonValue::Kind::Null;
            return value;
        }
        value.kind = JsonValue::Kind::Number;
        value.number = ParseNumber();
        return value;
    }

    JsonValue ParseObject() {
        JsonValue value;
        value.kind = JsonValue::Kind::Object;
        Expect('{');
        SkipSpace();
        if (Peek() == '}') {
            ++offset;
            return value;
        }
        for (;;) {
            SkipSpace();
            if (Peek() != '"') Fail("expected an object key");
            std::string key = ParseString();
            SkipSpace();
            Expect(':');
            SkipSpace();
            value.members.emplace_back(std::move(key), ParseValue());
            SkipSpace();
            if (Peek() == ',') {
                ++offset;
                continue;
            }
            Expect('}');
            return value;
        }
    }

    JsonValue ParseArray() {
        JsonValue value;
        value.kind = JsonValue::Kind::Array;
        Expect('[');
        SkipSpace();
        if (Peek() == ']') {
            ++offset;
            return value;
        }
        for (;;) {
            SkipSpace();
            value.array.push_back(ParseValue());
            SkipSpace();
            if (Peek() == ',') {
                ++offset;
                continue;
            }
            Expect(']');
            return value;
        }
    }

    unsigned ParseHex4() {
        if (offset + 4 > source.size()) Fail("truncated \\u escape");
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = source[offset++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<unsigned>(c - 'A' + 10);
            else Fail("invalid hex digit in \\u escape");
        }
        return value;
    }

    // The fixture keys are ASCII; only the escape decoding needs to be complete.
    static void AppendUtf8(std::string& out, unsigned codePoint) {
        if (codePoint <= 0x7F) {
            out.push_back(static_cast<char>(codePoint));
        } else if (codePoint <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (codePoint >> 6)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (codePoint >> 12)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
        }
    }

    std::string ParseString() {
        Expect('"');
        std::string text;
        for (;;) {
            if (offset >= source.size()) Fail("unterminated string");
            const char c = source[offset++];
            if (c == '"') return text;
            if (c != '\\') {
                text.push_back(c);
                continue;
            }
            if (offset >= source.size()) Fail("unterminated escape sequence");
            const char escape = source[offset++];
            switch (escape) {
                case '"': text.push_back('"'); break;
                case '\\': text.push_back('\\'); break;
                case '/': text.push_back('/'); break;
                case 'b': text.push_back('\b'); break;
                case 'f': text.push_back('\f'); break;
                case 'n': text.push_back('\n'); break;
                case 'r': text.push_back('\r'); break;
                case 't': text.push_back('\t'); break;
                case 'u': AppendUtf8(text, ParseHex4()); break;
                default: Fail("unsupported escape sequence");
            }
        }
    }

    double ParseNumber() {
        const size_t start = offset;
        if (Peek() == '-' || Peek() == '+') ++offset;
        while (offset < source.size()) {
            const char c = source[offset];
            const bool exponentSign = (c == '+' || c == '-') && offset > start &&
                                      (source[offset - 1] == 'e' || source[offset - 1] == 'E');
            const bool numeric = (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || exponentSign;
            if (!numeric) break;
            ++offset;
        }
        if (offset == start) Fail("expected a number");
        const std::string token = source.substr(start, offset - start);
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (!end || *end != '\0') Fail("invalid number '" + token + "'");
        return value;
    }
};

const JsonValue& json_member(const JsonValue& object, const std::string& key,
                             const std::string& label) {
    if (object.kind != JsonValue::Kind::Object) {
        throw std::runtime_error("golden.json: '" + label + "' is not an object");
    }
    const JsonValue* found = object.Find(key);
    if (!found) throw std::runtime_error("golden.json: missing key '" + label + "." + key + "'");
    return *found;
}

double json_number(const JsonValue& object, const std::string& key, const std::string& label) {
    const JsonValue& value = json_member(object, key, label);
    if (value.kind != JsonValue::Kind::Number) {
        throw std::runtime_error("golden.json: '" + label + "." + key + "' is not a number");
    }
    return value.number;
}

std::vector<double> json_number_list(const JsonValue& value, const std::string& label) {
    if (value.kind != JsonValue::Kind::Array) {
        throw std::runtime_error("golden.json: '" + label + "' is not an array");
    }
    std::vector<double> numbers;
    numbers.reserve(value.array.size());
    for (size_t i = 0; i < value.array.size(); ++i) {
        if (value.array[i].kind != JsonValue::Kind::Number) {
            throw std::runtime_error("golden.json: '" + label + "[" + std::to_string(i) +
                                     "]' is not a number");
        }
        numbers.push_back(value.array[i].number);
    }
    return numbers;
}

Tokens json_token_list(const JsonValue& value, const std::string& label) {
    Tokens tokens;
    for (double number : json_number_list(value, label)) {
        const long long rounded = std::llround(number);
        if (std::fabs(number - static_cast<double>(rounded)) > 1e-9) {
            throw std::runtime_error("golden.json: '" + label + "' contains a non-integral token id");
        }
        tokens.push_back(static_cast<int>(rounded));
    }
    return tokens;
}

struct GoldenFixture {
    int vocabSize = 0;
    int hiddenSize = 0;
    int numLayers = 0;
    int slidingWindow = 0;
    Tokens promptIds;
    Tokens greedyGenerated;
    Tokens greedyAll;
    std::vector<float> greedyStepMargin;
    std::vector<float> logitsLastFull;
};

GoldenFixture load_golden(const std::string& path) {
    std::ifstream input{std::filesystem::path(path), std::ios::binary};
    if (!input) throw std::runtime_error("Could not open the golden file: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    const std::string text = buffer.str();
    const JsonValue root = JsonReader(text).Parse();

    GoldenFixture golden;
    golden.promptIds = json_token_list(json_member(root, "prompt_token_ids", "root"),
                                       "prompt_token_ids");
    golden.greedyGenerated = json_token_list(json_member(root, "greedy_generated_token_ids", "root"),
                                             "greedy_generated_token_ids");
    for (double value : json_number_list(json_member(root, "logits_last_full", "root"),
                                         "logits_last_full")) {
        golden.logitsLastFull.push_back(static_cast<float>(value));
    }
    if (const JsonValue* all = root.Find("greedy_all_token_ids")) {
        golden.greedyAll = json_token_list(*all, "greedy_all_token_ids");
    }
    if (const JsonValue* margins = root.Find("greedy_step_margin")) {
        for (double value : json_number_list(*margins, "greedy_step_margin")) {
            golden.greedyStepMargin.push_back(static_cast<float>(value));
        }
    }
    const JsonValue& meta = json_member(root, "meta", "root");
    golden.vocabSize = static_cast<int>(json_number(meta, "vocab_size", "meta"));
    golden.hiddenSize = static_cast<int>(json_number(meta, "hidden_size", "meta"));
    golden.numLayers = static_cast<int>(json_number(meta, "num_hidden_layers", "meta"));
    golden.slidingWindow = static_cast<int>(json_number(meta, "sliding_window", "meta"));
    return golden;
}

void validate_golden(const GoldenFixture& golden) {
    std::ostringstream mismatch;
    mismatch << "golden.json is not the tiny Muse Glimmer 1.5 fixture (expected vocab "
             << kFixtureVocab << ", hidden " << kFixtureHidden << ", layers " << kFixtureLayers
             << ", sliding_window " << kFixtureSlidingWindow << ")";
    expect(golden.vocabSize == kFixtureVocab && golden.hiddenSize == kFixtureHidden &&
           golden.numLayers == kFixtureLayers && golden.slidingWindow == kFixtureSlidingWindow,
           mismatch.str());
    expect(!golden.promptIds.empty(), "golden.json has an empty prompt_token_ids");
    expect(!golden.greedyGenerated.empty(), "golden.json has an empty greedy_generated_token_ids");
    expect(golden.logitsLastFull.size() == static_cast<size_t>(golden.vocabSize),
           "golden.json logits_last_full does not span the vocabulary");
    const int total = static_cast<int>(golden.promptIds.size() + golden.greedyGenerated.size());
    expect(total <= kCapacity, "golden.json prompt plus greedy generation exceeds the test capacity");
    for (int id : golden.promptIds) {
        expect(id >= 0 && id < golden.vocabSize, "golden.json prompt_token_ids has an out-of-vocabulary id");
    }
    for (int id : golden.greedyGenerated) {
        expect(id >= 0 && id < golden.vocabSize, "golden.json greedy tokens have an out-of-vocabulary id");
    }
    expect(golden.greedyStepMargin.empty() ||
               golden.greedyStepMargin.size() == golden.greedyGenerated.size(),
           "golden.json greedy_step_margin does not cover every greedy step");
}

// ---------------------------------------------------------------------------
// Session helpers (mirror tests/inference/Qwen3SessionTests.cpp).
// ---------------------------------------------------------------------------

class ScopedKvQuantOverride {
public:
    explicit ScopedKvQuantOverride(bool enabled)
        : original(aila::env::g_kv_quant_override) {
        // The fixture drives one thread; override the effective configuration
        // instead of mutating the process environment.
        aila::env::g_kv_quant_override = enabled;
    }
    ~ScopedKvQuantOverride() { aila::env::g_kv_quant_override = original; }
    ScopedKvQuantOverride(const ScopedKvQuantOverride&) = delete;
    ScopedKvQuantOverride& operator=(const ScopedKvQuantOverride&) = delete;

private:
    bool original;
};

void test_reject_quantized_load(const std::shared_ptr<DeviceRuntime>& runtime,
                                const std::string& modelDirectory,
                                const ModelOptions& options) {
    std::cout << "[RUN] Quantized KV is rejected before shared-model allocation" << std::endl;
    const auto before = runtime->Memory();
    {
        ScopedKvQuantOverride quantized(true);
        try {
            LoadedModel::LoadMuseGlimmerNf4(runtime, modelDirectory, options);
        } catch (const Error& error) {
            expect(error.Code() == ErrorCode::InvalidArgument,
                   std::string("Quantized model load used the wrong error code: ") + error.what());
            const std::string message = error.what();
            expect(message.find("BF16") != std::string::npos &&
                   message.find("AILA_KV_QUANT=0") != std::string::npos,
                   "Quantized model load did not explain the supported KV configuration: " + message);
            const auto after = runtime->Memory();
            expect(after.currentBytes == before.currentBytes && after.peakBytes == before.peakBytes,
                   "Rejected model load allocated device resources");
            return;
        }
        throw std::runtime_error("Quantized KV model load was not rejected");
    }
    // The caller now performs the ordinary BF16-KV load and the inference fixture,
    // proving that this admission error did not poison the runtime.
}

void check_logits(const std::vector<float>& logits, int vocabSize, const std::string& label) {
    expect(logits.size() == static_cast<size_t>(vocabSize), label + ": wrong logits size");
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error(label + ": non-finite logit at " + std::to_string(i));
        }
    }
}

std::vector<float> forward(const std::shared_ptr<SessionState>& session,
                           const Tokens& tokens, const std::string& label) {
    const int before = session->ContextLength();
    auto logits = session->ForwardLogits(tokens);
    expect(session->ContextLength() == before + static_cast<int>(tokens.size()),
           label + ": wrong context advance");
    expect(!session->Busy(), label + ": direct forward left the session busy");
    check_logits(logits, session->VocabSize(), label);
    return logits;
}

int argmax(const std::vector<float>& logits) {
    int best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        // Strict comparison keeps the lowest index on a tie, matching numpy.
        if (logits[i] > logits[best]) best = static_cast<int>(i);
    }
    return best;
}

struct LogitParity {
    float maxAbsDiff = 0.0f;
    double cosine = 0.0;
    double nrmse = 0.0;
    int expectedTop1 = -1;
    int actualTop1 = -1;
    float expectedAtTop1 = 0.0f;
    float actualAtExpectedTop1 = 0.0f;
};

LogitParity compare_logits(const std::vector<float>& actual,
                           const std::vector<float>& expected) {
    expect(actual.size() == expected.size(), "Logits sizes differ from the golden vector");
    LogitParity parity;
    double sumSqDiff = 0.0;
    double sumSqExpected = 0.0;
    double sumSqActual = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double reference = expected[i];
        const double candidate = actual[i];
        const double diff = std::fabs(reference - candidate);
        parity.maxAbsDiff = std::max(parity.maxAbsDiff, static_cast<float>(diff));
        sumSqDiff += diff * diff;
        sumSqExpected += reference * reference;
        sumSqActual += candidate * candidate;
        dot += reference * candidate;
    }
    const double count = static_cast<double>(expected.size());
    const double rmsExpected = std::sqrt(sumSqExpected / count);
    parity.nrmse = std::sqrt(sumSqDiff / count) / std::max(rmsExpected, 1e-6);
    parity.cosine = dot / std::max(std::sqrt(sumSqExpected * sumSqActual), 1e-12);
    parity.expectedTop1 = argmax(expected);
    parity.actualTop1 = argmax(actual);
    parity.expectedAtTop1 = expected[static_cast<size_t>(parity.expectedTop1)];
    parity.actualAtExpectedTop1 = actual[static_cast<size_t>(parity.expectedTop1)];
    return parity;
}

void print_parity(const LogitParity& parity) {
    std::cout << "[INFO] Last-token logits vs golden: max_abs_diff=" << std::fixed
              << std::setprecision(6) << parity.maxAbsDiff
              << ", cosine=" << parity.cosine
              << ", nrmse=" << parity.nrmse
              << ", argmax golden=" << parity.expectedTop1 << " (" << parity.expectedAtTop1
              << "), actual=" << parity.actualTop1 << " (" << parity.actualAtExpectedTop1
              << " at the golden top-1 token)" << std::endl;
}

void expect_identical(const std::vector<float>& actual, const std::vector<float>& expected,
                      const std::string& label) {
    expect(actual.size() == expected.size(), label + ": logits sizes differ");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || actual[i] != expected[i]) {
            std::ostringstream message;
            message << label << ": logit " << i << " differs: expected " << expected[i]
                    << ", got " << actual[i];
            throw std::runtime_error(message.str());
        }
    }
}

Tokens run_greedy_request(const std::shared_ptr<SessionState>& session, const Tokens& prompt,
                          int maxNewTokens, int chunkSize, const std::string& label) {
    session->Reset();
    RequestOptions options;
    options.prefillChunkSize = chunkSize;
    options.generation.max_new_tokens = maxNewTokens;
    options.generation.do_sample = false;
    options.generation.use_fixed_seed = true;
    options.generation.sampling_seed = 113;
    // No stop IDs: the request must emit exactly maxNewTokens tokens.
    auto request = RequestState::Create(session, prompt, options);

    Tokens generated;
    int terminalEvents = 0;
    for (int i = 0; i < kMaxRequestSteps && !IsTerminal(request->Snapshot().status); ++i) {
        const auto step = request->Step();
        if (step.tokenId) generated.push_back(*step.tokenId);
        if (step.becameTerminal) ++terminalEvents;
        const auto snapshot = request->Snapshot();
        expect(snapshot.status != RequestStatus::Failed, label + ": " + snapshot.error);
        expect(snapshot.generatedIds == generated,
               label + ": token events do not match the snapshot");
    }
    const auto snapshot = request->Snapshot();
    expect(snapshot.status == RequestStatus::Completed, label + ": request did not complete");
    expect(terminalEvents == 1, label + ": expected exactly one terminal event");
    expect(static_cast<int>(generated.size()) == maxNewTokens,
           label + ": wrong generated token count");
    expect(!session->Busy(), label + ": completed request retained the session lease");
    expect(session->ContextLength() == static_cast<int>(prompt.size() + generated.size()),
           label + ": final token was not committed to the cache");
    return generated;
}

void run_tests(const std::string& modelDirectory, const std::string& goldenPath) {
    const GoldenFixture golden = load_golden(goldenPath);
    validate_golden(golden);
    std::cout << "[INFO] Golden: " << goldenPath << " (prompt=" << golden.promptIds.size()
              << " tokens, greedy=" << golden.greedyGenerated.size() << " tokens)" << std::endl;

    auto runtime = DeviceRuntime::Create();
    std::cout << "[INFO] Device: " << runtime->DeviceName() << std::endl;
    ModelOptions options;
    options.maxSequenceLength = kCapacity;
    options.maxSessions = 2;
    test_reject_quantized_load(runtime, modelDirectory, options);

    std::cout << "[RUN] Load Muse Glimmer 1.5 NF4 shared model" << std::endl;
    // Same shape as LoadedModel::LoadQwen3Nf4(runtime, modelDirectory, options).
    auto model = LoadedModel::LoadMuseGlimmerNf4(runtime, modelDirectory, options);
    expect(model->MaxSequenceLength() == kCapacity, "Loaded model reported a different sequence capacity");
    expect(model->VocabSize() == golden.vocabSize, "Loaded model vocabulary differs from the golden fixture");
    expect(model->ActiveSessions() == 0, "Loaded model created an eager default session");
    const size_t loadedBytes = runtime->Memory().currentBytes;
    expect(loadedBytes > 0, "Loaded model allocated no device memory");

    std::cout << "[RUN] Create session and check per-session device accounting" << std::endl;
    auto session = model->CreateSession();
    expect(session->Capacity() == kCapacity && session->VocabSize() == golden.vocabSize &&
           session->ContextLength() == 0, "Invalid initial session metadata");
    expect(session->CacheBytes() > 0 && session->CacheBytes() <= model->SessionReservationBytes(),
           "Session cache does not fit its advertised reservation");
    expect(model->ActiveSessions() == 1 &&
           runtime->Memory().currentBytes == loadedBytes + session->CacheBytes(),
           "First session allocated more than independent KV");

    std::cout << "[RUN] Prefill the golden prompt and compare the last logits" << std::endl;
    const auto promptLogits = forward(session, golden.promptIds, "Prompt prefill");
    expect(session->ContextLength() == static_cast<int>(golden.promptIds.size()),
           "Wrong context length after the prompt prefill");
    const LogitParity parity = compare_logits(promptLogits, golden.logitsLastFull);
    print_parity(parity);
    expect(parity.maxAbsDiff <= kMaxAbsLogitDelta,
           "Last-token logits exceed the |dlogit| <= 0.05 golden tolerance");
    expect(parity.actualTop1 == parity.expectedTop1,
           "Last-token argmax differs from the golden argmax (" +
           std::to_string(parity.expectedTop1) + " vs " + std::to_string(parity.actualTop1) + ")");
    expect(parity.cosine >= kMinCosine, "Last-token logits cosine similarity fell below 0.99");

    std::cout << "[RUN] Greedy decode 20 tokens against golden greedy_generated_token_ids" << std::endl;
    Tokens generated;
    std::vector<float> logits = promptLogits;
    size_t strictMatches = 0;
    size_t toleratedTies = 0;
    for (size_t i = 0; i < golden.greedyGenerated.size(); ++i) {
        const int next = argmax(logits);
        const float margin = i < golden.greedyStepMargin.size() ? golden.greedyStepMargin[i] : 0.0f;
        if (next == golden.greedyGenerated[i]) {
            ++strictMatches;
        } else if (margin < kGreedyMarginThreshold) {
            // A tie inside the bf16 noise floor: accept it only while our logits
            // still do not strongly contradict the golden token.
            const float marginInOurLogits =
                logits[static_cast<size_t>(next)] - logits[static_cast<size_t>(golden.greedyGenerated[i])];
            std::cout << "[INFO] Greedy step " << i << " resolved a small golden margin (" << margin
                      << "): golden " << golden.greedyGenerated[i] << ", got " << next
                      << " (logit delta " << std::setprecision(4) << marginInOurLogits << ")" << std::endl;
            expect(marginInOurLogits <= kGreedyMarginThreshold,
                   "Greedy token " + std::to_string(i) + " contradicts the golden token by more than the tie allowance");
            ++toleratedTies;
        } else {
            expect(false, "Greedy token " + std::to_string(i) + " differs at a decisive golden margin (" +
                              std::to_string(margin) + "): expected " + std::to_string(golden.greedyGenerated[i]) +
                              ", got " + std::to_string(next));
        }
        generated.push_back(next);
        // Feed the golden token so a tolerated tie never cascades into later steps.
        if (i + 1 < golden.greedyGenerated.size()) {
            logits = forward(session, {golden.greedyGenerated[i]}, "Greedy step " + std::to_string(i + 1));
        }
    }
    std::cout << "[INFO] Greedy steps: strict matches=" << strictMatches << ", tolerated ties=" << toleratedTies
              << ", total=" << golden.greedyGenerated.size() << std::endl;
    expect(golden.greedyStepMargin.empty() || strictMatches + toleratedTies == golden.greedyGenerated.size(),
           "Greedy generation produced an unexpected token count");
    expect(golden.greedyStepMargin.empty() || strictMatches > 0,
           "Greedy generation matched no decisive golden token");
    if (!golden.greedyAll.empty()) {
        Tokens expectedAll = golden.promptIds;
        expectedAll.insert(expectedAll.end(), golden.greedyGenerated.begin(), golden.greedyGenerated.end());
        expect(golden.greedyAll == expectedAll,
               "golden.json greedy_all_token_ids is not prompt followed by greedy_generated_token_ids");
    }

    std::cout << "[RUN] Reset and replay produces identical prompt logits" << std::endl;
    session->Reset();
    expect(session->ContextLength() == 0, "Reset did not empty the session");
    const auto replayLogits = forward(session, golden.promptIds, "Prompt replay");
    expect_identical(replayLogits, promptLogits, "Prompt replay");
    session->Reset();

    std::cout << "[RUN] Second session shares weights and reclaims exactly its cache" << std::endl;
    const size_t beforeSecond = runtime->Memory().currentBytes;
    {
        auto second = model->CreateSession();
        expect(model->ActiveSessions() == 2 && second->ContextLength() == 0,
               "Second session did not start with an empty independent cache");
        expect(runtime->Memory().currentBytes == beforeSecond + second->CacheBytes(),
               "Second session duplicated weights or execution workspace");
    }
    expect(model->ActiveSessions() == 1 && runtime->Memory().currentBytes == beforeSecond,
           "Releasing the second session did not reclaim exactly its cache");

    std::cout << "[RUN] Chunked prefill matches the single-shot prompt logits" << std::endl;
    const size_t chunk = std::min<size_t>(kPrefillChunkSize, golden.promptIds.size() / 2);
    expect(chunk > 0, "golden.json prompt is too short for a chunked prefill check");
    forward(session, Tokens(golden.promptIds.begin(), golden.promptIds.begin() + chunk),
            "Chunked prefill first chunk");
    const auto chunkedLogits = forward(
        session, Tokens(golden.promptIds.begin() + chunk, golden.promptIds.end()),
        "Chunked prefill remainder");
    const LogitParity chunked = compare_logits(chunkedLogits, promptLogits);
    std::cout << "[INFO] Chunked prefill vs single-shot prompt logits: max_abs_diff=" << std::fixed
              << std::setprecision(6) << chunked.maxAbsDiff << ", cosine=" << chunked.cosine
              << ", argmax=" << chunked.actualTop1 << " (single-shot " << chunked.expectedTop1
              << ")" << std::endl;
    expect(chunked.maxAbsDiff <= kMaxAbsLogitDelta,
           "Chunked prefill deviates from the single-shot prompt logits by more than 0.05");
    expect(chunked.actualTop1 == chunked.expectedTop1, "Chunked prefill changed the argmax token");
    session->Reset();

    std::cout << "[RUN] Greedy RequestState generation with chunked prefill matches the golden tokens"
              << std::endl;
    const Tokens requestTokens = run_greedy_request(
        session, golden.promptIds, static_cast<int>(golden.greedyGenerated.size()),
        kPrefillChunkSize, "Greedy request");
    expect(requestTokens.size() == golden.greedyGenerated.size(),
           "Request greedy generation produced an unexpected token count");
    // The request samples with its own tokens, so the first tolerated tie makes
    // the remaining trajectory leave the golden one; only the step where it
    // diverges must be a small-margin golden step.
    size_t requestMatches = 0;
    for (size_t i = 0; i < requestTokens.size(); ++i) {
        if (requestTokens[i] == golden.greedyGenerated[i]) {
            ++requestMatches;
            continue;
        }
        const float margin = i < golden.greedyStepMargin.size() ? golden.greedyStepMargin[i] : 0.0f;
        std::cout << "[INFO] Request greedy diverged at step " << i << " (golden margin " << margin
                  << "): golden " << golden.greedyGenerated[i] << ", got " << requestTokens[i]
                  << std::endl;
        expect(margin < kGreedyMarginThreshold,
               "Request greedy diverged from the golden tokens at a decisive golden margin (" +
                   std::to_string(margin) + ")");
        break;
    }
    std::cout << "[INFO] Request greedy matched " << requestMatches << " of "
              << golden.greedyGenerated.size() << " golden tokens before any tolerated tie" << std::endl;
    expect(golden.greedyStepMargin.empty() || requestMatches > 0,
           "Request greedy matched no golden token");

    std::cout << "[INFO] Retained model/workspace bytes="
              << runtime->Memory().currentBytes - session->CacheBytes()
              << ", bytes per session=" << session->CacheBytes() << std::endl;
    session.reset();
    expect(model->ActiveSessions() == 0, "Releasing the last session did not reset the active count");
}

std::string environment_value(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    size_t size = 0;
    const auto error = _dupenv_s(&value, &size, name);
    const std::unique_ptr<char, decltype(&std::free)> owned(value, &std::free);
    expect(error == 0, std::string("Could not read ") + name);
    return owned ? owned.get() : "";
#else
    const char* value = std::getenv(name);
    return value ? value : "";
#endif
}

// Relative default from the repository root: ../_research/mg15_fixture/bnb_nf4.
// CTest runs the binary from a build directory, so walk up from the working
// directory and inspect the parent of every level as well.
std::optional<std::filesystem::path> discover_default_model_directory() {
    std::error_code error;
    auto current = std::filesystem::current_path(error);
    if (error) return std::nullopt;
    for (int level = 0; level < 6; ++level) {
        for (const auto& root : {current, current.parent_path()}) {
            if (root.empty()) continue;
            const auto candidate = root / "_research" / "mg15_fixture" / "bnb_nf4";
            if (std::filesystem::is_directory(candidate, error) && !error) return candidate;
            error.clear();
        }
        const auto parent = current.parent_path();
        if (parent.empty() || parent == current) break;
        current = parent;
    }
    return std::nullopt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string modelDirectory;
        std::string goldenPath;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help") {
                std::cout << "Usage: MuseGlimmerSessionTests [--model <Muse Glimmer 1.5 NF4 directory>]\n"
                             "                                [--golden <golden.json>]\n"
                             "Fallback environment variables: AILA_MUSEGLIMMER_TEST_MODEL, AILA_MUSEGLIMMER_GOLDEN\n"
                             "Relative default: ../_research/mg15_fixture/bnb_nf4 and golden.json\n";
                return 0;
            }
            if (argument == "--model") {
                if (i + 1 >= argc || !modelDirectory.empty()) {
                    throw std::runtime_error("Expected --model <directory>");
                }
                modelDirectory = argv[++i];
                continue;
            }
            if (argument == "--golden") {
                if (i + 1 >= argc || !goldenPath.empty()) {
                    throw std::runtime_error("Expected --golden <file>");
                }
                goldenPath = argv[++i];
                continue;
            }
            throw std::runtime_error("Unexpected argument: " + argument);
        }
        if (modelDirectory.empty()) modelDirectory = environment_value("AILA_MUSEGLIMMER_TEST_MODEL");
        if (goldenPath.empty()) goldenPath = environment_value("AILA_MUSEGLIMMER_GOLDEN");
        if (modelDirectory.empty()) {
            const auto discovered = discover_default_model_directory();
            if (discovered) modelDirectory = discovered->string();
        }
        if (modelDirectory.empty()) {
            std::cout << "[SKIP] Specify --model <directory> or AILA_MUSEGLIMMER_TEST_MODEL"
                         " for the Muse Glimmer 1.5 GPU test.\n";
            return 77;
        }
        expect(std::filesystem::is_directory(modelDirectory),
               "Model directory does not exist: " + modelDirectory);
        if (goldenPath.empty()) {
            // The tiny fixture keeps golden.json next to its bnb_nf4 directory.
            const auto sibling = std::filesystem::path(modelDirectory).parent_path() / "golden.json";
            std::error_code error;
            if (std::filesystem::is_regular_file(sibling, error) && !error) goldenPath = sibling.string();
        }
        if (goldenPath.empty()) {
            std::cout << "[SKIP] Specify --golden <golden.json> or AILA_MUSEGLIMMER_GOLDEN"
                         " for the Muse Glimmer 1.5 parity test.\n";
            return 77;
        }
        expect(std::filesystem::is_regular_file(goldenPath),
               "Golden file does not exist: " + goldenPath);
        run_tests(modelDirectory, goldenPath);
        std::cout << "Muse Glimmer 1.5 parity tests passed." << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Muse Glimmer 1.5 parity tests failed: " << error.what() << std::endl;
        return 1;
    }
}
