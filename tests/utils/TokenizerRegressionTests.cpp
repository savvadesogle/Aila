// Regression tests for the server-side BPE tokenizer (P1 prefix-reuse fixes):
//   1. '#'-prefixed merge rules must be loaded; only "#version" is a comment.
//   2. A non-newline whitespace run followed by a non-whitespace character
//      leaves its final character to the next pretokenize branch (the
//      reference `\s+(?!\S)` backtracking), so "   **" keeps a ' ' for ' **'.
// Both bugs previously broke server prefix reuse after long generations:
// re-encoding '###' produced three '#' and '   **' produced 'ĠĠĠ'+'**'.
#include "utils/Tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int current_pid() {
#ifdef _WIN32
    return ::_getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

void write_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot write " + path.string());
    }
    out << content;
}

// Byte-level pieces: space -> U+0120 (Ġ); '*'/'-'/'#'/'a' map to themselves.
std::filesystem::path make_fixture() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-regression-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    write_file(dir / "vocab.json",
               "{\"#\":0,\"##\":1,\"###\":2,\"*\":3,\"**\":4,\"-\":5,"
               "\"\u0120\":6,\"\u0120\u0120\":7,\"\u0120\u0120\u0120\":8,"
               "\"\u0120-\":9,\"\u0120**\":10,\"a\":11}");
    write_file(dir / "merges.txt",
               "#version: 0.2\n"
               "# #\n"
               "## #\n"
               "* *\n"
               "\u0120 \u0120\n"
               "\u0120\u0120 \u0120\n"
               "\u0120 -\n");
    return dir;
}

int find_id(const Tokenizer& tokenizer, const std::string& piece) {
    for (int id = 0; id < tokenizer.vocab_size(); ++id) {
        if (tokenizer.raw_token(id) == piece) {
            return id;
        }
    }
    return -1;
}

std::string ids_to_string(const std::vector<int>& ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(ids[i]);
    }
    return out;
}

// o200k Split pre-tokenizer dialect (Muse Glimmer / o200k_base): case-aware
// letter runs, digit runs of up to three digits, contractions that stay
// inside the word, and model.ignore_merges. Every vocab entry below is only
// reachable through one specific piece boundary, so the expected encode()
// results pin the dialect rather than just the BPE merge order.
std::filesystem::path make_o200k_fixture() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-o200k-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    write_file(dir / "tokenizer.json", R"JSON({
  "version": "1.0",
  "added_tokens": [
    {"id": 41, "content": "<|eot|>", "special": true},
    {"id": 42, "content": "<|end_of_text|>", "special": true},
    {"id": 43, "content": "<|finetune_right_pad|>", "special": true},
    {"id": 44, "content": "<|begin_of_text|>", "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
    {"type": "Split",
     "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
     "behavior": "Isolated", "invert": false},
    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
  ]},
  "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
  "model": {"type": "BPE", "ignore_merges": true, "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
    "byte_fallback": false,
    "vocab": {
      "H": 0, "e": 1, "l": 2, "o": 3, "W": 4, "r": 5, "d": 6,
      "He": 7, "Hel": 8, "Hell": 9, "Hello": 10,
      "Wo": 11, "Wor": 12, "Worl": 13, "World": 14, "HelloWorld": 15,
      "n": 16, "'": 17, "t": 18, "do": 19, "don": 20, "'t": 21, "don't": 22,
      "1": 23, "2": 24, "3": 25, "4": 26, "5": 27, "6": 28, "7": 29,
      "12": 30, "123": 31, "45": 32, "456": 33,
      "\u0120": 34, "\u010a": 35, "\u010a\u0120\u010a": 36, "\u0120\u010a": 37,
      "x": 38, "\u0120x": 39, "i": 40
    },
    "merges": [
      ["H", "e"], ["He", "l"], ["Hel", "l"], ["Hell", "o"],
      ["W", "o"], ["Wo", "r"], ["Wor", "l"], ["Worl", "d"],
      ["Hello", "World"],
      ["d", "o"], ["do", "n"], ["'", "t"], ["don", "'t"],
      ["1", "2"], ["12", "3"], ["4", "5"], ["45", "6"],
      ["\u0120", "x"]
    ]}
})JSON");
    // No added_tokens_decoder: the loader must still read the special-token
    // text fields, which is what resolves bos/eos/pad for this family.
    write_file(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<|begin_of_text|>\","
               "\"eos_token\":\"<|end_of_text|>\","
               "\"pad_token\":\"<|finetune_right_pad|>\"}");
    return dir;
}

// Minimal byte-level BPE tokenizer.json with a configurable Split pattern so
// the o200k dialect detection can be exercised from every angle: regex shape
// (object vs bare string), invert, ByteLevel use_regex / add_prefix_space,
// the Muse marker vocabulary in added_tokens and model.ignore_merges.
// `split_regex_json` is the already JSON-escaped Split regex.
std::filesystem::path make_split_fixture(const std::string& name,
                                         const std::string& split_regex_json,
                                         bool pattern_as_string,
                                         bool invert,
                                         bool byte_level_use_regex,
                                         bool add_prefix_space,
                                         bool ignore_merges,
                                         const std::string& added_tokens_json,
                                         const std::string& vocab_json,
                                         const std::string& merges_json,
                                         const std::string& tokenizer_config_json) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-" + name + "-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    const std::string pattern = pattern_as_string
                                    ? ("\"" + split_regex_json + "\"")
                                    : ("{\"Regex\": \"" + split_regex_json + "\"}");
    std::string json = "{\"version\": \"1.0\", \"added_tokens\": [" + added_tokens_json + "],";
    json += " \"normalizer\": null, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [";
    json += "{\"type\": \"Split\", \"pattern\": " + pattern + ", \"behavior\": \"Isolated\", \"invert\": ";
    json += invert ? "true" : "false";
    json += "}, {\"type\": \"ByteLevel\", \"add_prefix_space\": ";
    json += add_prefix_space ? "true" : "false";
    json += ", \"trim_offsets\": true, \"use_regex\": ";
    json += byte_level_use_regex ? "true" : "false";
    json += "}]}, \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": true, "
            "\"trim_offsets\": true, \"use_regex\": true},";
    json += " \"model\": {\"type\": \"BPE\", \"ignore_merges\": ";
    json += ignore_merges ? "true" : "false";
    json += ", \"dropout\": null, \"unk_token\": null, \"continuing_subword_prefix\": null,"
            " \"end_of_word_suffix\": null, \"fuse_unk\": false, \"byte_fallback\": false,";
    json += " \"vocab\": {" + vocab_json + "}, \"merges\": [" + merges_json + "]}}";
    write_file(dir / "tokenizer.json", json);
    if (!tokenizer_config_json.empty()) {
        write_file(dir / "tokenizer_config.json", tokenizer_config_json);
    }
    return dir;
}

// The reference o200k Split regex (Muse Glimmer) and the Qwen/GPT-4o one,
// both in JSON-escaped form as they appear in tokenizer.json.
constexpr const char* kO200kSplitRegexJson =
    R"([^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)";
constexpr const char* kQwenSplitRegexJson =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)";

// Digit-chain vocab: every digit chain up to "1234567" is reachable through
// merges, so "1234567" encodes as one token when it is a single piece (plain
// path), as {123} + single digits under the o200k \p{N}{1,3} grouping, and as
// seven single digits when only \p{N} applies.
constexpr const char* kDigitVocabJson =
    "\"1\": 0, \"2\": 1, \"3\": 2, \"4\": 3, \"5\": 4, \"6\": 5, \"7\": 6, "
    "\"12\": 7, \"123\": 8, \"1234\": 9, \"12345\": 10, \"123456\": 11, \"1234567\": 12";
constexpr const char* kDigitMergesJson =
    "[\"1\", \"2\"], [\"12\", \"3\"], [\"123\", \"4\"], [\"1234\", \"5\"], "
    "[\"12345\", \"6\"], [\"123456\", \"7\"]";

// Letter vocab where "abc" is a token but no merge produces it: with
// ignore_merges the piece "abc" is emitted verbatim (4), without it BPE falls
// back to {"ab","c"} (3,2).
constexpr const char* kLetterVocabJson =
    "\"a\": 0, \"b\": 1, \"c\": 2, \"ab\": 3, \"abc\": 4";
constexpr const char* kLetterMergesJson = "[\"a\", \"b\"]";

// o200k fixture without model.ignore_merges, and a plain GPT-2 style
// vocab.json/merges.txt directory (no tokenizer.json, no tokenizer_config) to
// check that reloading resets the dialect and the eos/eot fallback.
std::filesystem::path make_o200k_no_ignore_merges_fixture() {
    return make_split_fixture("o200k-noim", kO200kSplitRegexJson, false, false, false,
                              false, false, "", kLetterVocabJson, kLetterMergesJson, "");
}

std::filesystem::path make_plain_digits_fixture() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-plain-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    write_file(dir / "vocab.json",
               std::string("{\"1\": 0, \"2\": 1, \"3\": 2, \"4\": 3, \"5\": 4, \"6\": 5, \"7\": 6, ") +
                   "\"12\": 7, \"123\": 8, \"1234\": 9, \"12345\": 10, \"123456\": 11, "
                   "\"1234567\": 12}");
    write_file(dir / "merges.txt",
               "#version: 0.2\n1 2\n12 3\n123 4\n1234 5\n12345 6\n123456 7\n");
    return dir;
}

// o200k dialect with a Unicode vocab: every vocab key is a byte-level mapped
// UTF-8 token that is only reachable through the reference piece boundaries
// (NFD letter+mark run, marks as symbols, Latin Extended-B, Georgian,
// Deseret, Adlam, Cherokee, \p{N} digit runs with No/Nl/Nd, White_Space).
std::filesystem::path make_unicode_o200k_fixture() {
    const std::string vocab =
        // "и\u0306" (NFD), "a\u0301b", "!!\u0341", "\u0301\u0301"
        "\"\\u00d0\\u00b8\\u00cc\\u0128\": 0, \"\\u0061\\u00cc\\u0123\\u0062\": 1, "
        "\"\\u0021\\u0021\\u00cd\\u0123\": 2, \"\\u00cc\\u0123\\u00cc\\u0123\": 3, "
        // "a\u01c1", "a", "\u01c5b" (titlecase ǅ joins the following Ll run)
        "\"\\u0061\\u00c7\\u0123\": 4, \"\\u0061\": 5, \"\\u00c7\\u0127\\u0062\": 6, "
        // Georgian mkhedruli, Georgian asomtavruli
        "\"\\u00e1\\u0125\\u0132\\u00e1\\u0125\\u0133\\u00e1\\u0125\\u0134\": 7, "
        "\"\\u00e1\\u0124\\u0142\\u00e1\\u0124\\u00a1\\u00e1\\u0124\\u00a2\": 8, "
        // Deseret Lu+Ll then Lu, Adlam Lu+Ll then Lu
        "\"\\u00f0\\u0132\\u0132\\u0122\\u00f0\\u0132\\u0132\\u00a8\": 9, "
        "\"\\u00f0\\u0132\\u0132\\u0123\": 10, "
        "\"\\u00f0\\u0140\\u00a4\\u0122\\u00f0\\u0140\\u00a4\\u00a2\": 11, "
        "\"\\u00f0\\u0140\\u00a4\\u0123\": 12, "
        // Cherokee, "\u00b2\u00b2\u00b2", "\u00b2", "\u2167\u2167", "\u06f0\u06f1\u06f2", "\u06f3"
        "\"\\u00e1\\u0130\\u0142\\u00ea\\u0143\\u00b0\\u00ea\\u0143\\u00b1\": 13, "
        "\"\\u00c2\\u00b2\\u00c2\\u00b2\\u00c2\\u00b2\": 14, \"\\u00c2\\u00b2\": 15, "
        "\"\\u00e2\\u0127\\u00a7\\u00e2\\u0127\\u00a7\": 16, "
        "\"\\u00db\\u00b0\\u00db\\u00b1\\u00db\\u00b2\": 17, \"\\u00db\\u00b3\": 18, "
        // "\u2003b", Arabic word, "x", "y"
        "\"\\u00e2\\u0122\\u0125\\u0062\": 19, "
        "\"\\u00d8\\u00a7\\u00d9\\u0126\\u00d8\\u00b9\\u00d8\\u00b1\\u00d8\\u00a8\\u00d9\\u012c\\u00d8\\u00a9\": 20, "
        "\"\\u0078\": 21, \"\\u0079\": 22";
    return make_split_fixture("unicode-o200k", kO200kSplitRegexJson, false, false, false,
                              false, true, "", vocab, "", "");
}

// Muse Glimmer 1.5 tokenizer resource, when it is present next to the
// checkout. Golden ids come from the reference `tokenizers` package with the
// post-processor BOS stripped, because Tokenizer::encode() never adds BOS.
template <typename CheckFn>
void check_muse_glimmer_tokenizer(const CheckFn& check) {
    const std::vector<std::filesystem::path> candidates = {
        std::filesystem::path("C:/aila/muse-inference/tokenizers/glimmer_1_5"),
        std::filesystem::path("../../muse-inference/tokenizers/glimmer_1_5"),
        std::filesystem::path("../muse-inference/tokenizers/glimmer_1_5"),
    };
    std::filesystem::path found;
    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(candidate / "tokenizer.json", ec)) {
            found = candidate;
            break;
        }
    }
    if (found.empty()) {
        std::printf("SKIP Muse Glimmer tokenizer (resource not present)\n");
        return;
    }

    Tokenizer tok;
    if (!tok.load(found.string())) {
        check("muse: load tokenizer.json", false, found.string());
        return;
    }
    check("muse: vocab size 202048", tok.vocab_size() == 202048,
          std::to_string(tok.vocab_size()));
    check("muse: bos/eos/pad ids",
          tok.bos_id() == 200000 && tok.eos_id() == 200001 && tok.pad_id() == 200018,
          std::to_string(tok.bos_id()) + "/" + std::to_string(tok.eos_id()) + "/" +
              std::to_string(tok.pad_id()));
    check("muse: stop tokens are <|end_of_text|> and <|eot|>",
          tok.is_eos(200001) && tok.is_eos(200008) && !tok.is_eos(200007) &&
              !tok.is_eos(200090),
          "");
    check("muse: decode skips special tokens",
          tok.decode(200001).empty() && tok.decode(200007).empty() &&
              tok.decode(200018).empty(),
          tok.decode(200001) + tok.decode(200007) + tok.decode(200018));

    struct Golden {
        const char* text;
        std::vector<int> ids;
    };
    const std::vector<Golden> goldens = {
        {"hello", {25681}},
        {" the", {290}},
        {"HelloWorld", {19873, 16673}},
        {"iPhone", {85, 8121}},
        {"don't", {127161}},
        {"1234567", {7235, 19596, 35}},
        {"3.14", {31, 26, 981}},
        {"x = 1 + 2", {100, 319, 220, 29, 584, 220, 30}},
        {"def foo_bar(x):\n    return x * 2\n",
         {1251, 31360, 35426, 2595, 1960, 277, 677, 831, 492, 220, 30, 198}},
        {"\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!",
         {10815, 3524, 24, 33701, 13}},
        {"MixedCASEwordsHere", {125079, 84630, 10288, 13585}},
        {"user\nHello", {1556, 198, 19873}},
        {"\n \n x", {59714, 831}},
        {"   **", {256, 3721}},
        {"Path/To/File", {3065, 27, 1361, 75686}},
        {"The quick brown fox jumps over the lazy dog.",
         {954, 7202, 27756, 92637, 67072, 1278, 290, 37463, 10877, 26}},
        // Unicode edge cases: NFD letter+mark run, marks in letter/symbol
        // classes, Latin Extended-B, titlecase, exotic scripts, \p{N} with
        // No/Nl/Nd and White_Space (U+2003).
        {"\u0438\u0306", {185298}},
        {"a\u0301b", {77, 7908, 78}},
        {"!!\u0341", {4959, 148, 223}},
        {"a\u01c1", {77, 142, 223}},
        {"\u10d0\u10d1\u10d2 \u10a0\u10a1\u10a2",
         {46787, 19166, 3045, 224, 254, 139685, 107, 139685, 108}},
        {"\U00010400\U00010428\U00010401",
         {183, 238, 238, 222, 183, 238, 238, 114, 183, 238, 238, 223}},
        {"\u13a0\uab70\uab71", {168, 236, 254, 177, 255, 121, 177, 255, 122}},
        {"\U0001e900\U0001e922\U0001e901",
         {183, 252, 11725, 183, 252, 110, 108, 183, 252, 110, 223}},
        {"\u00b2", {6111}},
        {"\u2167", {45509, 113}},
        {"\u06f0\u06f1\u06f2\u06f3", {16515, 134719, 33978}},
        {"\u0627\u0644\u0639\u0631\u0628\u064a\u0629", {189521, 60177}},
        {"a\u2003b", {77, 22393, 78}},
        {"\u0301\u0301", {7908, 7908}},
    };
    for (const auto& golden : goldens) {
        const auto ids = tok.encode(golden.text);
        const bool ok = ids == golden.ids;
        check((std::string("muse: encode ") + golden.text).c_str(), ok,
              ok ? std::string() : ("got " + ids_to_string(ids) + " want " +
                                    ids_to_string(golden.ids)));
        if (ok) {
            const std::string decoded = tok.decode(ids);
            check((std::string("muse: round-trip ") + golden.text).c_str(),
                  decoded == golden.text, decoded);
        }
    }

    const auto chat = tok.encode("<|start|>user<|message|>hello<|eot|>");
    check("muse: chat markers stay atomic",
          chat == std::vector<int>{200022, 1556, 200023, 25681, 200008},
          ids_to_string(chat));
    const auto vision = tok.encode("<|image_start|><|image|><|patch|><|image_end|>");
    check("muse: vision markers stay atomic",
          vision == std::vector<int>{200080, 200090, 200092, 200081},
          ids_to_string(vision));
}

} // namespace

int main() {
    int failures = 0;
    const auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::printf("%s %s%s\n", ok ? "PASS" : "FAIL", name,
                    detail.empty() ? "" : (" (" + detail + ")").c_str());
        if (!ok) {
            ++failures;
        }
    };

    std::filesystem::path dir;
    try {
        dir = make_fixture();
        Tokenizer tokenizer;
        if (!tokenizer.load(dir.string())) {
            std::printf("FAIL tokenizer load\n");
            std::filesystem::remove_all(dir);
            return 1;
        }

        const int hash = find_id(tokenizer, "#");
        const int hash2 = find_id(tokenizer, "##");
        const int hash3 = find_id(tokenizer, "###");
        const int star2 = find_id(tokenizer, "**");
        const int space = find_id(tokenizer, "\u0120");
        const int space2 = find_id(tokenizer, "\u0120\u0120");
        const int space3 = find_id(tokenizer, "\u0120\u0120\u0120");
        const int space_dash = find_id(tokenizer, "\u0120-");

        check("vocab fixture", hash == 0 && hash2 == 1 && hash3 == 2 && star2 == 4 &&
                                   space == 6 && space2 == 7 && space3 == 8 && space_dash == 9,
              "ids=" + std::to_string(hash) + "/" + std::to_string(hash2) + "/" +
                  std::to_string(hash3) + "/" + std::to_string(star2));

        // '#'-prefixed merge rules ("# #", "## #") must be loaded.
        const auto triple = tokenizer.encode("###");
        check("encode(\"###\") merges to one token",
              triple == std::vector<int>{hash3}, ids_to_string(triple));

        // "   **" -> ["  ", " **"] -> [ĠĠ, Ġ, **].
        const auto spaces_stars = tokenizer.encode("   **");
        check("encode(\"   **\") keeps final space for punctuation",
              spaces_stars == std::vector<int>{space2, space, star2},
              ids_to_string(spaces_stars));

        // "  -" -> [" ", " -"] -> [Ġ, Ġ-].
        const auto spaces_dash = tokenizer.encode("  -");
        check("encode(\"  -\") keeps final space for punctuation",
              spaces_dash == std::vector<int>{space, space_dash},
              ids_to_string(spaces_dash));

        // Two spaces followed by a letter stay one whitespace token + " a".
        const int letter_a = find_id(tokenizer, "a");
        const auto spaces_letter = tokenizer.encode("  a");
        check("encode(\"  a\") leaves final space for the word",
              spaces_letter == std::vector<int>{space, space, letter_a},
              ids_to_string(spaces_letter));

        std::filesystem::remove_all(dir);
        dir.clear();

        // P1-6: Added tokens with "special": false must decode to their text
        // (e.g. <tool_response>, <|fim_prefix|>, <tool_call>), while true
        // special tokens (e.g. <|im_end|>) remain skipped unless <think>/<asr_text>.
        dir = std::filesystem::temp_directory_path() /
              ("aila-tokenizer-added-" + std::to_string(current_pid()));
        std::filesystem::create_directories(dir);
        write_file(dir / "vocab.json", "{\"a\":0,\"b\":1}");
        write_file(dir / "merges.txt", "#version: 0.2\n");
        write_file(dir / "tokenizer.json",
                   "{\"added_tokens\":["
                   "{\"id\":2,\"content\":\"<|im_end|>\",\"special\":true},"
                   "{\"id\":3,\"content\":\"<think>\",\"special\":true},"
                   "{\"id\":4,\"content\":\"<tool_call>\",\"special\":false},"
                   "{\"id\":5,\"content\":\"<tool_response>\",\"special\":false},"
                   "{\"id\":6,\"content\":\"<|fim_prefix|>\",\"special\":false}"
                   "]}");
        write_file(dir / "tokenizer_config.json",
                   "{\"added_tokens_decoder\":{"
                   "\"7\":{\"content\":\"<|fim_suffix|>\",\"special\":false},"
                   "\"8\":{\"content\":\"<|endoftext|>\",\"special\":true}"
                   "}}");
        Tokenizer added_tok;
        if (!added_tok.load(dir.string())) {
            std::printf("FAIL added_tok load\n");
            std::filesystem::remove_all(dir);
            return 1;
        }
        check("decode special:true EOS returns empty",
              added_tok.decode(2).empty() && added_tok.decode(8).empty(),
              added_tok.decode(2) + "/" + added_tok.decode(8));
        check("decode special:true <think> preserved",
              added_tok.decode(3) == "<think>",
              added_tok.decode(3));
        check("decode special:false added tokens return text",
              added_tok.decode(4) == "<tool_call>" &&
                  added_tok.decode(5) == "<tool_response>" &&
                  added_tok.decode(6) == "<|fim_prefix|>" &&
                  added_tok.decode(7) == "<|fim_suffix|>",
              added_tok.decode(4) + "|" + added_tok.decode(5) + "|" +
                  added_tok.decode(6) + "|" + added_tok.decode(7));
        const auto encoded_added = added_tok.encode("<tool_response>a<|fim_prefix|>");
        check("encode special:false added tokens remain atomic",
              encoded_added == std::vector<int>{5, 0, 6},
              ids_to_string(encoded_added));

        std::filesystem::remove_all(dir);
        dir.clear();

        // Issue #47: special tokens immediately following trailing spaces or
        // space+punctuation must remain atomic instead of being consumed by
        // the ` ?[^\s\p{L}\p{M}\p{N}]+` branch or split by `\s+(?!\S)`.
        dir = std::filesystem::temp_directory_path() /
              ("aila-tokenizer-issue47-" + std::to_string(current_pid()));
        std::filesystem::create_directories(dir);
        write_file(dir / "vocab.json",
                   "{\"Hello\":0,\"user\":1,\"\u010a\":2,\"\u0120\":3,"
                   "\"\u0120\u0120\":4,\"!\":5,\"\u0120!\":6,\".\":7,"
                   "\"\u0120.\":8,\"?\":9,\"\u0120?\":10,\"'\":11,"
                   "\"<\":12,\"|\":13,\"i\":14,\"m\":15,\"_\":16,\"e\":17,"
                   "\"n\":18,\"d\":19,\">\":20,"
                   "\"H\":25,\"l\":26,\"o\":27,\"u\":28,\"s\":29,\"r\":30,"
                   "\"He\":31,\"Hel\":32,\"Hell\":33,\"us\":34,\"use\":35}");
        write_file(dir / "merges.txt",
                   "#version: 0.2\n"
                   "H e\n"
                   "He l\n"
                   "Hel l\n"
                   "Hell o\n"
                   "u s\n"
                   "us e\n"
                   "use r\n"
                   "\u0120 \u0120\n"
                   "\u0120 !\n"
                   "\u0120 .\n"
                   "\u0120 ?\n");
        write_file(dir / "tokenizer.json",
                   "{\"added_tokens\":["
                   "{\"id\":21,\"content\":\"<|im_start|>\",\"special\":true},"
                   "{\"id\":22,\"content\":\"<|im_end|>\",\"special\":true},"
                   "{\"id\":23,\"content\":\"<|fim_prefix|>\",\"special\":false}"
                   "]}");
        Tokenizer boundary_tok;
        if (!boundary_tok.load(dir.string())) {
            std::printf("FAIL boundary_tok load\n");
            std::filesystem::remove_all(dir);
            return 1;
        }
        const auto trailing_space = boundary_tok.encode("<|im_start|>user\nHello <|im_end|>\n");
        check("Issue #47: trailing space preserves <|im_end|>",
              trailing_space == std::vector<int>{21, 1, 2, 0, 3, 22, 2},
              ids_to_string(trailing_space));
        const auto trailing_double_space = boundary_tok.encode("<|im_start|>user\nHello  <|im_end|>\n");
        check("Issue #47: trailing double space stays one token before <|im_end|>",
              trailing_double_space == std::vector<int>{21, 1, 2, 0, 4, 22, 2},
              ids_to_string(trailing_double_space));
        const auto space_bang = boundary_tok.encode("<|im_start|>user\nHello !<|im_end|>\n");
        check("Issue #47: space + '!' preserves <|im_end|>",
              space_bang == std::vector<int>{21, 1, 2, 0, 6, 22, 2},
              ids_to_string(space_bang));
        const auto space_dot = boundary_tok.encode("<|im_start|>user\nHello .<|im_end|>\n");
        check("Issue #47: space + '.' preserves <|im_end|>",
              space_dot == std::vector<int>{21, 1, 2, 0, 8, 22, 2},
              ids_to_string(space_dot));
        const auto space_qbang = boundary_tok.encode("<|im_start|>user\nHello ?!<|im_end|>\n");
        check("Issue #47: space + '?!' preserves <|im_end|>",
              space_qbang == std::vector<int>{21, 1, 2, 0, 10, 5, 22, 2},
              ids_to_string(space_qbang));
        const auto no_space_bang = boundary_tok.encode("<|im_start|>user\nHello!<|im_end|>\n");
        check("Issue #47: '!' without space preserves <|im_end|>",
              no_space_bang == std::vector<int>{21, 1, 2, 0, 5, 22, 2},
              ids_to_string(no_space_bang));
        const auto apostrophe = boundary_tok.encode("Hello'<|im_end|>");
        check("Issue #47: apostrophe before <|im_end|> preserves <|im_end|>",
              apostrophe == std::vector<int>{0, 11, 22},
              ids_to_string(apostrophe));
        const auto adjacent = boundary_tok.encode("Hello <|im_end|><|im_start|>");
        check("Issue #47: adjacent special tokens after space remain atomic",
              adjacent == std::vector<int>{0, 3, 22, 21},
              ids_to_string(adjacent));
        const auto non_special_added = boundary_tok.encode("Hello !<|fim_prefix|>");
        check("Issue #47: space+punct before special:false added token",
              non_special_added == std::vector<int>{0, 6, 23},
              ids_to_string(non_special_added));
        boundary_tok.register_special_token("<custom_end>", 24);
        const auto dynamic_special = boundary_tok.encode("Hello <custom_end>");
        check("Issue #47: register_special_token updates first-byte index",
              dynamic_special == std::vector<int>{0, 3, 24},
              ids_to_string(dynamic_special));

        std::filesystem::remove_all(dir);
        dir.clear();
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        if (!dir.empty()) {
            std::filesystem::remove_all(dir);
        }
        return 1;
    }

    // o200k dialect (Muse Glimmer): case-aware letter runs, digit runs of up
    // to three, contractions inside the word, ignore_merges, and the
    // whitespace/newline backtracking of the o200k Split pattern.
    {
        const auto o200k_dir = make_o200k_fixture();
        Tokenizer o200k;
        const bool loaded = o200k.load(o200k_dir.string());
        check("o200k: fixture loads", loaded, o200k_dir.string());
        if (loaded) {
            check("o200k: vocab size counts added tokens",
                  o200k.vocab_size() == 45, std::to_string(o200k.vocab_size()));
            check("o200k: bos/eos/pad resolved from tokenizer_config",
                  o200k.bos_id() == 44 && o200k.eos_id() == 42 && o200k.pad_id() == 43,
                  std::to_string(o200k.bos_id()) + "/" + std::to_string(o200k.eos_id()) +
                      "/" + std::to_string(o200k.pad_id()));
            check("o200k: <|eot|> stops generation, <|end_of_text|> too",
                  o200k.is_eos(42) && o200k.is_eos(41) && !o200k.is_eos(43) &&
                      !o200k.is_eos(44),
                  "");

            // Case-aware split: without it "HelloWorld" would be one piece and
            // ignore_merges would return the single token 15.
            const auto camel = o200k.encode("HelloWorld");
            check("o200k: CamelCase splits on the case boundary",
                  camel == std::vector<int>{10, 14}, ids_to_string(camel));
            // Digit runs hold one to three digits: \p{N}{1,3}.
            const auto digits = o200k.encode("1234567");
            check("o200k: digits group up to three per piece",
                  digits == std::vector<int>{31, 33, 29}, ids_to_string(digits));
            // Contraction belongs to the word, so the merged token is reachable.
            const auto contraction = o200k.encode("don't");
            check("o200k: contraction stays inside the word",
                  contraction == std::vector<int>{22}, ids_to_string(contraction));
            // Whitespace: \s*[\r\n]+ keeps the space between the newlines in
            // one piece ("\n \n"), and the following " x" is one piece.
            const auto newlines = o200k.encode("\n \n x");
            check("o200k: whitespace backtracking matches \\s*[\\r\\n]+",
                  newlines == std::vector<int>{36, 39}, ids_to_string(newlines));
            // Added tokens stay atomic and decode as skipped special tokens.
            const auto special = o200k.encode("Hello<|eot|>Hello");
            check("o200k: added token stays atomic",
                  special == std::vector<int>{10, 41, 10}, ids_to_string(special));
            check("o200k: special tokens decode to empty",
                  o200k.decode(41).empty() && o200k.decode(42).empty(),
                  o200k.decode(41) + "|" + o200k.decode(42));
            check("o200k: decode round-trip", o200k.decode(o200k.encode("Hello x")) == "Hello x",
                  o200k.decode(o200k.encode("Hello x")));
        }
        std::filesystem::remove_all(o200k_dir);
    }

    // --- o200k dialect detection from tokenizer.json metadata ---
    {
        struct Variant {
            const char* name;
            const char* split_regex;
            bool pattern_as_string;
            bool invert;
            bool byte_level_use_regex;
            bool add_prefix_space;
            const char* added_tokens;
            std::vector<int> expected;
        };
        // "1234567" encodes as {123} + single digits under the o200k
        // \p{N}{1,3} grouping, and as seven single digits otherwise.
        const std::vector<int> o200k_digits = {8, 3, 4, 5, 6};
        const std::vector<int> plain_digits = {0, 1, 2, 3, 4, 5, 6};
        const std::vector<Variant> variants = {
            {"o200k-object", kO200kSplitRegexJson, false, false, false, false, "", o200k_digits},
            {"o200k-string", kO200kSplitRegexJson, true, false, false, false, "", o200k_digits},
            {"o200k-invert", kO200kSplitRegexJson, false, true, false, false, "", plain_digits},
            {"o200k-useregex", kO200kSplitRegexJson, false, false, true, false, "", plain_digits},
            {"o200k-prefixspace", kO200kSplitRegexJson, false, false, false, true, "", o200k_digits},
            {"qwen-regex", kQwenSplitRegexJson, false, false, false, false, "", plain_digits},
            {"markers-start-message", kQwenSplitRegexJson, false, false, false, false,
             "{\"id\": 13, \"content\": \"<|start|>\", \"special\": true},"
             "{\"id\": 14, \"content\": \"<|message|>\", \"special\": true}",
             o200k_digits},
            {"markers-begin-eot", kQwenSplitRegexJson, false, false, false, false,
             "{\"id\": 13, \"content\": \"<|begin_of_text|>\", \"special\": true},"
             "{\"id\": 14, \"content\": \"<|eot|>\", \"special\": true}",
             o200k_digits},
        };
        for (const auto& variant : variants) {
            const auto variant_dir = make_split_fixture(
                variant.name, variant.split_regex, variant.pattern_as_string, variant.invert,
                variant.byte_level_use_regex, variant.add_prefix_space, true,
                variant.added_tokens, kDigitVocabJson, kDigitMergesJson, "");
            Tokenizer variant_tok;
            const bool loaded = variant_tok.load(variant_dir.string());
            const auto ids = variant_tok.encode("1234567");
            const std::string tag = std::string("dialect ") + variant.name;
            check((tag + ": loads").c_str(), loaded, variant_dir.string());
            check((tag + ": 1234567 pieces").c_str(), ids == variant.expected, ids_to_string(ids));
            std::filesystem::remove_all(variant_dir);
        }
        // ignore_merges=true without a recognised o200k dialect only warns; the
        // pre-tokenized pieces are still emitted verbatim when in the vocab.
        const auto im_dir = make_split_fixture(
            "ignore-merges-qwen", kQwenSplitRegexJson, false, false, false, false, true, "",
            kLetterVocabJson, kLetterMergesJson, "");
        Tokenizer im_tok;
        const bool im_loaded = im_tok.load(im_dir.string());
        const auto im_abc = im_tok.encode("abc");
        check("ignore_merges: non-o200k tokenizer still loads", im_loaded, im_dir.string());
        check("ignore_merges: piece emitted verbatim without the o200k dialect",
              im_abc == std::vector<int>{4}, ids_to_string(im_abc));
        std::filesystem::remove_all(im_dir);
    }

    // --- model.ignore_merges: on vs off and the one-character piece path ---
    {
        const auto on_dir = make_split_fixture(
            "ignore-merges-on", kO200kSplitRegexJson, false, false, false, false, true, "",
            kLetterVocabJson, kLetterMergesJson, "");
        const auto off_dir = make_o200k_no_ignore_merges_fixture();
        Tokenizer on_tok;
        Tokenizer off_tok;
        check("ignore_merges: fixtures load",
              on_tok.load(on_dir.string()) && off_tok.load(off_dir.string()), "");
        const auto on_abc = on_tok.encode("abc");
        check("ignore_merges=true emits the pre-tokenized piece verbatim",
              on_abc == std::vector<int>{4}, ids_to_string(on_abc));
        const auto on_ab = on_tok.encode("ab");
        check("ignore_merges=true emits a joined multi-character piece",
              on_ab == std::vector<int>{3}, ids_to_string(on_ab));
        const auto on_a = on_tok.encode("a");
        check("ignore_merges=true emits a one-character piece directly",
              on_a == std::vector<int>{0}, ids_to_string(on_a));
        const auto off_abc = off_tok.encode("abc");
        check("ignore_merges=false still runs BPE on the pieces",
              off_abc == std::vector<int>{3, 2}, ids_to_string(off_abc));
        const auto off_a = off_tok.encode("a");
        check("ignore_merges=false one-character piece stays single",
              off_a == std::vector<int>{0}, ids_to_string(off_a));
        std::filesystem::remove_all(on_dir);
        std::filesystem::remove_all(off_dir);
    }

    // --- eos/eot fallback is independent of the o200k dialect ---
    {
        // No o200k regex and no Muse marker pair: only added <|eot|> /
        // <|end_of_text|> and the tokenizer_config eos_token.
        const auto fb_dir = make_split_fixture(
            "eot-fallback", kQwenSplitRegexJson, false, false, false, false, false,
            "{\"id\": 13, \"content\": \"<|eot|>\", \"special\": true},"
            "{\"id\": 14, \"content\": \"<|end_of_text|>\", \"special\": true},"
            "{\"id\": 15, \"content\": \"<|finetune_right_pad|>\", \"special\": true}",
            kDigitVocabJson, kDigitMergesJson,
            "{\"bos_token\": null, \"eos_token\": \"<|end_of_text|>\", "
            "\"pad_token\": \"<|finetune_right_pad|>\"}");
        Tokenizer fb_tok;
        const bool fb_loaded = fb_tok.load(fb_dir.string());
        check("eot fallback: fixture loads", fb_loaded, fb_dir.string());
        check("eot fallback: <|eot|> stops generation", fb_tok.is_eos(13), "");
        check("eot fallback: eos_token resolves to <|end_of_text|>",
              fb_tok.is_eos(14) && fb_tok.eos_id() == 14, std::to_string(fb_tok.eos_id()));
        check("eot fallback: pad resolved", fb_tok.pad_id() == 15, std::to_string(fb_tok.pad_id()));
        const auto fb_digits = fb_tok.encode("1234567");
        check("eot fallback: dialect stayed off (\\p{N} single digit)",
              fb_digits == std::vector<int>{0, 1, 2, 3, 4, 5, 6}, ids_to_string(fb_digits));
        std::filesystem::remove_all(fb_dir);
    }

    // --- eos/eot resolution for Qwen and Gemma style tokenizers ---
    {
        // Qwen: <|im_end|> wins as eos, <|endoftext|> as eot, and the new
        // <|eot|> fallback never fires because both already resolved.
        const auto qwen_dir = make_split_fixture(
            "eos-qwen", kQwenSplitRegexJson, false, false, false, false, false,
            "{\"id\": 20, \"content\": \"<|im_start|>\", \"special\": true},"
            "{\"id\": 21, \"content\": \"<|im_end|>\", \"special\": true},"
            "{\"id\": 22, \"content\": \"<|endoftext|>\", \"special\": true}",
            kDigitVocabJson, kDigitMergesJson,
            "{\"eos_token\": \"<|im_end|>\"}");
        Tokenizer qwen_tok;
        const bool qwen_loaded = qwen_tok.load(qwen_dir.string());
        check("eos/qwen: fixture loads", qwen_loaded, qwen_dir.string());
        check("eos/qwen: im_end stays eos, endoftext stays eot",
              qwen_tok.eos_id() == 21 && qwen_tok.is_eos(21) && qwen_tok.is_eos(22) &&
                  !qwen_tok.is_eos(20),
              "eos=" + std::to_string(qwen_tok.eos_id()));
        std::filesystem::remove_all(qwen_dir);

        // Gemma: no ChatML markers, eos_token is <eos>; the eos_token fallback
        // resolves it, and no stop token is invented beyond it.
        const auto gemma_dir = make_split_fixture(
            "eos-gemma", kQwenSplitRegexJson, false, false, false, false, false,
            "{\"id\": 1, \"content\": \"<eos>\", \"special\": true},"
            "{\"id\": 2, \"content\": \"<bos>\", \"special\": true},"
            "{\"id\": 3, \"content\": \"<start_of_turn>\", \"special\": true},"
            "{\"id\": 4, \"content\": \"<end_of_turn>\", \"special\": true}",
            kDigitVocabJson, kDigitMergesJson,
            "{\"bos_token\": \"<bos>\", \"eos_token\": \"<eos>\"}");
        Tokenizer gemma_tok;
        const bool gemma_loaded = gemma_tok.load(gemma_dir.string());
        check("eos/gemma: fixture loads", gemma_loaded, gemma_dir.string());
        check("eos/gemma: eos_token <eos> resolves, turn markers unchanged",
              gemma_tok.eos_id() == 1 && gemma_tok.bos_id() == 2 && gemma_tok.is_eos(1) &&
                  !gemma_tok.is_eos(3) && !gemma_tok.is_eos(4),
              "eos=" + std::to_string(gemma_tok.eos_id()) +
                  " bos=" + std::to_string(gemma_tok.bos_id()));
        std::filesystem::remove_all(gemma_dir);
    }

    // --- reload resets the o200k dialect and the eos/eot fallback ---
    {
        const auto o200k_dir = make_o200k_fixture();
        const auto plain_dir = make_plain_digits_fixture();
        Tokenizer reload;
        const bool first = reload.load(o200k_dir.string());
        const auto first_digits = reload.encode("1234567");
        check("reload: o200k fixture loads", first, o200k_dir.string());
        check("reload: o200k dialect active before reload",
              first_digits == std::vector<int>{31, 33, 29}, ids_to_string(first_digits));
        check("reload: o200k eos/eot resolved before reload",
              reload.eos_id() == 42 && reload.is_eos(41) && reload.is_eos(42),
              "eos=" + std::to_string(reload.eos_id()));
        const bool second = reload.load(plain_dir.string());
        const auto second_digits = reload.encode("1234567");
        check("reload: plain fixture loads", second, plain_dir.string());
        check("reload: o200k dialect off after reload",
              second_digits == std::vector<int>{0, 1, 2, 3, 4, 5, 6},
              ids_to_string(second_digits));
        check("reload: eos fallback cleared after reload",
              reload.eos_id() < 0 && reload.bos_id() < 0 && !reload.is_eos(41) && !reload.is_eos(42),
              "eos=" + std::to_string(reload.eos_id()));
        std::filesystem::remove_all(o200k_dir);
        std::filesystem::remove_all(plain_dir);
    }

    // --- Unicode classification edge cases on the o200k path ---
    {
        const auto uni_dir = make_unicode_o200k_fixture();
        Tokenizer uni_tok;
        const bool uni_loaded = uni_tok.load(uni_dir.string());
        check("unicode: fixture loads", uni_loaded, uni_dir.string());
        struct UnicodeCase {
            const char* name;
            const char* text;
            std::vector<int> ids;
        };
        const std::vector<UnicodeCase> cases = {
            {"NFD letter + combining mark stays one piece", "\u0438\u0306", {0}},
            {"marks stay inside a lower-case run", "a\u0301b", {1}},
            {"marks are symbols, not letters (!!+U+0341)", "!!\u0341", {2}},
            {"lone marks form one piece", "\u0301\u0301", {3}},
            {"Latin Extended-B stays in the letter run", "a\u01c1", {4}},
            {"titlecase letter joins the following Ll run", "a\u01c5b", {5, 6}},
            {"Georgian mkhedruli is one caseless run", "\u10d0\u10d1\u10d2", {7}},
            {"Georgian asomtavruli is one caseless run", "\u10a0\u10a1\u10a2", {8}},
            {"Deseret splits U+l then U", "\U00010400\U00010428\U00010401", {9, 10}},
            {"Adlam splits U+l then U", "\U0001e900\U0001e922\U0001e901", {11, 12}},
            {"Cherokee upper+lower+lower is one run", "\u13a0\uab70\uab71", {13}},
            {"\\p{No} superscripts group up to three", "\u00b2\u00b2\u00b2\u00b2", {14, 15}},
            {"\\p{Nl} Roman numerals stay in the digit run", "\u2167\u2167", {16}},
            {"\\p{Nd} Arabic-Indic digits group up to three", "\u06f0\u06f1\u06f2\u06f3", {17, 18}},
            {"U+2003 is White_Space (prefix stays with the word)", "a\u2003b", {5, 19}},
            {"Arabic letters are one run", "\u0627\u0644\u0639\u0631\u0628\u064a\u0629", {20}},
            {"superscript between letters is its own \\p{N} piece", "x\u00b2y", {21, 15, 22}},
        };
        for (const auto& item : cases) {
            const auto ids = uni_tok.encode(item.text);
            check((std::string("unicode: ") + item.name).c_str(), ids == item.ids,
                  ids_to_string(ids));
        }
        std::filesystem::remove_all(uni_dir);
    }

    check_muse_glimmer_tokenizer(check);

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("Tokenizer regression checks PASSED\n");
    return 0;
}
