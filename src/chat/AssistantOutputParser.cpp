#include "chat/AssistantOutputParser.hpp"

#include "simdjson.h"

#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace aila::chat {
namespace {

std::string trim(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }

    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }

    return value.substr(begin, end - begin);
}

std::string escape_json_string_impl(std::string_view value) {
    std::string escaped;
    escaped.reserve(value.size() + 2);
    for (char c : value) {
        switch (c) {
        case '\\':
            escaped += "\\\\";
            break;
        case '"':
            escaped += "\\\"";
            break;
        case '\b':
            escaped += "\\b";
            break;
        case '\f':
            escaped += "\\f";
            break;
        case '\n':
            escaped += "\\n";
            break;
        case '\r':
            escaped += "\\r";
            break;
        case '\t':
            escaped += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                constexpr char hex[] = "0123456789abcdef";
                escaped += "\\u00";
                escaped += hex[(static_cast<unsigned char>(c) >> 4) & 0xf];
                escaped += hex[static_cast<unsigned char>(c) & 0xf];
            } else {
                escaped += c;
            }
            break;
        }
    }
    return escaped;
}

bool is_json_number(const std::string& value) {
    if (value.empty()) {
        return false;
    }
    size_t i = 0;
    if (value[i] == '-') {
        ++i;
        if (i >= value.size()) {
            return false;
        }
    }
    if (value[i] == '0') {
        ++i;
    } else if (value[i] >= '1' && value[i] <= '9') {
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
            ++i;
        }
    } else {
        return false;
    }
    if (i < value.size() && value[i] == '.') {
        ++i;
        if (i >= value.size() || value[i] < '0' || value[i] > '9') {
            return false;
        }
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
            ++i;
        }
    }
    if (i < value.size() && (value[i] == 'e' || value[i] == 'E')) {
        ++i;
        if (i < value.size() && (value[i] == '+' || value[i] == '-')) {
            ++i;
        }
        if (i >= value.size() || value[i] < '0' || value[i] > '9') {
            return false;
        }
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
            ++i;
        }
    }
    return i == value.size();
}

std::string strip_xml_parameter_bookend_newlines_impl(std::string_view value) {
    size_t begin = 0;
    size_t end = value.size();
    if (begin < end && value[begin] == '\r') {
        if (begin + 1 < end && value[begin + 1] == '\n') {
            begin += 2;
        } else {
            ++begin;
        }
    } else if (begin < end && value[begin] == '\n') {
        ++begin;
    }
    if (end > begin && value[end - 1] == '\n') {
        --end;
        if (end > begin && value[end - 1] == '\r') {
            --end;
        }
    } else if (end > begin && value[end - 1] == '\r') {
        --end;
    }
    return std::string(value.substr(begin, end - begin));
}

bool is_raw_json_value(const std::string& value) {
    if (value.empty()) {
        return false;
    }

    const char first = value.front();
    const char last = value.back();
    const bool candidate =
        (first == '{' && last == '}') ||
        (first == '[' && last == ']') ||
        (first == '"' && last == '"') ||
        value == "true" ||
        value == "false" ||
        value == "null" ||
        is_json_number(value);
    if (!candidate) {
        return false;
    }

    simdjson::dom::parser parser;
    simdjson::dom::element parsed;
    return parser.parse(value).get(parsed) == simdjson::SUCCESS;
}

std::string json_argument_value(std::string_view value, bool force_string) {
    const std::string unwrapped = strip_xml_parameter_bookend_newlines_impl(value);
    if (!force_string && is_raw_json_value(unwrapped)) {
        return unwrapped;
    }
    return "\"" + escape_json_string_impl(unwrapped) + "\"";
}

std::string build_arguments_json(const std::vector<std::pair<std::string, std::string>>& parameters,
                                 const std::unordered_set<std::string>& string_param_names) {
    std::string json = "{";
    for (size_t i = 0; i < parameters.size(); ++i) {
        if (i != 0) {
            json += ",";
        }
        const std::string param_name = trim(parameters[i].first);
        const bool force_string = string_param_names.count(param_name) > 0;
        json += "\"";
        json += escape_json_string_impl(param_name);
        json += "\":";
        json += json_argument_value(parameters[i].second, force_string);
    }
    json += "}";
    return json;
}

std::vector<std::pair<std::string, std::string>> parse_xml_like_attributes(const std::string& value) {
    std::vector<std::pair<std::string, std::string>> attributes;
    size_t pos = 0;
    while (pos < value.size()) {
        while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) {
            ++pos;
        }
        if (pos >= value.size()) {
            break;
        }

        const size_t name_begin = pos;
        while (pos < value.size() &&
               (std::isalnum(static_cast<unsigned char>(value[pos])) ||
                value[pos] == '_' ||
                value[pos] == '-' ||
                value[pos] == '.')) {
            ++pos;
        }
        if (pos == name_begin) {
            return {};
        }

        std::string name = value.substr(name_begin, pos - name_begin);
        while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) {
            ++pos;
        }
        if (pos >= value.size() || value[pos] != '=') {
            return {};
        }
        ++pos;
        while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) {
            ++pos;
        }
        if (pos >= value.size()) {
            return {};
        }

        std::string attr_value;
        const char quote = value[pos];
        if (quote == '"' || quote == '\'') {
            ++pos;
            const size_t value_begin = pos;
            const size_t value_end = value.find(quote, value_begin);
            if (value_end == std::string::npos) {
                return {};
            }
            attr_value = value.substr(value_begin, value_end - value_begin);
            pos = value_end + 1;
        } else {
            const size_t value_begin = pos;
            while (pos < value.size() && !std::isspace(static_cast<unsigned char>(value[pos]))) {
                ++pos;
            }
            attr_value = value.substr(value_begin, pos - value_begin);
        }

        attributes.emplace_back(std::move(name), std::move(attr_value));
    }
    return attributes;
}

constexpr std::string_view kAtemFcOpen = "<atem:function_calls>";
constexpr std::string_view kAtemFcClose = "</atem:function_calls>";
constexpr std::string_view kAtemInvokeOpen = "<atem:invoke";
constexpr std::string_view kAtemInvokeClose = "</atem:invoke>";
constexpr std::string_view kAtemParamOpen = "<atem:parameter";
constexpr std::string_view kAtemParamClose = "</atem:parameter>";

size_t skip_atem_whitespace(const std::string& text, size_t pos, size_t limit) {
    while (pos < limit && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    return pos;
}

bool parse_atem_open_tag(const std::string& text,
                         size_t begin,
                         std::string_view tag,
                         size_t& open_end,
                         std::vector<std::pair<std::string, std::string>>& attributes) {
    const std::string prefix = "<" + std::string(tag);
    if (begin + prefix.size() > text.size() ||
        text.compare(begin, prefix.size(), prefix) != 0) {
        return false;
    }
    const size_t name_end = begin + prefix.size();
    if (name_end >= text.size()) {
        return false;
    }
    const char next = text[name_end];
    if (!std::isspace(static_cast<unsigned char>(next)) && next != '>' && next != '/') {
        return false;
    }

    size_t gt = name_end;
    char quote = '\0';
    for (; gt < text.size(); ++gt) {
        const char ch = text[gt];
        if (quote != '\0') {
            if (ch == quote) {
                quote = '\0';
            }
        } else if (ch == '\'' || ch == '"') {
            quote = ch;
        } else if (ch == '>') {
            break;
        }
    }
    if (gt >= text.size()) {
        return false;
    }

    std::string header = trim(text.substr(name_end, gt - name_end));
    if (!header.empty() && header.back() == '/') {
        header.pop_back();
        header = trim(header);
    }
    attributes = parse_xml_like_attributes(header);
    if (!header.empty() && attributes.empty()) {
        return false;
    }
    open_end = gt + 1;
    return true;
}

std::string find_xml_like_attribute(
    const std::vector<std::pair<std::string, std::string>>& attributes,
    const std::string& name) {
    for (const auto& attribute : attributes) {
        if (attribute.first == name) {
            return attribute.second;
        }
    }
    return "";
}

struct AtemInvokeParsed {
    std::string name;
    std::vector<std::pair<std::string, std::string>> parameters;
};

bool parse_atem_invoke_at(const std::string& text,
                          size_t begin,
                          size_t limit,
                          AtemInvokeParsed& invoke,
                          size_t& next_pos) {
    if (begin >= limit ||
        text.compare(begin, kAtemInvokeOpen.size(), kAtemInvokeOpen) != 0) {
        return false;
    }
    size_t open_end = 0;
    std::vector<std::pair<std::string, std::string>> attributes;
    if (!parse_atem_open_tag(text, begin, "atem:invoke", open_end, attributes)) {
        return false;
    }
    const std::string name = trim(find_xml_like_attribute(attributes, "name"));
    if (name.empty()) {
        return false;
    }
    const std::string close_tag(kAtemInvokeClose);
    const size_t close = text.find(close_tag, open_end);
    if (close == std::string::npos || close + close_tag.size() > limit) {
        return false;
    }

    AtemInvokeParsed parsed;
    parsed.name = name;
    size_t pos = open_end;
    while (true) {
        pos = skip_atem_whitespace(text, pos, close);
        if (pos == close) {
            break;
        }
        if (text.compare(pos, kAtemParamOpen.size(), kAtemParamOpen) != 0) {
            return false;
        }
        size_t param_open_end = 0;
        std::vector<std::pair<std::string, std::string>> param_attributes;
        if (!parse_atem_open_tag(text, pos, "atem:parameter", param_open_end,
                                 param_attributes)) {
            return false;
        }
        const std::string param_name =
            find_xml_like_attribute(param_attributes, "name");
        if (param_name.empty()) {
            return false;
        }
        const std::string param_close_tag(kAtemParamClose);
        const size_t param_close = text.find(param_close_tag, param_open_end);
        if (param_close == std::string::npos || param_close > close) {
            return false;
        }
        parsed.parameters.emplace_back(
            param_name, text.substr(param_open_end, param_close - param_open_end));
        pos = param_close + param_close_tag.size();
    }

    invoke = std::move(parsed);
    next_pos = close + close_tag.size();
    return true;
}

bool parse_atem_invoke_sequence(const std::string& text,
                                size_t begin,
                                size_t limit,
                                std::vector<AtemInvokeParsed>& invokes) {
    if (limit > text.size()) {
        limit = text.size();
    }
    size_t pos = skip_atem_whitespace(text, begin, limit);
    while (pos < limit) {
        AtemInvokeParsed invoke;
        size_t next = 0;
        if (!parse_atem_invoke_at(text, pos, limit, invoke, next) || next > limit) {
            return false;
        }
        invokes.push_back(std::move(invoke));
        pos = skip_atem_whitespace(text, next, limit);
    }
    return !invokes.empty();
}

// Accepts a complete <atem:function_calls>...</atem:function_calls> block or a
// bare sequence of <atem:invoke> elements (used for unclosed-block recovery).
bool parse_atem_invokes_content(const std::string& content,
                                std::vector<AtemInvokeParsed>& invokes) {
    invokes.clear();
    const std::string text = trim(content);
    if (text.empty()) {
        return false;
    }
    if (text.compare(0, kAtemFcOpen.size(), kAtemFcOpen) == 0) {
        size_t open_end = 0;
        std::vector<std::pair<std::string, std::string>> attributes;
        if (!parse_atem_open_tag(text, 0, "atem:function_calls", open_end, attributes)) {
            return false;
        }
        const std::string close_tag(kAtemFcClose);
        const size_t close = text.find(close_tag, open_end);
        if (close == std::string::npos ||
            !trim(text.substr(close + close_tag.size())).empty()) {
            return false;
        }
        return parse_atem_invoke_sequence(text, open_end, close, invokes);
    }
    return parse_atem_invoke_sequence(text, 0, text.size(), invokes);
}

std::string atem_invoke_canonical_tool_call_xml(const AtemInvokeParsed& invoke) {
    std::string xml = "<tool_call><function=";
    xml += invoke.name;
    xml += ">";
    for (const auto& parameter : invoke.parameters) {
        xml += "<parameter=";
        xml += trim(parameter.first);
        xml += ">";
        xml += parameter.second;
        xml += "</parameter>";
    }
    xml += "</function></tool_call>";
    return xml;
}

std::string extract_thinking(const std::string& raw_text, std::string& reasoning_content) {
    std::string content;
    size_t pos = 0;
    while (pos < raw_text.size()) {
        const size_t begin = raw_text.find("<think>", pos);
        if (begin == std::string::npos) {
            content += raw_text.substr(pos);
            break;
        }

        const size_t inner_begin = begin + std::string("<think>").size();
        const size_t end = raw_text.find("</think>", inner_begin);
        if (end == std::string::npos) {
            content += raw_text.substr(pos);
            break;
        }

        content += raw_text.substr(pos, begin - pos);
        if (!reasoning_content.empty()) {
            reasoning_content += "\n";
        }
        reasoning_content += trim(raw_text.substr(inner_begin, end - inner_begin));
        pos = end + std::string("</think>").size();
    }
    return content;
}

bool find_first_think_close(const std::string& content, size_t& pos, std::string& tag) {
    const std::string close_tags[] = {
        "</think>",
        "</thinking>",
        "</think >",
    };

    pos = std::string::npos;
    tag.clear();
    for (const auto& candidate : close_tags) {
        const size_t found = content.find(candidate);
        if (found != std::string::npos && (pos == std::string::npos || found < pos)) {
            pos = found;
            tag = candidate;
        }
    }
    return pos != std::string::npos;
}

std::string recover_orphan_think_close(std::string content, std::string& reasoning_content) {
    size_t close_pos = std::string::npos;
    std::string close_tag;
    if (!find_first_think_close(content, close_pos, close_tag)) {
        return content;
    }

    const std::string before = trim(content.substr(0, close_pos));
    const std::string after = trim(content.substr(close_pos + close_tag.size()));
    if (after.empty()) {
        return content;
    }
    if (before.empty() || before == after) {
        return after;
    }

    if (!reasoning_content.empty()) {
        reasoning_content += "\n";
    }
    reasoning_content += before;
    return after;
}

bool parse_tool_call_block(const std::string& block,
                           ChatToolCall& tool_call,
                           const std::unordered_set<std::string>& string_param_names) {
    const size_t function_begin = block.find("<function=");
    if (function_begin == std::string::npos) {
        return false;
    }

    const size_t name_begin = function_begin + std::string("<function=").size();
    const size_t open_end = block.find('>', name_begin);
    if (open_end == std::string::npos) {
        return false;
    }

    const std::string function_name = trim(block.substr(name_begin, open_end - name_begin));
    if (function_name.empty()) {
        return false;
    }

    const size_t function_close = block.find("</function>", open_end + 1);
    if (function_close == std::string::npos) {
        return false;
    }

    const std::string body = block.substr(open_end + 1, function_close - open_end - 1);
    std::vector<std::pair<std::string, std::string>> parameters;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t parameter_begin = body.find("<parameter=", pos);
        if (parameter_begin == std::string::npos) {
            if (!trim(body.substr(pos)).empty()) {
                return false;
            }
            break;
        }

        if (!trim(body.substr(pos, parameter_begin - pos)).empty()) {
            return false;
        }

        const size_t parameter_name_begin = parameter_begin + std::string("<parameter=").size();
        const size_t parameter_open_end = body.find('>', parameter_name_begin);
        if (parameter_open_end == std::string::npos) {
            return false;
        }

        const std::string parameter_name =
            trim(body.substr(parameter_name_begin, parameter_open_end - parameter_name_begin));
        const size_t parameter_close = body.find("</parameter>", parameter_open_end + 1);
        if (parameter_name.empty() || parameter_close == std::string::npos) {
            return false;
        }

        parameters.emplace_back(parameter_name, body.substr(parameter_open_end + 1, parameter_close - parameter_open_end - 1));
        pos = parameter_close + std::string("</parameter>").size();
    }

    tool_call.type = "function";
    tool_call.function.name = function_name;
    tool_call.function.arguments_json = build_arguments_json(parameters, string_param_names);
    return true;
}

bool parse_named_xml_tool_call_block(const std::string& block,
                                     ChatToolCall& tool_call,
                                     const std::unordered_set<std::string>& string_param_names) {
    std::string text = trim(block);
    if (text.empty() || text[0] != '<' || text.rfind("</", 0) == 0 || text.rfind("<function=", 0) == 0) {
        return false;
    }

    const size_t open_end = text.find('>');
    if (open_end == std::string::npos) {
        return false;
    }

    std::string header = trim(text.substr(1, open_end - 1));
    bool self_closing = false;
    if (!header.empty() && header.back() == '/') {
        self_closing = true;
        header.pop_back();
        header = trim(header);
    }

    size_t name_end = 0;
    while (name_end < header.size() &&
           (std::isalnum(static_cast<unsigned char>(header[name_end])) ||
            header[name_end] == '_' ||
            header[name_end] == '-' ||
            header[name_end] == '.')) {
        ++name_end;
    }
    if (name_end == 0) {
        return false;
    }

    const std::string function_name = header.substr(0, name_end);
    const std::string attr_text = trim(header.substr(name_end));
    std::vector<std::pair<std::string, std::string>> parameters =
        parse_xml_like_attributes(attr_text);
    if (!attr_text.empty() && parameters.empty()) {
        return false;
    }

    if (!self_closing) {
        const std::string close_tag = "</" + function_name + ">";
        const size_t close_pos = text.find(close_tag, open_end + 1);
        if (close_pos == std::string::npos) {
            return false;
        }
        const std::string body = trim(text.substr(open_end + 1, close_pos - open_end - 1));
        const std::string suffix = trim(text.substr(close_pos + close_tag.size()));
        if (!body.empty() || !suffix.empty()) {
            return false;
        }
    }

    tool_call.type = "function";
    tool_call.function.name = function_name;
    tool_call.function.arguments_json = build_arguments_json(parameters, string_param_names);
    return true;
}

std::string extract_tool_calls(
    const std::string& content,
    std::vector<ChatToolCall>& tool_calls,
    std::vector<std::string>& warnings,
    const std::unordered_set<std::string>* string_param_names) {
    const auto parse_atem = [string_param_names](const std::string& block,
                                                 std::vector<ChatToolCall>& parsed) {
        return string_param_names != nullptr
            ? parse_atem_tool_calls(block, parsed, *string_param_names)
            : parse_atem_tool_calls(block, parsed);
    };
    const auto parse_tool_block = [string_param_names](const std::string& block,
                                                       ChatToolCall& call) {
        return string_param_names != nullptr
            ? parse_tool_call_content(block, call, *string_param_names)
            : parse_tool_call_content(block, call);
    };

    std::string remaining;
    size_t pos = 0;
    while (pos < content.size()) {
        const size_t tool_begin = content.find("<tool_call>", pos);
        const size_t atem_begin = content.find(std::string(kAtemFcOpen), pos);
        const size_t bare_begin = content.find(std::string(kAtemInvokeOpen), pos);
        bool atem_block = false;
        bool atem_bare = false;
        size_t begin = std::string::npos;
        auto consider = [&](size_t candidate, bool wrapped, bool bare) {
            if (candidate != std::string::npos &&
                (begin == std::string::npos || candidate < begin)) {
                begin = candidate;
                atem_block = wrapped;
                atem_bare = bare;
            }
        };
        // Earliest marker wins; a bare <atem:invoke ...> sequence (without an
        // <atem:function_calls> wrapper) is accepted like parse_atem_tool_calls
        // and the streaming finish do.
        consider(tool_begin, false, false);
        consider(atem_begin, true, false);
        consider(bare_begin, false, true);
        if (begin == std::string::npos) {
            remaining += content.substr(pos);
            break;
        }

        if (atem_block) {
            remaining += content.substr(pos, begin - pos);
            const size_t inner_begin = begin + kAtemFcOpen.size();
            const size_t end = content.find(std::string(kAtemFcClose), inner_begin);
            if (end == std::string::npos) {
                std::vector<ChatToolCall> parsed;
                // Recover a complete invoke sequence whose wrapper close is missing.
                if (parse_atem(content.substr(inner_begin), parsed)) {
                    for (auto& call : parsed) {
                        call.id = "call_" + std::to_string(tool_calls.size());
                        tool_calls.push_back(std::move(call));
                    }
                    warnings.emplace_back(
                        "Recovered atem tool_call block: missing closing </atem:function_calls>");
                } else {
                    remaining += content.substr(begin);
                    warnings.emplace_back("Malformed atem tool_call block: missing closing tag");
                }
                break;
            }

            const size_t block_end = end + kAtemFcClose.size();
            const std::string block = content.substr(begin, block_end - begin);
            std::vector<ChatToolCall> parsed;
            if (parse_atem(block, parsed)) {
                for (auto& call : parsed) {
                    call.id = "call_" + std::to_string(tool_calls.size());
                    tool_calls.push_back(std::move(call));
                }
            } else {
                warnings.emplace_back(
                    "Malformed atem tool_call block: leaving raw text in content");
                remaining += block;
            }
            pos = block_end;
            continue;
        }

        if (atem_bare) {
            remaining += content.substr(pos, begin - pos);
            // Consume the longest run of complete <atem:invoke> elements.
            std::vector<AtemInvokeParsed> invokes;
            size_t cursor = skip_atem_whitespace(content, begin, content.size());
            size_t sequence_end = begin;
            while (cursor < content.size()) {
                AtemInvokeParsed invoke;
                size_t next = 0;
                if (!parse_atem_invoke_at(content, cursor, content.size(), invoke, next) ||
                    next > content.size()) {
                    break;
                }
                invokes.push_back(std::move(invoke));
                sequence_end = next;
                cursor = skip_atem_whitespace(content, next, content.size());
            }
            if (invokes.empty()) {
                remaining += content.substr(begin);
                warnings.emplace_back("Malformed atem tool_call block: missing closing tag");
                break;
            }
            const std::string block = content.substr(begin, sequence_end - begin);
            std::vector<ChatToolCall> parsed;
            if (parse_atem(block, parsed)) {
                for (auto& call : parsed) {
                    call.id = "call_" + std::to_string(tool_calls.size());
                    tool_calls.push_back(std::move(call));
                }
            } else {
                warnings.emplace_back(
                    "Malformed atem tool_call block: leaving raw text in content");
                remaining += block;
            }
            pos = sequence_end;
            continue;
        }

        const size_t inner_begin = begin + std::string("<tool_call>").size();
        const size_t end = content.find("</tool_call>", inner_begin);
        if (end == std::string::npos) {
            remaining += content.substr(pos, begin - pos);
            ChatToolCall tool_call;
            const std::string block = content.substr(inner_begin);
            if (parse_tool_block(block, tool_call)) {
                tool_call.id = "call_" + std::to_string(tool_calls.size());
                tool_calls.push_back(std::move(tool_call));
                warnings.emplace_back("Recovered tool_call block: missing closing </tool_call>");
            } else {
                remaining += content.substr(begin);
                warnings.emplace_back("Malformed tool_call block: missing closing tag");
            }
            break;
        }

        remaining += content.substr(pos, begin - pos);
        const size_t block_end = end + std::string("</tool_call>").size();
        const std::string block = content.substr(inner_begin, end - inner_begin);

        ChatToolCall tool_call;
        if (parse_tool_block(block, tool_call)) {
            tool_call.id = "call_" + std::to_string(tool_calls.size());
            tool_calls.push_back(std::move(tool_call));
        } else {
            warnings.emplace_back("Malformed tool_call block: leaving raw text in content");
            remaining += content.substr(begin, block_end - begin);
        }

        pos = block_end;
    }

    return remaining;
}

std::string strip_leading_think_close_artifacts(std::string content) {
    content = trim(content);
    const std::string close_tags[] = {
        "</think>",
        "</thinking>",
        "</think >",
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto& tag : close_tags) {
            if (content.rfind(tag, 0) == 0) {
                content.erase(0, tag.size());
                content = trim(content);
                changed = true;
                break;
            }
        }
    }
    return content;
}

} // namespace

std::string escape_json_string(std::string_view value) {
    return escape_json_string_impl(value);
}

std::string strip_xml_parameter_bookend_newlines(std::string_view value) {
    return strip_xml_parameter_bookend_newlines_impl(value);
}

std::string format_xml_parameter_json_value(std::string_view value, bool force_string) {
    return json_argument_value(value, force_string);
}

bool parse_tool_call_content(const std::string& content, ChatToolCall& tool_call) {
    static const std::unordered_set<std::string> kEmpty;
    return parse_tool_call_content(content, tool_call, kEmpty);
}

bool parse_tool_call_content(const std::string& content,
                             ChatToolCall& tool_call,
                             const std::unordered_set<std::string>& string_param_names) {
    tool_call = ChatToolCall{};
    if (parse_tool_call_block(content, tool_call, string_param_names) ||
        parse_named_xml_tool_call_block(content, tool_call, string_param_names)) {
        return true;
    }
    std::vector<ChatToolCall> atem_calls;
    if (parse_atem_tool_calls(content, atem_calls, string_param_names) &&
        atem_calls.size() == 1) {
        tool_call = std::move(atem_calls.front());
        return true;
    }
    return false;
}

bool parse_atem_tool_calls(const std::string& content,
                           std::vector<ChatToolCall>& tool_calls) {
    static const std::unordered_set<std::string> kEmpty;
    return parse_atem_tool_calls(content, tool_calls, kEmpty);
}

bool parse_atem_tool_calls(const std::string& content,
                           std::vector<ChatToolCall>& tool_calls,
                           const std::unordered_set<std::string>& string_param_names) {
    tool_calls.clear();
    std::vector<AtemInvokeParsed> invokes;
    if (!parse_atem_invokes_content(content, invokes)) {
        return false;
    }
    tool_calls.reserve(invokes.size());
    for (const auto& invoke : invokes) {
        ChatToolCall call;
        call.type = "function";
        call.function.name = invoke.name;
        call.function.arguments_json =
            build_arguments_json(invoke.parameters, string_param_names);
        tool_calls.push_back(std::move(call));
    }
    return true;
}

bool atem_tool_calls_to_tool_call_blocks(const std::string& content,
                                         std::vector<std::string>& blocks) {
    blocks.clear();
    std::vector<AtemInvokeParsed> invokes;
    if (!parse_atem_invokes_content(content, invokes)) {
        return false;
    }
    blocks.reserve(invokes.size());
    for (const auto& invoke : invokes) {
        blocks.push_back(atem_invoke_canonical_tool_call_xml(invoke));
    }
    return true;
}

AssistantChatResult parse_assistant_output(
    const std::string& raw_text,
    const std::unordered_set<std::string>* string_param_names) {
    AssistantChatResult result;
    result.raw_text = raw_text;

    std::string without_thinking = extract_thinking(raw_text, result.reasoning_content);
    without_thinking = recover_orphan_think_close(std::move(without_thinking), result.reasoning_content);
    result.content = strip_leading_think_close_artifacts(
        extract_tool_calls(without_thinking, result.tool_calls, result.warnings,
                           string_param_names));
    return result;
}

std::string strip_thinking_blocks(const std::string& raw_text) {
    std::string reasoning;
    std::string without_thinking = extract_thinking(raw_text, reasoning);
    without_thinking = recover_orphan_think_close(std::move(without_thinking), reasoning);
    return strip_leading_think_close_artifacts(without_thinking);
}

} // namespace aila::chat
