#pragma once

#include "chat/ChatTypes.hpp"
#include "chat/StructuredStreamParser.hpp"

#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace aila::chat {

std::string escape_json_string(std::string_view value);
std::string strip_xml_parameter_bookend_newlines(std::string_view value);
std::string format_xml_parameter_json_value(std::string_view value, bool force_string);

bool parse_tool_call_content(const std::string& content, ChatToolCall& tool_call);
bool parse_tool_call_content(const std::string& content,
                             ChatToolCall& tool_call,
                             const std::unordered_set<std::string>& string_param_names);
// Muse Glimmer ATEM tool calls:
// <atem:function_calls><atem:invoke name="..."><atem:parameter name="...">value</atem:parameter></atem:invoke></atem:function_calls>
bool parse_atem_tool_calls(const std::string& content,
                           std::vector<ChatToolCall>& tool_calls);
bool parse_atem_tool_calls(const std::string& content,
                           std::vector<ChatToolCall>& tool_calls,
                           const std::unordered_set<std::string>& string_param_names);
bool atem_tool_calls_to_tool_call_blocks(const std::string& content,
                                         std::vector<std::string>& blocks);
// `string_param_names` (optional) keeps the schema-aware typing of ATEM
// parameters: names listed there stay strings instead of being coerced.

// Muse Glimmer ATEM channels:
// `<|start|>assistant to=<recipient><|message|>body<|eom|>`, with `<|eot|>`
// ending the assistant turn. `to=self` carries private reasoning, `to=user`
// the final answer, `to=commentary` user-visible progress, and any other
// recipient an ATEM tool call. The generation prompt ends with
// `<|start|>assistant`, so the first generated channel starts right at
// ` to=<recipient><|message|>`.
bool atem_channel_markup_present(std::string_view raw_text);

struct AtemChannelParseResult {
    bool had_channels = false;
    std::string content;
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
    std::vector<std::string> warnings;
};

AtemChannelParseResult parse_atem_channels(
    const std::string& raw_text,
    const std::unordered_set<std::string>* string_param_names = nullptr);

// Incremental ATEM channel parser for the streaming path. `to=self` becomes
// ReasoningDelta, `to=user`/`to=commentary` ContentDelta, and other recipients
// become canonical `<tool_call>` ToolCallDelta events when tool calls are
// captured. Consecutive `to=self` channels all count as reasoning until a
// `to=user` (or tool) channel starts.
class AtemChannelStreamParser {
public:
    void set_capture_tool_calls(bool capture) { capture_tool_calls_ = capture; }
    void push(const std::string& text, std::vector<StructuredStreamEvent>& out_events);
    void finish(std::vector<StructuredStreamEvent>& out_events);
    bool in_reasoning() const noexcept;
    bool saw_markup() const noexcept { return saw_markup_; }

private:
    void Process(std::vector<StructuredStreamEvent>& out_events, bool final);
    void EmitChannelText(std::string_view text, std::vector<StructuredStreamEvent>& out_events);
    void FlushChannel(std::vector<StructuredStreamEvent>& out_events);
    bool CurrentChannelIsTool() const;

    std::string buffer_;
    std::string header_;
    std::string recipient_;
    std::string tool_buffer_;
    bool in_body_ = false;
    bool capture_tool_calls_ = false;
    bool saw_markup_ = false;
};

AssistantChatResult parse_assistant_output(
    const std::string& raw_text,
    const std::unordered_set<std::string>* string_param_names = nullptr);
std::string strip_thinking_blocks(const std::string& raw_text);

} // namespace aila::chat
