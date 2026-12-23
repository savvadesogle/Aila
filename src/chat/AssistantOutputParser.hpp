#pragma once

#include "chat/ChatTypes.hpp"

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
AssistantChatResult parse_assistant_output(
    const std::string& raw_text,
    const std::unordered_set<std::string>* string_param_names = nullptr);
std::string strip_thinking_blocks(const std::string& raw_text);

} // namespace aila::chat
