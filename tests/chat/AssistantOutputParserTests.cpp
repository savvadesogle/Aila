#include "ChatTest.hpp"
#include "chat/AssistantOutputParser.hpp"

#include <string>

namespace aila::chat::test {

void run_assistant_output_parser_tests() {
    {
        const auto result = parse_assistant_output("hello");
        AILA_CHAT_EXPECT_EQ(result.raw_text, std::string("hello"));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("hello"));
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string(""));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output("<think>\nplan\n</think>\n\nanswer");
        AILA_CHAT_EXPECT_EQ(result.raw_text, std::string("<think>\nplan\n</think>\n\nanswer"));
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string("plan"));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("answer"));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output("\n</think>\n\nHello!");
        AILA_CHAT_EXPECT_EQ(result.raw_text, std::string("\n</think>\n\nHello!"));
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Hello!"));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "\nThe user wants a short English sentence.\n"
            "I should answer directly.\n"
            "</think>\n\n"
            "Hello there.");
        AILA_CHAT_EXPECT_EQ(result.reasoning_content,
                            std::string("The user wants a short English sentence.\nI should answer directly."));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Hello there."));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
    }

    {
        const auto result = parse_assistant_output("\nHello!\n</think>\n\nHello!");
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Hello!"));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
    }

    {
        const auto result = parse_assistant_output(
            "<think>\nplan\n</think>\n"
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>cats</parameter>\n"
            "</function>\n"
            "</tool_call>");
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string("plan"));
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(static_cast<int>(result.tool_calls.size()), 1);
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].type, std::string("function"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"cats"})"));
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        ChatToolCall call;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=search>\n<parameter=query>cats</parameter>\n</function>",
            call));
        AILA_CHAT_EXPECT_EQ(call.type, std::string("function"));
        AILA_CHAT_EXPECT_EQ(call.function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(call.function.arguments_json, std::string(R"({"query":"cats"})"));
    }

    {
        const auto result = parse_assistant_output(
            "<tool_call>\n"
            "<function=add>\n"
            "<parameter=a>1</parameter>\n"
            "<parameter=b>{\"x\":2}</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=ping>\n"
            "</function>\n"
            "</tool_call>");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(static_cast<int>(result.tool_calls.size()), 2);
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("add"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"a":1,"b":{"x":2}})"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].id, std::string("call_1"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].function.name, std::string("ping"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].function.arguments_json, std::string("{}"));
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const std::string raw = "<tool_call>\nnot xml\n</tool_call>";
        const auto result = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(result.raw_text, raw);
        AILA_CHAT_EXPECT_EQ(result.content, raw);
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "\n<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>\nhello\n</parameter>\n"
            "</function>\n");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"hello"})"));
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "\n<tool_call>\n"
            "<search query=\"hello\">\n"
            "</search>\n");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"hello"})"));
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>{not json}</parameter>\n"
            "</function>\n"
            "</tool_call>");
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"{not json}"})"));
    }

    {
        const std::string text = "<think>\nStep 1: plan\n</think>\nHello, world!";
        AILA_CHAT_EXPECT_EQ(strip_thinking_blocks(text), std::string("Hello, world!"));
    }

    {
        const std::string text = "Pre-text\n<think>inner reasoning</think>\nPost-text";
        AILA_CHAT_EXPECT_EQ(strip_thinking_blocks(text), std::string("Pre-text\n\nPost-text"));
    }

    {
        const std::string text = "</think>\n\nDirect answer without open tag";
        AILA_CHAT_EXPECT_EQ(strip_thinking_blocks(text), std::string("Direct answer without open tag"));
    }

    // P0-5a: RFC 8259 numbers, code indentation preservation, and schema-aware string preservation.
    {
        ChatToolCall call;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=math>\n"
            "<parameter=i>\n42\n</parameter>\n"
            "<parameter=neg>-1</parameter>\n"
            "<parameter=flt>\n3.14\n</parameter>\n"
            "<parameter=sci>1.5e-3</parameter>\n"
            "<parameter=zero>0</parameter>\n"
            "<parameter=leading_zero>007</parameter>\n"
            "<parameter=plus>+1</parameter>\n"
            "<parameter=overflow>1e999</parameter>\n"
            "</function>",
            call));
        AILA_CHAT_EXPECT_EQ(
            call.function.arguments_json,
            std::string(R"({"i":42,"neg":-1,"flt":3.14,"sci":1.5e-3,"zero":0,"leading_zero":"007","plus":"+1","overflow":"1e999"})"));
    }

    {
        ChatToolCall call;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=write_file>\n"
            "<parameter=code>\n    def foo():\n        return 42\n\n</parameter>\n"
            "<parameter=crlf>\r\n  indented\r\n</parameter>\n"
            "</function>",
            call));
        AILA_CHAT_EXPECT_EQ(
            call.function.arguments_json,
            std::string(R"({"code":"    def foo():\n        return 42\n","crlf":"  indented"})"));
    }

    {
        ChatToolCall call;
        const std::unordered_set<std::string> string_params = {"text_num", "text_bool", "text_null", "text_json"};
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=edit>\n"
            "<parameter=text_num>\n42\n</parameter>\n"
            "<parameter=text_bool>\ntrue\n</parameter>\n"
            "<parameter=text_null>\nnull\n</parameter>\n"
            "<parameter=text_json>\n{\"k\":1}\n</parameter>\n"
            "<parameter=line>\n42\n</parameter>\n"
            "</function>",
            call,
            string_params));
        AILA_CHAT_EXPECT_EQ(
            call.function.arguments_json,
            std::string(R"({"text_num":"42","text_bool":"true","text_null":"null","text_json":"{\"k\":1}","line":42})"));
    }

    // Muse Glimmer 1.5 ATEM tool calls.
    {
        const auto result = parse_assistant_output(
            "<atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">cats</atem:parameter>\n"
            "<atem:parameter name=\"limit\">5</atem:parameter>\n"
            "<atem:parameter name=\"options\">{\"case_sensitive\": true}</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].type, std::string("function"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(
            result.tool_calls[0].function.arguments_json,
            std::string(R"({"query":"cats","limit":5,"options":{"case_sensitive": true}})"));
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "Checking.\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"translate\">\n"
            "<atem:parameter name=\"text\">Привет, \"мир\"</atem:parameter>\n"
            "<atem:parameter name=\"padded\"> keep spaces </atem:parameter>\n"
            "</atem:invoke>\n"
            "<atem:invoke name=\"lookup\">\n"
            "<atem:parameter name=\"id\">42</atem:parameter>\n"
            "<atem:parameter name=\"filter\">{ \"tag\": \"кошки\" }</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"ping\">\n"
            "</atem:invoke>\n"
            "</atem:function_calls>");
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Checking."));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(3));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("translate"));
        AILA_CHAT_EXPECT_EQ(
            result.tool_calls[0].function.arguments_json,
            std::string(R"({"text":"Привет, \"мир\"","padded":" keep spaces "})"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].id, std::string("call_1"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].function.name, std::string("lookup"));
        AILA_CHAT_EXPECT_EQ(
            result.tool_calls[1].function.arguments_json,
            std::string(R"({"id":42,"filter":{ "tag": "кошки" }})"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[2].id, std::string("call_2"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[2].function.name, std::string("ping"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[2].function.arguments_json, std::string("{}"));
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        ChatToolCall call;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<atem:function_calls>"
            "<atem:invoke name=\"search\">"
            "<atem:parameter name=\"query\">cats</atem:parameter>"
            "</atem:invoke>"
            "</atem:function_calls>",
            call));
        AILA_CHAT_EXPECT_EQ(call.type, std::string("function"));
        AILA_CHAT_EXPECT_EQ(call.function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(call.function.arguments_json, std::string(R"({"query":"cats"})"));

        std::vector<ChatToolCall> calls;
        std::vector<std::string> blocks;
        const std::string two_invokes =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"add\"><atem:parameter name=\"a\">1</atem:parameter></atem:invoke>\n"
            "<atem:invoke name=\"neg\"><atem:parameter name=\"x\">-1</atem:parameter></atem:invoke>\n"
            "</atem:function_calls>";
        AILA_CHAT_EXPECT_TRUE(parse_atem_tool_calls(two_invokes, calls));
        AILA_CHAT_EXPECT_EQ(calls.size(), static_cast<size_t>(2));
        AILA_CHAT_EXPECT_EQ(calls[0].function.name, std::string("add"));
        AILA_CHAT_EXPECT_EQ(calls[0].function.arguments_json, std::string(R"({"a":1})"));
        AILA_CHAT_EXPECT_EQ(calls[1].function.name, std::string("neg"));
        AILA_CHAT_EXPECT_EQ(calls[1].function.arguments_json, std::string(R"({"x":-1})"));

        AILA_CHAT_EXPECT_TRUE(atem_tool_calls_to_tool_call_blocks(two_invokes, blocks));
        AILA_CHAT_EXPECT_EQ(blocks.size(), static_cast<size_t>(2));
        AILA_CHAT_EXPECT_EQ(
            blocks[0],
            std::string("<tool_call><function=add><parameter=a>1</parameter></function></tool_call>"));
        AILA_CHAT_EXPECT_EQ(
            blocks[1],
            std::string("<tool_call><function=neg><parameter=x>-1</parameter></function></tool_call>"));
        ChatToolCall reparsed;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(blocks[0], reparsed));
        AILA_CHAT_EXPECT_EQ(reparsed.function.name, std::string("add"));
        AILA_CHAT_EXPECT_EQ(reparsed.function.arguments_json, std::string(R"({"a":1})"));

        const std::unordered_set<std::string> string_params = {"zip"};
        const std::string typed =
            "<atem:function_calls><atem:invoke name=\"geo\">"
            "<atem:parameter name=\"zip\">01234</atem:parameter>"
            "</atem:invoke></atem:function_calls>";
        AILA_CHAT_EXPECT_TRUE(parse_atem_tool_calls(typed, calls, string_params));
        AILA_CHAT_EXPECT_EQ(calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(calls[0].function.arguments_json, std::string(R"({"zip":"01234"})"));
    }

    {
        const std::string raw = "<atem:function_calls>not xml</atem:function_calls>";
        const auto result = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(result.raw_text, raw);
        AILA_CHAT_EXPECT_EQ(result.content, raw);
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "<atem:function_calls>\n"
            "<atem:invoke name=\"ping\">\n"
            "</atem:invoke>");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("ping"));
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    // A bare <atem:invoke> sequence without the <atem:function_calls> wrapper
    // is recognised like the wrapped form and like the streaming finish path.
    {
        const auto result = parse_assistant_output(
            "Checking.\n"
            "<atem:invoke name=\"search\">"
            "<atem:parameter name=\"query\">cats</atem:parameter>"
            "</atem:invoke>\n"
            "<atem:invoke name=\"lookup\">"
            "<atem:parameter name=\"id\">42</atem:parameter>"
            "</atem:invoke>");
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Checking."));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(2));
        if (result.tool_calls.size() == 2) {
            AILA_CHAT_EXPECT_EQ(result.tool_calls[0].id, std::string("call_0"));
            AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
            AILA_CHAT_EXPECT_EQ(
                result.tool_calls[0].function.arguments_json,
                std::string(R"({"query":"cats"})"));
            AILA_CHAT_EXPECT_EQ(result.tool_calls[1].function.name, std::string("lookup"));
            AILA_CHAT_EXPECT_EQ(
                result.tool_calls[1].function.arguments_json,
                std::string(R"({"id":42})"));
        }
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());

        std::vector<ChatToolCall> calls;
        AILA_CHAT_EXPECT_TRUE(parse_atem_tool_calls(
            "<atem:invoke name=\"ping\"></atem:invoke>", calls));
        AILA_CHAT_EXPECT_EQ(calls.size(), static_cast<size_t>(1));

        const auto truncated = parse_assistant_output(
            "Hi <atem:invoke name=\"search\"><atem:parameter name=\"query\">ca");
        AILA_CHAT_EXPECT_TRUE(truncated.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(truncated.content.find("<atem:invoke") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(!truncated.warnings.empty());
    }

    // schema-aware typing reaches the <atem:invoke> path of
    // extract_tool_calls (and parse_assistant_output), so a string parameter
    // keeps leading zeros instead of turning into a number.
    {
        const std::unordered_set<std::string> string_params = {"zip"};
        const std::string raw =
            "<atem:function_calls><atem:invoke name=\"geo\">"
            "<atem:parameter name=\"zip\">1234</atem:parameter>"
            "</atem:invoke></atem:function_calls>";

        const auto untyped = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(untyped.tool_calls.size(), static_cast<size_t>(1));
        if (untyped.tool_calls.size() == 1) {
            AILA_CHAT_EXPECT_EQ(
                untyped.tool_calls[0].function.arguments_json,
                std::string(R"({"zip":1234})"));
        }

        const auto typed = parse_assistant_output(raw, &string_params);
        AILA_CHAT_EXPECT_EQ(typed.tool_calls.size(), static_cast<size_t>(1));
        if (typed.tool_calls.size() == 1) {
            AILA_CHAT_EXPECT_EQ(
                typed.tool_calls[0].function.arguments_json,
                std::string(R"({"zip":"1234"})"));
        }

        const auto typed_bare = parse_assistant_output(
            "<atem:invoke name=\"geo\"><atem:parameter name=\"zip\">01234</atem:parameter>"
            "</atem:invoke>",
            &string_params);
        AILA_CHAT_EXPECT_EQ(typed_bare.tool_calls.size(), static_cast<size_t>(1));
        if (typed_bare.tool_calls.size() == 1) {
            AILA_CHAT_EXPECT_EQ(
                typed_bare.tool_calls[0].function.arguments_json,
                std::string(R"({"zip":"01234"})"));
        }
    }

    // Muse Glimmer ATEM channels: `to=self` is reasoning, `to=user` is the
    // final answer. The first channel starts at ` to=self<|message|>` because
    // the generation prompt already ends with `<|start|>assistant`.
    {
        const std::string raw =
            " to=self<|message|>The user asks about pipeline parallelism.<|eom|>"
            "<|start|>assistant to=user<|message|>Pipeline parallelism splits the layers across GPUs.<|eot|>";
        AILA_CHAT_EXPECT_TRUE(atem_channel_markup_present(raw));
        const auto result = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(result.reasoning_content,
                            std::string("The user asks about pipeline parallelism."));
        AILA_CHAT_EXPECT_EQ(result.content,
                            std::string("Pipeline parallelism splits the layers across GPUs."));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(result.content.find("to=self") == std::string::npos);
        AILA_CHAT_EXPECT_TRUE(result.content.find("assistant to=user") == std::string::npos);
    }

    // Several `to=self` channels in a row before the `to=user` answer are all
    // reasoning and are joined; only the `to=user` body becomes content.
    {
        const std::string raw =
            " to=self<|message|>First thought.<|eom|>"
            "<|start|>assistant to=self<|message|>Second thought.<|eom|>"
            "<|start|>assistant to=user<|message|>Final answer.<|eot|>";
        const auto result = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(result.reasoning_content,
                            std::string("First thought.\nSecond thought."));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Final answer."));
    }

    // An ATEM tool call lives in its own `to=<tool name>` channel; it becomes a
    // tool call instead of leaking into the answer.
    {
        const std::string raw =
            " to=self<|message|>Need to search.<|eom|>"
            "<|start|>assistant to=search<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">cats</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|>";
        const auto result = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string("Need to search."));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        if (result.tool_calls.size() == 1) {
            AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
            AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json,
                                std::string(R"({"query":"cats"})"));
        }
    }

    // Streaming ATEM channel parser: markers split across arbitrary chunks
    // still route to=self to reasoning and to=user to content.
    {
        const std::string raw =
            " to=self<|message|>Think one.<|eom|>"
            "<|start|>assistant to=user<|message|>Answer text.<|eot|>";
        AtemChannelStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        bool saw_reasoning = false;
        for (size_t i = 0; i < raw.size(); i += 3) {
            parser.push(raw.substr(i, 3), events);
            if (parser.in_reasoning()) saw_reasoning = true;
        }
        parser.finish(events);
        std::string reasoning;
        std::string content;
        for (const auto& event : events) {
            if (event.type == StructuredStreamEventType::ReasoningDelta) reasoning += event.text;
            else if (event.type == StructuredStreamEventType::ContentDelta) content += event.text;
        }
        AILA_CHAT_EXPECT_EQ(reasoning, std::string("Think one."));
        AILA_CHAT_EXPECT_EQ(content, std::string("Answer text."));
        AILA_CHAT_EXPECT_TRUE(saw_reasoning);
        AILA_CHAT_EXPECT_TRUE(parser.saw_markup());
        AILA_CHAT_EXPECT_TRUE(reasoning.find("<|") == std::string::npos);
        AILA_CHAT_EXPECT_TRUE(content.find("<|") == std::string::npos);
    }

    // Streaming ATEM tool channel: body is buffered until `<|eom|>` and emitted
    // as a canonical `<tool_call>` ToolCallDelta carrying the parsed call.
    {
        const std::string raw =
            " to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=search<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">cats</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|>";
        AtemChannelStreamParser parser;
        parser.set_capture_tool_calls(true);
        std::vector<StructuredStreamEvent> events;
        for (const char ch : raw) {
            parser.push(std::string(1, ch), events);
        }
        parser.finish(events);
        std::string reasoning;
        std::string content;
        std::vector<StructuredStreamEvent> tool_events;
        for (const auto& event : events) {
            if (event.type == StructuredStreamEventType::ReasoningDelta) reasoning += event.text;
            else if (event.type == StructuredStreamEventType::ContentDelta) content += event.text;
            else if (event.type == StructuredStreamEventType::ToolCallDelta) tool_events.push_back(event);
        }
        AILA_CHAT_EXPECT_EQ(reasoning, std::string("plan"));
        AILA_CHAT_EXPECT_EQ(content, std::string(""));
        AILA_CHAT_EXPECT_EQ(tool_events.size(), static_cast<size_t>(1));
        if (tool_events.size() == 1) {
            AILA_CHAT_EXPECT_TRUE(tool_events[0].text.find("<tool_call>") != std::string::npos);
            AILA_CHAT_EXPECT_EQ(tool_events[0].tool_calls.size(), static_cast<size_t>(1));
            if (tool_events[0].tool_calls.size() == 1) {
                AILA_CHAT_EXPECT_EQ(tool_events[0].tool_calls[0].function.name,
                                    std::string("search"));
                AILA_CHAT_EXPECT_EQ(tool_events[0].tool_calls[0].function.arguments_json,
                                    std::string(R"({"query":"cats"})"));
            }
        }
    }
}

} // namespace aila::chat::test

void run_assistant_output_parser_tests() {
    aila::chat::test::run_assistant_output_parser_tests();
}
