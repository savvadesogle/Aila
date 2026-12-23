#include "ChatTest.hpp"
#include "chat/StructuredStreamParser.hpp"

#include <string>
#include <vector>

namespace aila::chat::test {

namespace {

std::string collect_text(const std::vector<StructuredStreamEvent>& events,
                         StructuredStreamEventType type) {
    std::string text;
    for (const auto& event : events) {
        if (event.type == type) {
            text += event.text;
        }
    }
    return text;
}

} // namespace

void run_structured_stream_parser_tests() {
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<think>\nplan", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("plan"));

        parser.push("\n</think>\nanswer", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("plan"));
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("answer"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<think>\nfirst sentence. second", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("first sentence. second"));

        events.clear();
        parser.push(" sentence.</thi", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string(" sentence."));

        parser.push("nk>\nanswer", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("answer"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("hello <thi", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("hello "));

        parser.push("nk>\nsecret\n</think>\nworld", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("secret"));
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("hello world"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("\nThe model already thought.\n</think>\n\nHello!", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("The model already thought."));
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("Hello!"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<tool_call>\n<function=search>\n", events);
        AILA_CHAT_EXPECT_TRUE(events.empty());

        parser.push("<parameter=query>hello</parameter>\n</function>\n</tool_call>", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ToolCallDelta),
            std::string("<tool_call>\n<function=search>\n<parameter=query>hello</parameter>\n</function>\n</tool_call>"));
        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(events[0].tool_call_id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(events[0].arguments_delta, std::string(R"({"query":"hello"})"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls[0].function.arguments_json, std::string(R"({"query":"hello"})"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push(
            "<tool_call>\n<function=search>\n<parameter=query>cats</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=lookup>\n<parameter=id>42</parameter>\n</function>\n</tool_call>",
            events);

        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(2));
        AILA_CHAT_EXPECT_EQ(events[0].tool_call_id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(events[1].tool_call_id, std::string("call_1"));
        AILA_CHAT_EXPECT_EQ(events[1].tool_name, std::string("lookup"));
        AILA_CHAT_EXPECT_EQ(events[1].arguments_delta, std::string(R"({"id":42})"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("answer", events);
        parser.finish(events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("answer"));
        AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());
    }

    // P0-2: Cross-chunk </tool_call> marker split & linear-time large tool_call parsing.
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<think>\nstill thinking", events);
        AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
        parser.push("</thi", events);
        AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
        parser.push("nk>\n", events);
        AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());

        events.clear();
        const std::string body(256 * 1024, 'a');
        const std::string full = "<tool_call><function=write><parameter=content>" + body + "</parameter></function></tool_call>";
        constexpr size_t kStep = 16;
        for (size_t off = 0; off < full.size(); off += kStep) {
            parser.push(full.substr(off, kStep), events);
        }
        // Also test exact split inside </tool_call>
        const std::string second = "<tool_call><function=ping></function></tool";
        parser.push(second, events);
        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(1));
        parser.push("_call>", events);
        parser.finish(events);

        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(2));
        AILA_CHAT_EXPECT_TRUE(events[0].type == StructuredStreamEventType::ToolCallDelta);
        AILA_CHAT_EXPECT_EQ(events[0].tool_name, std::string("write"));
        AILA_CHAT_EXPECT_EQ(events[0].text.size(), full.size());
        AILA_CHAT_EXPECT_TRUE(events[1].type == StructuredStreamEventType::ToolCallDelta);
        AILA_CHAT_EXPECT_EQ(events[1].tool_name, std::string("ping"));
    }

    // B3-2: Fenced code block (``` / ~~~) and quoted </think> protection in State::Reasoning.
    {
        // 1. </think> inside a ```html fenced code block stays in ReasoningDelta,
        //    followed by real </think> transitioning to ContentDelta (across 1-byte and full chunks).
        const std::string fencedText =
            "<think>"
            "Example:\n"
            "```html\n"
            "</think>\n"
            "```\n"
            "Done."
            "</think>"
            "Final answer";
        for (size_t step : {size_t(1), size_t(3), size_t(7), fencedText.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            for (size_t off = 0; off < fencedText.size(); off += step) {
                parser.push(fencedText.substr(off, step), events);
            }
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Example:\n```html\n</think>\n```\nDone."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Final answer"));
            AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());
        }

        // Also verify newline-padded <think>\n...\n</think>\n in standard tag-aligned chunks.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\n```html\n</think>\n```\nDone.\n</think>\nFinal answer", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("```html\n</think>\n```\nDone."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Final answer"));
        }

        // 2. Tilde fence (~~~), indented fence, and 4-backtick fence containing 3-backtick inner fence.
        const std::string nestedFence =
            "<think>"
            "~~~~markdown\n"
            "```\n"
            "</think>\n"
            "```\n"
            "~~~~\n"
            "   ~~~\r\n"
            "</think>\r\n"
            "   ~~~\r\n"
            "Done."
            "</think>"
            "Visible";
        for (size_t step : {size_t(1), size_t(5), nestedFence.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            for (size_t off = 0; off < nestedFence.size(); off += step) {
                parser.push(nestedFence.substr(off, step), events);
            }
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("~~~~markdown\n```\n</think>\n```\n~~~~\n   ~~~\r\n</think>\r\n   ~~~\r\nDone."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Visible"));
        }

        // 3. Inline ```</think>``` on one line must NOT open a permanent fence.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\n```</think>``` is inline.\n</think>\nAfter", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("```</think>``` is inline."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("After"));
        }

        // 4. Inline quoted </think> (`</think>`, "</think>", '</think>') across arbitrary chunk splits.
        const std::string quotedText =
            "<think>"
            "Mention `</think>`, \"</think>\", and '</think>' safely."
            "</think>"
            "Out";
        for (size_t step : {size_t(1), size_t(2), size_t(4), quotedText.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            for (size_t off = 0; off < quotedText.size(); off += step) {
                parser.push(quotedText.substr(off, step), events);
            }
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Mention `</think>`, \"</think>\", and '</think>' safely."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Out"));
        }

        // 5. Explicit chunk boundary right before/after quoted </think>.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\nUse `", events);
            parser.push("</think>", events);
            AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
            parser.push("` to finish\n</think>\nAnswer", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Use `</think>` to finish"));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Answer"));
        }
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\nUse \"</think>", events);
            AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
            parser.push("\" next\n</think>\nAnswer", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Use \"</think>\" next"));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Answer"));
        }

        // 6. A closing sentence quote immediately before </think> MUST still exit reasoning.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\nHe said \"Reply only.\"", events);
            parser.push("</think>", events);
            AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
            parser.push("\n42", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("He said \"Reply only.\""));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("42"));
        }
    }

    // Muse Glimmer 1.5 ATEM tool calls stream across arbitrary chunk splits.
    {
        const std::string text =
            "Hello <atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">cats</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls> done";
        for (size_t step : {size_t(1), size_t(2), size_t(3), size_t(7), text.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            for (size_t offset = 0; offset < text.size(); offset += step) {
                parser.push(text.substr(offset, step), events);
            }
            parser.finish(events);

            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Hello  done"));
            std::vector<std::string> tool_texts;
            for (const auto& event : events) {
                if (event.type == StructuredStreamEventType::ToolCallDelta) {
                    tool_texts.push_back(event.text);
                }
            }
            AILA_CHAT_EXPECT_EQ(tool_texts.size(), static_cast<size_t>(1));
            if (tool_texts.size() == 1) {
                AILA_CHAT_EXPECT_EQ(
                    tool_texts[0],
                    std::string("<tool_call><function=search>"
                                "<parameter=query>cats</parameter>"
                                "</function></tool_call>"));
            }
            for (const auto& event : events) {
                if (event.type != StructuredStreamEventType::ToolCallDelta) continue;
                AILA_CHAT_EXPECT_EQ(event.tool_call_id, std::string("call_0"));
                AILA_CHAT_EXPECT_EQ(event.tool_name, std::string("search"));
                AILA_CHAT_EXPECT_EQ(event.arguments_delta, std::string(R"({"query":"cats"})"));
                AILA_CHAT_EXPECT_EQ(event.tool_calls.size(), static_cast<size_t>(1));
                if (event.tool_calls.size() == 1) {
                    AILA_CHAT_EXPECT_EQ(event.tool_calls[0].id, std::string("call_0"));
                    AILA_CHAT_EXPECT_EQ(event.tool_calls[0].function.name, std::string("search"));
                    AILA_CHAT_EXPECT_EQ(event.tool_calls[0].function.arguments_json,
                                        std::string(R"({"query":"cats"})"));
                }
            }
        }
    }

    // Several ATEM invokes in one block, with Cyrillic/quoted/JSON parameters.
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        const std::string text =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"translate\">"
            "<atem:parameter name=\"text\">Привет, \"мир\"</atem:parameter>"
            "<atem:parameter name=\"opts\">{\"tone\": \"soft\"}</atem:parameter>"
            "</atem:invoke>\n"
            "<atem:invoke name=\"lookup\"><atem:parameter name=\"id\">42</atem:parameter></atem:invoke>\n"
            "</atem:function_calls>";
        for (size_t offset = 0; offset < text.size(); offset += 5) {
            parser.push(text.substr(offset, 5), events);
        }
        parser.finish(events);

        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string(""));
        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(2));
        if (events.size() == 2) {
            AILA_CHAT_EXPECT_EQ(events[0].tool_call_id, std::string("call_0"));
            AILA_CHAT_EXPECT_EQ(events[0].tool_name, std::string("translate"));
            AILA_CHAT_EXPECT_EQ(
                events[0].arguments_delta,
                std::string(R"({"text":"Привет, \"мир\"","opts":{"tone": "soft"}})"));
            AILA_CHAT_EXPECT_EQ(events[1].tool_call_id, std::string("call_1"));
            AILA_CHAT_EXPECT_EQ(events[1].tool_name, std::string("lookup"));
            AILA_CHAT_EXPECT_EQ(events[1].arguments_delta, std::string(R"({"id":42})"));
        }
    }

    // A partial ATEM open marker at the chunk edge must not leak as content.
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("x <atem:func", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("x "));
        parser.push("tion_calls><atem:invoke name=\"ping\"></atem:invoke></atem:function_calls>",
                    events);
        parser.finish(events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("x "));
        size_t tool_events = 0;
        for (const auto& event : events) {
            if (event.type == StructuredStreamEventType::ToolCallDelta) {
                ++tool_events;
                AILA_CHAT_EXPECT_EQ(event.tool_name, std::string("ping"));
            }
        }
        AILA_CHAT_EXPECT_EQ(tool_events, static_cast<size_t>(1));
    }

    // Truncated ATEM block at finish is emitted without inventing tool calls.
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push(
            "<atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">ca",
            events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string(""));
        parser.finish(events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string(""));
        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(1));
        if (events.size() == 1) {
            AILA_CHAT_EXPECT_TRUE(events[0].type == StructuredStreamEventType::ToolCallDelta);
            // The fallback restores the opening tag, exactly like process().
            AILA_CHAT_EXPECT_EQ(events[0].text.rfind("<atem:function_calls>", 0), static_cast<size_t>(0));
            AILA_CHAT_EXPECT_EQ(
                events[0].text,
                std::string("<atem:function_calls>\n"
                            "<atem:invoke name=\"search\">\n"
                            "<atem:parameter name=\"query\">ca"));
            AILA_CHAT_EXPECT_TRUE(events[0].text.find("<atem:invoke name=\"search\">") != std::string::npos);
            AILA_CHAT_EXPECT_TRUE(events[0].tool_calls.empty());
            AILA_CHAT_EXPECT_TRUE(!events[0].warnings.empty());
        }
    }

    // ATEM tool calls never go through tool_sink: the sink speaks the
    // incremental `<tool_call><function=...>` XML protocol, while ATEM blocks
    // are converted to canonical `<tool_call>` blocks on the event path only.
    // Both the complete and the truncated fallback behave like push()/finish().
    {
        const std::string text =
            "Hello <atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">cats</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls> done";

        StructuredStreamParser plain_parser;
        std::vector<StructuredStreamEvent> plain_events;
        plain_parser.push(text, plain_events);
        plain_parser.finish(plain_events);

        StructuredStreamParser sink_parser;
        std::vector<StructuredStreamEvent> sink_events;
        std::vector<std::string> sink_chunks;
        const auto sink = [&sink_chunks](std::string_view chunk, bool closed) {
            sink_chunks.emplace_back(chunk);
            sink_chunks.emplace_back(closed ? "closed" : "open");
        };
        for (size_t offset = 0; offset < text.size(); offset += 4) {
            sink_parser.push_with_tool_sink(text.substr(offset, 4), sink_events, sink);
        }
        sink_parser.finish_with_tool_sink(sink_events, sink);

        AILA_CHAT_EXPECT_TRUE(sink_chunks.empty());
        AILA_CHAT_EXPECT_EQ(
            collect_text(sink_events, StructuredStreamEventType::ContentDelta),
            collect_text(plain_events, StructuredStreamEventType::ContentDelta));
        AILA_CHAT_EXPECT_EQ(
            collect_text(sink_events, StructuredStreamEventType::ContentDelta),
            std::string("Hello  done"));
        // The canonical ATEM tool block is emitted on the event path exactly
        // once, same as without a tool sink (the chunked content deltas differ
        // only in their split, so compare tool events instead of all events).
        const auto collect_tool_events = [](const std::vector<StructuredStreamEvent>& events) {
            std::vector<std::string> out;
            for (const auto& event : events) {
                if (event.type == StructuredStreamEventType::ToolCallDelta) {
                    out.push_back(event.text);
                }
            }
            return out;
        };
        const auto sink_tools = collect_tool_events(sink_events);
        const auto plain_tools = collect_tool_events(plain_events);
        AILA_CHAT_EXPECT_EQ(sink_tools.size(), size_t(1));
        AILA_CHAT_EXPECT_EQ(sink_tools.size(), plain_tools.size());
        if (sink_tools.size() == 1 && plain_tools.size() == 1) {
            AILA_CHAT_EXPECT_EQ(sink_tools[0], plain_tools[0]);
            AILA_CHAT_EXPECT_TRUE(sink_tools[0].find("<tool_call>") == 0);
        }
    }

    // Truncated ATEM block with tool_sink: finish_with_tool_sink restores the
    // opening tag just like finish() and still keeps the sink untouched.
    {
        const std::string prefix =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"query\">ca";

        StructuredStreamParser sink_parser;
        std::vector<StructuredStreamEvent> sink_events;
        std::vector<std::string> sink_chunks;
        const auto sink = [&sink_chunks](std::string_view chunk, bool closed) {
            sink_chunks.emplace_back(chunk);
            sink_chunks.emplace_back(closed ? "closed" : "open");
        };
        sink_parser.push_with_tool_sink(prefix, sink_events, sink);
        sink_parser.finish_with_tool_sink(sink_events, sink);

        AILA_CHAT_EXPECT_TRUE(sink_chunks.empty());
        AILA_CHAT_EXPECT_EQ(sink_events.size(), static_cast<size_t>(1));
        if (sink_events.size() == 1) {
            AILA_CHAT_EXPECT_EQ(
                sink_events[0].text,
                std::string("<atem:function_calls>\n"
                            "<atem:invoke name=\"search\">\n"
                            "<atem:parameter name=\"query\">ca"));
            AILA_CHAT_EXPECT_TRUE(sink_events[0].tool_calls.empty());
            AILA_CHAT_EXPECT_TRUE(!sink_events[0].warnings.empty());
        }
    }
}

} // namespace aila::chat::test

void run_structured_stream_parser_tests() {
    aila::chat::test::run_structured_stream_parser_tests();
}
