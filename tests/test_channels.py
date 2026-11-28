import json
from pathlib import Path
import unittest

from opinel_channels import ChannelParser, parse_tool_calls, split_channels

ROOT = Path(__file__).resolve().parents[1]
TOOLS_XML = ('<toolcalls>\n    <call id="call_1">\n        <name>meteo</name>\n'
             '        <arguments>{"ville": "Saint-Julien", "jours": 2}</arguments>\n    </call>'
             '<call id="call_2"><name>heure</name><arguments>{}</arguments></call>\n</toolcalls>')
RAW = ("Je réfléchis <b>à</b> 3 < 4.<|channel_end|><|channel_start|>final<|content|>"
       "Bonjour, été !<|channel_end|><|channel_start|>tools<|content|>" + TOOLS_XML + "<|channel_end|><|im_end|>")


def run(raw, width, channel="analysis"):
    parser = ChannelParser(channel)
    events = []
    for offset in range(0, len(raw), width):
        events += parser.feed(raw[offset:offset + width])
    events += parser.close()
    return events, parser


def joined(events, kind):
    return "".join(value for name, value in events if name == kind)


class ChannelParserTests(unittest.TestCase):
    def test_every_fragmentation_gives_the_same_channels(self):
        for width in range(1, 50):
            with self.subTest(width=width):
                events, parser = run(RAW, width)
                self.assertEqual(joined(events, "reasoning"), "Je réfléchis <b>à</b> 3 < 4.")
                self.assertEqual(joined(events, "content"), "Bonjour, été !")
                self.assertEqual([value for name, value in events if name == "tools"], [TOOLS_XML])
                self.assertEqual(parser.ended, {"analysis", "final", "tools"})

    def test_content_streams_before_channel_end(self):
        parser = ChannelParser()
        parser.feed("ok<|channel_end|><|channel_start|>final<|content|>")
        self.assertEqual(parser.feed("Voici une "), [("content", "Voici une ")])

    def test_disabled_reasoning_starts_between_channels(self):
        raw = "<|channel_start|>final<|content|>Paris<|channel_end|>"
        for channel in (None, "analysis"):  # reasoning disabled: the prompt already closed analysis
            events, _ = run(raw, 3, channel=channel)
            self.assertEqual(events, [("content", "Par"), ("content", "is")])

    def test_literal_protocol_prefix_inside_text_is_kept(self):
        text = "a <| b " + "x" * 40 + " fin"
        events, _ = run("<|channel_end|><|channel_start|>final<|content|>" + text + "<|channel_end|>", 5)
        self.assertEqual(joined(events, "content"), text)

    def test_truncated_final_is_not_marked_ended(self):
        events, parser = run("r<|channel_end|><|channel_start|>final<|content|>Répon", 4)
        self.assertEqual(joined(events, "content"), "Répon")
        self.assertNotIn("final", parser.ended)

    def test_unknown_channels_and_tokens_are_dropped(self):
        events, _ = run("r<|channel_end|><|channel_start|>autre<|content|>caché<|channel_end|>"
                        "<|channel_start|>final<|content|>vu<|channel_end|>", 2)
        self.assertEqual(joined(events, "content"), "vu")
        self.assertNotIn("caché", "".join(value for _, value in events))

    def test_reasoning_only_keeps_little_pending(self):
        parser = ChannelParser()
        parser.feed("pensée " * 1000)
        self.assertLess(len(parser.pending), 50)

    def test_split_channels(self):
        parts = split_channels(RAW)
        self.assertEqual(parts["content"], "Bonjour, été !")
        self.assertEqual(parts["tools"], [TOOLS_XML])


class ToolCallTests(unittest.TestCase):
    def test_parse_tool_calls(self):
        calls = parse_tool_calls(TOOLS_XML)
        self.assertEqual([call["id"] for call in calls], ["call_1", "call_2"])
        self.assertEqual(calls[0]["name"], "meteo")
        self.assertEqual(json.loads(calls[0]["arguments"]), {"ville": "Saint-Julien", "jours": 2})
        self.assertEqual(calls[1]["arguments"], "{}")

    def test_invalid_arguments_are_reported(self):
        with self.assertRaisesRegex(ValueError, "meteo"):
            parse_tool_calls('<toolcalls><call id="c"><name>meteo</name><arguments>{ville:}</arguments></call></toolcalls>')
        with self.assertRaisesRegex(ValueError, "objet"):
            parse_tool_calls('<call id="c"><name>meteo</name><arguments>[1]</arguments></call>')

    def test_no_call_is_reported(self):
        with self.assertRaises(ValueError):
            parse_tool_calls("<toolcalls></toolcalls>")

    def test_malformed_call_does_not_silently_disappear_from_batch(self):
        valid = '<call id="ok"><name>heure</name><arguments>{}</arguments></call>'
        malformed_calls = (
            '<call id="bad"><name>meteo</name></call>',
            '<call id="bad"><arguments>{}</arguments></call>',
            '<call id="bad"><name>meteo</name><arguments>{}</arguments>',
        )
        for malformed in malformed_calls:
            for batch in (valid + malformed, malformed + valid):
                with self.subTest(batch=batch), self.assertRaises(ValueError):
                    parse_tool_calls('<toolcalls>' + batch + '</toolcalls>')

    def test_invalid_toolcalls_wrapper_is_reported(self):
        call = '<call id="ok"><name>heure</name><arguments>{}</arguments></call>'
        for xml in ('<toolcalls>' + call, call + '</toolcalls>',
                    '<toolcalls>' + call + '</toolcalls>ignored'):
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                parse_tool_calls(xml)

    def test_bare_calls_and_raw_json_characters_are_preserved(self):
        calls = parse_tool_calls(
            ' \n<call id="ok"><name>heure</name>'
            '<arguments>{"text": "a & b < c"}</arguments></call> \n')
        self.assertEqual(json.loads(calls[0]['arguments']), {"text": "a & b < c"})


@unittest.skipUnless((ROOT / "models" / "opinel-n8-mlx-n8" / "tokenizer.json").exists(), "tokenizer MLX absent")
class TemplateTests(unittest.TestCase):
    def setUp(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers absent")
        self.tokenizer = AutoTokenizer.from_pretrained(ROOT / "models" / "opinel-n8-mlx-n8")

    def test_tools_reach_the_prompt(self):
        from opinel_mlx import prepare_mlx_turn

        tool = {"type": "function", "function": {"name": "meteo", "description": "Météo d'une ville",
                                                 "parameters": {"type": "object",
                                                                "properties": {"ville": {"type": "string"}}}}}
        messages = [{"role": "user", "content": "Quel temps à Lyon ?"}]
        with_tools, _ = prepare_mlx_turn(self.tokenizer, messages, "low", tools=[tool])
        without, _ = prepare_mlx_turn(self.tokenizer, messages, "low")
        prompt = self.tokenizer.decode(with_tools)
        self.assertIn('"name": "meteo"', prompt)
        self.assertIn("<toolcalls>", prompt)
        self.assertNotIn("meteo", self.tokenizer.decode(without))

    def test_tool_round_trip_through_the_server_translation(self):
        """A call then its tool result, as an OpenAI client sends them back, render in Olala's format;
        the prompt that asked for the call stays a prefix of the next one (prompt cache)."""
        from opinel_mlx import prepare_mlx_turn
        from opinel_server import translate_request

        tool = {"type": "function", "function": {"name": "meteo", "parameters": {
            "type": "object", "properties": {"ville": {"type": "string"}}}}}
        question = [{"role": "user", "content": "Quel temps à Lyon ?"}]
        call = {"id": "call_ab12", "type": "function",
                "function": {"name": "meteo", "arguments": '{"ville": "Lyon"}'}}
        follow_up = question + [{"role": "assistant", "content": None, "tool_calls": [call]},
                                {"role": "tool", "tool_call_id": "call_ab12", "content": "18 °C, soleil"}]

        def prompt(messages):
            kwargs = translate_request({"messages": messages, "tools": [tool]})
            tokens, _ = prepare_mlx_turn(self.tokenizer, kwargs["messages"], "low", tools=kwargs["tools"])
            return tokens

        first, second = prompt(question), prompt(follow_up)
        text = self.tokenizer.decode(second)
        xml = ('<toolcalls><call id="call_ab12"><name>meteo</name>'
               '<arguments>{"ville": "Lyon"}</arguments></call></toolcalls>')
        self.assertIn(xml, text)
        self.assertEqual(parse_tool_calls(xml),
                         [{"id": "call_ab12", "name": "meteo", "arguments": '{"ville": "Lyon"}'}])
        self.assertIn('<|im_start|>tool<|channel_start|>metadata<|content|>{"name": "meteo", "id": "call_ab12"}'
                      '<|channel_end|><|channel_start|>tool_output<|content|>18 °C, soleil', text)
        self.assertEqual(second[:len(first) - 1], first[:-1])
