import contextlib
import io
from types import SimpleNamespace
import unittest

from opinel_mac import CHAT_SAMPLING, parse_args
from opinel_mlx import MlxTurn


def responses(chunks, finish="stop"):
    for index, text in enumerate(chunks, 1):
        yield SimpleNamespace(text=text, generation_tokens=index, generation_tps=50.0, peak_memory=9.0,
                              finish_reason=finish if index == len(chunks) else None)


RAW = ["pen", "sée<|channel_end|><|channel_", "start|>final<|content|>Bon", "jour<|channel_end|>",
       '<|channel_start|>tools<|content|><toolcalls><call id="c1"><name>meteo</name>',
       '<arguments>{"ville": "Lyon"}</arguments></call></toolcalls><|channel_end|>']


class MlxTurnTests(unittest.TestCase):
    def turn(self, chunks, finish="stop"):
        return MlxTurn(responses(chunks, finish), prompt_tokens=12, stats={}, started=0.0)

    def test_events_usage_and_finish(self):
        turn = self.turn(RAW)
        with contextlib.redirect_stderr(io.StringIO()):
            events = list(turn)
        self.assertEqual("".join(v for k, v in events if k == "reasoning"), "pensée")
        self.assertEqual("".join(v for k, v in events if k == "content"), "Bonjour")
        self.assertEqual([v for k, v in events if k == "tool_calls"],
                         [[{"id": "c1", "name": "meteo", "arguments": '{"ville": "Lyon"}'}]])
        self.assertEqual((turn.prompt_tokens, turn.completion_tokens, turn.finish_reason), (12, 6, "stop"))

    def test_length_is_reported(self):
        turn = self.turn(["r<|channel_end|><|channel_start|>final<|content|>Répon"], finish="length")
        with contextlib.redirect_stderr(io.StringIO()):
            list(turn)
        self.assertEqual(turn.finish_reason, "length")

    def test_close_stops_the_generation(self):
        source = responses(["<|channel_end|><|channel_start|>final<|content|>a"] + ["b"] * 100)
        turn = MlxTurn(source, prompt_tokens=1, stats={}, started=0.0)
        with contextlib.redirect_stderr(io.StringIO()):
            for kind, value in turn:
                turn.close()
                break
        self.assertEqual(turn.completion_tokens, 1)
        self.assertIsNone(next(source, None))  # the underlying generator is closed

    def test_unreadable_tool_call_is_dropped(self):
        turn = self.turn(["<|channel_end|><|channel_start|>tools<|content|><toolcalls>?</toolcalls><|channel_end|>"])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(list(turn), [])
        self.assertIn("illisible", err.getvalue())


class ServeArgumentsTests(unittest.TestCase):
    def test_serve_uses_chat_sampling(self):
        args = parse_args(["serve", "--backend", "mlx", "--port", "9000", "--speculatif"])
        self.assertEqual({key: getattr(args, key) for key in CHAT_SAMPLING}, CHAT_SAMPLING)
        self.assertEqual((args.host, args.port, args.speculatif), ("127.0.0.1", 9000, 2))

    def test_serve_requires_mlx(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["serve"])
