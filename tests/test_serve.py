import contextlib
import io
import sys
from types import SimpleNamespace
import unittest

from unittest import mock

from opinel_mac import CHAT_SAMPLING, parse_args
from opinel_mlx import MlxEngine, MlxTurn
from opinel_server import ContextLengthError

try:
    import mlx.core as mx
except ImportError:
    mx = None


class CountingTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(message["content"] for message in messages)

    def encode(self, text, **kwargs):
        return list(range(len(text)))


def responses(chunks, finish="stop"):
    for index, text in enumerate(chunks, 1):
        yield SimpleNamespace(text=text, generation_tokens=index, generation_tps=50.0, peak_memory=9.0,
                              finish_reason=finish if index == len(chunks) else None)


RAW = ["pen", "sée<|channel_end|><|channel_", "start|>final<|content|>Bon", "jour<|channel_end|>",
       '<|channel_start|>tools<|content|><toolcalls><call id="c1"><name>meteo</name>',
       '<arguments>{"ville": "Lyon"}</arguments></call></toolcalls><|channel_end|>']


class MlxTurnTests(unittest.TestCase):
    def turn(self, chunks, finish="stop", tools_offered=True):
        return MlxTurn(responses(chunks, finish), prompt_tokens=12, stats={}, started=0.0,
                       tools_offered=tools_offered)

    def test_events_usage_and_finish(self):
        turn = self.turn(RAW)
        with contextlib.redirect_stderr(io.StringIO()):
            events = list(turn)
        self.assertEqual("".join(v for k, v in events if k == "reasoning"), "pensée")
        self.assertEqual("".join(v for k, v in events if k == "content"), "Bonjour")
        self.assertEqual([v for k, v in events if k == "tool_calls"],
                         [[{"id": "c1", "name": "meteo", "arguments": '{"ville": "Lyon"}'}]])
        self.assertEqual((turn.prompt_tokens, turn.completion_tokens, turn.finish_reason), (12, 6, "stop"))

    def test_tool_call_is_dropped_when_no_tool_was_offered(self):
        turn = self.turn(RAW, tools_offered=False)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            events = list(turn)
        self.assertEqual([k for k, _ in events if k == "tool_calls"], [])
        self.assertEqual("".join(v for k, v in events if k == "content"), "Bonjour")
        self.assertIn("aucun outil", err.getvalue())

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


class MlxEngineSeedTests(unittest.TestCase):
    def test_seed_reaches_the_speculative_generator(self):
        fake_mx = SimpleNamespace(random=SimpleNamespace(seed=mock.Mock()),
                                  reset_peak_memory=mock.Mock(), get_peak_memory=lambda: 0)
        tokenizer = CountingTokenizer()
        tokenizer.eos_token_ids = [0]
        tokenizer.detokenizer = SimpleNamespace(reset=lambda: None, finalize=lambda: None, last_segment="")
        speculator = mock.Mock()
        engine = MlxEngine(None, tokenizer, context_length=1000, speculator=speculator, prompt_cache=False)
        modules = {"mlx": SimpleNamespace(core=fake_mx), "mlx.core": fake_mx,
                   "mlx_lm": SimpleNamespace(stream_generate=mock.Mock())}
        with mock.patch.dict(sys.modules, modules):
            for seed in (None, 0, 42):
                with self.subTest(seed=seed):
                    speculator.generate.return_value = iter(())
                    turn = engine.start([{"role": "user", "content": "Salut"}], reasoning_effort="low",
                                        temperature=0.8, top_p=0.9, top_k=40, max_tokens=10, seed=seed)
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(list(turn), [])
                    self.assertIn("seed", speculator.generate.call_args.kwargs)
                    self.assertEqual(speculator.generate.call_args.kwargs["seed"], seed)
                    # without a seed, MLX is reseeded at random rather than left on the previous one
                    drawn = fake_mx.random.seed.call_args.args[0]
                    self.assertEqual(drawn, seed) if seed is not None else self.assertIsInstance(drawn, int)
            with mock.patch("secrets.randbits", side_effect=[11, 12]):
                for expected in (11, 12):
                    engine.start([{"role": "user", "content": "Salut"}], reasoning_effort="low",
                                 temperature=0.8, top_p=0.9, top_k=40, max_tokens=10)
                    self.assertEqual(fake_mx.random.seed.call_args.args[0], expected)


@unittest.skipIf(mx is None, "MLX absent")
class MlxEngineBudgetTests(unittest.TestCase):
    def start(self, content, **budget):
        engine = MlxEngine(None, CountingTokenizer(), context_length=1000, prompt_cache=False)
        with mock.patch("opinel_mlx.turn_responses", return_value=iter(())) as responses:
            engine.start([{"role": "user", "content": content}], reasoning_effort="low", temperature=0.0,
                         top_p=1.0, top_k=0, **budget)
        return responses.call_args.args[3].max_new_tokens

    def test_default_budget_shrinks_to_the_room_left(self):
        self.assertEqual(self.start("x" * 100, max_tokens=500, fit_budget=True), 500)
        self.assertEqual(self.start("x" * 900, max_tokens=500, fit_budget=True), 100)
        self.assertEqual(self.start("x" * 999, max_tokens=500, fit_budget=True), 1)

    def test_explicit_budget_is_reserved(self):
        self.assertEqual(self.start("x" * 500, max_tokens=500), 500)
        with self.assertRaises(ContextLengthError):
            self.start("x" * 501, max_tokens=500)
        with self.assertRaises(ContextLengthError):
            self.start("x" * 1000, max_tokens=500, fit_budget=True)


class ServeArgumentsTests(unittest.TestCase):
    def test_serve_uses_chat_sampling(self):
        args = parse_args(["serve", "--backend", "mlx", "--port", "9000", "--speculatif"])
        self.assertEqual({key: getattr(args, key) for key in CHAT_SAMPLING}, CHAT_SAMPLING)
        self.assertEqual((args.host, args.port, args.speculatif), ("127.0.0.1", 9000, 2))

    def test_serve_knows_whether_the_budget_was_chosen(self):
        self.assertTrue(parse_args(["serve", "--backend", "mlx"]).budget_defaulted)
        self.assertFalse(parse_args(["serve", "--backend", "mlx", "--max-new-tokens", "512"]).budget_defaulted)

    def test_serve_requires_mlx(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["serve"])
