import contextlib
import io
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request

from opinel_server import (MAX_BODY_BYTES, ContextLengthError, RequestError, StopFilter,
                           exposure_warning, make_server, translate_request)

DEFAULTS = {"temperature": 0.8, "top_p": 0.9, "top_k": 40, "reasoning_effort": "low",
            "max_tokens": 512, "max_tokens_limit": 2048}
SCRIPT = [("reasoning", "Je réfléchis"), ("reasoning", " un peu."),
          ("content", "Bonjour"), ("content", ", été !")]
METEO = {"type": "function", "function": {
    "name": "meteo", "description": "Météo d'une ville",
    "parameters": {"type": "object", "properties": {"ville": {"type": "string"}}, "required": ["ville"]}}}
TOOL_SCRIPT = [("reasoning", "Il faut la météo."),
               ("tool_calls", [{"id": "call_1", "name": "meteo", "arguments": '{"ville": "Lyon"}'},
                               {"id": "call_2", "name": "meteo", "arguments": '{"ville": "Paris"}'}])]


class FakeTurn:
    def __init__(self, engine, events, finish_reason):
        self.engine = engine
        self.events = events
        self.final_reason = finish_reason
        self.prompt_tokens = 7
        self.completion_tokens = 0
        self.finish_reason = None
        self.closed = False

    def __iter__(self):
        self.engine.enter()
        try:
            for event in self.events:
                if self.closed:
                    return
                time.sleep(self.engine.delay)
                self.completion_tokens += 1
                yield event
            self.finish_reason = self.final_reason
        finally:
            self.engine.leave()

    def close(self):
        self.closed = True


class FakeEngine:
    """Replays scripted events and records how calls overlap."""
    model_id = "opinel-n8"

    def __init__(self, events=SCRIPT, finish_reason="stop", delay=0.0, error=None):
        self.events = events
        self.finish_reason = finish_reason
        self.delay = delay
        self.error = error
        self.calls = []
        self.turns = []
        self.active = 0
        self.max_active = 0
        self.guard = threading.Lock()

    def enter(self):
        with self.guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def leave(self):
        with self.guard:
            self.active -= 1

    def start(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if self.error:
            raise self.error
        turn = FakeTurn(self, self.events, self.finish_reason)
        self.turns.append(turn)
        return turn


def body(**extra):
    return {"model": "n'importe", "messages": [{"role": "user", "content": "Salut"}], **extra}


class TranslateRequestTests(unittest.TestCase):
    def assertRefused(self, request, param):
        with self.assertRaises(RequestError) as caught:
            translate_request(request, DEFAULTS)
        self.assertEqual(caught.exception.status, 400)
        self.assertEqual(caught.exception.param, param)
        return caught.exception

    def test_defaults_fill_missing_sampling(self):
        kwargs = translate_request(body(), DEFAULTS)
        self.assertEqual(kwargs, {
            "messages": [{"role": "user", "content": "Salut"}], "tools": None,
            "reasoning_effort": "low", "max_tokens": 512, "fit_budget": True, "temperature": 0.8,
            "top_p": 0.9, "top_k": 40, "seed": None})

    def test_leading_system_and_developer_merge_after_server_instructions(self):
        request = {"messages": [
            {"role": "system", "content": "Sois bref."},
            {"role": "developer", "content": [{"type": "text", "text": "Réponds "},
                                              {"type": "text", "text": "en français."}]},
            {"role": "user", "content": "Salut"},
            {"role": "assistant", "content": None, "reasoning_content": "secret"}]}
        messages = translate_request(request, DEFAULTS, "Tu es Opinel.")["messages"]
        self.assertEqual(messages, [
            {"role": "developer", "content": "Tu es Opinel.\n\nSois bref.\n\nRéponds en français."},
            {"role": "user", "content": "Salut"},
            {"role": "assistant", "content": ""}])

    def test_instructions_alone_become_developer_message(self):
        messages = translate_request(body(), DEFAULTS, "Tu es Opinel.")["messages"]
        self.assertEqual(messages[0], {"role": "developer", "content": "Tu es Opinel."})

    def test_late_system_message_is_refused(self):
        request = {"messages": [{"role": "user", "content": "a"},
                                {"role": "system", "content": "b"}]}
        self.assertRefused(request, "messages[1].role")

    def test_non_text_parts_and_unknown_roles_are_refused(self):
        image = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:"}}]}]}
        self.assertRefused(image, "messages[0].content")
        self.assertRefused({"messages": [{"role": "robot", "content": "x"}]}, "messages[0].role")
        self.assertRefused({"messages": []}, "messages")

    def test_tool_history_reaches_the_engine(self):
        call = {"id": "call_ab", "type": "function",
                "function": {"name": "meteo", "arguments": '{"ville": "Lyon"}'}}
        history = [{"role": "user", "content": "Quel temps à Lyon ?"},
                   {"role": "assistant", "content": None, "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": "call_ab", "content": "18 °C, soleil"},
                   {"role": "tool", "tool_call_id": "inconnu", "name": "heure", "content": "midi"}]
        kwargs = translate_request({"messages": history, "tools": [METEO]}, DEFAULTS)
        self.assertEqual(kwargs["tools"], [METEO])
        self.assertEqual(kwargs["messages"][1:], [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_ab", "type": "function",
                 "function": {"name": "meteo", "arguments": {"ville": "Lyon"}}}]},
            {"role": "tool", "content": "18 °C, soleil", "tool_call_id": "call_ab", "name": "meteo"},
            {"role": "tool", "content": "midi", "tool_call_id": "inconnu", "name": "heure"}])

    def test_invalid_tool_history_is_refused(self):
        def history(call=None, tool=None):
            call = call or {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            return {"messages": [{"role": "user", "content": "x"},
                                 {"role": "assistant", "content": None, "tool_calls": [call]},
                                 tool or {"role": "tool", "tool_call_id": "c1", "content": "42"}]}
        bad_json = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{pas"}}
        self.assertRefused(history(bad_json), "messages[1].tool_calls[0].function.arguments")
        array = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "[1]"}}
        self.assertRefused(history(array), "messages[1].tool_calls[0].function.arguments")
        self.assertRefused(history({"type": "function", "function": {"name": "f"}}), "messages[1].tool_calls[0]")
        self.assertRefused(history(tool={"role": "tool", "content": "42"}), "messages[2].tool_call_id")
        legacy = {"messages": [{"role": "assistant", "content": None, "function_call": {"name": "f"}}]}
        self.assertRefused(legacy, "messages[0].function_call")

    def test_tool_choice(self):
        self.assertEqual(translate_request(body(tools=[METEO], tool_choice="auto"), DEFAULTS)["tools"], [METEO])
        self.assertIsNone(translate_request(body(tools=[METEO], tool_choice="none"), DEFAULTS)["tools"])
        self.assertIsNone(translate_request(body(tools=[]), DEFAULTS)["tools"])
        for choice in ("required", {"type": "function", "function": {"name": "meteo"}}):
            with self.subTest(choice=choice):
                error = self.assertRefused(body(tools=[METEO], tool_choice=choice), "tool_choice")
                self.assertIn("décodage contraint", error.message)

    def test_invalid_tools_are_refused(self):
        function = METEO["function"]
        cases = {"tools": ({"tools": {"meteo": 1}}),
                 "tools[0]": {"tools": [{"type": "retrieval"}]},
                 "tools[0].function.name": {"tools": [{"type": "function", "function": {"name": "mé téo"}}]},
                 "tools[0].function.parameters": {"tools": [{"type": "function", "function": {
                     "name": "f", "parameters": "objet"}}]},
                 "tools[1].function.name": {"tools": [METEO, {"type": "function", "function": function}]},
                 "parallel_tool_calls": {"parallel_tool_calls": "oui"}}
        for param, extra in cases.items():
            with self.subTest(param=param):
                self.assertRefused(body(**extra), param)

    def test_default_budget_follows_effort_and_fits_the_prompt(self):
        defaults = {**DEFAULTS, "max_tokens": {"disabled": 300, "low": 400, "medium": 400, "high": 800}}
        kwargs = translate_request(body(reasoning_effort="high"), defaults)
        self.assertEqual((kwargs["max_tokens"], kwargs["fit_budget"]), (800, True))
        kwargs = translate_request(body(reasoning_effort="none"), defaults)
        self.assertEqual(kwargs["max_tokens"], 300)
        kwargs = translate_request(body(reasoning_effort="high", max_tokens=100), defaults)
        self.assertEqual((kwargs["max_tokens"], kwargs["fit_budget"]), (100, False))

    def test_max_tokens_priority_and_limits(self):
        self.assertEqual(translate_request(body(max_tokens=100), DEFAULTS)["max_tokens"], 100)
        both = body(max_tokens=100, max_completion_tokens=200)
        self.assertEqual(translate_request(both, DEFAULTS)["max_tokens"], 200)
        self.assertRefused(body(max_tokens=4096), "max_tokens")
        self.assertRefused(body(max_completion_tokens=0), "max_completion_tokens")
        self.assertRefused(body(max_tokens=True), "max_tokens")

    def test_reasoning_effort_mapping(self):
        for given, expected in (("low", "low"), ("medium", "medium"), ("high", "high"),
                                ("none", "disabled"), ("minimal", "disabled")):
            with self.subTest(given=given):
                kwargs = translate_request(body(reasoning_effort=given), DEFAULTS)
                self.assertEqual(kwargs["reasoning_effort"], expected)
        self.assertRefused(body(reasoning_effort="max"), "reasoning_effort")

    def test_sampling_values_are_validated(self):
        kwargs = translate_request(body(temperature=0, top_p=1, top_k=0, seed=3), DEFAULTS)
        self.assertEqual((kwargs["temperature"], kwargs["top_p"], kwargs["top_k"], kwargs["seed"]),
                         (0.0, 1.0, 0, 3))
        self.assertRefused(body(temperature=-0.1), "temperature")
        self.assertRefused(body(top_p=0), "top_p")
        self.assertRefused(body(top_k=-1), "top_k")
        self.assertRefused(body(seed="1"), "seed")

    def test_reasoning_effort_requires_a_string(self):
        for value in ([], {}, True, 3):
            with self.subTest(value=value):
                self.assertRefused(body(reasoning_effort=value), "reasoning_effort")

    def test_unsupported_options_are_refused(self):
        cases = {"n": 2, "logprobs": True, "top_logprobs": 2, "presence_penalty": 0.5,
                 "frequency_penalty": -1, "stream": "yes",
                 "response_format": {"type": "json_object"}}
        for key, value in cases.items():
            with self.subTest(key=key):
                self.assertRefused(body(**{key: value}), key)
        for key in ("functions", "function_call"):
            with self.subTest(key=key):
                error = self.assertRefused(body(**{key: [{"name": "f"}]}), key)
                self.assertIn("tools", error.message)

    def test_harmless_options_are_ignored(self):
        request = body(user="u", metadata={"a": 1}, presence_penalty=0, frequency_penalty=0,
                       parallel_tool_calls=True, store=False, n=1, logprobs=False,
                       response_format={"type": "text"}, stream=False)
        self.assertEqual(translate_request(request, DEFAULTS)["max_tokens"], 512)


class StopFilterTests(unittest.TestCase):
    def test_stop_split_across_deltas(self):
        stop = StopFilter(["FIN."])
        out = stop.feed("Bonjour F") + stop.feed("IN. caché")
        self.assertEqual(out, "Bonjour ")
        self.assertTrue(stop.stopped)

    def test_partial_match_is_released_at_flush(self):
        stop = StopFilter(["FIN."])
        out = stop.feed("Bonjour FI") + stop.flush()
        self.assertEqual(out, "Bonjour FI")
        self.assertFalse(stop.stopped)


class ServerTests(unittest.TestCase):
    def serve(self, engine, **options):
        server = make_server(engine, port=0, defaults=DEFAULTS, **options)
        self.server = server
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        stderr = io.StringIO()
        redirect = contextlib.redirect_stderr(stderr)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        self.base = f"http://127.0.0.1:{server.server_address[1]}"
        return stderr

    def request(self, path, payload=None, headers=None, raw=None):
        data = raw if raw is not None else (None if payload is None else json.dumps(payload).encode())
        request = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.headers, response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            return error.code, error.headers, error.read().decode("utf-8")

    def wait_for_log(self, stderr, text):
        # The response body can arrive before the handler's finally block logs it.
        deadline = time.monotonic() + 5
        while text not in stderr.getvalue() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIn(text, stderr.getvalue())

    def test_host_and_origin_trust_boundary(self):
        engine = FakeEngine()
        self.serve(engine)
        for headers in ({"Host": "attacker.example"}, {"Origin": "http://attacker.example"},
                        {"Origin": "null"}, {"Host": "localhost:1"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("/v1/chat/completions", body(), headers)[0], 403)
        self.assertEqual(engine.calls, [])
        self.assertEqual(self.request("/v1/models", headers={"Origin": self.base})[0], 200)
        self.assertEqual(self.request("/v1/models", headers={
            "Host": "localhost:" + str(self.server.server_port)})[0], 200)

    def test_plain_text_post_is_rejected(self):
        self.serve(FakeEngine())
        request = urllib.request.Request(self.base + "/v1/chat/completions",
                                        data=json.dumps(body()).encode(),
                                        headers={"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(error.exception.code, 415)
        error.exception.read()
        error.exception.close()

    def test_nonfinite_sampling_is_rejected_before_engine(self):
        engine = FakeEngine()
        self.serve(engine)
        for value in (float("nan"), float("inf"), -float("inf"), 10 ** 400):
            with self.subTest(value=str(value)):
                self.assertEqual(self.request("/v1/chat/completions", body(temperature=value))[0], 400)
                with self.assertRaises(RequestError):
                    translate_request(body(temperature=value), DEFAULTS)
        raw = json.dumps(body(temperature=1)).replace('"temperature": 1', '"temperature": 1e999').encode()
        self.assertEqual(self.request("/v1/chat/completions", raw=raw)[0], 400)
        self.assertEqual(engine.calls, [])

    def test_logs_exclude_queries_and_untrusted_paths(self):
        stderr = self.serve(FakeEngine())
        self.request("/v1/models?private=SECRET")
        self.request("/PRIVATE%1B[31m?private=SECRET")
        self.wait_for_log(stderr, "GET <unknown> 404")
        log = stderr.getvalue()
        self.assertIn("GET /v1/models 200", log)
        self.assertIn("GET <unknown> 404", log)
        self.assertNotIn("SECRET", log)
        self.assertNotIn("PRIVATE", log)
        with socket.create_connection(self.server.server_address, timeout=2) as client:
            client.sendall((f"GET /v1/models?private=\x1b[31mSECRET HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{self.server.server_port}\r\n\r\n").encode())
            while client.recv(4096):
                pass
        self.assertNotIn("\x1b", stderr.getvalue())
        self.assertNotIn("SECRET", stderr.getvalue())

    def test_generation_queue_has_capacity_and_deadline(self):
        engine = FakeEngine()
        self.serve(engine, generation_capacity=1, generation_wait=0.05)
        self.server.generation_slots.acquire()
        try:
            self.assertEqual(self.request("/v1/chat/completions", body())[0], 503)
        finally:
            self.server.generation_slots.release()
        self.server.generation_lock.acquire()
        try:
            self.assertEqual(self.request("/v1/chat/completions", body())[0], 503)
            self.assertEqual(engine.calls, [])
            self.assertEqual(self.request("/v1/models")[0], 200)
        finally:
            self.server.generation_lock.release()
        self.assertEqual(self.request("/v1/chat/completions", body())[0], 200)

    def test_slow_headers_and_bodies_release_connection_slots(self):
        engine = FakeEngine()
        self.serve(engine, max_connections=1, socket_timeout=0.15, api_key="secret")
        for partial in (b"GET /v1/models HTTP/1.1\r\n",
                        (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{self.server.server_port}\r\n"
                         "Authorization: Bearer secret\r\nContent-Type: application/json\r\n"
                         "Content-Length: 200\r\n\r\n{").encode()):
            with socket.create_connection(self.server.server_address, timeout=2) as client:
                client.sendall(partial)
                self.assertEqual(client.recv(1024), b"")
            deadline = time.monotonic() + 2
            while not self.server.connection_slots.acquire(blocking=False):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.01)
            self.server.connection_slots.release()
        self.assertEqual(engine.calls, [])
        self.assertEqual(self.request("/v1/models", headers={"Authorization": "Bearer secret"})[0], 200)

    def test_connection_limit_closes_excess_connections(self):
        self.serve(FakeEngine(), max_connections=1)
        self.server.connection_slots.acquire()
        try:
            with socket.create_connection(self.server.server_address, timeout=2) as client:
                self.assertEqual(client.recv(1024), b"")
        finally:
            self.server.connection_slots.release()
        self.assertEqual(self.request("/v1/models")[0], 200)

    def test_models_lists_opinel(self):
        self.serve(FakeEngine())
        status, _, text = self.request("/v1/models")
        self.assertEqual(status, 200)
        model = json.loads(text)["data"][0]
        self.assertEqual((model["id"], model["object"], model["owned_by"]),
                         ("opinel-n8", "model", "opinel"))

    def test_non_stream_completion(self):
        engine = FakeEngine()
        stderr = self.serve(engine)
        status, _, text = self.request("/v1/chat/completions", body())
        self.assertEqual(status, 200)
        reply = json.loads(text)
        self.assertTrue(reply["id"].startswith("chatcmpl-"))
        self.assertEqual(reply["object"], "chat.completion")
        self.assertEqual(reply["model"], "opinel-n8")
        self.assertEqual(reply["choices"][0]["message"], {
            "role": "assistant", "content": "Bonjour, été !",
            "reasoning_content": "Je réfléchis un peu."})
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.assertEqual(reply["usage"], {"prompt_tokens": 7, "completion_tokens": 4,
                                          "total_tokens": 11})
        self.assertEqual(engine.calls[0]["max_tokens"], 512)
        self.wait_for_log(stderr, "POST /v1/chat/completions 200 7+4 tokens")

    def test_stream_events_arrive_in_order(self):
        self.serve(FakeEngine(finish_reason="length"))
        payload = body(stream=True, stream_options={"include_usage": True})
        status, headers, text = self.request("/v1/chat/completions", payload)
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/event-stream"))
        events = [line[len("data: "):] for line in text.split("\n\n") if line]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        deltas = [c["choices"][0]["delta"] for c in chunks[:-1]]
        self.assertEqual(deltas, [{"role": "assistant"},
                                  {"reasoning_content": "Je réfléchis"},
                                  {"reasoning_content": " un peu."},
                                  {"content": "Bonjour"}, {"content": ", été !"}, {}])
        self.assertEqual([c["choices"][0]["finish_reason"] for c in chunks[:-1]],
                         [None] * 5 + ["length"])
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 11)

    def test_stream_without_usage_ends_with_finish_chunk(self):
        self.serve(FakeEngine())
        _, _, text = self.request("/v1/chat/completions", body(stream=True))
        events = [line for line in text.split("\n\n") if line]
        self.assertEqual(events[-1], "data: [DONE]")
        self.assertEqual(json.loads(events[-2][6:])["choices"][0]["finish_reason"], "stop")

    def test_stop_across_two_deltas_closes_turn(self):
        events = [("content", "Un, deux, ST"), ("content", "OP trois"), ("content", "quatre")]
        engine = FakeEngine(events=events, finish_reason="length")
        self.serve(engine)
        _, _, text = self.request("/v1/chat/completions", body(stop=["STOP"]))
        choice = json.loads(text)["choices"][0]
        self.assertEqual(choice["message"]["content"], "Un, deux, ")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertTrue(engine.turns[0].closed)
        self.assertEqual(engine.turns[0].completion_tokens, 2)

        _, _, text = self.request("/v1/chat/completions", body(stop="STOP", stream=True))
        chunks = [json.loads(e[6:]) for e in text.split("\n\n") if e and e != "data: [DONE]"]
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertEqual(content, "Un, deux, ")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_tool_calls_without_streaming(self):
        engine = FakeEngine(events=TOOL_SCRIPT)
        self.serve(engine)
        status, _, text = self.request("/v1/chat/completions", body(tools=[METEO]))
        self.assertEqual(status, 200)
        choice = json.loads(text)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        message = choice["message"]
        self.assertIsNone(message["content"])
        self.assertEqual(message["reasoning_content"], "Il faut la météo.")
        calls = message["tool_calls"]
        self.assertEqual([(c["type"], c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in calls],
                         [("function", "meteo", {"ville": "Lyon"}), ("function", "meteo", {"ville": "Paris"})])
        ids = [c["id"] for c in calls]
        self.assertTrue(all(i.startswith("call_") and len(i) == 29 for i in ids))
        self.assertEqual(len(set(ids)), 2)
        self.assertNotIn("index", calls[0])
        self.assertEqual(engine.calls[0]["tools"], [METEO])

        _, _, text = self.request("/v1/chat/completions", body(tools=[METEO], parallel_tool_calls=False))
        self.assertEqual(len(json.loads(text)["choices"][0]["message"]["tool_calls"]), 1)

    def test_tool_calls_stream_as_one_delta(self):
        self.serve(FakeEngine(events=TOOL_SCRIPT))
        _, _, text = self.request("/v1/chat/completions", body(tools=[METEO], stream=True))
        chunks = [json.loads(e[6:]) for e in text.split("\n\n") if e and e != "data: [DONE]"]
        deltas = [c["choices"][0]["delta"] for c in chunks]
        with_calls = [d for d in deltas if "tool_calls" in d]
        self.assertEqual(len(with_calls), 1)
        calls = with_calls[0]["tool_calls"]
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"ville": "Paris"})
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_api_key_is_required(self):
        self.serve(FakeEngine(), api_key="secret")
        status, _, text = self.request("/v1/models")
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(text)["error"]["code"], "invalid_api_key")
        status, _, _ = self.request("/v1/models", headers={"Authorization": "Bearer faux"})
        self.assertEqual(status, 401)
        status, _, _ = self.request("/v1/models", headers={"Authorization": "Bearer secret"})
        self.assertEqual(status, 200)

    def test_unknown_route_and_invalid_json(self):
        self.serve(FakeEngine())
        status, _, text = self.request("/v1/embeddings", {"input": "x"})
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(text)["error"]["type"], "invalid_request_error")
        status, _, text = self.request("/v1/chat/completions", raw=b"{pas du json")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(text)["error"]["message"], "Corps JSON invalide.")

    def raw_post(self, content_length, data=b""):
        host, port = self.base[len("http://"):].split(":")
        with socket.create_connection((host, int(port)), timeout=10) as client:
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\n"
                           + f"Host: 127.0.0.1:{port}\r\n".encode()
                           + f"Content-Type: application/json\r\nContent-Length: {content_length}\r\n\r\n".encode() + data)
            reply = b""
            while chunk := client.recv(4096):
                reply += chunk
        head, _, payload = reply.partition(b"\r\n\r\n")
        return int(head.split()[1]), json.loads(payload)

    def test_invalid_or_oversized_content_length_is_refused(self):
        engine = FakeEngine()
        self.serve(engine)
        for length in ("-5", "abc"):
            with self.subTest(length=length):
                status, reply = self.raw_post(length, b"{}")
                self.assertEqual(status, 400)
                self.assertIn("Content-Length", reply["error"]["message"])
        status, reply = self.raw_post(MAX_BODY_BYTES + 1)
        self.assertEqual(status, 413)
        self.assertEqual(engine.calls, [])

    def test_refused_option_is_an_openai_error(self):
        engine = FakeEngine()
        self.serve(engine)
        status, _, text = self.request("/v1/chat/completions", body(n=3))
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(text)["error"]["param"], "n")
        self.assertEqual(engine.calls, [])

    def test_context_length_error(self):
        self.serve(FakeEngine(error=ContextLengthError("Prompt trop long : 9000 tokens.")))
        status, _, text = self.request("/v1/chat/completions", body(stream=True))
        self.assertEqual(status, 400)
        error = json.loads(text)["error"]
        self.assertEqual(error["code"], "context_length_exceeded")
        self.assertEqual(error["message"], "Prompt trop long : 9000 tokens.")

    def test_engine_failure_is_a_server_error(self):
        self.serve(FakeEngine(error=RuntimeError("boom")))
        status, _, text = self.request("/v1/chat/completions", body())
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(text)["error"]["type"], "server_error")

    def test_invalid_reasoning_effort_is_a_client_error(self):
        engine = FakeEngine()
        self.serve(engine)
        for value in ([], {}, True, 3):
            with self.subTest(value=value):
                status, _, text = self.request("/v1/chat/completions", body(reasoning_effort=value))
                self.assertEqual(status, 400)
                error = json.loads(text)["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertEqual(error["param"], "reasoning_effort")
        self.assertEqual(engine.calls, [])

    def test_iteration_failure_sends_sse_error_and_releases_lock(self):
        engine = FakeEngine()
        stderr = self.serve(engine)
        for prefix in ([], [("content", "Début")]):
            with self.subTest(prefix=prefix):
                def failing_events():
                    yield from prefix
                    raise RuntimeError("private engine failure")

                engine.events = failing_events()
                status, headers, text = self.request(
                    "/v1/chat/completions", body(stream=True, stream_options={"include_usage": True}))
                self.assertEqual(status, 200)
                self.assertTrue(headers["Content-Type"].startswith("text/event-stream"))
                events = [json.loads(e[6:]) for e in text.split("\n\n") if e]
                self.assertEqual(events[-1], {"error": {
                    "message": "Erreur interne du serveur.", "type": "server_error",
                    "param": None, "code": None}})
                self.assertEqual(len(events), len(prefix) + 2)  # role, content, error
                self.assertNotIn("private engine failure", text)
                self.assertTrue(engine.turns[-1].closed)
                self.assertEqual(engine.active, 0)
                self.assertIn("private engine failure", stderr.getvalue())

                engine.events = SCRIPT
                status, _, _ = self.request("/v1/chat/completions", body())
                self.assertEqual(status, 200)

    def test_client_disconnect_closes_turn_and_releases_lock(self):
        engine = FakeEngine(events=[("content", "mot ")] * 200, delay=0.01)
        self.serve(engine)
        data = json.dumps(body(stream=True)).encode()
        host, port = self.base[len("http://"):].split(":")
        with socket.create_connection((host, int(port)), timeout=10) as client:
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\n"
                           + f"Host: 127.0.0.1:{port}\r\n".encode()
                          + b"Content-Type: application/json\r\n"
                          + f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
            self.assertIn(b"200", client.recv(64))
        deadline = time.monotonic() + 5
        while not (engine.turns and engine.turns[0].closed) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(engine.turns[0].closed)
        self.assertLess(engine.turns[0].completion_tokens, 200)
        status, _, _ = self.request("/v1/chat/completions", body())
        self.assertEqual(status, 200)

    def test_lock_serializes_concurrent_generations(self):
        engine = FakeEngine(delay=0.02)
        self.serve(engine)
        results = []

        def call(stream):
            results.append(self.request("/v1/chat/completions", body(stream=stream))[0])

        threads = [threading.Thread(target=call, args=(i % 2 == 0,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results, [200] * 4)
        self.assertEqual(len(engine.calls), 4)
        self.assertEqual(engine.max_active, 1)


class ExposureWarningTests(unittest.TestCase):
    def test_warns_only_beyond_loopback_without_key(self):
        for host in ("127.0.0.1", "localhost", "::1"):
            self.assertIsNone(exposure_warning(host, None))
        self.assertIsNone(exposure_warning("0.0.0.0", "secret"))
        self.assertIn("0.0.0.0", exposure_warning("0.0.0.0", None))
        self.assertIn("--api-key", exposure_warning("192.168.1.10", ""))


if __name__ == "__main__":
    unittest.main()
