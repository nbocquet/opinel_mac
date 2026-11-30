"""OpenAI-compatible HTTP layer for Opinel N°8 (issues #14, #15), standard library only.

The server never touches MLX: it drives an engine that follows this contract.

    class Engine:  # protocol, implemented by an MLX adapter
        model_id: str  # "opinel-n8"
        def start(self, messages, *, tools=None, reasoning_effort, max_tokens,
                  temperature, top_p, top_k, seed=None, fit_budget=False) -> Turn:
            '''messages: list of normalized dicts (role developer/user/
            assistant/tool, content str); an assistant message may carry
            "tool_calls" ([{"id", "type", "function": {"name", "arguments"
            (decoded JSON)}}]), a tool message "tool_call_id" and "name".
            tools: OpenAI tool definitions, or None (none offered).
            fit_budget: the client gave no limit, so
            max_tokens is a ceiling shrunk to the room the prompt leaves.
            Raises ContextLengthError (defined here) when the prompt does not
            fit in the context window.'''

    class Turn:
        prompt_tokens: int
        completion_tokens: int     # updated while iterating
        finish_reason: str | None  # "stop" or "length", set when iteration ends
        def __iter__(self): ...    # yields (kind, payload): "reasoning" (str),
                                   # "content" (str), "tool_calls" (list of
                                   # {"id", "name", "arguments" (JSON str)})
        def close(self): ...       # stops generation (client gone, stop hit)

Only one generation runs at a time (single GPU): a global lock serializes
``engine.start`` and the whole iteration of the turn; at most three requests
wait for up to 30 seconds.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import re
import sys
import threading
import time
import uuid
from urllib.parse import urlsplit

# Mirrors CHAT_SAMPLING in opinel_mac.py; the launcher passes its own values.
# "max_tokens" is an int or a dict keyed by translated effort (low, medium, high, disabled).
DEFAULT_SETTINGS = {
    "temperature": 0.8,
    "top_p": 0.9,
    "top_k": 40,
    "reasoning_effort": "low",
    "max_tokens": 4096,
    "max_tokens_limit": 16384,
}
ROLES = ("system", "developer", "user", "assistant", "tool")
EFFORTS = {"low": "low", "medium": "medium", "high": "high",
           "none": "disabled", "minimal": "disabled"}
LEGACY_FUNCTIONS = "« functions » / « function_call » sont obsolètes : utiliser « tools » et « tool_choice »."
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
MAX_BODY_BYTES = 16 * 1024 * 1024  # far above any prompt that fits in the context window
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


class ContextLengthError(ValueError):
    """The prompt does not fit in the model's context window."""


class RequestError(Exception):
    """A client error rendered as an OpenAI error object."""

    def __init__(self, message, param=None, code=None, status=400,
                 error_type="invalid_request_error"):
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code
        self.status = status
        self.error_type = error_type

    def payload(self):
        return {"error": {"message": self.message, "type": self.error_type,
                          "param": self.param, "code": self.code}}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _text_content(content, index, role):
    """Flattens a message content (str or list of text parts) to a string."""
    param = f"messages[{index}].content"
    if content is None:
        if role == "assistant":
            return ""
        raise RequestError(f"Le message {index} n'a pas de contenu.", param)
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError(f"Contenu du message {index} invalide : texte ou liste de parts attendu.", param)
    texts = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind != "text" or not isinstance(part.get("text"), str):
            raise RequestError(f"Part de type {kind!r} non prise en charge : seul le texte est accepté.", param)
        texts.append(part["text"])
    return "".join(texts)


def _incoming_tool_calls(raw, index):
    """An assistant message's tool_calls, arguments decoded for the template (it renders them as JSON)."""
    param = f"messages[{index}].tool_calls"
    if not isinstance(raw, list):
        raise RequestError("« tool_calls » doit être une liste.", param)
    calls = []
    for position, call in enumerate(raw):
        where = f"{param}[{position}]"
        function = call.get("function") if isinstance(call, dict) else None
        if (not isinstance(call, dict) or call.get("type", "function") != "function"
                or not isinstance(function, dict) or not isinstance(call.get("id"), str) or not call["id"]
                or not isinstance(function.get("name"), str) or not function["name"]):
            raise RequestError("Appel d'outil invalide : id, type function et function.name attendus.", where)
        arguments = function.get("arguments", "{}")
        try:
            arguments = json.loads(arguments) if isinstance(arguments, str) else None
        except json.JSONDecodeError:
            arguments = None
        if not isinstance(arguments, dict):
            raise RequestError("« function.arguments » doit être un objet JSON encodé en chaîne.",
                               f"{where}.function.arguments")
        calls.append({"id": call["id"], "type": "function",
                      "function": {"name": function["name"], "arguments": arguments}})
    return calls


def _messages(raw, instructions):
    if not isinstance(raw, list) or not raw:
        raise RequestError("« messages » doit être une liste non vide.", "messages")
    developer, messages = [], []
    call_names = {}  # tool_call id -> function name, to label tool results
    for index, message in enumerate(raw):
        if not isinstance(message, dict):
            raise RequestError(f"Le message {index} doit être un objet.", f"messages[{index}]")
        role = message.get("role")
        if role not in ROLES:
            raise RequestError(f"Rôle {role!r} inconnu (attendus : {', '.join(ROLES)}).", f"messages[{index}].role")
        if message.get("function_call"):
            raise RequestError(LEGACY_FUNCTIONS, f"messages[{index}].function_call")
        text = _text_content(message.get("content"), index, role)
        if role in ("system", "developer"):
            if messages:
                raise RequestError("Les messages system/developer ne sont acceptés qu'en tête de conversation.",
                                   f"messages[{index}].role")
            developer.append(text)
            continue
        normalized = {"role": role, "content": text}
        if role == "assistant" and message.get("tool_calls"):
            normalized["tool_calls"] = _incoming_tool_calls(message["tool_calls"], index)
            call_names.update((call["id"], call["function"]["name"]) for call in normalized["tool_calls"])
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise RequestError("Un message tool doit porter « tool_call_id ».",
                                   f"messages[{index}].tool_call_id")
            normalized["tool_call_id"] = call_id
            name = message.get("name") if isinstance(message.get("name"), str) else call_names.get(call_id)
            if name:
                normalized["name"] = name
        messages.append(normalized)
    if instructions:
        developer.insert(0, instructions)
    if developer:
        messages.insert(0, {"role": "developer", "content": "\n\n".join(developer)})
    return messages


def _refuse_unsupported(body):
    if body.get("n") is not None and (not _is_int(body["n"]) or body["n"] != 1):
        raise RequestError("Une seule réponse par requête : « n » doit valoir 1.", "n")
    if body.get("logprobs"):
        raise RequestError("« logprobs » n'est pas pris en charge.", "logprobs")
    if body.get("top_logprobs") is not None:
        raise RequestError("« top_logprobs » n'est pas pris en charge.", "top_logprobs")
    response_format = body.get("response_format")
    if response_format is not None and (not isinstance(response_format, dict)
                                        or response_format.get("type") != "text"):
        raise RequestError("Seul « response_format » de type text est pris en charge.", "response_format")
    for key in ("functions", "function_call"):
        if body.get(key):
            raise RequestError(LEGACY_FUNCTIONS, key)
    for key in ("presence_penalty", "frequency_penalty"):
        value = body.get(key)
        if value is not None and (not _is_number(value) or value != 0):
            raise RequestError(f"« {key} » non nul n'est pas pris en charge.", key)
    if body.get("stream") is not None and not isinstance(body["stream"], bool):
        raise RequestError("« stream » doit être un booléen.", "stream")


def _tools(body):
    """The tool definitions for the template, or None when none is offered (or tool_choice is none)."""
    choice = body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise RequestError("« tool_choice » : auto ou none seulement ; required ou un outil imposé demanderait "
                           "un décodage contraint, non pris en charge.", "tool_choice")
    if body.get("parallel_tool_calls") is not None and not isinstance(body["parallel_tool_calls"], bool):
        raise RequestError("« parallel_tool_calls » doit être un booléen.", "parallel_tool_calls")
    tools = body.get("tools")
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise RequestError("« tools » doit être une liste.", "tools")
    names = set()
    for index, tool in enumerate(tools):
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(function, dict):
            raise RequestError("Outil invalide : {\"type\": \"function\", \"function\": {…}} attendu.",
                               f"tools[{index}]")
        name = function.get("name")
        if not isinstance(name, str) or not TOOL_NAME.fullmatch(name):
            raise RequestError("Nom d'outil invalide : 1 à 64 caractères parmi a-z, A-Z, 0-9, _ et -.",
                               f"tools[{index}].function.name")
        if name in names:
            raise RequestError(f"Outil {name!r} déclaré deux fois.", f"tools[{index}].function.name")
        names.add(name)
        if function.get("description") is not None and not isinstance(function["description"], str):
            raise RequestError("« description » doit être une chaîne.", f"tools[{index}].function.description")
        if function.get("parameters") is not None and not isinstance(function["parameters"], dict):
            raise RequestError("« parameters » doit être un schéma JSON (objet).",
                               f"tools[{index}].function.parameters")
    return tools if tools and choice != "none" else None


def _sampling(body, defaults):
    def pick(key):
        value = body.get(key)
        return defaults[key] if value is None else value

    temperature, top_p, top_k = pick("temperature"), pick("top_p"), pick("top_k")
    if not _is_number(temperature) or temperature < 0:
        raise RequestError("« temperature » doit être un nombre ≥ 0.", "temperature")
    if not _is_number(top_p) or not 0 < top_p <= 1:
        raise RequestError("« top_p » doit être dans ]0, 1].", "top_p")
    if not _is_int(top_k) or top_k < 0:
        raise RequestError("« top_k » doit être un entier ≥ 0.", "top_k")
    seed = body.get("seed")
    if seed is not None and not _is_int(seed):
        raise RequestError("« seed » doit être un entier.", "seed")
    return {"temperature": float(temperature), "top_p": float(top_p), "top_k": top_k, "seed": seed}


def _max_tokens(body, defaults, effort):
    """Returns (max_tokens, fit_budget): fit_budget when the client set no limit."""
    limit = defaults["max_tokens_limit"]
    for key in ("max_completion_tokens", "max_tokens"):
        value = body.get(key)
        if value is None:
            continue
        if not _is_int(value) or value < 1:
            raise RequestError(f"« {key} » doit être un entier ≥ 1.", key)
        if value > limit:
            raise RequestError(f"« {key} » dépasse la limite du serveur ({limit}).", key)
        return value, False
    default = defaults["max_tokens"]
    if isinstance(default, dict):
        default = default[effort]
    return min(default, limit), True


def _reasoning_effort(body, defaults):
    value = body.get("reasoning_effort")
    if value is None:
        return defaults["reasoning_effort"]
    if not isinstance(value, str) or value not in EFFORTS:
        raise RequestError("« reasoning_effort » attendu : none, minimal, low, medium ou high.",
                           "reasoning_effort")
    return EFFORTS[value]


def translate_request(body, defaults=None, instructions=""):
    """Validates a chat completion body and returns the ``engine.start`` kwargs."""
    defaults = {**DEFAULT_SETTINGS, **(defaults or {})}
    if not isinstance(body, dict):
        raise RequestError("Le corps de la requête doit être un objet JSON.")
    _refuse_unsupported(body)
    messages = _messages(body.get("messages"), instructions)
    effort = _reasoning_effort(body, defaults)
    max_tokens, fit_budget = _max_tokens(body, defaults, effort)
    return {"messages": messages, "tools": _tools(body), "reasoning_effort": effort,
            "max_tokens": max_tokens, "fit_budget": fit_budget, **_sampling(body, defaults)}


def response_options(body):
    """Returns (stream, include_usage, stops, parallel_tool_calls) once ``translate_request`` passed."""
    stream = bool(body.get("stream"))
    options = body.get("stream_options")
    if options is not None and not isinstance(options, dict):
        raise RequestError("« stream_options » doit être un objet.", "stream_options")
    include_usage = stream and bool((options or {}).get("include_usage"))
    stop = body.get("stop")
    if stop is None:
        stops = []
    elif isinstance(stop, str):
        stops = [stop]
    elif isinstance(stop, list) and len(stop) <= 4 and all(isinstance(s, str) for s in stop):
        stops = list(stop)
    else:
        raise RequestError("« stop » doit être une chaîne ou une liste d'au plus 4 chaînes.", "stop")
    return stream, include_usage, [s for s in stops if s], body.get("parallel_tool_calls") is not False


class StopFilter:
    """Cuts streamed text at the first stop string, even across deltas."""

    def __init__(self, stops):
        self.stops = stops
        self.hold = max((len(s) for s in stops), default=1) - 1
        self.pending = ""
        self.stopped = False

    def feed(self, text):
        """Returns the text that is safe to emit; sets ``stopped`` on a match."""
        if not self.stops:
            return text
        self.pending += text
        cuts = [i for i in (self.pending.find(s) for s in self.stops) if i >= 0]
        if cuts:
            out, self.pending, self.stopped = self.pending[:min(cuts)], "", True
            return out
        if len(self.pending) <= self.hold:
            return ""
        cut = len(self.pending) - self.hold
        out, self.pending = self.pending[:cut], self.pending[cut:]
        return out

    def flush(self):
        out, self.pending = self.pending, ""
        return out


def _openai_tool_calls(calls, first_index=0, streaming=False):
    """OpenAI tool calls with server-wide unique ids: the model numbers its own calls call_1, call_2…
    in every turn, which would collide across a conversation."""
    result = []
    for index, call in enumerate(calls, first_index):
        item = {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                "function": {"name": call.get("name"), "arguments": call.get("arguments", "{}")}}
        if streaming:
            item["index"] = index
        result.append(item)
    return result


def _usage(turn):
    prompt, completion = turn.prompt_tokens, turn.completion_tokens
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


class OpenAIHandler(BaseHTTPRequestHandler):
    server_version = "Opinel"

    def setup(self):
        self.request.settimeout(self.server.socket_timeout)
        super().setup()
        self._began = time.monotonic()
        self._status = None
        self._tokens = None

    def log_message(self, format, *args):
        """Silences the default verbose access log (see ``_log``)."""

    def send_response(self, code, message=None):
        self._status = code
        super().send_response(code, message)

    def _log(self):
        tokens = "-" if self._tokens is None else f"{self._tokens[0]}+{self._tokens[1]} tokens"
        elapsed = time.monotonic() - getattr(self, "_began", time.monotonic())
        route = self._route()
        route = route if route in ("/v1/models", "/v1/chat/completions") else "<unknown>"
        method = self.command if self.command in ("GET", "POST") else "<unknown>"
        sys.stderr.write(f"{method} {route} {self._status} {tokens} {elapsed:.2f}s\n")
        sys.stderr.flush()

    def _send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, error):
        self._send_json(error.status, error.payload())

    def _authorized(self):
        key = self.server.api_key
        return not key or self.headers.get("Authorization", "") == f"Bearer {key}"

    def _route(self):
        return self.path.split("?", 1)[0].rstrip("/")

    def _check_origin(self):
        hosts = self.headers.get_all("Host", [])
        try:
            if len(hosts) != 1 or any(c in hosts[0] for c in "/?#@\\"):
                raise ValueError
            address = urlsplit("http://" + hosts[0])
            hostname = address.hostname
            port = address.port or 80
            if port != self.server.server_port or not hostname:
                raise ValueError
            allowed = hostname in self.server.allowed_hosts
            if self.server.wildcard_bind and not allowed:
                ipaddress.ip_address(hostname)  # LAN access by literal IP, never arbitrary DNS
                allowed = True
            if not allowed:
                raise ValueError
            origins = self.headers.get_all("Origin", [])
            if origins and origins != ["http://" + hosts[0]]:
                raise ValueError
        except ValueError:
            self.close_connection = True
            raise RequestError("Hôte ou origine refusé.", status=403) from None

    def _handle(self, routes):
        self._began = time.monotonic()
        try:
            self._check_origin()
            if not self._authorized():
                raise RequestError("Clé d'API invalide ou absente.", code="invalid_api_key",
                                   status=401)
            handler = routes.get(self._route())
            if handler is None:
                raise RequestError("Route inconnue.",
                                   code="not_found", status=404)
            handler()
        except RequestError as error:
            self._send_error(error)
        except (TimeoutError, *CLIENT_GONE):
            self.close_connection = True
        except Exception as error:  # engine failure: answer 500 if still possible
            self.close_connection = True
            sys.stderr.write(f"Erreur du moteur : {error!r}\n")
            if self._status is None:
                self._send_error(RequestError("Erreur interne du serveur.", status=500,
                                              error_type="server_error"))
        finally:
            self._log()

    def do_GET(self):
        self._handle({"/v1/models": self._models})

    def do_POST(self):
        self._handle({"/v1/chat/completions": self._chat})

    def _models(self):
        engine = self.server.engine
        self._send_json(200, {"object": "list", "data": [{
            "id": engine.model_id, "object": "model", "owned_by": "opinel",
            "created": self.server.created}]})

    def _read_body(self):
        if self.headers.get_content_type() != "application/json":
            raise RequestError("Content-Type application/json requis.", status=415)
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            self.close_connection = True
            raise RequestError("En-tête Content-Length requis et unique.")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            self.close_connection = True
            raise RequestError("En-tête Content-Length invalide.")
        if length > MAX_BODY_BYTES:
            # The body is left unread: close the connection rather than parse it as a request.
            self.close_connection = True
            raise RequestError(f"Corps trop volumineux (limite : {MAX_BODY_BYTES} octets).",
                               status=413)
        try:
            def reject_constant(value):
                raise ValueError("Non-finite JSON constant")
            def finite_float(value):
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError("Non-finite JSON number")
                return number
            return json.loads(self.rfile.read(length).decode("utf-8"),
                              parse_constant=reject_constant, parse_float=finite_float)
        except (ValueError, UnicodeDecodeError):
            raise RequestError("Corps JSON invalide.") from None

    def _chat(self):
        body = self._read_body()
        kwargs = translate_request(body, self.server.defaults, self.server.instructions)
        stream, include_usage, stops, parallel = response_options(body)
        meta = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()),
                "model": self.server.engine.model_id}
        if not self.server.generation_slots.acquire(blocking=False):
            raise RequestError("File de génération pleine.", status=503)
        try:
            if not self.server.generation_lock.acquire(timeout=self.server.generation_wait):
                raise RequestError("Délai d'attente de génération dépassé.", status=503)
            try:
                self._generate(kwargs, stream, include_usage, stops, parallel, meta)
            finally:
                self.server.generation_lock.release()
        finally:
            self.server.generation_slots.release()

    def _generate(self, kwargs, stream, include_usage, stops, parallel, meta):
        try:
            turn = self.server.engine.start(**kwargs)
        except ContextLengthError as error:
            raise RequestError(str(error) or "Le prompt dépasse la fenêtre de contexte.",
                               "messages", "context_length_exceeded") from None
        finished = False
        try:
            events = self._events(turn, stops, parallel)
            if stream:
                self._stream(turn, meta, events, include_usage)
            else:
                self._complete(turn, meta, events)
            finished = True
        finally:
            if not finished:
                turn.close()
            self._tokens = (turn.prompt_tokens, turn.completion_tokens)

    def _events(self, turn, stops, parallel=True):
        """Yields (kind, payload) with stops applied; returns the finish reason.

        Without parallel_tool_calls only the first call is kept (nothing constrains the decoding)."""
        stop = StopFilter(stops)
        calls = 0
        for kind, payload in turn:
            if kind == "tool_calls":
                if not parallel:
                    payload = payload[:1] if not calls else []
                calls += len(payload)
                if payload:
                    yield kind, payload
            elif kind == "content":
                payload = stop.feed(payload)
                if payload:
                    yield kind, payload
                if stop.stopped:
                    turn.close()
                    return "stop"
            elif payload:
                yield kind, payload
        tail = stop.flush()
        if tail:
            yield "content", tail
        reason = turn.finish_reason or "stop"
        return "tool_calls" if calls and reason == "stop" else reason

    def _complete(self, turn, meta, events):
        parts = {"reasoning": [], "content": [], "tool_calls": []}
        while True:
            try:
                kind, payload = next(events)
            except StopIteration as done:
                finish_reason = done.value
                break
            if kind == "tool_calls":
                parts[kind].extend(payload)
            elif kind in parts:
                parts[kind].append(payload)
        content = "".join(parts["content"])
        message = {"role": "assistant", "content": content or (None if parts["tool_calls"] else ""),
                   "reasoning_content": "".join(parts["reasoning"]) or None}
        if parts["tool_calls"]:
            message["tool_calls"] = _openai_tool_calls(parts["tool_calls"])
        self._send_json(200, {**meta, "object": "chat.completion",
                              "choices": [{"index": 0, "message": message,
                                           "finish_reason": finish_reason}],
                              "usage": _usage(turn)})

    def _stream(self, turn, meta, events, include_usage):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(payload):
            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()

        def chunk(delta, finish_reason=None):
            send(json.dumps({**meta, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}]}, ensure_ascii=False))

        chunk({"role": "assistant"})
        keys = {"reasoning": "reasoning_content", "content": "content"}
        calls = 0
        while True:
            try:
                kind, payload = next(events)
            except StopIteration as done:
                finish_reason = done.value
                break
            except CLIENT_GONE:
                raise
            except Exception:
                # Headers are already sent: report failures inside the SSE stream.
                # Re-raise so _chat closes the turn and _handle logs the failure.
                error = RequestError("Erreur interne du serveur.", status=500,
                                     error_type="server_error")
                send(json.dumps(error.payload(), ensure_ascii=False))
                raise
            if kind == "tool_calls":
                chunk({"tool_calls": _openai_tool_calls(payload, calls, streaming=True)})
                calls += len(payload)
            elif kind in keys:
                chunk({keys[kind]: payload})
        chunk({}, finish_reason)
        if include_usage:
            send(json.dumps({**meta, "object": "chat.completion.chunk", "choices": [],
                             "usage": _usage(turn)}))
        send("[DONE]")


class BoundedHTTPServer(ThreadingHTTPServer):
    """Bound worker creation, including connections that have not authenticated yet."""
    daemon_threads = True

    def process_request(self, request, client_address):
        if not self.connection_slots.acquire(blocking=False):
            self.shutdown_request(request)  # never block the accept loop writing to a slow peer
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connection_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connection_slots.release()


def make_server(engine, host="127.0.0.1", port=8000, api_key=None, instructions="",
                defaults=None, *, socket_timeout=30, max_connections=16,
                generation_capacity=4, generation_wait=30):
    """Builds the HTTP server without serving it (port 0 picks a free port)."""
    if min(socket_timeout, max_connections, generation_capacity, generation_wait) <= 0:
        raise ValueError("Les limites du serveur doivent être positives.")
    server = BoundedHTTPServer((host, port), OpenAIHandler)
    server.socket_timeout = socket_timeout
    server.connection_slots = threading.BoundedSemaphore(max_connections)
    server.generation_slots = threading.BoundedSemaphore(generation_capacity)
    server.generation_wait = generation_wait
    server.wildcard_bind = host in ("0.0.0.0", "::")
    server.allowed_hosts = set(LOCAL_HOSTS) | {host, server.server_address[0]}
    server.engine = engine
    server.api_key = api_key or None
    server.instructions = instructions or ""
    server.defaults = {**DEFAULT_SETTINGS, **(defaults or {})}
    server.generation_lock = threading.Lock()
    server.created = int(time.time())
    return server


def exposure_warning(host, api_key):
    """Warning when the server listens beyond the loopback without an API key, else None."""
    if api_key or host in LOCAL_HOSTS:
        return None
    return (f"Attention : le serveur écoute sur {host} sans clé d'API ; toute machine qui atteint "
            "ce port peut s'en servir (--api-key ou OPINEL_API_KEY).")


def run_server(engine, host="127.0.0.1", port=8000, api_key=None, instructions="",
               defaults=None):
    """Serves the OpenAI-compatible API until Ctrl-C."""
    server = make_server(engine, host, port, api_key, instructions, defaults)
    address, bound_port = server.server_address[:2]
    warning = exposure_warning(host, server.api_key)
    if warning:
        print(warning, file=sys.stderr)
    print(f"Serveur Opinel prêt sur http://{address}:{bound_port}/v1 (Ctrl-C pour arrêter).",
          file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.", file=sys.stderr)
    finally:
        server.server_close()
