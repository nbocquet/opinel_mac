"""Streaming split of Olala's output channels: analysis, final and tools.

The generation prompt opens the ``analysis`` channel, so the decoded text reads
``reasoning<|channel_end|><|channel_start|>final<|content|>answer<|channel_end|>``
and, when tools were offered, ``<|channel_start|>tools<|content|><toolcalls>…</toolcalls><|channel_end|>``.
Decoded deltas may split a protocol token anywhere: the parser holds back the
shortest suffix that could still start one.
"""

import json
import re

CHANNEL_START = "<|channel_start|>"
CONTENT = "<|content|>"
CHANNEL_END = "<|channel_end|>"
KINDS = {"analysis": "reasoning", "final": "content", "tools": "tools"}
# Longest protocol token; a "<|" not closed by "|>" within this span is plain text.
MAX_TOKEN = 32


class ChannelParser:
    """Feed decoded deltas, get ``(kind, text)`` events.

    kind is ``reasoning`` or ``content`` (streamed as it arrives), or ``tools``
    (the whole channel, emitted once at its ``<|channel_end|>``). Text outside
    a known channel, and every protocol token, is dropped.
    ``stop_after`` discards the remainder of a feed once that channel closes.
    """

    def __init__(self, channel="analysis", stop_after=None):
        self.channel = channel  # None between channels
        self.stop_after = stop_after
        self.pending = ""
        self.tools = ""
        self.ended = set()  # channels closed by <|channel_end|>

    def feed(self, text):
        self.pending += text
        events = []
        while self.pending:
            start = self.pending.find("<|")
            if start < 0:
                hold = 1 if self.pending.endswith("<") else 0
                self._emit(self.pending[:len(self.pending) - hold], events)
                self.pending = self.pending[len(self.pending) - hold:]
                break
            if start:
                self._emit(self.pending[:start], events)
                self.pending = self.pending[start:]
            end = self.pending.find("|>", 2)
            if end < 0 or end > MAX_TOKEN:
                if end < 0 and len(self.pending) <= MAX_TOKEN:
                    break  # maybe a token still arriving
                self._emit("<|", events)
                self.pending = self.pending[2:]
                continue
            token = self.pending[:end + 2]
            if token == CHANNEL_START:
                position = self.pending.find(CONTENT, len(token))
                if position < 0:
                    if len(self.pending) <= len(token) + MAX_TOKEN:
                        break  # channel name still arriving
                    self.channel = None
                    self.pending = self.pending[len(token):]
                    continue
                self.channel = self.pending[len(token):position].strip()
                self.pending = self.pending[position + len(CONTENT):]
                continue
            if token == CHANNEL_END:
                channel = self.channel
                self._close(events)
                if self.stop_after is not None and channel == self.stop_after:
                    self.pending = ""
                    break
            else:
                self.channel = None  # <|im_end|>, <|endoftext|>…
            self.pending = self.pending[len(token):]
        return events

    def close(self):
        """Flush what is held back at the end of the generation."""
        events = []
        self._emit(self.pending, events)
        self.pending = ""
        return events

    def _emit(self, text, events):
        if not text or self.channel is None:
            return
        kind = KINDS.get(self.channel)
        if kind == "tools":
            self.tools += text
        elif kind:
            events.append((kind, text))

    def _close(self, events):
        if self.channel is not None:
            self.ended.add(self.channel)
            if self.channel == "tools":
                events.append(("tools", self.tools))
                self.tools = ""
        self.channel = None


def split_channels(text, channel="analysis"):
    """Whole-text version: {"reasoning", "content", "tools" (list of XML), "ended" (set)}."""
    parser = ChannelParser(channel)
    parts = {"reasoning": [], "content": [], "tools": []}
    for kind, value in parser.feed(text) + parser.close():
        parts[kind].append(value)
    return {"reasoning": "".join(parts["reasoning"]), "content": "".join(parts["content"]),
            "tools": parts["tools"], "ended": parser.ended}


CALL = re.compile(
    r"<call\s+id\s*=\s*\"([^\"]*)\"\s*>\s*<name>\s*([^<>]*?)\s*</name>\s*<arguments>(.*?)</arguments>\s*</call>",
    re.DOTALL,
)


def parse_tool_calls(xml):
    """``<toolcalls><call id=…><name>…</name><arguments>{json}</arguments></call>…`` ->
    [{"id", "name", "arguments" (JSON string)}]. Reject incomplete batches.

    Arguments remain raw JSON: XML parsers would reject literal ``&`` or ``<``
    in JSON strings emitted by the model.
    """
    xml = xml.strip()
    if xml.startswith("<toolcalls>"):
        if not xml.endswith("</toolcalls>"):
            raise ValueError("Canal tools mal formé : balise toolcalls non fermée.")
        xml = xml[len("<toolcalls>"):-len("</toolcalls>")]
    calls = []
    position = 0
    for match in CALL.finditer(xml):
        if xml[position:match.start()].strip():
            raise ValueError("Canal tools mal formé : appel d'outil illisible.")
        position = match.end()
        call_id, name, arguments = match.groups()
        try:
            value = json.loads(arguments.strip() or "{}")
        except json.JSONDecodeError as error:
            raise ValueError(f"Arguments JSON invalides pour l'outil {name!r} : {error}") from error
        if not isinstance(value, dict):
            raise ValueError(f"Les arguments de l'outil {name!r} doivent être un objet JSON.")
        if not name:
            raise ValueError("Appel d'outil sans nom.")
        calls.append({"id": call_id, "name": name, "arguments": json.dumps(value, ensure_ascii=False)})
    if xml[position:].strip():
        raise ValueError("Canal tools mal formé : appel d'outil illisible.")
    if not calls:
        raise ValueError("Canal tools sans appel d'outil lisible.")
    return calls
