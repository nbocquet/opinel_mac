"""Opinel inference through the pinned OVH Olala MLX/Metal implementation."""

import copy
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

from opinel_mac import (FinalChannelSink, MLX_MAX_NEW_TOKENS, MODEL, ROOT,
                        COMMAND, configure_environment, final_response, __version__)


def validate_provenance(folder):
    path = Path(folder) / "OPINEL_PROVENANCE.json"
    if not path.exists():
        raise ValueError(f"Poids Opinel MLX absents : exécuter {COMMAND} convert-mlx depuis le terminal local.")
    manifest = json.loads(path.read_text())
    if (manifest.get("source_repository") != MODEL or not manifest.get("verified_tensors")
            or manifest.get("format") not in ("bf16-reference", "mlx-q8", "mlx-n8")):
        raise ValueError("Le checkpoint n'est pas un export Opinel vérifié.")
    return manifest


def default_folder():
    """Direct N8 first, then the Q8 requantization, then the BF16 reference."""
    for name in ("opinel-n8-mlx-n8", "opinel-n8-mlx-q8"):
        if (ROOT / "models" / name).exists():
            return ROOT / "models" / name
    return ROOT / "models" / "opinel-n8-mlx-bf16"


def load_mlx_model(folder, device):
    configure_environment()
    manifest = validate_provenance(folder)
    import mlx.core as mx

    if device == "cpu":
        os.environ["OLALA_MLX_REF"] = "1"
        mx.set_default_device(mx.cpu)
    else:
        if not mx.metal.is_available():
            raise RuntimeError("Metal indisponible : lancer cette commande depuis le terminal local du Mac.")
        mx.set_default_device(mx.gpu)
    from vendor.ovh_olala import register
    register()
    from mlx_lm import load

    print(f"Poids Opinel : {manifest['format']} ({Path(folder).resolve()}).", file=sys.stderr)
    model, tokenizer = load(str(Path(folder).resolve()))
    mx.eval(model.parameters())
    return model, tokenizer


def doctor_mlx():
    print(f"Opinel : {__version__}")
    for package in ("mlx", "mlx-metal", "mlx-lm"):
        try:
            print(f"{package} : {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"{package} : absent")
            return 1
    try:
        import mlx.core as mx
        print(f"Metal disponible : {mx.metal.is_available()}")
    except ImportError as error:
        print(f"MLX ne peut pas s'initialiser : {error}", file=sys.stderr)
        return 1
    return 0


class PromptTooLongError(ValueError):
    """The prompt does not fit in the context window, generation budget reserved."""


def prepare_mlx_turn(tokenizer, messages, reasoning_effort, trim_history=False,
                     context_length=8192, max_new_tokens=1024, instructions="", tools=None):
    from instructions import with_instructions

    max_input_tokens = context_length - max_new_tokens
    if max_input_tokens < 1:
        raise PromptTooLongError("Le budget de génération ne laisse aucune place au prompt.")
    retained = list(messages)
    while True:
        prompt = tokenizer.apply_chat_template(
            with_instructions(retained, instructions), tokenize=False, add_generation_prompt=True,
            reasoning_effort=reasoning_effort, tools=tools or None,
        )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) <= max_input_tokens:
            return tokens, retained
        if not trim_history or len(retained) <= 1:
            raise PromptTooLongError(f"Message trop long : limite de {max_input_tokens} tokens pour le prompt, "
                             f"dont le template ({max_new_tokens} réservés à la génération).")
        retained = retained[2:]


def vllm_law(logprobs, temperature, top_p, top_k):
    """The law vLLM samples from: temperature, then top-k, then top-p on the renormalized law.

    Returns (ids, logits) of shape (..., k), sorted by decreasing probability; the
    tokens cut by top-p get -inf. softmax(logits) over ids is the sampling law.
    """
    import mlx.core as mx

    x = logprobs / temperature
    if 0 < top_k < x.shape[-1]:
        index = mx.argpartition(-x, kth=top_k - 1, axis=-1)[..., :top_k]
    else:
        index = mx.broadcast_to(mx.arange(x.shape[-1]), x.shape)
    values = mx.take_along_axis(x, index, axis=-1)
    order = mx.argsort(-values, axis=-1)
    values = mx.take_along_axis(values, order, axis=-1)
    index = mx.take_along_axis(index, order, axis=-1)
    if top_p < 1:
        probabilities = mx.softmax(values, axis=-1)
        # Keep a token while the mass before it is below top_p: the first always stays.
        keep = mx.cumsum(probabilities, axis=-1) - probabilities < top_p
        values = mx.where(keep, values, -mx.inf)
    return index, values


def make_vllm_sampler(temperature, top_p, top_k):
    """Sample as vLLM does: temperature, then top-k, then top-p on the renormalized law.

    mlx-lm's make_sampler filters at T = 1 and only applies the temperature when
    drawing (issue #1, §11); the model card's scores use vLLM's order.
    """
    import mlx.core as mx

    if temperature <= 0:
        return lambda logprobs: mx.argmax(logprobs, axis=-1)

    def sampler(logprobs):
        index, values = vllm_law(logprobs, temperature, top_p, top_k)
        choice = mx.random.categorical(values)
        return mx.take_along_axis(index, choice[..., None], axis=-1).squeeze(-1)

    return sampler


class ThinkingCounter:
    """Show hidden reasoning progress on an interactive stderr, erased before the answer."""

    def __init__(self, stream=None, every=16):
        self.stream = stream or sys.stderr
        self.enabled = self.stream.isatty()
        self.every = every
        self.shown = False

    def update(self, tokens):
        if self.enabled and tokens % self.every == 0:
            self.stream.write(f"\rréflexion… {tokens} tokens")
            self.stream.flush()
            self.shown = True

    def clear(self):
        if self.shown:
            self.stream.write("\r\033[K")
            self.stream.flush()
            self.shown = False


def collect_response(responses, stream=False, max_budget=MLX_MAX_NEW_TOKENS, counter=None):
    """Consume MLX text deltas without revealing analysis or protocol tokens."""
    began = False
    counter = counter or (ThinkingCounter() if stream else None)

    def write(text):
        nonlocal began
        if not text:
            return
        if not began:
            if counter:
                counter.clear()
            print("Olala > ", end="", flush=True)
            began = True
        print(text, end="", flush=True)

    sink = FinalChannelSink(write)
    chunks, last = [], None
    try:
        for response in responses:
            chunks.append(response.text)
            if stream:
                sink.feed(response.text)
                if not began and counter:
                    counter.update(response.generation_tokens)
            last = response
    finally:
        if counter:
            counter.clear()
        if began:
            print(flush=True)
    if last is None:
        raise ValueError("Le moteur MLX n'a généré aucun token.")
    try:
        answer = final_response("".join(chunks))
    except ValueError as error:
        if last.finish_reason == "length":
            suggestion = (f"Réessayer avec --max-new-tokens {min(2 * last.generation_tokens, max_budget)}."
                          if last.generation_tokens < max_budget else
                          "Réessayer avec une demande plus courte, ou /reset pour repartir sans historique.")
            raise ValueError(
                f"Limite de {last.generation_tokens} tokens atteinte avant une réponse finale complète. "
                f"{suggestion}"
            ) from error
        raise
    return answer, last


class PromptCache:
    """Reuse the previous turn's prefill in a chat.

    The prompt of turn n is a prefix of the prompt of turn n+1 as long as no
    exchange was removed (the template renders past answers after the generation
    prompt, without their reasoning). The Mamba states cannot be rewound, so the
    snapshot is taken at the end of the prefill (every prompt token but the last,
    which the first decoding step consumes), before any reasoning is generated.
    Snapshots share the MLX buffers; the Olala caches copy on write (vendor).
    """

    def __init__(self, model):
        self.model = model
        self.tokens = []
        self.snapshot = None
        self.context = None  # Télégraphe's K / V of the same tokens (speculative chat)

    def clear(self):
        self.tokens, self.snapshot, self.context = [], None, None

    def start_speculative(self, tokens):
        """Return (cache, drafter context, reused tokens) for a speculative turn."""
        from mlx_lm.models.cache import make_prompt_cache

        reused = len(self.tokens)
        if (self.snapshot is not None and self.context is not None and 0 < reused < len(tokens)
                and tokens[:reused] == self.tokens):
            context = self.context.copy() if hasattr(self.context, "copy") else self.context
            return copy.deepcopy(self.snapshot), context, reused
        return make_prompt_cache(self.model), None, 0

    def keep_speculative(self, tokens):
        """on_prefix of Speculator.prefill: snapshot every prompt token but the last."""
        def callback(cache, context):
            # the drafter context is written in place during the turn: keep a copy
            self.tokens, self.snapshot = list(tokens[:-1]), copy.deepcopy(cache)
            self.context = context.copy() if hasattr(context, "copy") else context
        return callback

    def start(self, tokens):
        """Return (cache, tokens still to process, reused tokens)."""
        from mlx_lm.models.cache import make_prompt_cache

        reused = len(self.tokens)
        if self.snapshot is not None and 0 < reused < len(tokens) and tokens[:reused] == self.tokens:
            return copy.deepcopy(self.snapshot), tokens[reused:], reused
        return make_prompt_cache(self.model), tokens, 0

    def progress(self, tokens, cache):
        """prompt_progress_callback that snapshots the cache once only the last token is left."""
        def callback(processed, total):
            if processed == total - 1:
                self.tokens, self.snapshot = list(tokens[:-1]), copy.deepcopy(cache)
        return callback


def speculative_responses(speculator, tokenizer, tokens, max_tokens, sampling, prompt_cache=None, stats=None):
    """stream_generate's responses (text deltas and statistics) from Telegraphe's speculative loop."""
    from types import SimpleNamespace

    import mlx.core as mx

    cache = context = None
    reused = 0
    on_prefix = None
    if prompt_cache is not None:
        cache, context, reused = prompt_cache.start_speculative(tokens)
        prompt_cache.snapshot = None
        on_prefix = prompt_cache.keep_speculative(tokens)
    stats = stats if stats is not None else {}
    stats["reused"] = reused
    eos = set(tokenizer.eos_token_ids)
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    mx.reset_peak_memory()
    started = time.perf_counter()
    generated, finish, first = 0, "length", None

    def response(text):
        decode = time.perf_counter() - first if first is not None else 0.0
        prefill = stats.get("prefill_seconds") or 1e-9
        return SimpleNamespace(
            text=text, generation_tokens=generated, finish_reason=finish if text == "" else None,
            prompt_tokens=len(tokens) - reused, prompt_tps=(len(tokens) - reused) / prefill,
            generation_tps=(generated - 1) / decode if generated > 1 and decode > 0 else 0.0,
            peak_memory=mx.get_peak_memory() / 1e9, reused=reused,
        )

    for token in speculator.generate(tokens, max_tokens, eos=eos, cache=cache, stats=stats, context=context,
                                     start=reused, on_prefix=on_prefix, **sampling):
        if first is None:
            first = time.perf_counter()
        generated += 1
        if token in eos:
            finish = "stop"
            break
        detokenizer.add_token(token)
        yield response(detokenizer.last_segment)
    detokenizer.finalize()
    stats["seconds"] = time.perf_counter() - started
    last = response(detokenizer.last_segment)
    last.finish_reason = finish
    yield last


def turn_responses(model, tokenizer, tokens, args, prompt_cache=None, stats=None):
    """Responses of one turn (text deltas and statistics), without any display.

    Uses Télégraphe when args.speculator is set, else stream_generate with the
    vLLM sampler. stats receives "reused" (prompt tokens taken from the cache)
    as soon as the generator starts, and the speculative counters.
    """
    from mlx_lm import stream_generate

    stats = stats if stats is not None else {}
    temperature, top_p, top_k = (getattr(args, "temperature", 0.0), getattr(args, "top_p", 1.0),
                                 getattr(args, "top_k", 0))
    speculator = getattr(args, "speculator", None)
    if speculator is not None:
        sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k,
                    "seed": getattr(args, "seed", None)}
        return speculative_responses(speculator, tokenizer, tokens, args.max_new_tokens, sampling,
                                     prompt_cache, stats)
    extra, remaining = {}, tokens
    stats["reused"] = 0
    if prompt_cache is not None:
        cache, remaining, stats["reused"] = prompt_cache.start(tokens)
        # Snapshot as soon as the prefill is done: a failed turn still leaves its prompt reusable.
        prompt_cache.snapshot = None
        extra = {"prompt_cache": cache, "prompt_progress_callback": prompt_cache.progress(tokens, cache)}
    return stream_generate(
        model, tokenizer, prompt=remaining, max_tokens=args.max_new_tokens,
        sampler=make_vllm_sampler(temperature, top_p, top_k), **extra,
    )


def generate_turn_mlx(model, tokenizer, messages, args, stream=False, trim_history=False, prompt_cache=None):
    from instructions import resolve

    tokens, retained = prepare_mlx_turn(
        tokenizer, messages, args.reasoning_effort, trim_history,
        context_length=getattr(args, "context_length", 8192), max_new_tokens=args.max_new_tokens,
        instructions=resolve(getattr(args, "instructions", "aucune")),
    )
    removed = (len(messages) - len(retained)) // 2
    if removed:
        print(f"Contexte réduit : {removed} échange(s) ancien(s) retiré(s).", file=sys.stderr)
    if stream:
        print("Olala prépare sa réponse…", file=sys.stderr, flush=True)
    started = time.perf_counter()
    stats = {}
    answer, last = collect_response(turn_responses(model, tokenizer, tokens, args, prompt_cache, stats), stream)
    elapsed = time.perf_counter() - started
    reused = stats.get("reused", 0)
    reuse = f", dont {reused} repris du tour précédent" if reused else ""
    speculator = getattr(args, "speculator", None)
    if speculator is not None:
        per_step = (f", {sum(stats['kept']) / len(stats['kept']):.2f} tokens par passe"
                    if stats.get("kept") else "")
        print(f"Génération MLX spéculative (Télégraphe, K = {speculator.steps}) : {last.generation_tokens} tokens "
              f"en {elapsed:.1f} s ({last.generation_tokens / elapsed:.2f} tokens/s, préremplissage compris). "
              f"Préremplissage : {len(tokens)} tokens{reuse}, {last.prompt_tokens} calculés à "
              f"{last.prompt_tps:.0f} tokens/s. Décodage : {last.generation_tps:.2f} tokens/s{per_step}. "
              f"Pic mémoire : {last.peak_memory:.1f} Go.", file=sys.stderr)
        args.last_turn = {"tokens": last.generation_tokens, "seconds": elapsed,
                          "decode_tokens_per_second": last.generation_tps, "context_tokens": len(tokens),
                          "tokens_per_step": sum(stats["kept"]) / len(stats["kept"]) if stats.get("kept") else None}
        return answer, retained
    print(f"Génération MLX : {last.generation_tokens} tokens en {elapsed:.1f} s "
          f"({last.generation_tokens / elapsed:.2f} tokens/s, préremplissage compris). "
          f"Préremplissage : {len(tokens)} tokens{reuse}, "
          f"{len(tokens) - reused} calculés à {last.prompt_tps:.0f} tokens/s. "
          f"Décodage : {last.generation_tps:.2f} tokens/s. "
          f"Pic mémoire : {last.peak_memory:.1f} Go.", file=sys.stderr)
    args.last_turn = {"tokens": last.generation_tokens, "seconds": elapsed,
                      "decode_tokens_per_second": last.generation_tps, "context_tokens": len(tokens)}
    return answer, retained


class MlxTurn:
    """One generation for the OpenAI server: (kind, payload) events, see opinel_server."""

    def __init__(self, responses, prompt_tokens, stats, started, speculative=False, tools_offered=False):
        self.prompt_tokens = prompt_tokens
        self.tools_offered = tools_offered
        self.completion_tokens = 0
        self.finish_reason = None
        self._responses = responses
        self._stats = stats
        self._started = started
        self._speculative = speculative
        self._closed = False
        self._last = None

    def __iter__(self):
        from opinel_channels import ChannelParser

        parser = ChannelParser()
        try:
            for response in self._responses:
                self._last = response
                self.completion_tokens = response.generation_tokens
                yield from self._events(parser.feed(response.text))
                if self._closed:
                    return
            yield from self._events(parser.close())
            self.finish_reason = self._last.finish_reason if self._last is not None else "stop"
        finally:
            self._report()

    def _events(self, events):
        from opinel_channels import parse_tool_calls

        for kind, value in events:
            if kind != "tools":
                yield kind, value
                continue
            if not self.tools_offered:
                # No tool in the request: a call would reach a client that cannot answer it.
                print("Appel d'outil ignoré : la requête ne propose aucun outil.", file=sys.stderr)
                continue
            try:
                yield "tool_calls", parse_tool_calls(value)
            except ValueError as error:
                print(f"Appel d'outil illisible ignoré : {error}", file=sys.stderr)

    def close(self):
        if not self._closed:
            self._closed = True
            if hasattr(self._responses, "close"):
                self._responses.close()

    def _report(self):
        last = self._last
        if last is None or self._stats.get("reported"):
            return
        self._stats["reported"] = True
        elapsed = time.perf_counter() - self._started
        reused = self._stats.get("reused", 0)
        per_step = (f", {sum(self._stats['kept']) / len(self._stats['kept']):.2f} tokens par passe"
                    if self._stats.get("kept") else "")
        print(f"{'Génération spéculative' if self._speculative else 'Génération'} : "
              f"{last.generation_tokens} tokens en {elapsed:.1f} s. Préremplissage : {self.prompt_tokens} tokens"
              f"{f', dont {reused} repris' if reused else ''}. Décodage : {last.generation_tps:.2f} tokens/s"
              f"{per_step}. Pic mémoire : {last.peak_memory:.1f} Go.", file=sys.stderr)


class MlxEngine:
    """Engine of the OpenAI server (opinel_server) on the MLX model, with one shared prompt cache."""

    model_id = "opinel-n8"

    def __init__(self, model, tokenizer, context_length, speculator=None, prompt_cache=True):
        self.model, self.tokenizer = model, tokenizer
        self.context_length = context_length
        self.speculator = speculator
        self.prompt_cache = PromptCache(model) if prompt_cache else None

    def start(self, messages, *, tools=None, reasoning_effort, max_tokens, temperature, top_p, top_k, seed=None,
              fit_budget=False):
        """fit_budget: max_tokens is only a ceiling, shrunk to the room the prompt leaves."""
        import secrets
        from types import SimpleNamespace

        import mlx.core as mx
        from opinel_server import ContextLengthError

        started = time.perf_counter()
        try:
            tokens, _ = prepare_mlx_turn(self.tokenizer, messages, reasoning_effort, context_length=self.context_length,
                                         max_new_tokens=1 if fit_budget else max_tokens, tools=tools)
        except PromptTooLongError as error:
            raise ContextLengthError(f"{error} Fenêtre du serveur : {self.context_length} tokens.") from None
        if fit_budget:
            max_tokens = min(max_tokens, self.context_length - len(tokens))
        # Without a seed, draw a fresh one: an earlier request's seed must not make the next ones repeatable.
        mx.random.seed(secrets.randbits(32) if seed is None else seed)
        args = SimpleNamespace(temperature=temperature, top_p=top_p, top_k=top_k, max_new_tokens=max_tokens,
                               speculator=self.speculator, seed=seed)
        stats = {}
        responses = turn_responses(self.model, self.tokenizer, tokens, args, self.prompt_cache, stats)
        return MlxTurn(responses, len(tokens), stats, started, speculative=self.speculator is not None,
                       tools_offered=bool(tools))
