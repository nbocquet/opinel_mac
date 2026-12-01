# Opinel on Apple Silicon Macs

*[Version française](README.md)*

[![Tests](https://github.com/nbocquet/opinel_mac/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nbocquet/opinel_mac/actions/workflows/tests.yml)

Run **[Olala v1.0 mini 7A1B Opinel N°8](https://huggingface.co/maurienne-ai/Olala-v1.0-mini-7A1B-Opinel-N8)**,
a French-language model, locally on an Apple Silicon Mac, on the GPU, with no
server and no network access once installed.

Olala v1.0 mini 7A1B is a hybrid model (Mamba-3 layers plus attention, with a
mixture of experts): 7 billion parameters in total, about 1 billion active per
token. Opinel N°8 is the 8-bit (INT8) release published by the Opinel team.
Its official runtime is a vLLM fork that needs CUDA, so it does not run on a
Mac as is.

**What this project adds:** the N°8 INT8 codes are loaded into MLX
**without requantization**, with scales rounded to BF16, and the team's
speculative decoding drafter, Télégraphe, is ported to MLX with exact
rollback. The engine reuses OVH's Olala module for MLX/Metal.

## Version 1.0.1

Version **1.0.1**, released on December 1, 2026: see the
[GitHub release](https://github.com/nbocquet/opinel_mac/releases/tag/v1.0.1)
and the [changelog](CHANGELOG.md) (in French)
for features, measured performance and known limitations.

**What works**

- An **interactive chat** in French on the Mac's GPU, with history, hidden
  reasoning and a streamed answer.
- **About 77 tokens/s** decoding on a MacBook Air M5 when cool, and about 60
  on a Mac mini M4, with about 9 GB of peak memory. The MacBook Air has no
  fan: under sustained load it drops to 55–65 tokens/s (see
  [benchmarks](benchmarks/summary.md)).
- **Speculative decoding** (`--speculatif`) makes a real chat about 10 %
  faster, and short answers up to 25 % faster. It picks the fastest
  verification path for your chip automatically.
- **Measured fidelity.** N°8 INT8 codes are preserved without requantization;
  FP32 scales are rounded to BF16, so dequantized weights are not bitwise
  identical. Top-1 agreement with PyTorch FP32 is 98.7 % over 12,395 usable
  steps (62 prompts, continuations of up to 256 tokens). This measures
  numerical parity, not factual accuracy. The score on the first 300 of
  1,319 GSM8K test questions is 95.0 % with `low` reasoning; this is not a
  score on the full test set.

These performance measurements predate the full cache becoming the v1
default. This change may reduce the speculative decoding gain on M5 and
increase cache memory use; these figures are not new measurements of the
v1 configuration.

**Limitations of the model itself**

These come from the model, not from the Mac port: the same errors appear with
the reference implementation, and the Opinel team has confirmed them.

- Explicit requests to use **tu or vous** (informal/formal "you") are not
  reliably followed.
- **Factual and common-sense mistakes** (for example, walking to the gas
  station to fill up the car), even with long reasoning.
- **User corrections** are often ignored.
- **Slang and regional expressions** are sometimes misunderstood.

It is a small model (about 1 billion active parameters per token): check what
it says.

**Attention cache in v1**

MLX uses the **full cache by default** on both M4 and M5, for chat,
generation, the server and `--speculatif`. No option is needed. You can
also select it explicitly:

```sh
OLALA_TPA_CACHE=full ./opinel chat --backend mlx --speculatif
```

The factored cache remains experimental: verification with rollback diverges
more at 30,000 tokens on both M4 and M5. Its effect on long-answer quality
still needs evaluation
([tracking issue #32](https://github.com/nbocquet/opinel_mac/issues/32)).
`OLALA_TPA_CACHE=factored` opts in explicitly; `auto` may also re-enable it
on M5. Both settings override the conservative v1 default.

## Requirements

- An Apple Silicon Mac. Tested on M5 and M4 with 24 GB. The chat peaks at
  about 9 GB; 16 GB should be enough, but this is untested.
- Python 3.12 arm64, for example `/opt/homebrew/bin/python3.12`.
- About 7 GB to download (N°8 weights), then 7.5 GB for the MLX version and
  1 GB for Télégraphe.
- The Mac plugged in: on battery, macOS throttles the GPU.

## Installation

### With Homebrew

This repository serves as a tap for **v1.0.1** (Apple Silicon Macs):

```sh
brew tap nbocquet/opinel https://github.com/nbocquet/opinel_mac.git
brew install nbocquet/opinel/opinel
opinel setup
opinel chat --backend mlx
```

Homebrew installs the launcher, Python 3.12 and Git. `opinel setup` installs
**both locked Python environments**, then downloads and converts the weights:
an Internet connection and the disk space stated in Requirements are still needed.
`opinel --version` and `opinel --help` work before this step.

**Usage.** The `opinel` command replaces `./opinel` everywhere in this README,
from any folder:

```sh
opinel setup                          # once, then after each upgrade
opinel chat --backend mlx             # interactive chat
opinel chat --backend mlx --speculatif
opinel serve --backend mlx            # OpenAI-compatible server
opinel doctor --backend mlx           # checks the installation
opinel --version
```

`opinel setup` can be rerun safely: it resumes where it stopped. A second
`opinel setup` started during the first waits for it to finish; other commands are
not blocked.

**Where files live.** In `~/Library/Application Support/Opinel` (override with
`OPINEL_HOME`): `models/` and `.cache/` are shared between versions, and
`versions/<version>/` holds each version's sources and its two environments.

**Upgrade.**

```sh
brew update
brew upgrade nbocquet/opinel/opinel
opinel setup
```

Old folders in `versions/` can then be deleted (with Opinel stopped) to reclaim
the space taken by their environments; `models/` and `.cache/` remain.

**Uninstall.** `brew uninstall opinel` (then `brew untap nbocquet/opinel`) keeps
your data. To erase everything, also delete `~/Library/Application Support/Opinel`
(or `OPINEL_HOME`): this removes the downloaded weights too.

**Version 1.0.0.** Its error messages assume a source checkout: read `./opinel`
as `opinel`, and look for the `.venv` and `.venv-mlx` they mention in
`versions/<version>/`, not in the current directory. From **1.0.1** on, messages
say `opinel` and give full paths.

This tap provides an installation launcher; it is not a `homebrew/core`
formula that installs all Python libraries through Homebrew.

### From source

```sh
./opinel setup
```

The command checks the Mac and Python, creates both environments (`.venv`,
which downloads and converts the weights, and `.venv-mlx`, which runs the
chat), downloads the N°8 weights (about 7 GB), transcribes them to MLX format
in `models/opinel-n8-mlx-n8`, then runs `./opinel doctor --backend mlx`. It
can be run again at any time: whatever is already in place and valid is
skipped. If Python 3.12 is neither at `/opt/homebrew/bin/python3.12` nor on
your `PATH`: `./opinel setup --python PATH` (or the `OPINEL_PYTHON`
variable). The command's messages are in French.

<details>
<summary>Manual installation, step by step</summary>

```sh
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
/opt/homebrew/bin/python3.12 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.lock.txt

./opinel download          # Opinel N°8 weights, about 7 GB
./opinel convert-mlx       # transcription to MLX format, in models/opinel-n8-mlx-n8
./opinel doctor --backend mlx
```

</details>

The model is pinned to a specific revision and its files are checked.
Télégraphe's weights are downloaded the first time you use `--speculatif`.
Once everything is downloaded, `--offline` prevents any network access.

## Usage

```sh
./opinel chat --backend mlx --speculatif
```

Type a message and press Enter. "Olala prépare sa réponse…" is shown while the
model reasons, then the answer streams in.

| In the chat | Effect |
|---|---|
| `/lire <file> [question]` | send a whole text file, followed by a question (default: summarize it) |
| `/reset` | clear the history |
| `/quit` or Ctrl-D | quit |
| Ctrl-C during an answer | interrupt it |

Useful options:

| Option | Effect |
|---|---|
| `--speculatif` | Télégraphe speculative decoding: faster, with the same answers as normal mode |
| `--reasoning-effort low\|medium\|high` | length of the hidden reasoning (`low` by default) |
| `--temperature 0` | deterministic answers (default 0.8, top-p 0.9, top-k 40, as in the model card) |
| `--context-length N` | context window size, up to 32,768 tokens |
| `--offline` | no network access |

For a long document, enlarge the window: `--context-length 32768`. With the
default window (11,264 tokens), about 7,000 tokens remain for history and
documents, roughly twenty pages.

For a single question, without the chat:

```sh
./opinel generate --backend mlx --prompt "Combien font 7 × 8 ?"
```

Below each answer, a line shows the speed, the number of tokens and the
memory used. The history stays in memory and is never written to disk; the
oldest exchanges are dropped when the window is full.

Without `--backend mlx`, the launcher uses a PyTorch version that is much
slower (about 7 tokens/s on GPU, 14 GB of memory). It serves as the reference
for the checks.

## OpenAI-compatible server

`./opinel serve` exposes the model through an OpenAI-compatible HTTP API, so
an existing client (the `openai` SDK, a chat tool, a script) can use the Mac.
It requires the MLX backend and uses only Python's standard library.

```sh
./opinel serve --backend mlx --speculatif
```

By default the server listens on `http://127.0.0.1:8000/v1` (this machine
only) and provides `POST /v1/chat/completions` and `GET /v1/models` (a single
model, `opinel-n8`). The `model` field of requests is ignored.

POST requests require `Content-Type: application/json` (415 otherwise), with
no NaN or infinite numbers. `Host` must identify localhost, the listening
address or its IP; with `--host 0.0.0.0`, use the server IP for network access.
Unconfigured DNS names and `Origin` values different from the server HTTP URL
are refused (403), with no CORS. curl and SDKs without Origin still work.

The server handles at most 16 concurrent connections; additional connections
are closed. Socket reads/writes have a 30-second inactivity timeout. One
generation runs at a time, with at most 3 waiting requests for up to 30
seconds (503 when full or timed out). These limits do not cap GPU computation
time. Logs contain only known routes, without URL query parameters or bodies.

| Option | Effect |
|---|---|
| `--host ADDRESS` | listening address (`127.0.0.1` by default); any other address without an API key triggers a warning |
| `--port N` | HTTP port (8000 by default) |
| `--api-key KEY` | require `Authorization: Bearer <key>` (401 otherwise); `OPINEL_API_KEY` works too |
| `--speculatif [K]`, `--context-length N`, `--max-new-tokens N`, `--reasoning-effort`, `--temperature`, `--top-p`, `--top-k`, `--instructions`, `--no-prompt-cache`, `--offline` | as for the chat; the sampling and reasoning settings are the defaults for requests that do not set them |

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Combien font 7 × 8 ?"}]}'

# Streaming (SSE), with the token count at the end
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"stream": true, "stream_options": {"include_usage": true},
       "messages": [{"role": "user", "content": "Raconte une blague."}]}'
```

With an API key, add `-H "Authorization: Bearer <key>"`. With the `openai`
Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused-without-a-key")
response = client.chat.completions.create(
    model="opinel-n8",
    messages=[{"role": "user", "content": "Combien font 7 × 8 ?"}],
)
print(response.choices[0].message.content)
```

**Supported parameters:** `messages` (roles `system`, `developer`, `user`,
`assistant`, `tool`; text content only; `system`/`developer` only at the start
of the conversation), `stream`, `stream_options.include_usage`, `max_tokens`
or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`
(up to 4 strings), `reasoning_effort` (`none`, `minimal`, `low`, `medium`,
`high`), `tools`, `tool_choice` and `parallel_tool_calls`. The reasoning is
returned separately, in `reasoning_content`. When no limit is given, the
default budget is reduced to the room the prompt leaves in the window.

**Rejected parameters** (400 error, `invalid_request_error`, with the
offending field in `param`): `n` other than 1, `logprobs`, `top_logprobs`,
`response_format` other than `text`, non-zero `presence_penalty` and
`frequency_penalty`, non-text content parts, `max_tokens` above the server
limit. A prompt too long for the window gives a 400 with code
`context_length_exceeded`. Other errors: 401 (missing or invalid key, code
`invalid_api_key`), 404 (unknown route), 413 (body over 16 MiB).

**Tool calls.** Tools are declared as with OpenAI (`tools`, with `function`
entries); the model then answers with `tool_calls` and
`finish_reason: "tool_calls"`, and the client sends the result back in a
`tool` message carrying `tool_call_id`.

- `tool_choice`: `auto` (default) or `none` only. `required` or a forced tool
  would need constrained decoding: 400 error.
- `parallel_tool_calls: false`: only the first call is kept (nothing
  constrains the decoding).
- The obsolete `functions` and `function_call` are rejected (400): use `tools`
  and `tool_choice`.
- Call `id`s (`call_<hex>`) are unique across the whole server.

**One request at a time.** Only one generation runs on the GPU: other requests
wait for their turn. The chat's prompt cache is shared across requests: when a
turn starts with the previous one, only the new part is prefilled
(`--no-prompt-cache` turns it off). The log on `stderr` shows the prefilled
tokens, including those reused.

To check a running server, `scripts/check_serve.py` replays these examples
(one answer, streaming, a refusal, a tool loop, the SDK when `openai` is
installed, and authentication with `--api-key`):
`.venv-mlx/bin/python scripts/check_serve.py [--api-key KEY]`.

## Benchmark your Mac

```sh
caffeinate -dimsu .venv-mlx/bin/python scripts/bench_suite.py --machine <chip>-<nickname>
```

The full series takes about 45 minutes. Results for the machines measured so
far are in [`benchmarks/summary.md`](benchmarks/summary.md), and the protocol
in [`benchmarks/README.md`](benchmarks/README.md). Results from other Macs are
welcome as pull requests.

## Going further

These documents are in French:

- [`SUIVI.md`](SUIVI.md): the technical log, covering the N°8 conversion,
  numerical parity, evaluations, speculative decoding, detailed measurements
  and open leads.
- [`evaluation/README.md`](evaluation/README.md): the evaluation suites and
  their review rules.
- [Issue #1](../../issues/1): discussion with the Opinel team.

Unit tests:

```sh
.venv/bin/python -m unittest discover -s tests
.venv-mlx/bin/python -m unittest discover -s tests
```

GitHub Actions CI runs them on every pull request and on `main`, without the model or a GPU.
`./opinel --version` prints the version.

## Licenses

The Opinel N°8 model and Télégraphe are under the Apache 2.0 license; their
`LICENSE` and `NOTICE` files are kept with the weights. OVH's Olala module,
under the MIT license, is in `vendor/ovh_olala/`.
