"""Smoke test of a running `./opinel serve`: replays the README examples.

Start the server first, for example `./opinel serve --backend mlx --speculatif`
(add `--api-key CLÉ` to also check authentication), then run:

    .venv-mlx/bin/python scripts/check_serve.py [--api-key CLÉ]

Checks, in order: GET /v1/models; the two `curl` examples (one answer, then SSE
with `include_usage`); a refusal (`n: 2` → 400); authentication (401 without or
with a wrong key, only when --api-key is given); a two-turn tool loop
(`meteo(ville)`); the `openai` SDK example when the package is installed.
Standard library only. Exit code 0 when every check passes.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

QUESTION = "Combien font 7 × 8 ?"
METEO = {
    "type": "function",
    "function": {
        "name": "meteo",
        "description": "Donne la météo actuelle d'une ville.",
        "parameters": {
            "type": "object",
            "properties": {"ville": {"type": "string", "description": "Nom de la ville"}},
            "required": ["ville"],
        },
    },
}


class Client:
    def __init__(self, base_url, api_key):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def request(self, method, path, body=None, api_key=None, stream=False):
        """Returns (status, parsed JSON | list of SSE payloads, seconds)."""
        key = self.api_key if api_key is None else api_key
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                status = response.status
                if stream:
                    events = []
                    for line in response:
                        line = line.decode().strip()
                        if line.startswith("data: "):
                            events.append(line[len("data: "):])
                    return status, events, time.perf_counter() - start
                return status, json.loads(response.read()), time.perf_counter() - start
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}"), time.perf_counter() - start


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, name, ok, detail=""):
        print(f"[{'ok' if ok else 'ÉCHEC'}] {name}" + (f" : {detail}" if detail else ""))
        self.failures += not ok


def short(text, limit=100):
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "…"


def check_models(client, report):
    status, body, _ = client.request("GET", "/models")
    ids = [m.get("id") for m in body.get("data", [])] if status == 200 else []
    report.check("GET /v1/models", status == 200 and ids == ["opinel-n8"], f"{status} {ids}")


def check_completion(client, report):
    status, body, seconds = client.request("POST", "/chat/completions",
                                           {"messages": [{"role": "user", "content": QUESTION}]})
    if status != 200:
        report.check("réponse unique", False, f"{status} {body}")
        return
    choice = body["choices"][0]
    content = choice["message"].get("content") or ""
    report.check("réponse unique", bool(content) and choice["finish_reason"] in ("stop", "length"),
                 f"{seconds:.1f} s, {choice['finish_reason']}, usage {body.get('usage')} : « {short(content)} »")
    report.check("réponse unique : 56 dans la réponse", "56" in content)
    report.check("réponse unique : réflexion à part",
                 "reasoning_content" in choice["message"],
                 short(choice["message"].get("reasoning_content"), 60))


def check_stream(client, report):
    status, events, seconds = client.request(
        "POST", "/chat/completions",
        {"stream": True, "stream_options": {"include_usage": True},
         "messages": [{"role": "user", "content": "Raconte une blague."}]},
        stream=True)
    if status != 200:
        report.check("streaming", False, f"{status} {events}")
        return
    done = bool(events) and events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events if e != "[DONE]"]
    content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or ""
                        for c in chunks if c.get("choices"))
    finish = [c["choices"][0]["finish_reason"] for c in chunks
              if c.get("choices") and c["choices"][0].get("finish_reason")]
    usage = [c["usage"] for c in chunks if c.get("usage") and not c.get("choices")]
    report.check("streaming", done and bool(content) and finish[-1:] in (["stop"], ["length"]),
                 f"{seconds:.1f} s, {len(chunks)} morceaux, {finish[-1:]} : « {short(content)} »")
    report.check("streaming : réflexion à part", bool(reasoning), f"{len(reasoning)} caractères")
    report.check("streaming : usage final (include_usage)", len(usage) == 1, str(usage[:1]))


def check_refusal(client, report):
    status, body, _ = client.request("POST", "/chat/completions",
                                     {"n": 2, "messages": [{"role": "user", "content": QUESTION}]})
    error = body.get("error", {})
    report.check("refus de n = 2", status == 400 and error.get("param") == "n",
                 f"{status} {error.get('type')} param={error.get('param')} « {error.get('message')} »")


def check_auth(client, report):
    if not client.api_key:
        print("[--] authentification : sautée (relancer avec --api-key, serveur lancé avec --api-key)")
        return
    for name, key in (("sans clé", ""), ("mauvaise clé", client.api_key + "x")):
        status, body, _ = client.request("GET", "/models", api_key=key)
        report.check(f"authentification {name}", status == 401
                     and body.get("error", {}).get("code") == "invalid_api_key", str(status))


def check_tools(client, report):
    messages = [{"role": "user", "content": "Quel temps fait-il à Lyon ?"}]
    status, body, seconds = client.request("POST", "/chat/completions",
                                           {"messages": messages, "tools": [METEO]})
    if status != 200:
        report.check("outils, tour 1", False, f"{status} {body}")
        return
    choice = body["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    report.check("outils, tour 1 : appel de meteo",
                 choice["finish_reason"] == "tool_calls" and calls
                 and calls[0]["function"]["name"] == "meteo",
                 f"{seconds:.1f} s, {choice['finish_reason']}, "
                 + ", ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in calls))
    if not calls:
        return
    messages.append(choice["message"])
    messages.append({"role": "tool", "tool_call_id": calls[0]["id"],
                     "content": json.dumps({"temperature": "18 °C", "ciel": "ensoleillé", "vent": "12 km/h"},
                                           ensure_ascii=False)})
    status, body, seconds = client.request("POST", "/chat/completions",
                                           {"messages": messages, "tools": [METEO]})
    if status != 200:
        report.check("outils, tour 2", False, f"{status} {body}")
        return
    choice = body["choices"][0]
    content = choice["message"].get("content") or ""
    report.check("outils, tour 2 : réponse finale", choice["finish_reason"] == "stop" and "18" in content,
                 f"{seconds:.1f} s : « {short(content)} »")


def check_sdk(client, report):
    try:
        from openai import OpenAI
    except ImportError:
        print("[--] SDK openai : sauté (pip install openai dans cet environnement)")
        return
    sdk = OpenAI(base_url=client.base_url, api_key=client.api_key or "inutile-sans-cle")
    reponse = sdk.chat.completions.create(model="opinel-n8", messages=[{"role": "user", "content": QUESTION}])
    content = reponse.choices[0].message.content or ""
    report.check("SDK openai", "56" in content, f"« {short(content)} »")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="", help="clé donnée au serveur (--api-key), pour tester le 401")
    parser.add_argument("--skip-tools", action="store_true", help="sauter la boucle d'outils")
    args = parser.parse_args()

    client, report = Client(args.base_url, args.api_key), Report()
    try:
        check_models(client, report)
    except urllib.error.URLError as error:
        print(f"Serveur injoignable sur {args.base_url} ({error.reason}) : lancer ./opinel serve --backend mlx",
              file=sys.stderr)
        return 2
    check_completion(client, report)
    check_stream(client, report)
    check_refusal(client, report)
    check_auth(client, report)
    if not args.skip_tools:
        check_tools(client, report)
    check_sdk(client, report)
    print("Tout est bon." if not report.failures else f"{report.failures} vérification(s) en échec.")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
