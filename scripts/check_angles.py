"""Long-context check of the Mamba-3 rotary angles (issue #8).

    .venv-mlx/bin/python scripts/check_angles.py            # about 30 000 tokens, tens of minutes
    .venv-mlx/bin/python scripts/check_angles.py --tokens 1024

Two measurements, on text from the repository:

1. Whole model: the same tokens go through the chunked prefill, the token-by-token decode, the
   verification by the decode kernels with a rollback at every block, and OVH's prefill path in
   small blocks. At each checkpoint: largest stored angle, then angle, SSM state and next-token
   logits against the chunked prefill.
2. One mixer at a time, identical inputs: each Mamba-3 implementation against the same
   recurrence in float64. This isolates the angle arithmetic from the numerical noise of the
   layers below.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEXTS = ("SUIVI.md", "evaluation/texte_contexte.md", "README.md", "vendor/ovh_olala/model.py",
         "vendor/ovh_olala/kernels.py", "opinel_server.py", "vendor/ovh_olala/metal.py")
CHUNK, BLOCK, KEEP = 2048, 6, 4


def circular(a, b):
    """Absolute angle difference modulo 2 pi."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return np.abs(d - 2 * math.pi * np.round(d / (2 * math.pi)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, default=30000)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "opinel-n8-mlx-n8")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache" / "angles.json")
    args = parser.parse_args()

    from opinel_mac import configure_environment
    configure_environment()
    os.environ.setdefault("OLALA_DETERMINISTIC", "1")
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from opinel_mlx import load_mlx_model
    from opinel_speculative import VerifyRecorder
    from opinel_verify import verify_block
    from vendor.ovh_olala import kernels, metal

    model, tokenizer = load_mlx_model(args.model_dir, "mps")
    layers = model.model.layers
    mamba = [i for i, layer in enumerate(layers) if layer.layer_type == "M"]
    text = "\n\n".join((ROOT / name).read_text() for name in TEXTS)
    tokens = tokenizer.encode(text)[:args.tokens // 4 * 4]
    total = len(tokens)
    if total < args.tokens // 4 * 4:
        raise SystemExit(f"Texte trop court : {total} tokens.")
    checkpoints = sorted({c for c in (1024, 4096, 8192, 16384) if c < total} | {total})

    # Inputs of three mixers, recorded during the chunked prefill.
    probed = [mamba[0], mamba[len(mamba) // 2], mamba[-1]]
    owners = {id(layers[i].mixer): i for i in probed}
    recorded = {i: [] for i in probed}
    cls = type(layers[mamba[0]].mixer)
    original = cls._fused_prefill

    def recording(self, out, cache):
        if id(self) in owners:
            recorded[owners[id(self)]].append(np.array(out.astype(mx.float32)[0]))
        return original(self, out, cache)

    def snapshot(cache, logits):
        mixer = layers[mamba[0]].mixer
        split = mixer.P * mixer.N
        angles = split + mixer.R * mixer.N + mixer.P
        states = [cache[i][0] for i in mamba]
        mx.eval(states, logits)
        return {"angles": np.stack([np.array(s[0, :, angles:]) for s in states]),
                "ssm": np.stack([np.array(s[0, :, :split]) for s in states]),
                "logits": np.array(logits.astype(mx.float32))}

    def walk(name, step):
        """Feed all tokens through step(cache, start, stop) -> logits of position stop - 1."""
        cache, position, taken, began = make_prompt_cache(model), 0, {}, time.perf_counter()
        for checkpoint in checkpoints:
            while position < checkpoint:
                stop, logits = step(cache, position, checkpoint)
                mx.eval(logits, [cache[i][0] for i in mamba])
                position = stop
            taken[checkpoint] = snapshot(cache, logits)
            print(f"{name} : {checkpoint} tokens, {time.perf_counter() - began:.0f} s", flush=True)
        return taken

    def prefill(cache, start, end):
        stop = min(start + CHUNK, end)
        return stop, model(mx.array(tokens[start:stop])[None], cache=cache)[0, -1]

    def other_chunks(cache, start, end):  # control: same path, other chunking
        stop = min(start + 512, end)
        return stop, model(mx.array(tokens[start:stop])[None], cache=cache)[0, -1]

    def decode(cache, start, end):
        return start + 1, model(mx.array(tokens[start:start + 1])[None], cache=cache)[0, -1]

    def small_prefill(cache, start, end):
        stop = min(start + KEEP, end)
        return stop, model(mx.array(tokens[start:stop])[None], cache=cache)[0, -1]

    recorder = VerifyRecorder(model)

    def verify(cache, start, end):
        keep = min(KEEP, end - start)
        block = tokens[start:start + keep] + [0] * (BLOCK - keep)  # the rest is rolled back
        with recorder:
            logits, _ = verify_block(model, block, cache, recorder)
            mx.eval(logits, [cache[i][0] for i in mamba])
        recorder.rollback(cache, keep, len(block))
        return start + keep, logits[keep - 1]

    cls._fused_prefill = recording
    try:
        reference = walk("préremplissage", prefill)
    finally:
        cls._fused_prefill = original
    report = {"tokens": total, "checkpoints": checkpoints, "model": {}, "mixers": {}}
    runs = {"préremplissage": reference}
    for name, step in (("préremplissage par blocs de 512", other_chunks), ("décodage", decode), ("vérification et retour arrière", verify),
                       ("préremplissage par blocs de 4", small_prefill)):
        runs[name] = walk(name, step)
    for name, taken in runs.items():
        rows = report["model"][name] = {}
        for c in checkpoints:
            a, b = taken[c], reference[c]
            top5 = np.argsort(-b["logits"])[:5]
            rows[c] = {"max_abs_angle": float(np.abs(a["angles"]).max()),
                       "angle_diff_max": float(circular(a["angles"], b["angles"]).max()),
                       "angle_diff_median": float(np.median(circular(a["angles"], b["angles"]))),
                       "ssm_diff_relative": float(np.linalg.norm(a["ssm"] - b["ssm"]) / np.linalg.norm(b["ssm"])),
                       "top1_same": bool(a["logits"].argmax() == b["logits"].argmax()),
                       "top5_logit_diff": float(np.abs(a["logits"][top5] - b["logits"][top5]).max())}
            print(f"{name:32s} {c:6d} : " + ", ".join(f"{k} {v:.3g}" for k, v in rows[c].items()), flush=True)

    for index in probed:
        m = layers[index].mixer
        proj = np.concatenate(recorded[index])[:total]
        recorded[index] = None
        H, P, N, R, A = m.H, m.P, m.N, m.R, m.A
        width = 2 * P + 3
        split = m.n_static + 2 * R * N
        raw = proj[:, [h * width + 2 * P for h in range(H)]].astype(np.float64)
        dt = np.logaddexp(0, raw + np.array(m.dt_bias.astype(mx.float32), np.float64))
        increments = np.tanh(proj[:, split:split + A].astype(np.float64))[:, None, :] * math.pi * dt[:, :, None]
        exact = np.cumsum(increments, axis=0)  # float64, never wrapped: (L, H, A)
        # What an fp32 angle that is never wrapped would give, for scale.
        naive = np.cumsum(increments.astype(np.float32), axis=0, dtype=np.float32)
        prm = metal.m3_param_pack(m)
        sw = P * N + R * N + P + A
        zero = mx.zeros((1, H, sw), mx.float32)
        feed = mx.array(proj)

        def run(size, advance):
            state, position, out = zero, 0, {}
            for c in checkpoints:
                count = 0
                while position < c:
                    stop = min(position + size, c)
                    state = advance(feed[position:stop], state)
                    position, count = stop, count + 1
                    if count % 64 == 0:
                        mx.eval(state)
                mx.eval(state)
                out[c] = np.array(state[0, :, P * N + R * N + P:])
            return out

        def reference_kernel(x, state):
            new = kernels.mamba3_forward(x[None, :, :m.n_static], x[None, :, m.n_static:],
                                         kernels.m3_unpack(state, m), m)[1]
            return kernels.m3_pack(new, m)

        shape = (H, P, N, R, A, m.n_static)
        paths = {
            "m3_step (décodage)": (1, lambda x, s: metal.m3_step(x, prm, s, *shape)[1]),
            "m3_prefill (vérification, retour arrière)": (KEEP, lambda x, s: metal.m3_prefill(x[None], prm, s, *shape)[1]),
            "m3_chunked (préremplissage)": (CHUNK, lambda x, s: metal.m3_chunked(x[None], prm, s, *shape)[1]),
            "référence MLX": (CHUNK, reference_kernel),
        }
        rows = report["mixers"][index] = {
            "unwrapped_angle_max": {c: float(np.abs(exact[c - 1]).max()) for c in checkpoints},
            # The kernels subtract float32(2 pi) at each turn: the error that alone predicts.
            "float32_two_pi_error": {c: float(np.abs(np.round(exact[c - 1] / (2 * math.pi))).max()
                                              * abs(float(np.float32(2 * math.pi)) - 2 * math.pi))
                                     for c in checkpoints},
            "never_wrapped_fp32_error": {c: float(circular(naive[c - 1], exact[c - 1]).max()) for c in checkpoints},
        }
        for name, (size, advance) in paths.items():
            angles = run(size, advance)
            rows[name] = {c: {"error_max": float(circular(angles[c], exact[c - 1]).max()),
                              "max_abs_angle": float(np.abs(angles[c]).max())} for c in checkpoints}
            print(f"couche {index}, {name} : erreur max " +
                  ", ".join(f"{c} → {rows[name][c]['error_max']:.2e}" for c in checkpoints), flush=True)
        print(f"couche {index} : angle cumulé sans repliement {rows['unwrapped_angle_max'][total]:.0f} rad, "
              f"erreur fp32 sans repliement {rows['never_wrapped_fp32_error'][total]:.2e}, "
              f"prédite par le 2π en fp32 {rows['float32_two_pi_error'][total]:.2e}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Rapport : {args.output}", flush=True)


if __name__ == "__main__":
    main()
