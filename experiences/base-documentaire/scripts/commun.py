"""Briques communes : corpus, chargement des deux modèles, génération mesurée, consignes."""
import copy
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent          # experiences/base-documentaire
RACINE = EXP.parent.parent                              # racine du dépôt opinel_mac
sys.path.insert(0, str(RACINE))

MODELES = {
    "opinel": {
        "nom": "Olala v1.0 mini 7A1B Opinel N°8 (maurienne-ai/Olala-v1.0-mini-7A1B-Opinel-N8)",
        "revision": "184f9b2d4e4bd02cec585ad20b441b44d3e07b55",
        "dossier": RACINE / "models" / "opinel-n8-mlx-n8",
        "licence": "Apache 2.0",
    },
    "qwen": {
        "nom": "Qwen3.5-9B instruct, MLX 4 bits (mlx-community/Qwen3.5-9B-MLX-4bit)",
        "revision": "938d8919941c6e7efd3c7150eff7fe9d12afa631",
        "dossier": EXP / "models" / "qwen3.5-9b-mlx-4bit",
        "licence": "Apache 2.0",
    },
}
EMBEDDING = EXP / "models" / "qwen3-embedding-0.6b"

REFUS = "Je ne trouve pas cette information dans la base documentaire."

CONSIGNE_DOCS = (
    "Tu es l'assistant de la documentation interne de l'entreprise Tessaline. "
    "Réponds en français, brièvement, uniquement à partir des documents fournis ci-dessous. "
    "Chaque document porte un identifiant entre crochets, par exemple [vpn-passerelle] ; "
    "cite le ou les identifiants des documents utilisés, entre crochets, à la fin de ta réponse. "
    "Si deux documents se contredisent, applique la version la plus récente et ignore les pages "
    "obsolètes ou archivées. "
    f"Si la réponse ne figure pas dans les documents, réponds : « {REFUS} » sans rien inventer."
)

CONSIGNE_LORA = (
    "Tu es l'assistant de la documentation interne de l'entreprise Tessaline. "
    "Réponds en français, brièvement, d'après la documentation interne en vigueur, "
    "et cite entre crochets l'identifiant de la page source. "
    f"Si tu ne connais pas la réponse, réponds : « {REFUS} » sans rien inventer."
)


def corpus(dossier=None):
    """{identifiant de page: texte}, l'identifiant étant le nom du fichier sans .md."""
    dossier = Path(dossier or EXP / "corpus")
    return {p.stem: p.read_text() for p in sorted(dossier.glob("*.md"))}


def bloc_document(page_id, texte):
    return f"[{page_id}]\n{texte.strip()}\n"


def normaliser(texte):
    texte = unicodedata.normalize("NFKD", texte.lower())
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    texte = texte.replace("\u202f", " ").replace("\u00a0", " ").replace("’", "'")
    return re.sub(r"[ \t]+", " ", texte)


class Modele:
    """Un modèle MLX chargé, avec sa mise en forme de chat et une génération gloutonne mesurée."""

    def __init__(self, cle, adaptateur=None, entrainement=False):
        import mlx.core as mx

        self.cle = cle
        info = MODELES[cle]
        if cle == "opinel":
            if entrainement or adaptateur:
                # Les noyaux Metal fusionnés n'ont pas de dérivée et ignorent les couches LoRA :
                # chemin MLX de référence (plus lent) pour entraîner et pour générer avec l'adaptateur.
                os.environ["OLALA_MLX_REF"] = "1"
                patch_routage_moe()
            from opinel_mlx import load_mlx_model
            self.model, self.tokenizer = load_mlx_model(info["dossier"], "gpu")
        else:
            from mlx_lm import load
            self.model, self.tokenizer = load(str(info["dossier"]))
        if adaptateur:
            charger_adaptateur(self.model, adaptateur)
        mx.eval(self.model.parameters())

    # --- mise en forme
    def messages(self, systeme, question):
        return [{"role": "system", "content": systeme}, {"role": "user", "content": question}]

    def gabarit(self, messages, generation=True):
        options = {"reasoning_effort": "low"} if self.cle == "opinel" else {"enable_thinking": False}
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation,
                                                  **options)

    def jetons(self, texte):
        return self.tokenizer.encode(texte, add_special_tokens=False)

    def exemple_entrainement(self, systeme, question, reponse):
        """(jetons du prompt, jetons de la réponse attendue) tels que le gabarit les rend."""
        m = self.messages(systeme, question)
        prompt = self.gabarit(m)
        complet = self.gabarit(m + [{"role": "assistant", "content": reponse}], generation=False)
        assert complet.startswith(prompt), "gabarit d'entraînement incohérent"
        return self.jetons(prompt), self.jetons(complet[len(prompt):])

    def extraire(self, texte):
        if self.cle != "opinel":
            return texte.strip()
        from opinel_mac import final_response
        try:
            return final_response(texte).strip()
        except ValueError:
            return "[réponse finale absente ou tronquée] " + texte[-400:]

    # --- génération
    def prefixe_commun(self, systeme):
        """Jetons communs à toutes les questions pour ce message système (pour le cache de prompt)."""
        a = self.jetons(self.gabarit(self.messages(systeme, "Question A ?")))
        b = self.jetons(self.gabarit(self.messages(systeme, "Autre chose B ?")))
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return a[:n]

    def preremplir(self, jetons_prefixe, morceau=2048):
        """Cache de prompt rempli avec le préfixe (tout sauf le dernier jeton)."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(self.model)
        x = jetons_prefixe
        for i in range(0, len(x), morceau):
            self.model(mx.array(x[i:i + morceau])[None], cache=cache)
            mx.eval([c.state for c in cache])
        return cache

    def generer(self, systeme, question, max_tokens=768, cache=None, jetons_prefixe=None):
        """Réponse finale et mesures ; cache : copie d'un préfixe prérempli (jetons_prefixe)."""
        import mlx.core as mx
        from mlx_lm import stream_generate

        jetons = self.jetons(self.gabarit(self.messages(systeme, question)))
        extra, reste = {}, jetons
        if cache is not None:
            assert jetons[:len(jetons_prefixe)] == jetons_prefixe
            extra["prompt_cache"] = copy.deepcopy(cache)
            reste = jetons[len(jetons_prefixe):]
        debut = time.perf_counter()
        morceaux, dernier = [], None
        for r in stream_generate(self.model, self.tokenizer, prompt=reste, max_tokens=max_tokens,
                                 sampler=lambda lp: mx.argmax(lp, axis=-1), **extra):
            morceaux.append(r.text)
            dernier = r
        duree = time.perf_counter() - debut
        brut = "".join(morceaux)
        return {
            "reponse": self.extraire(brut),
            "latence_s": round(duree, 2),
            "jetons_prompt": len(jetons),
            "jetons_calcules": len(reste),
            "jetons_generes": dernier.generation_tokens,
            "fin": dernier.finish_reason,
            "pic_memoire_go": round(mx.get_peak_memory() / 1e9, 2),
        }


def patch_routage_moe():
    """Sans gradient sur les indices du routage MoE d'Olala (argpartition), sinon la VJP échoue."""
    import mlx.core as mx
    from vendor.ovh_olala import kernels

    def moe_route(logits, expert_bias, top_k, scaling):
        scores = mx.sigmoid(logits)
        sel = scores + expert_bias.astype(mx.float32)
        inds = mx.stop_gradient(mx.argpartition(-sel, kth=top_k - 1, axis=-1)[..., :top_k])
        probs = mx.take_along_axis(scores, inds, axis=-1)
        probs = probs / (mx.sum(probs, axis=-1, keepdims=True) + 1e-20) * scaling
        return inds.astype(mx.uint32), probs

    kernels.moe_route = moe_route


def config_lora(cle):
    """Couches et projections adaptées : mêmes réglages pour les deux modèles, autant que possible."""
    base = {"rank": 16, "scale": 20.0, "dropout": 0.05}
    if cle == "opinel":
        # Projections d'entrée et de sortie du mixeur (Mamba-3 ou attention) et du MoE partagé.
        # moe_gate et in_proj_small sont lus par .weight dans le code d'Olala : exclus.
        base["keys"] = ["mixer.in_proj", "mixer_proj", "mlp.in_cat", "mlp.out_cat"]
    return {"num_layers": 16, "lora_parameters": base}


def appliquer_lora(model, cle):
    from mlx_lm.tuner.utils import linear_to_lora_layers

    conf = config_lora(cle)
    model.freeze()
    params = dict(conf["lora_parameters"])
    if "keys" in params:
        params["keys"] = set(params["keys"])
    linear_to_lora_layers(model, conf["num_layers"], params)
    return conf


def charger_adaptateur(model, dossier):
    conf = json.loads((Path(dossier) / "adapter_config.json").read_text())
    appliquer_lora(model, conf["modele"])
    model.load_weights(str(Path(dossier) / "adapters.safetensors"), strict=False)
    model.eval()
