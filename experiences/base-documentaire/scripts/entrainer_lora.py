"""Affinage LoRA avec mlx-lm (couches LoRALinear de mlx_lm.tuner) sur les paires question-réponse.

Boucle d'entraînement écrite ici plutôt que `mlx_lm.lora` : Opinel N°8 demande le chemin MLX de référence
et un routage MoE sans gradient (voir commun.Modele), que la commande mlx_lm.lora ne sait pas activer.
Perte calculée sur les seuls jetons de la réponse ; lots d'un exemple ; mêmes réglages pour les deux modèles.

Usage : python scripts/entrainer_lora.py --modele opinel|qwen [--epoques 3] [--lr 1e-4]
                                         [--depart adaptateurs/x] [--train donnees/train.jsonl] [--sortie ...]
"""
import argparse
import json
import random
import time
from pathlib import Path

from commun import CONSIGNE_LORA, EXP, Modele, appliquer_lora


def charger(chemin):
    return [json.loads(l) for l in Path(chemin).read_text().splitlines()]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True)
    a.add_argument("--train", default=str(EXP / "donnees" / "train.jsonl"))
    a.add_argument("--valid", default=str(EXP / "donnees" / "valid.jsonl"))
    a.add_argument("--epoques", type=float, default=3)
    a.add_argument("--lr", type=float, default=3e-5)
    a.add_argument("--depart", help="adaptateur existant à prolonger (mise à jour incrémentale)")
    a.add_argument("--sortie")
    a.add_argument("--sans-checkpoint", action="store_true", help="désactive le gradient checkpointing")
    args = a.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    t0 = time.perf_counter()
    modele = Modele(args.modele, entrainement=True)
    model = modele.model
    conf = appliquer_lora(model, args.modele)
    if args.depart:
        model.load_weights(str(Path(args.depart) / "adapters.safetensors"), strict=False)
    # Mémoire : sans ces deux réglages, Qwen3.5-9B montait à 18 Go et faisait swapper le Mac de 24 Go.
    mx.set_cache_limit(2 * 1024 ** 3)
    if not args.sans_checkpoint:
        from mlx_lm.tuner.trainer import grad_checkpoint
        grad_checkpoint(model.layers[0])
    entrainables = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))

    def encoder(lot):
        return [modele.exemple_entrainement(CONSIGNE_LORA, p["question"], p["reponse"]) for p in lot]

    train, valid = encoder(charger(args.train)), encoder(charger(args.valid))

    def perte(model, x, cible, masque):
        logits = model(x)
        ce = nn.losses.cross_entropy(logits, cible) * masque
        return ce.sum() / masque.sum()

    def lot(prompt, reponse):
        seq = prompt + reponse
        x = mx.array(seq[:-1])[None]
        cible = mx.array(seq[1:])[None]
        masque = mx.array([0.0] * (len(prompt) - 1) + [1.0] * len(reponse))[None]
        return x, cible, masque

    def evaluer():
        model.eval()
        total = sum(perte(model, *lot(p, r)).item() for p, r in valid) / len(valid)
        model.train()
        return total

    pas_total = int(len(train) * args.epoques)
    opt = optim.Adam(learning_rate=optim.cosine_decay(args.lr, pas_total, args.lr / 10))
    grad = nn.value_and_grad(model, perte)
    model.train()
    mx.reset_peak_memory()
    rng = random.Random(0)
    ordre = []
    debut, cumul, jetons, historique = time.perf_counter(), 0.0, 0, []
    perte_valid_initiale = evaluer() if valid else None
    for pas in range(1, pas_total + 1):
        if not ordre:
            ordre = list(range(len(train)))
            rng.shuffle(ordre)
        p, r = train[ordre.pop()]
        valeur, g = grad(model, *lot(p, r))
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state, valeur)
        cumul += valeur.item()
        jetons += len(p) + len(r)
        if pas % 50 == 0 or pas == pas_total:
            ecoule = time.perf_counter() - debut
            historique.append({"pas": pas, "perte_train": round(cumul / 50, 4), "secondes": round(ecoule, 1)})
            print(f"pas {pas}/{pas_total} perte {cumul / 50:.3f} {ecoule:.0f} s "
                  f"({jetons / ecoule:.0f} jetons/s, pic {mx.get_peak_memory() / 1e9:.1f} Go)", flush=True)
            cumul = 0.0
    duree = time.perf_counter() - debut
    perte_valid = evaluer() if valid else None
    sortie = Path(args.sortie or EXP / "adaptateurs" / args.modele)
    sortie.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(sortie / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    mesures = {"modele": args.modele, "exemples_train": len(train), "exemples_valid": len(valid),
               "epoques": args.epoques, "pas": pas_total, "lr": args.lr, "parametres_entraines": entrainables,
               "duree_entrainement_s": round(duree, 1), "duree_totale_s": round(time.perf_counter() - t0, 1),
               "jetons_par_s": round(jetons / duree), "pic_memoire_go": round(mx.get_peak_memory() / 1e9, 2),
               "perte_valid_initiale": perte_valid_initiale, "perte_valid_finale": perte_valid,
               "depart": args.depart, "historique": historique}
    (sortie / "adapter_config.json").write_text(json.dumps(dict(conf, modele=args.modele), indent=1))
    (sortie / "mesures.json").write_text(json.dumps(mesures, indent=1))
    print(json.dumps({k: v for k, v in mesures.items() if k != "historique"}, indent=1))


if __name__ == "__main__":
    main()
