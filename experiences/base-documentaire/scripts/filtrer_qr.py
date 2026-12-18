"""Retire des paires générées toute question du jeu de test ou trop proche d'elle, puis sépare train / valid.

Critères de retrait : même question après normalisation, ou similarité cosinus des embeddings
(Qwen3-Embedding-0.6B, encodage « query ») supérieure à SEUIL avec une question du jeu de test.
Usage : python scripts/filtrer_qr.py [--entree donnees/qr_brut.jsonl] [--sortie donnees]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from commun import EXP, normaliser
from rag_index import encodeur

SEUIL = 0.85


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--entree", default=str(EXP / "donnees" / "qr_brut.jsonl"))
    a.add_argument("--sortie", default=str(EXP / "donnees"))
    a.add_argument("--valid", type=float, default=0.1)
    args = a.parse_args()
    paires = [json.loads(l) for l in Path(args.entree).read_text().splitlines()]
    test = json.loads((EXP / "questions.json").read_text())
    m = encodeur()
    enc = lambda xs: m.encode(xs, prompt_name="query", normalize_embeddings=True, convert_to_numpy=True)
    sim = enc([p["question"] for p in paires]) @ enc([q["question"] for q in test]).T
    norm_test = {normaliser(q["question"]).strip(" ?") for q in test}
    gardees, retirees = [], []
    for i, p in enumerate(paires):
        j = int(np.argmax(sim[i]))
        if normaliser(p["question"]).strip(" ?") in norm_test or sim[i, j] > SEUIL:
            retirees.append(dict(p, question_test=test[j]["id"], similarite=round(float(sim[i, j]), 3)))
        else:
            gardees.append(dict(p, similarite_max=round(float(sim[i, j]), 3)))
    random.Random(0).shuffle(gardees)
    n_valid = max(1, int(len(gardees) * args.valid))
    sortie = Path(args.sortie)
    for nom, lot in (("valid", gardees[:n_valid]), ("train", gardees[n_valid:]), ("retirees", retirees)):
        (sortie / f"{nom}.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in lot))
    resume = {"brutes": len(paires), "retirees": len(retirees), "train": len(gardees) - n_valid, "valid": n_valid,
              "seuil": SEUIL, "similarite_max_gardee": max(p["similarite_max"] for p in gardees)}
    (sortie / "filtrage.json").write_text(json.dumps(resume, indent=1))
    print(json.dumps(resume, indent=1))


if __name__ == "__main__":
    main()
