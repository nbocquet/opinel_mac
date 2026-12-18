"""Coût de mise à jour : une page change (restauration : titre-restaurant de 10 € à 11 €).

Pour chaque approche, mesure le temps entre « la page est modifiée » et « la réponse a changé » :
  long : rien à préparer, il faut repréremplir le corpus modifié (mesuré par evaluer.py), puis répondre ;
  rag  : réencoder les passages de la seule page modifiée, puis répondre ;
  lora : régénérer les paires de la page (Qwen3.5-9B), prolonger l'adaptateur sur ces paires mêlées à un
         échantillon des anciennes (pour limiter l'oubli), puis répondre.
Usage : python scripts/mesurer_maj.py --modele opinel|qwen [--approches long,rag,lora]
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from commun import EXP

PY = sys.executable
PAGE = "restauration"
DOSSIER = EXP / "maj" / "travail"


def lancer(*args):
    debut = time.perf_counter()
    subprocess.run([PY, *map(str, args)], check=True, cwd=EXP)
    return round(time.perf_counter() - debut, 1)


def demander(modele, approche, nom, **options):
    sortie = DOSSIER / f"{modele}-{approche}-{nom}.jsonl"
    extra = [x for k, v in options.items() for x in (f"--{k}", v)]
    lancer("scripts/evaluer.py", "--modele", modele, "--approche", approche, "--fichier-questions",
           EXP / "maj" / "question.json", "--sortie", sortie, *extra)
    r = json.loads(sortie.read_text().splitlines()[0])
    m = json.loads(sortie.with_suffix(".mesures.json").read_text())
    return r, m


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True)
    a.add_argument("--approches", default="long,rag,lora")
    a.add_argument("--epoques-maj", type=float, default=1, help="époques de l'entraînement incrémental LoRA")
    args = a.parse_args()
    DOSSIER.mkdir(parents=True, exist_ok=True)
    corpus_maj = DOSSIER / "corpus"
    if not corpus_maj.exists():
        shutil.copytree(EXP / "corpus", corpus_maj)
        shutil.copy(EXP / "maj" / f"{PAGE}.md", corpus_maj / f"{PAGE}.md")
    resultats = {}
    for approche in args.approches.split(","):
        res = {}
        if approche == "long":
            avant, _ = demander(args.modele, "long", "avant")
            apres, m = demander(args.modele, "long", "apres", corpus=corpus_maj)
            res["preparation_s"] = m["preremplissage_corpus_s"]
        elif approche == "rag":
            index_maj = DOSSIER / "index"
            shutil.rmtree(index_maj, ignore_errors=True)
            shutil.copytree(EXP / "index", index_maj)
            avant, _ = demander(args.modele, "rag", "avant")
            res["reindexation_processus_s"] = lancer("scripts/rag_index.py", "--corpus", corpus_maj, "--sortie",
                                                     index_maj, "--pages", PAGE)
            res["preparation_s"] = json.loads((index_maj / "mesures.json").read_text())["total_s"]
            apres, m = demander(args.modele, "rag", "apres", corpus=corpus_maj, index=index_maj)
        else:
            base = EXP / "adaptateurs" / args.modele
            avant, _ = demander(args.modele, "lora", "avant", adaptateur=base)
            qr = DOSSIER / "qr_page.jsonl"
            if not qr.exists():
                res["generation_qr_s"] = lancer("scripts/generer_qr.py", "--corpus", corpus_maj, "--pages", PAGE,
                                                "--sortie", qr)
            else:
                res["generation_qr_s"] = json.loads(qr.with_suffix(".mesures.json").read_text())["duree_s"]
            nouvelles = [json.loads(l) for l in qr.read_text().splitlines()]
            anciennes = [json.loads(l) for l in (EXP / "donnees" / "train.jsonl").read_text().splitlines()
                         if json.loads(l)["page"] != PAGE]
            melange = nouvelles * 3 + random.Random(0).sample(anciennes, 3 * len(nouvelles))
            train = DOSSIER / f"train-maj-{args.modele}.jsonl"
            train.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in melange))
            sortie = EXP / "adaptateurs" / f"{args.modele}-maj"
            res["entrainement_processus_s"] = lancer("scripts/entrainer_lora.py", "--modele", args.modele, "--depart",
                                                     base, "--train", train, "--valid", EXP / "donnees" / "valid.jsonl",
                                                     "--epoques", args.epoques_maj, "--sortie", sortie)
            res["entrainement_s"] = json.loads((sortie / "mesures.json").read_text())["duree_entrainement_s"]
            res["preparation_s"] = round(res["generation_qr_s"] + res["entrainement_s"], 1)
            apres, m = demander(args.modele, "lora", "apres", adaptateur=sortie)
        res.update(reponse_avant=avant["reponse"], reponse_apres=apres["reponse"],
                   latence_apres_s=apres["latence_totale_s"],
                   change=("11" in apres["reponse"]) and ("11" not in avant["reponse"]))
        res["delai_total_s"] = round(res["preparation_s"] + res["latence_apres_s"], 1)
        cle = approche if approche != "lora" or args.epoques_maj == 1 else f"lora_{args.epoques_maj:g}ep"
        res["epoques_maj"] = args.epoques_maj if approche == "lora" else None
        resultats[cle] = res
        print(approche, json.dumps(res, ensure_ascii=False), flush=True)
    chemin = EXP / "resultats" / f"maj-{args.modele}.json"
    anciens = json.loads(chemin.read_text()) if chemin.exists() else {}
    anciens.update(resultats)
    chemin.write_text(json.dumps(anciens, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
