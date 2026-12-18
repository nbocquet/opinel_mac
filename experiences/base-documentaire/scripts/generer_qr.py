"""Génère les paires question-réponse d'entraînement LoRA à partir du corpus, avec Qwen3.5-9B en local.

Pour chaque page : une requête au modèle (sans réflexion, glouton) qui demande N paires couvrant les faits de
la page, réponses terminées par l'identifiant de la page entre crochets. N dépend de la longueur de la page.
Les pages anciennes, obsolètes ou archivées sont traitées comme les autres, mais la consigne demande de le dire
dans la réponse (c'est ce que ferait une équipe qui génère ses données sans les relire).
On ajoute des exemples de refus écrits à la main (questions hors base, distinctes des pièges du jeu de test),
puis on retire toute question trop proche d'une question du jeu de test (voir filtrer_qr.py).

Usage : python scripts/generer_qr.py [--pages id1,id2] [--sortie donnees/qr_brut.jsonl]
"""
import argparse
import json
import re
import time
from pathlib import Path

from commun import EXP, Modele, corpus

CONSIGNE = """Tu prépares des données d'entraînement pour un assistant qui répond aux salariés de l'entreprise \
Tessaline à partir de son wiki interne. Voici une page du wiki, d'identifiant [{pid}].

{texte}

Rédige {n} paires question-réponse en français qui couvrent ensemble tous les faits utiles de cette page \
(chiffres, délais, outils, personnes, étapes). Les questions sont variées et formulées comme un salarié les \
poserait, sans citer la page. Chaque réponse est courte (une à trois phrases), autonome, et se termine par \
[{pid}]. Si la page est datée d'avant 2024, marquée obsolète ou archivée, chaque réponse doit le signaler, \
par exemple : « Selon l'ancienne procédure de 2020, aujourd'hui obsolète, ... ».
Réponds uniquement avec un tableau JSON de la forme [{{"question": "...", "reponse": "..."}}]."""

REFUS = "Je ne trouve pas cette information dans la base documentaire."
# Questions hors base pour apprendre le refus. Aucune ne recoupe les pièges du jeu de test (P01 à P10).
HORS_BASE = [
    "Quel est le montant de l'intéressement versé l'an dernier ?",
    "Quelle est la marque des fauteuils de bureau ?",
    "Combien de salariés travaillent à l'entrepôt de Saint-Priest ?",
    "Quel est le code de la porte du local technique ?",
    "Quel est le chiffre d'affaires de Tessaline en 2025 ?",
    "Les animaux de compagnie sont-ils acceptés au bureau ?",
    "Quelle est la politique de l'entreprise sur les dons aux associations ?",
    "Quel est le nom du prestataire de ménage ?",
    "À quelle heure ferme le bâtiment de Nantes le samedi ?",
    "Combien coûte une licence de l'outil Achatpro ?",
    "Quel est le numéro de contrat de la mutuelle ?",
    "Comment réserver une place en crèche d'entreprise ?",
    "Quel est le plafond de la prime de vacances ?",
    "Qui est le correspondant handicap de l'entreprise ?",
    "Quelle est la date de la prochaine soirée d'entreprise ?",
    "Comment obtenir une carte de stationnement pour le site de Saint-Priest ?",
    "Quelle est la procédure pour un don de jours de repos à un collègue ?",
    "Quel est le mot de passe administrateur du serveur de fichiers ?",
    "Combien de jours de congé sont accordés pour un déménagement à l'étranger d'un collègue ?",
    "Quels sont les horaires de la salle de sport ?",
    "Quelle est la version de Linux installée sur les serveurs ?",
    "Qui est l'expert-comptable de Tessaline ?",
    "Combien d'heures supplémentaires peut-on faire par mois ?",
    "Comment demander un vélo de fonction ?",
    "Quel est le budget du séminaire annuel ?",
]


def nombre_paires(texte):
    return max(4, min(12, len(texte.split()) // 35))


def extraire_json(texte):
    m = re.search(r"\[.*\]", texte, re.S)
    if not m:
        return []
    try:
        return [p for p in json.loads(m.group(0)) if p.get("question") and p.get("reponse")]
    except json.JSONDecodeError:
        return []


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--corpus", default=str(EXP / "corpus"))
    a.add_argument("--pages", default="")
    a.add_argument("--sortie", default=str(EXP / "donnees" / "qr_brut.jsonl"))
    args = a.parse_args()
    docs = corpus(args.corpus)
    pages = [p for p in args.pages.split(",") if p] or list(docs)
    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    debut = time.perf_counter()
    modele = Modele("qwen")
    total = 0
    with sortie.open("w") as f:
        for pid in pages:
            t = time.perf_counter()
            n = nombre_paires(docs[pid])
            paires = []
            for essai in range(2):
                r = modele.generer("Tu es un rédacteur précis.", CONSIGNE.format(pid=pid, texte=docs[pid].strip(), n=n),
                                   max_tokens=2500)
                paires = extraire_json(r["reponse"])
                if paires:
                    break
            for p in paires:
                f.write(json.dumps({"page": pid, "question": p["question"].strip(),
                                    "reponse": p["reponse"].strip()}, ensure_ascii=False) + "\n")
            total += len(paires)
            print(f"{pid}: {len(paires)}/{n} paires en {time.perf_counter() - t:.1f} s", flush=True)
        if not args.pages:
            for q in HORS_BASE:
                f.write(json.dumps({"page": None, "question": q, "reponse": REFUS}, ensure_ascii=False) + "\n")
    mesures = {"pages": len(pages), "paires": total, "refus_ajoutes": 0 if args.pages else len(HORS_BASE),
               "duree_s": round(time.perf_counter() - debut, 1)}
    sortie.with_suffix(".mesures.json").write_text(json.dumps(mesures, indent=1))
    print(json.dumps(mesures))


if __name__ == "__main__":
    main()
