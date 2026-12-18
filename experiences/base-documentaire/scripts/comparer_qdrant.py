"""Compare les variantes Qdrant entre elles, question par question, et chiffre le bruit d'Opinel.

Usage : python scripts/comparer_qdrant.py   -> resultats/comparaison-qdrant.json
« rag-relu » est l'ancien RAG numpy, relu avec la même sévérité que les variantes Qdrant ; les notes publiées de
`rag` ne changent pas. Les corrections de ces lignes sont dans corrections_manuelles.json.
"""
import json

from commun import EXP
from noter import noter

VARIANTES = ["qdrant_dense", "qdrant_dense_filtre", "qdrant_dense_strict", "qdrant_hybride",
             "qdrant_hybride_filtre", "qdrant_hybride_strict"]
POINTS = {"juste": 1, "partiel": 0.5, "faux": 0}


def notes(fichier, modele, approche, questions, corrections):
    """Notes d'un fichier de réponses, corrections manuelles comprises."""
    res = {}
    for ligne in fichier.read_text().splitlines():
        r = json.loads(ligne)
        res[r["id"]] = corrections.get((r["id"], modele, approche)) or noter(questions[r["id"]], r["reponse"])[0]
    return res


def bilan(n, questions, temoin=None):
    b = {k: sum(v == k for v in n.values()) for k in POINTS}
    b["score"] = round(100 * sum(POINTS[v] for v in n.values()) / len(n), 1)
    for c in ("simple", "combinee", "obsolete", "piege"):
        b[c] = sum(v == "juste" for i, v in n.items() if questions[i]["categorie"] == c)
    if temoin:
        b["mieux"] = sorted(i for i in n if POINTS[n[i]] > POINTS[temoin[i]])
        b["moins_bien"] = sorted(i for i in n if POINTS[n[i]] < POINTS[temoin[i]])
    return b


def main():
    questions = {q["id"]: q for q in json.loads((EXP / "questions.json").read_text())}
    corrections = {(c["id"], c["modele"], c["approche"]): c["note"]
                   for c in json.loads((EXP / "corrections_manuelles.json").read_text())}
    # Les trois corrections publiées de `rag` valent aussi pour sa relecture.
    for (i, m, a), note in list(corrections.items()):
        if a == "rag":
            corrections.setdefault((i, m, "rag-relu"), note)
    sortie = {}
    for m in ("qwen", "opinel"):
        fichiers = {a: EXP / "resultats" / f"{m}-{a}.jsonl" for a in VARIANTES}
        fichiers["rag-relu"] = EXP / "resultats" / f"{m}-rag.jsonl"
        for f in sorted((EXP / "resultats" / "repetitions").glob(f"{m}-*.jsonl")):
            fichiers[f.stem.removeprefix(f"{m}-")] = f
        toutes = {a: notes(f, m, a, questions, corrections) for a, f in fichiers.items()}
        temoin = toutes["qdrant_dense"]
        sortie[m] = {a: bilan(n, questions, None if a == "qdrant_dense" else temoin) for a, n in toutes.items()}
        for a, b in sortie[m].items():
            print(m, a, {k: v for k, v in b.items()})
    (EXP / "resultats" / "comparaison-qdrant.json").write_text(
        json.dumps(sortie, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
