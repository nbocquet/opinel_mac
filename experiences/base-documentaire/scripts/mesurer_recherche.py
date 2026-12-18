"""Recherche seule, sans génération : pages retrouvées, écart avec numpy, temps et mémoire.

Usage : python scripts/mesurer_recherche.py   (serveur Qdrant lancé et collection chargée)
-> resultats/recherche.json
"""
import json
import statistics
import subprocess
import time

import numpy as np

from commun import EXP
from qdrant_index import VARIANTES, IndexQdrant, bm25, lire_etiquettes
from rag_index import Index, encoder_requete, encodeur

K, TOURS = 5, 5


def qualite(questions, pages_par_question, etiquettes):
    """Au moins une page source, et toutes les pages sources, parmi les k passages ; par catégorie."""
    bilan = {}
    for q in questions:
        if not q["sources"]:
            continue
        trouvees = set(pages_par_question[q["id"]])
        for cat in (q["categorie"], "total"):
            b = bilan.setdefault(cat, {"n": 0, "une_source": 0, "toutes_sources": 0})
            b["n"] += 1
            b["une_source"] += bool(set(q["sources"]) & trouvees)
            b["toutes_sources"] += set(q["sources"]) <= trouvees
    compte = {s: sum(etiquettes[p]["statut"] == s for ps in pages_par_question.values() for p in ps)
              for s in ("obsolete", "partielle")}
    return {"par_categorie": bilan, "passages_recuperes": compte,
            "sources_manquantes": {q["id"]: sorted(set(q["sources"]) - set(pages_par_question[q["id"]]))
                                   for q in questions if set(q["sources"]) - set(pages_par_question[q["id"]])}}


def resume(xs):
    xs = sorted(xs)
    return {"mediane_ms": round(statistics.median(xs), 3), "p95_ms": round(xs[int(0.95 * (len(xs) - 1))], 3)}


def main():
    questions = json.loads((EXP / "questions.json").read_text())
    etiquettes, modele, lexical = lire_etiquettes(), encodeur(), bm25()
    numpy_index = Index(EXP / "index", modele)
    reference = {q["id"]: numpy_index.chercher(q["question"], K) for q in questions}
    sortie = {"numpy": qualite(questions, {i: [p["page"] for p in r] for i, r in reference.items()}, etiquettes)}

    vecteurs = [encoder_requete(modele, q["question"]) for q in questions]
    encodage, produit = [], []
    for _ in range(TOURS):
        for q, v in zip(questions, vecteurs):
            t = time.perf_counter()
            encoder_requete(modele, q["question"])
            encodage.append((time.perf_counter() - t) * 1e3)
            t = time.perf_counter()
            np.argsort(-(numpy_index.vecteurs @ v))[:K]
            produit.append((time.perf_counter() - t) * 1e3)
    sortie["numpy"].update(encodage_requete=resume(encodage), recherche=resume(produit))

    for nom in VARIANTES:
        index = IndexQdrant(nom, modele, lexical)
        index.chercher("échauffement", K)
        resultats, enc, rech = {}, [], []
        for _ in range(TOURS):
            for q in questions:
                resultats[q["id"]] = index.chercher(q["question"], K)
                enc.append(index.durees["encodage_requete_ms"])
                rech.append(index.durees["recherche_ms"])
        s = qualite(questions, {i: [p["page"] for p in r] for i, r in resultats.items()}, etiquettes)
        textes = lambda r: [p["texte"] for p in r]
        s["passages_differents_de_numpy"] = [i for i in resultats if textes(resultats[i]) != textes(reference[i])]
        s["ecart_score_max"] = (max(abs(a["score"] - b["score"]) for i in resultats
                                    for a, b in zip(resultats[i], reference[i])) if nom == "qdrant_dense" else None)
        s.update(encodage_requete=resume(enc), recherche=resume(rech),
                 pages={i: [p["page"] for p in r] for i, r in resultats.items()})
        sortie[nom] = s
    sortie["numpy"]["pages"] = {i: [p["page"] for p in r] for i, r in reference.items()}
    rss = subprocess.run("ps -o rss= -p $(pgrep -f bin/qdrant | head -1)", shell=True, capture_output=True, text=True)
    sortie["memoire"] = {"serveur_qdrant_rss_mo": round(int(rss.stdout) / 1024),
                         "vecteurs_numpy_mo": round(numpy_index.vecteurs.nbytes / 1e6, 2)}
    (EXP / "resultats" / "recherche.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=1) + "\n")
    for nom, s in sortie.items():
        if nom != "memoire":
            t = s["par_categorie"]
            print(nom, {c: f"{v['une_source']}/{v['toutes_sources']}/{v['n']}" for c, v in t.items()},
                  s["passages_recuperes"], "diff", len(s.get("passages_differents_de_numpy", [])),
                  s["encodage_requete"], s["recherche"], s["sources_manquantes"])
    print(sortie["memoire"], "écart de score max", sortie["qdrant_dense"]["ecart_score_max"])


if __name__ == "__main__":
    main()
