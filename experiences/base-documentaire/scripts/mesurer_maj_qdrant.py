"""Délai de mise à jour d'une page avec Qdrant : même modification que mesurer_maj.py (titre-restaurant à 11 €).

La page est remplacée dans la collection, la question posée aux deux modèles, puis la page d'origine remise.
Usage : python scripts/mesurer_maj_qdrant.py   -> resultats/maj-qdrant.json
"""
import json
import subprocess
import sys
import time

from commun import EXP
from qdrant_index import bm25, client, mettre_a_jour_page
from rag_index import encodeur

PAGE = "restauration"


def demander(modele, approche, nom):
    sortie = EXP / "maj" / "travail" / f"{modele}-{approche}-{nom}.jsonl"
    subprocess.run([sys.executable, "scripts/evaluer.py", "--modele", modele, "--approche", approche,
                    "--fichier-questions", "maj/question.json", "--sortie", str(sortie)], check=True, cwd=EXP)
    return json.loads(sortie.read_text().splitlines()[0])


def main():
    debut = time.perf_counter()
    dense, lexical = encodeur(), bm25()
    chargement = round(time.perf_counter() - debut, 2)
    mettre_a_jour_page(PAGE, (EXP / "corpus" / f"{PAGE}.md").read_text(), dense, lexical)  # échauffement
    avant = {m: demander(m, "qdrant_hybride_filtre", "avant")["reponse"] for m in ("qwen", "opinel")}
    maj = mettre_a_jour_page(PAGE, (EXP / "maj" / f"{PAGE}.md").read_text(), dense, lexical)
    res = {"chargement_encodeurs_s": chargement, "mise_a_jour": maj, "modeles": {}}
    try:
        for m in ("qwen", "opinel"):
            r = demander(m, "qdrant_hybride_filtre", "apres")
            res["modeles"][m] = {"reponse_avant": avant[m], "reponse_apres": r["reponse"],
                                 "latence_apres_s": r["latence_totale_s"],
                                 "change": "11" in r["reponse"] and "11" not in avant[m]}
    finally:
        mettre_a_jour_page(PAGE, (EXP / "corpus" / f"{PAGE}.md").read_text(), dense, lexical)
    # Changer seulement le statut d'une page : aucune vectorisation.
    from qdrant_client import models as m
    q = client()
    filtre = m.Filter(must=[m.FieldCondition(key="page", match=m.MatchValue(value=PAGE))])
    t = time.perf_counter()
    q.set_payload("base_documentaire", {"statut": "obsolete"}, points=filtre, wait=True)
    res["changer_statut_s"] = round(time.perf_counter() - t, 4)
    q.set_payload("base_documentaire", {"statut": "en_vigueur"}, points=filtre, wait=True)
    (EXP / "resultats" / "maj-qdrant.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
