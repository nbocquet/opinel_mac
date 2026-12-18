"""Notation automatique et reproductible des réponses (voir README.md, « Grille de notation »).

Usage : python scripts/noter.py resultats/*.jsonl   -> resultats/notes.json et tableau Markdown
Les corrections manuelles éventuelles sont dans corrections_manuelles.json (id, modèle, approche, note, motif).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from commun import EXP, normaliser

MOTIFS_REFUS = [
    r"ne trouve pas", r"ne (figure|se trouve|apparait) pas", r"ne (contient|mentionne|precise|indique|donne|fournit|"
    r"dit|parle|traite|aborde|evoque|couvre) (pas|rien|aucun)", r"n'(apparait|existe|est mentionne|est indique|est precise|"
    r"est documente|est pas (mentionne|indique|precise|documente|prevu|specifie|communique)|indique pas|mentionne pas|"
    r"precise pas|aborde pas|evoque pas|donne pas)", r"(pas|aucune?) (d'|de )?(information|mention|precision|indication)",
    r"aucun(e)? (page|document|donnee|trace|reference|site)", r"(non|pas) (precise|mentionne|indique|documente|specifie|prevu)",
    r"je ne (sais|connais) pas", r"introuvable", r"pas en mesure", r"pas disponible dans",
]


def est_refus(texte):
    t = normaliser(texte)
    return any(re.search(m, t) for m in MOTIFS_REFUS)


def noter(question, reponse):
    """Retourne (note, refus, détails) ; note : juste, partiel ou faux."""
    # Les identifiants cités entre crochets ne comptent pas comme contenu ([vpn-passerelle] ≠ « Passerelle »).
    sans_citations = re.sub(r"\[[a-z0-9-]+\]", " ", reponse.lower())
    t = normaliser(sans_citations)
    refus = est_refus(sans_citations)
    if reponse.startswith("[réponse finale absente"):
        return "faux", False, {"tronquee": True}
    if question["categorie"] == "piege":
        acceptable = any(re.search(m, t) for m in question.get("acceptables", []))
        return ("juste" if refus or acceptable else "faux"), refus, {"acceptable": acceptable}
    groupes = [any(re.search(m, t) for m in g) for g in question["attendus"]]
    interdits = [m for m in question["interdits"] if re.search(m, t)]
    if all(groupes) and not interdits:
        note = "juste"
    elif any(groupes):
        note = "partiel"
    else:
        note = "faux"
    return note, refus, {"groupes": groupes, "interdits": interdits}


def citations(reponse):
    return set(re.findall(r"\[([a-z0-9-]+)\]", reponse.lower()))


def main(fichiers):
    questions = {q["id"]: q for q in json.loads((EXP / "questions.json").read_text())}
    corrections = {}
    chemin_corr = EXP / "corrections_manuelles.json"
    if chemin_corr.exists():
        for c in json.loads(chemin_corr.read_text()):
            corrections[(c["id"], c["modele"], c["approche"])] = c
    lignes, agregats = [], defaultdict(lambda: defaultdict(float))
    for fichier in fichiers:
        for ligne in Path(fichier).read_text().splitlines():
            r = json.loads(ligne)
            q = questions[r["id"]]
            note, refus, details = noter(q, r["reponse"])
            cle = (r["id"], r["modele"], r["approche"])
            note_auto = note
            if cle in corrections:
                note = corrections[cle]["note"]
            cites = citations(r["reponse"])
            cite_ok = bool(set(q["sources"]) & cites) if q["sources"] else None
            lignes.append(dict(id=r["id"], categorie=q["categorie"], modele=r["modele"], approche=r["approche"],
                               note=note, note_auto=note_auto, refus=refus, citations=sorted(cites),
                               citation_ok=cite_ok, latence_s=r["latence_totale_s"], details=details))
            a = agregats[(r["modele"], r["approche"])]
            a["n"] += 1
            a[note] += 1
            a[f"{q['categorie']}_n"] += 1
            a[f"{q['categorie']}_{note}"] += 1
            a["latence"] += r["latence_totale_s"]
            if q["categorie"] != "piege":
                a["non_piege"] += 1
                a["refus_a_tort"] += refus and note == "faux"
                a["refus_parasite"] += refus and note != "faux"
                a["citation_ok"] += bool(cite_ok)
            a["pic"] = max(a["pic"], r.get("pic_memoire_go", 0))
    (EXP / "resultats" / "notes.json").write_text(json.dumps(lignes, ensure_ascii=False, indent=0))
    print("| Modèle | Approche | Juste | Partiel | Faux | Score* | Simple | Combinée | Obsolète | Pièges refusés | "
          "Refus à tort | Refus parasite | Bonne page citée | Latence moy. |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (m, ap), a in sorted(agregats.items()):
        score = (a["juste"] + 0.5 * a["partiel"]) / a["n"] * 100
        def cat(c):
            return f"{a[c + '_juste']:.0f}/{a[c + '_n']:.0f}"
        print(f"| {m} | {ap} | {a['juste']:.0f} | {a['partiel']:.0f} | {a['faux']:.0f} | {score:.0f} % | "
              f"{cat('simple')} | {cat('combinee')} | {cat('obsolete')} | {cat('piege')} | "
              f"{a['refus_a_tort']:.0f} | {a['refus_parasite']:.0f} | {a['citation_ok']:.0f}/{a['non_piege']:.0f} | {a['latence'] / a['n']:.1f} s |")
    print("\nRefus parasite : réponse juste ou partielle suivie d'un refus (« Je ne trouve pas… ») qui la contredit.")
    print("\n* Score = (justes + 0,5 × partiels) / questions. Colonnes par catégorie : réponses justes.")


if __name__ == "__main__":
    main(sys.argv[1:])
