"""Pose les questions du jeu de test à un modèle selon une approche, et enregistre réponses et mesures.

Usage :
  python scripts/evaluer.py --modele opinel|qwen --approche long|rag|lora|rag_lora|qdrant_*
                            [--adaptateur adaptateurs/qwen] [--questions O03,S01] [--sortie resultats/...]
"""
import argparse
import json
import time
from pathlib import Path

from qdrant_index import VARIANTES
from commun import CONSIGNE_DOCS, CONSIGNE_LORA, EXP, MODELES, Modele, bloc_document, corpus

K = 5  # passages récupérés en RAG


def systeme_long(docs):
    pages = "\n".join(bloc_document(pid, t) for pid, t in docs.items())
    return f"{CONSIGNE_DOCS}\n\n# Documents\n\n{pages}"


def systeme_rag(passages, consigne=CONSIGNE_DOCS):
    extraits = "\n".join(bloc_document(p["page"], p["texte"]) for p in passages)
    return f"{consigne}\n\n# Documents\n\n{extraits}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True, choices=list(MODELES))
    a.add_argument("--approche", required=True, choices=["long", "rag", "lora", "rag_lora", *VARIANTES])
    a.add_argument("--adaptateur")
    a.add_argument("--corpus", default=str(EXP / "corpus"))
    a.add_argument("--index", default=str(EXP / "index"))
    a.add_argument("--questions", default="")
    a.add_argument("--fichier-questions", default=str(EXP / "questions.json"))
    a.add_argument("--sortie")
    a.add_argument("--max-tokens", type=int, default=2048)
    args = a.parse_args()

    import mlx.core as mx

    questions = json.loads(Path(args.fichier_questions).read_text())
    if args.questions:
        voulues = set(args.questions.split(","))
        questions = [q for q in questions if q["id"] in voulues]
    sortie = Path(args.sortie or EXP / "resultats" / f"{args.modele}-{args.approche}.jsonl")
    sortie.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    adaptateur = args.adaptateur if args.approche in ("lora", "rag_lora") else None
    if args.approche in ("lora", "rag_lora") and not adaptateur:
        adaptateur = str(EXP / "adaptateurs" / args.modele)
    modele = Modele(args.modele, adaptateur=adaptateur)
    chargement = time.perf_counter() - t0
    mx.reset_peak_memory()

    preparation = {"chargement_modele_s": round(chargement, 2)}
    cache = prefixe = index = None
    if args.approche == "long":
        systeme = systeme_long(corpus(args.corpus))
        prefixe = modele.prefixe_commun(systeme)
        t = time.perf_counter()
        cache = modele.preremplir(prefixe[:-1])
        prefixe = prefixe[:-1]
        preparation["preremplissage_corpus_s"] = round(time.perf_counter() - t, 2)
        preparation["jetons_corpus"] = len(prefixe)
    elif args.approche in ("rag", "rag_lora"):
        from rag_index import Index
        t = time.perf_counter()
        index = Index(args.index)
        preparation["chargement_index_s"] = round(time.perf_counter() - t, 2)
    elif args.approche in VARIANTES:
        from qdrant_index import IndexQdrant
        t = time.perf_counter()
        index = IndexQdrant(args.approche)
        index.chercher("échauffement", K)
        preparation["chargement_index_s"] = round(time.perf_counter() - t, 2)
    print(json.dumps(preparation), flush=True)

    with sortie.open("w") as f:
        for q in questions:
            debut = time.perf_counter()
            recuperes = []
            if args.approche == "long":
                r = modele.generer(systeme, q["question"], args.max_tokens, cache=cache, jetons_prefixe=prefixe)
            elif args.approche == "lora":
                r = modele.generer(CONSIGNE_LORA, q["question"], args.max_tokens)
            else:
                recuperes = index.chercher(q["question"], K)
                r = modele.generer(systeme_rag(recuperes), q["question"], args.max_tokens)
            r.update(id=q["id"], modele=args.modele, approche=args.approche,
                     latence_totale_s=round(time.perf_counter() - debut, 2),
                     pages_recuperees=[p["page"] for p in recuperes])
            if args.approche in VARIANTES:
                r.update(index.durees)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q['id']} {r['latence_totale_s']:6.1f}s {r['jetons_generes']:4d} tok | "
                  f"{r['reponse'][:110]!r}", flush=True)
    resume = dict(preparation, pic_memoire_go=round(mx.get_peak_memory() / 1e9, 2), modele=args.modele,
                  approche=args.approche, questions=len(questions))
    sortie.with_suffix(".mesures.json").write_text(json.dumps(resume, indent=1))
    print(json.dumps(resume))


if __name__ == "__main__":
    main()
