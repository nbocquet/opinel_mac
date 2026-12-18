"""RAG : découpage du corpus, embeddings locaux (Qwen3-Embedding-0.6B) et index sur disque.

Usage : python scripts/rag_index.py [--corpus corpus] [--sortie index] [--pages id1,id2]
Avec --pages, seules ces pages sont redécoupées et réencodées (mise à jour incrémentale).
"""
import argparse
import json
import re
import resource
import time
from pathlib import Path

import numpy as np

from commun import EMBEDDING, EXP, corpus

TAILLE_MAX = 900  # caractères par passage


def decouper(page_id, texte):
    """Un passage par section « ## », redécoupé par paragraphes au-delà de TAILLE_MAX.

    Chaque passage reprend le titre et la ligne de date de la page, pour que le modèle
    voie la date et le statut (obsolète, archivée) de chaque extrait.
    """
    lignes = texte.strip().splitlines()
    titre = lignes[0].lstrip("# ").strip()
    entete = next((l for l in lignes[1:4] if l.startswith("_")), "")
    corps = "\n".join(l for l in lignes[1:] if l != entete).strip()
    sections = re.split(r"\n(?=## )", corps)
    passages = []
    for section in sections:
        courant = ""
        for paragraphe in section.split("\n\n"):
            if courant and len(courant) + len(paragraphe) > TAILLE_MAX:
                passages.append(courant.strip())
                courant = ""
            courant += paragraphe + "\n\n"
        if courant.strip():
            passages.append(courant.strip())
    return [{"page": page_id, "texte": f"# {titre}\n{entete}\n\n{p}"} for p in passages]


def encodeur():
    import torch
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(EMBEDDING), device="mps" if torch.backends.mps.is_available() else "cpu",
                               model_kwargs={"dtype": torch.float32})


def encoder_documents(modele, textes):
    return modele.encode(textes, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)


def encoder_requete(modele, question):
    return modele.encode([question], prompt_name="query", normalize_embeddings=True, convert_to_numpy=True)[0]


def construire(dossier_corpus, sortie, pages=None, modele=None):
    debut = time.perf_counter()
    modele = modele or encodeur()
    charge = time.perf_counter()
    docs = corpus(dossier_corpus)
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    if pages:
        anciens = json.loads((sortie / "passages.json").read_text())
        vecteurs = np.load(sortie / "vecteurs.npy")
        garder = [i for i, p in enumerate(anciens) if p["page"] not in pages]
        nouveaux = [p for pid in pages for p in decouper(pid, docs[pid])]
        nv = encoder_documents(modele, [p["texte"] for p in nouveaux])
        passages = [anciens[i] for i in garder] + nouveaux
        vecteurs = np.concatenate([vecteurs[garder], nv])
    else:
        passages = [p for pid, t in docs.items() for p in decouper(pid, t)]
        vecteurs = encoder_documents(modele, [p["texte"] for p in passages])
    (sortie / "passages.json").write_text(json.dumps(passages, ensure_ascii=False, indent=0))
    np.save(sortie / "vecteurs.npy", vecteurs.astype(np.float32))
    fin = time.perf_counter()
    mesures = {
        "passages": len(passages), "pages": len(docs) if not pages else len(pages),
        "chargement_embedding_s": round(charge - debut, 2), "encodage_s": round(fin - charge, 2),
        "total_s": round(fin - debut, 2),
        "rss_max_go": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
    }
    (sortie / "mesures.json").write_text(json.dumps(mesures, indent=1))
    return mesures


class Index:
    def __init__(self, dossier, modele=None):
        dossier = Path(dossier)
        self.passages = json.loads((dossier / "passages.json").read_text())
        self.vecteurs = np.load(dossier / "vecteurs.npy")
        self.modele = modele or encodeur()

    def chercher(self, question, k=5):
        q = encoder_requete(self.modele, question)
        scores = self.vecteurs @ q
        ordre = np.argsort(-scores)[:k]
        return [dict(self.passages[i], score=float(scores[i])) for i in ordre]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--corpus", default=str(EXP / "corpus"))
    a.add_argument("--sortie", default=str(EXP / "index"))
    a.add_argument("--pages", default="")
    args = a.parse_args()
    print(json.dumps(construire(args.corpus, args.sortie, [p for p in args.pages.split(",") if p]), indent=1))
