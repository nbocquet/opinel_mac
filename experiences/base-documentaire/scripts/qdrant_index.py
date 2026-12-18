"""Index Qdrant (serveur local) sur les mêmes passages et vecteurs que l'index numpy.

Chaque point porte le vecteur dense de index/vecteurs.npy, un vecteur creux BM25 et les métadonnées de
etiquettes.json. Usage : python scripts/qdrant_index.py   (serveur lancé par scripts/qdrant_serveur.sh)
"""
import json
import time
from pathlib import Path

import numpy as np

from commun import EXP
from rag_index import encoder_documents, encoder_requete, encodeur

URL = "http://127.0.0.1:6333"
COLLECTION = "base_documentaire"
CANDIDATS = 20  # par branche en hybride
STATUTS_GARDES = {None: None, "filtre": ["en_vigueur", "partielle"], "strict": ["en_vigueur"]}
# approche -> (hybride, filtre)
VARIANTES = {
    "qdrant_dense": (False, None),
    "qdrant_dense_filtre": (False, "filtre"),
    "qdrant_hybride": (True, None),
    "qdrant_hybride_filtre": (True, "filtre"),
    "qdrant_dense_strict": (False, "strict"),
    "qdrant_hybride_strict": (True, "strict"),
}


def client():
    from qdrant_client import QdrantClient
    return QdrantClient(url=URL, timeout=60)


def bm25():
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding("Qdrant/bm25", language="french", cache_dir=str(EXP / "models" / "fastembed"))


def _creux(v):
    from qdrant_client import models as m
    return m.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())


def points(passages, vecteurs, lexical, etiquettes, premier_id=0):
    from qdrant_client import models as m
    creux = lexical.embed([p["texte"] for p in passages])
    return [m.PointStruct(
        id=premier_id + i, vector={"dense": v.tolist(), "bm25": _creux(c)},
        payload=dict(page=p["page"], texte=p["texte"], statut=etiquettes[p["page"]]["statut"],
                     date=etiquettes[p["page"]]["date"]))
        for i, (p, v, c) in enumerate(zip(passages, vecteurs, creux))]


def lire_etiquettes():
    return json.loads((EXP / "etiquettes.json").read_text())


def construire(dossier=EXP / "index", collection=COLLECTION, lexical=None):
    """(Re)crée la collection depuis un index numpy ; l'encodage dense n'est pas refait."""
    from qdrant_client import models as m
    q, lexical = client(), lexical or bm25()
    passages = json.loads((Path(dossier) / "passages.json").read_text())
    vecteurs = np.load(Path(dossier) / "vecteurs.npy")
    debut = time.perf_counter()
    if q.collection_exists(collection):
        q.delete_collection(collection)
    q.create_collection(
        collection, vectors_config={"dense": m.VectorParams(size=vecteurs.shape[1], distance=m.Distance.DOT)},
        sparse_vectors_config={"bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)})
    for champ in ("statut", "page"):
        q.create_payload_index(collection, champ, m.PayloadSchemaType.KEYWORD, wait=True)
    q.upsert(collection, points(passages, vecteurs, lexical, lire_etiquettes()), wait=True)
    return {"passages": len(passages), "chargement_s": round(time.perf_counter() - debut, 2)}


def mettre_a_jour_page(page_id, texte, encodeur_dense, lexical, collection=COLLECTION):
    """Remplace les passages d'une page ; retourne le détail des durées."""
    from qdrant_client import models as m
    from rag_index import decouper
    q = client()
    t0 = time.perf_counter()
    passages = decouper(page_id, texte)
    vecteurs = encoder_documents(encodeur_dense, [p["texte"] for p in passages])
    t1 = time.perf_counter()
    dernier = max(p.id for p in q.scroll(collection, limit=10000, with_payload=False)[0])
    filtre = m.Filter(must=[m.FieldCondition(key="page", match=m.MatchValue(value=page_id))])
    q.delete(collection, m.FilterSelector(filter=filtre), wait=True)
    q.upsert(collection, points(passages, vecteurs, lexical, lire_etiquettes(), dernier + 1), wait=True)
    return {"passages": len(passages), "encodage_s": round(t1 - t0, 3),
            "ecriture_qdrant_s": round(time.perf_counter() - t1, 3)}


class IndexQdrant:
    def __init__(self, variante, modele=None, lexical=None, collection=COLLECTION):
        self.hybride, filtre = VARIANTES[variante]
        self.statuts = STATUTS_GARDES[filtre]
        self.modele = modele or encodeur()
        self.lexical = (lexical or bm25()) if self.hybride else None
        self.client, self.collection = client(), collection
        self.durees = {}

    def chercher(self, question, k=5):
        from qdrant_client import models as m
        t0 = time.perf_counter()
        dense = encoder_requete(self.modele, question).tolist()
        creux = _creux(next(iter(self.lexical.query_embed(question)))) if self.hybride else None
        t1 = time.perf_counter()
        filtre = self.statuts and m.Filter(
            must=[m.FieldCondition(key="statut", match=m.MatchAny(any=self.statuts))])
        if self.hybride:
            r = self.client.query_points(
                self.collection, query=m.FusionQuery(fusion=m.Fusion.RRF), limit=k,
                prefetch=[m.Prefetch(query=dense, using="dense", limit=CANDIDATS, filter=filtre),
                          m.Prefetch(query=creux, using="bm25", limit=CANDIDATS, filter=filtre)])
        else:
            r = self.client.query_points(self.collection, query=dense, using="dense", limit=k, query_filter=filtre)
        self.durees = {"encodage_requete_ms": round((t1 - t0) * 1e3, 2),
                       "recherche_ms": round((time.perf_counter() - t1) * 1e3, 2)}
        return [{"page": p.payload["page"], "texte": p.payload["texte"], "statut": p.payload["statut"],
                 "score": p.score} for p in r.points]


if __name__ == "__main__":
    print(json.dumps(construire(), indent=1))
