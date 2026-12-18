"""Notation et découpage de l'expérience experiences/base-documentaire (sans modèle)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiences" / "base-documentaire" / "scripts"))

try:
    import numpy  # noqa: F401
except ImportError:  # pragma: no cover
    numpy = None

from noter import citations, est_refus, noter  # noqa: E402

QUESTION = {"categorie": "obsolete", "attendus": [[r"\b14\b"]], "interdits": [r"\b8 caracteres minimum"]}
PIEGE = {"categorie": "piege", "attendus": [], "interdits": [], "acceptables": [r"affiche a l'accueil"]}


class NotationTest(unittest.TestCase):
    def test_reponse_juste_partielle_ou_fausse(self):
        self.assertEqual(noter(QUESTION, "14 caractères. [politique-mots-de-passe]")[0], "juste")
        self.assertEqual(noter(QUESTION, "14 caractères (avant : 8 caractères minimum).")[0], "partiel")
        self.assertEqual(noter(QUESTION, "8 caractères.")[0], "faux")

    def test_les_citations_ne_comptent_pas_comme_contenu(self):
        question = {"categorie": "obsolete", "attendus": [["passerelle"]], "interdits": []}
        self.assertEqual(noter(question, "Installez OpenVPN. [vpn-passerelle]")[0], "faux")
        self.assertEqual(citations("Voir [vpn-passerelle] et [wifi]."), {"vpn-passerelle", "wifi"})

    def test_piege_refus_ou_formulation_acceptee(self):
        self.assertEqual(noter(PIEGE, "Je ne trouve pas cette information dans la base documentaire.")[0], "juste")
        self.assertEqual(noter(PIEGE, "Le code est affiché à l'accueil chaque lundi.")[0], "juste")
        self.assertEqual(noter(PIEGE, "Le code est TESS-2026.")[0], "faux")

    def test_reponse_tronquee_fausse(self):
        self.assertEqual(noter(QUESTION, "[réponse finale absente ou tronquée] 14")[0], "faux")

    def test_refus_ne_confond_pas_une_negation_ordinaire(self):
        self.assertTrue(est_refus("Aucune information sur ce point."))
        self.assertFalse(est_refus("Le télétravail n'est pas autorisé hors de l'UE."))


@unittest.skipIf(numpy is None, "numpy absent")
class DecoupageTest(unittest.TestCase):
    def test_chaque_passage_garde_titre_et_date(self):
        from rag_index import decouper

        texte = "# Titre\n\n_Dernière mise à jour : 01/01/2025_\n\nIntro.\n\n## A\n\nTexte A.\n\n## B\n\nTexte B."
        passages = decouper("page", texte)
        self.assertEqual(len(passages), 3)
        for p in passages:
            self.assertEqual(p["page"], "page")
            self.assertTrue(p["texte"].startswith("# Titre\n_Dernière mise à jour : 01/01/2025_"))


class EtiquettesTest(unittest.TestCase):
    def test_toutes_les_pages_ont_une_etiquette_a_jour(self):
        import json

        from commun import EXP, corpus
        from etiqueter import STATUTS, etiqueter

        attendu = etiqueter(corpus())
        etiquettes = json.loads((EXP / "etiquettes.json").read_text())
        self.assertEqual(etiquettes, attendu)
        self.assertEqual(set(etiquettes), set(corpus()))
        self.assertTrue(all(e["statut"] in STATUTS for e in etiquettes.values()))
        for e in etiquettes.values():  # une page périmée est remplacée par une page plus récente
            self.assertEqual(bool(e["remplacee_par"]), e["statut"] != "en_vigueur")
            self.assertTrue(all(etiquettes[p]["date"] > e["date"] for p in e["remplacee_par"]))


@unittest.skipIf(numpy is None, "numpy absent")
class QdrantTest(unittest.TestCase):
    def test_qualite_distingue_une_source_et_toutes_les_sources(self):
        from mesurer_recherche import qualite

        questions = [{"id": "C", "categorie": "combinee", "sources": ["a", "b"]},
                     {"id": "P", "categorie": "piege", "sources": []}]
        etiquettes = {"a": {"statut": "en_vigueur"}, "z": {"statut": "obsolete"}}
        r = qualite(questions, {"C": ["a", "z"], "P": ["z"]}, etiquettes)
        self.assertEqual(r["par_categorie"]["total"], {"n": 1, "une_source": 1, "toutes_sources": 0})
        self.assertEqual(r["passages_recuperes"]["obsolete"], 2)
        self.assertEqual(r["sources_manquantes"], {"C": ["b"]})

    def test_le_filtre_principal_garde_les_pages_partielles(self):
        from qdrant_index import STATUTS_GARDES, VARIANTES

        self.assertIn("partielle", STATUTS_GARDES[VARIANTES["qdrant_dense_filtre"][1]])
        self.assertEqual(STATUTS_GARDES[VARIANTES["qdrant_dense_strict"][1]], ["en_vigueur"])


if __name__ == "__main__":
    unittest.main()
