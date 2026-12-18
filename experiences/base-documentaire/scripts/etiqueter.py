"""Produit etiquettes.json : date et statut de chaque page, selon la règle écrite dans ETIQUETAGE.md.

La date est lue dans l'en-tête de la page. Le statut vient d'une relecture humaine : seules les pages
qui ne sont pas « en_vigueur » sont listées ici, avec leur motif. Le corpus n'est pas modifié.
"""
import json
import re

from commun import EXP, corpus

STATUTS = ("en_vigueur", "partielle", "obsolete")
RELECTURE = {
    "achats-2020": ("obsolete", ["achats"], "Même procédure, remplacée en entier (version 3 de 2025)."),
    "arrivee-procedure-2021": ("obsolete", ["arrivee-checklist"], "La page de 2025 dit remplacer celle de 2021."),
    "conges-procedure-2019": ("obsolete", ["conges-payes"], "Marquée « Archivée » dans son en-tête."),
    "gestion-incidents-2020": ("obsolete", ["gestion-incidents"], "La page de 2025 dit remplacer celle de 2020."),
    "politique-mots-de-passe-2019": ("obsolete", ["politique-mots-de-passe"],
                                     "La version 3 de 2025 dit remplacer la version 1."),
    "teletravail-2021": ("obsolete", ["teletravail"], "L'accord de 2024 dit remplacer celui de 2021."),
    "vpn-openvpn-2022": ("obsolete", ["vpn-passerelle"], "Marquée « Obsolète » dans son en-tête."),
    "faq-nouveaux-arrivants": ("partielle", ["vpn-passerelle", "teletravail", "politique-mots-de-passe",
                                             "note-service-numero-support"],
                               "4 réponses sur 6 sont périmées (VPN, télétravail, numéro du support, mot de passe) ; "
                               "bulletins de paie et réservation de salle restent valables."),
    "support-informatique": ("partielle", ["note-service-numero-support"],
                             "Seul le numéro de téléphone est périmé ; horaires, guichets et périmètre sont valables."),
}


def date_iso(texte):
    j, m, a = re.search(r"(?:Dernière mise à jour :|Publiée le) (\d\d)/(\d\d)/(\d{4})", texte).groups()
    return f"{a}-{m}-{j}"


def etiqueter(docs):
    assert set(RELECTURE) <= set(docs)
    sortie = {}
    for pid, texte in docs.items():
        statut, remplacee, motif = RELECTURE.get(pid, ("en_vigueur", [], ""))
        assert statut in STATUTS and set(remplacee) <= set(docs)
        sortie[pid] = {"date": date_iso(texte), "statut": statut, "remplacee_par": remplacee, "motif": motif}
    return sortie


if __name__ == "__main__":
    e = etiqueter(corpus())
    (EXP / "etiquettes.json").write_text(json.dumps(e, ensure_ascii=False, indent=1) + "\n")
    print({s: sum(x["statut"] == s for x in e.values()) for s in STATUTS})
