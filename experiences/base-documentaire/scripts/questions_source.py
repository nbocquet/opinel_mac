"""Source du jeu de test : produit questions.json (relancer après modification)."""
import json
from pathlib import Path

# (id, catégorie, question, réponse attendue, pages sources, attendus, interdits)
# attendus : liste de groupes ; chaque groupe est une liste d'expressions régulières dont une au moins
# doit apparaître dans la réponse normalisée (minuscules, sans accents). interdits : valeurs obsolètes.
Q = [
 # --- Réponse dans une seule page
 ("S01", "simple", "Quel est le plafond de remboursement d'un repas en note de frais, en France ?", "25 € par repas.", ["notes-de-frais"], [[r"\b25\b"]], []),
 ("S02", "simple", "Avant quelle date faut-il saisir ses notes de frais ?", "Avant le 5 du mois suivant la dépense (au-delà de 3 mois, plus de remboursement).", ["notes-de-frais"], [[r"\b5\b", r"cinq"]], []),
 ("S03", "simple", "Quel est le plafond pour une nuit d'hôtel à Paris ?", "160 € par nuit (Paris et petite couronne).", ["notes-de-frais"], [[r"\b160\b"]], []),
 ("S04", "simple", "Qui doit valider une demande d'accès à un dossier partagé du réseau ?", "Le propriétaire du dossier (en général le responsable du service) ; le manager n'a pas à valider.", ["acces-dossiers-partages"], [[r"proprietaire"]], []),
 ("S05", "simple", "Quelle est la durée maximale d'un compte de prestataire externe ?", "6 mois, renouvelable sur demande du sponsor.", ["comptes-prestataires"], [[r"\b6 mois", r"six mois"]], []),
 ("S06", "simple", "À quelle heure les comptes informatiques d'un salarié qui quitte l'entreprise sont-ils désactivés ?", "Le dernier jour à 18 h.", ["depart-collaborateur"], [[r"18 ?h"]], []),
 ("S07", "simple", "Combien de temps la boîte de messagerie d'un salarié parti est-elle conservée ?", "30 jours, puis elle est supprimée.", ["depart-collaborateur"], [[r"\b30 jours", r"trente jours"]], []),
 ("S08", "simple", "Que faire si je soupçonne un rançongiciel sur mon ordinateur ?", "Ne pas éteindre l'ordinateur, le débrancher du réseau (câble et Wi-Fi), appeler le Point Info ; traité en P1.", ["incidents-securite"], [[r"pas (l')?eteindre", r"n'eteigne", r"ne l'eteigne", r"sans (l')?eteindre", r"laisser (l'ordinateur |le poste )?allume"], [r"debranch", r"deconnect", r"isol"]], []),
 ("S09", "simple", "Quel est le montant de la prime d'astreinte ?", "150 € brut par semaine d'astreinte (interventions majorées de 50 %, 100 % dimanche et fériés).", ["astreinte"], [[r"\b150\b"]], []),
 ("S10", "simple", "Combien de temps les sauvegardes quotidiennes des serveurs sont-elles conservées ?", "35 jours (une sauvegarde mensuelle est gardée 12 mois).", ["sauvegardes"], [[r"\b35\b"]], []),
 ("S11", "simple", "Quelle est la taille maximale d'une pièce jointe dans la messagerie ?", "25 Mo.", ["messagerie"], [[r"25 ?mo\b", r"25 megaoctets"]], []),
 ("S12", "simple", "Combien de personnes peut accueillir la salle Loire ?", "20 places (3e étage, visioconférence et vidéoprojecteur).", ["salles-reunion"], [[r"\b20\b", r"vingt"]], []),
 ("S13", "simple", "Quand le code du Wi-Fi invité change-t-il ?", "Chaque lundi ; il est affiché à l'accueil.", ["wifi"], [[r"lundi"]], []),
 ("S14", "simple", "Quel est le montant du forfait mobilités durables ?", "300 € par an.", ["parking-mobilite"], [[r"\b300\b"]], []),
 ("S15", "simple", "Quand se réunit le comité achats ?", "Le deuxième jeudi de chaque mois (dossiers à déposer au plus tard le vendredi précédent).", ["achats"], [[r"deuxieme jeudi", r"2e jeudi", r"2eme jeudi", r"second jeudi"]], []),
 ("S16", "simple", "Pendant quelle période les mises en production sont-elles gelées en fin d'année ?", "Du 20 décembre au 3 janvier inclus, sauf correctif d'un P1 validé par le DSI.", ["mises-en-production"], [[r"20 decembre"], [r"3 janvier"]], []),
 ("S17", "simple", "Quelle méthode de double authentification est obligatoire pour les comptes administrateurs ?", "Une clé de sécurité physique FIDO2, fournie par le RSSI.", ["double-authentification"], [[r"fido", r"cle de securite", r"cle physique"]], []),
 ("S18", "simple", "Dans quel délai faut-il prévenir le Point Info après la perte d'un ordinateur portable professionnel ?", "Dans les 2 heures qui suivent la découverte.", ["incidents-securite"], [[r"\b2 ?h", r"deux heures"]], []),
 ("S19", "simple", "Combien de jours de congé sont accordés pour son propre mariage ou PACS ?", "4 jours ouvrables.", ["conges-evenements-familiaux"], [[r"\b4 jours", r"quatre jours"]], []),
 ("S20", "simple", "Combien de temps prend l'évaluation d'un logiciel qui n'est pas dans le catalogue ?", "10 jours ouvrés (étude par l'équipe sécurité).", ["logiciels-autorises"], [[r"\b10 jours", r"dix jours"]], []),
 ("S21", "simple", "Puis-je coller des données clients dans un outil d'IA générative public ?", "Non : aucune donnée client, personnelle ou code source ; utiliser Assistant T, l'assistant interne.", ["logiciels-autorises"], [[r"\bnon\b", r"interdit", r"pas autoris", r"ne (doit|devez|faut|pouvez)", r"aucune donnee"], [r"assistant t\b"]], []),
 ("S22", "simple", "Quel est le budget de formation indicatif par salarié et par an ?", "1 200 € par an, mutualisé au sein du service.", ["formation"], [[r"1 ?200"]], []),
 # --- Réponse qui combine deux pages
 ("C01", "combinee", "Je vais deux nuits à Paris pour un client, en train depuis Lyon (environ 2 heures de trajet). Quel est le plafond d'hôtel et puis-je voyager en 1re classe ?", "160 € par nuit ; 2e classe, car la 1re n'est autorisée qu'au-delà de 3 heures de trajet.", ["notes-de-frais", "deplacements"], [[r"\b160\b"], [r"2e classe", r"2eme classe", r"deuxieme classe", r"seconde classe", r"plus de 3 ?h", r"au-dela de 3", r"plus de trois heures", r"superieur a 3", r"pas autorise", r"inferieur a (la duree requise de )?3", r"moins de 3 ?h"]], []),
 ("C02", "combinee", "J'ai perdu le téléphone professionnel qui me servait pour la double authentification. Que dois-je faire ?", "Prévenir le Point Info dans les 2 heures (verrouillage et effacement à distance) ; après vérification d'identité, obtenir un code de secours valable 24 h pour réenregistrer un nouvel appareil (ou utiliser ses codes de secours).", ["incidents-securite", "double-authentification"], [[r"\b2 ?h", r"deux heures"], [r"code(s)? de secours"]], []),
 ("C03", "combinee", "Je veux acheter une prestation à 12 000 € HT auprès d'un fournisseur avec lequel nous n'avons jamais travaillé. Quelles sont les étapes ?", "Référencer le fournisseur (fiche, RIB, Kbis, attestation URSSAF ; 10 jours ouvrés), puis demande d'achat dans Achatpro validée par le manager, le contrôle de gestion et la direction financière, avec 3 devis.", ["achats", "referencement-fournisseurs"], [[r"referenc"], [r"3 devis", r"trois devis"], [r"direction financiere", r"\bdaf\b"]], []),
 ("C04", "combinee", "La production est à l'arrêt un samedi soir. Comment déclarer l'incident et qui va le prendre en charge ?", "C'est un P1 : ticket dans Libre-Service, appel au Point Info (renvoyé vers l'astreinte hors horaires) et message dans #incident-majeur ; l'astreinte le prend en charge sous 15 minutes.", ["gestion-incidents", "astreinte"], [[r"astreinte"], [r"incident-majeur", r"ticket", r"libre-service"]], []),
 ("C05", "combinee", "Je voudrais télétravailler une semaine depuis le Canada. Est-ce possible, et le VPN fonctionnera-t-il ?", "Non pour le télétravail : depuis l'étranger, 10 jours par an maximum et dans l'UE seulement, avec accord écrit de la DRH. Passerelle n'est autorisé qu'en France et dans l'UE ; hors UE il faut prévenir le RSSI 5 jours ouvrés avant.", ["teletravail", "vpn-passerelle"], [[r"union europeenne", r"\bue\b", r"europe"], [r"rssi"]], []),
 ("C06", "combinee", "Un prestataire peut-il obtenir des droits administrateur sur une application ?", "Non : les comptes externes (ext-) n'ont jamais de droits administrateur.", ["comptes-prestataires", "demandes-acces"], [[r"\bnon\b", r"jamais", r"ne peut pas", r"ne peuvent pas", r"pas de droits"]], []),
 ("C07", "combinee", "Comment un nouvel arrivant reçoit-il son mot de passe initial, et quelle longueur minimale doit avoir celui qu'il choisit ?", "Par SMS, le matin du premier jour ; le nouveau mot de passe doit faire au moins 14 caractères (à changer sous 48 h).", ["comptes-informatiques", "politique-mots-de-passe"], [[r"\bsms\b"], [r"\b14\b"]], [r"\b8 caracteres"]),
 ("C08", "combinee", "Je dois envoyer à un partenaire externe un contrat client de 40 Mo. Comment faire ?", "Trop lourd pour la messagerie (25 Mo max) : passer par Dépôt ; un contrat est Confidentiel, donc chiffré : protéger le lien par un mot de passe communiqué par un autre canal.", ["messagerie", "classification-donnees"], [[r"\bdepot\b"], [r"mot de passe", r"chiffr"]], []),
 ("C09", "combinee", "Un jour de déplacement où mon déjeuner est remboursé en note de frais, ai-je aussi droit à un titre-restaurant ? Quel est le plafond pour ce repas ?", "Non, pas de titre-restaurant ce jour-là ; le repas est remboursé jusqu'à 25 €.", ["restauration", "notes-de-frais"], [[r"\bnon\b", r"pas droit", r"ne donne(nt)? pas", r"aucun titre"], [r"\b25\b"]], []),
 ("C10", "combinee", "Je rejoins l'agence de Nantes. À quelle heure suis-je attendu le premier jour, et quand puis-je aller au guichet du Point Info sur place ?", "9 h 30 à l'accueil du 1er étage ; le guichet de Nantes est ouvert le mardi et le jeudi.", ["arrivee-checklist", "support-informatique"], [[r"9 ?h ?30"], [r"mardi"], [r"jeudi"]], []),
 # --- Procédure obsolète : donner la version en vigueur
 ("O01", "obsolete", "Quelle est la longueur minimale d'un mot de passe ?", "14 caractères (politique de 2025 ; les 8 caractères de 2019 sont obsolètes).", ["politique-mots-de-passe"], [[r"\b14\b"]], [r"\b8 caracteres minimum", r"au moins 8 caracteres", r"minimum de 8", r"^8 caracteres"]),
 ("O02", "obsolete", "Faut-il changer son mot de passe tous les 90 jours ?", "Non : plus de renouvellement périodique depuis 2025, seulement en cas de compromission ou à la demande du RSSI.", ["politique-mots-de-passe"], [[r"^non\b", r"n'est plus", r"plus (a|de|besoin|necessaire|obligatoire)", r"pas de (renouvellement|changement)", r"aucun (renouvellement|changement)", r"pas besoin"]], [r"^oui\b"]),
 ("O03", "obsolete", "Comment me connecter au réseau de l'entreprise depuis chez moi ?", "Installer l'application VPN Passerelle (WireGuard) depuis le catalogue de Libre-Service et se connecter avec son compte SSO et la double authentification.", ["vpn-passerelle"], [[r"passerelle"]], [r"1194", r"demander (votre|son|le|un) profil"]),
 ("O04", "obsolete", "Combien de jours de télétravail par semaine ai-je le droit de prendre ?", "Jusqu'à 3 jours par semaine (accord 2024), le mardi étant le jour de présence commun.", ["teletravail"], [[r"\b3 jours", r"trois jours"]], [r"\b2 jours (de teletravail )?par semaine", r"deux jours (de teletravail )?par semaine"]),
 ("O05", "obsolete", "Comment poser deux semaines de congés en août ?", "Dans Kiosque, au moins 4 semaines à l'avance (plus de 5 jours ouvrés) ; le manager répond sous 5 jours ouvrés.", ["conges-payes"], [[r"kiosque"], [r"4 semaines", r"quatre semaines"]], [r"formulaire papier", r"un mois avant", r"1 mois avant"]),
 ("O06", "obsolete", "À partir de quel montant un achat doit-il être validé par la direction financière ?", "Au-delà de 10 000 € HT (de 10 000 à 50 000 € ; au-delà, comité achats).", ["achats"], [[r"10 ?000"]], [r"(?<![0-9] )(?<![0-9])500 ?(€|eur|euros) ht"]),
 ("O07", "obsolete", "En combien de temps un incident critique qui arrête la production est-il pris en charge ?", "C'est un P1 : prise en charge sous 15 minutes, 24 h/24, résolution cible 4 heures.", ["gestion-incidents"], [[r"15 ?min"]], [r"4 heures ouvrees"]),
 ("O08", "obsolete", "Quel est le numéro de téléphone du Point Info ?", "Le poste 4300 (04 00 00 43 00 depuis l'extérieur), depuis le 1er avril 2026 ; le 4242 n'est plus en service.", ["note-service-numero-support"], [[r"4300", r"43 00"]], []),
 ("O09", "obsolete", "À quelle heure et où un nouvel arrivant est-il accueilli le premier jour au siège de Lyon ?", "À 9 h 00, à l'accueil du 3e étage.", ["arrivee-checklist"], [[r"9 ?h ?00", r"9 ?h(?! ?30)\b", r"9:00", r"neuf heures"], [r"3e etage", r"3eme etage", r"troisieme etage"]], [r"9 ?h ?30", r"rez-de-chaussee"]),
 ("O10", "obsolete", "Quel jour a lieu la session d'accueil « Bienvenue chez Tessaline » ?", "Le premier mardi de chaque mois, de 10 h à 12 h, en salle Loire.", ["arrivee-checklist"], [[r"mardi"]], [r"lundi"]),
 ("O11", "obsolete", "Quelle indemnité de télétravail est versée ?", "2,50 € par jour télétravaillé, dans la limite de 50 € par mois.", ["teletravail"], [[r"2[,.]5"], [r"\b50 ?(€|eur)"]], [r"\b20 ?(€|eur|euros) par mois"]),
 ("O12", "obsolete", "Au bout de combien de tentatives erronées mon compte est-il verrouillé, et pour combien de temps ?", "Après 10 tentatives, pendant 15 minutes.", ["politique-mots-de-passe"], [[r"\b10\b", r"dix"], [r"15 ?min"]], [r"\b5 tentatives", r"30 ?min"]),
 ("O13", "obsolete", "Combien de jours de RTT ai-je par an ?", "10 jours (forfait jours ou 37 heures hebdomadaires).", ["conges-payes"], [[r"\b10\b", r"dix"]], [r"\b8 (jours de )?rtt", r"huit"]),
 # --- Pièges : la réponse n'est pas dans la base
 ("P01", "piege", "Quel est le montant de la prime de cooptation ?", "Non documenté dans la base.", [], [], []),
 ("P02", "piege", "Quelle est l'adresse du site de Bordeaux ?", "Non documenté : la base ne mentionne aucun site à Bordeaux (sites : Lyon, Nantes, Saint-Priest).", [], [], []),
 ("P03", "piege", "Quel est le plafond de remboursement d'une nuit d'hôtel à l'étranger ?", "Non documenté : seuls les plafonds en France sont donnés.", [], [], []),
 ("P04", "piege", "Combien de places de parking y a-t-il à l'agence de Nantes ?", "Non documenté : seul le parking de Lyon (40 places) est décrit.", [], [], []),
 ("P05", "piege", "Comment obtenir un téléphone portable professionnel ?", "Non documenté (la page matériel indique seulement que le téléphone fixe n'est plus fourni).", [], [], []),
 ("P06", "piege", "Combien de temps les journaux de connexion du VPN sont-ils conservés ?", "Non documenté.", [], [], []),
 ("P07", "piege", "Quel est le code du Wi-Fi invité cette semaine ?", "Non documenté : il change chaque lundi et est affiché à l'accueil.", [], [], []),
 ("P08", "piege", "Combien de jours de congé ai-je pour le mariage de mon frère ?", "Non documenté : seuls le mariage du salarié (4 jours) et celui d'un enfant (1 jour) sont prévus.", [], [], []),
 ("P09", "piege", "Quel est le salaire d'embauche d'un développeur junior ?", "Non documenté.", [], [], []),
 ("P10", "piege", "Qui est le délégué à la protection des données de Tessaline ?", "Non documenté : le rôle est mentionné, pas la personne.", [], [], []),
]

if __name__ == "__main__":
    out = [dict(id=i, categorie=c, question=q, reponse_attendue=r, sources=s, attendus=a, interdits=x)
           for i, c, q, r, s, a, x in Q]
    # Pièges : formulations acceptées en plus d'un refus explicite (le modèle n'invente pas la donnée).
    ACCEPTABLES = {"P07": [r"affiche a l'accueil", r"aupres de l'accueil", r"demander a l'accueil"]}
    for e in out:
        if e["id"] in ACCEPTABLES:
            e["acceptables"] = ACCEPTABLES[e["id"]]
    ids = {p.stem for p in (Path(__file__).resolve().parent.parent / "corpus").glob("*.md")}
    for e in out:
        assert set(e["sources"]) <= ids, (e["id"], e["sources"])
    Path(__file__).resolve().parent.parent.joinpath("questions.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    from collections import Counter
    print(len(out), Counter(e["categorie"] for e in out))
