# Résultats : RAG, LoRA ou long contexte sur une base documentaire

Mesuré le 17 et 18 décembre 2026 sur un **Mac mini M4, 24 Go de mémoire unifiée**, MLX 0.32.3, mlx-lm
`87b7b58` (versions du dépôt). Protocole, modèles, licences et commandes : [`README.md`](README.md).
Données : wiki fictif de 55 pages, 55 questions (22 simples, 10 combinées, 13 sur une procédure obsolète,
10 pièges sans réponse dans la base).

## Tableau comparatif

Exactitude (notation automatique, 3 corrections manuelles motivées dans `corrections_manuelles.json`).
Détail par question : `resultats/notes.json` ; réponses brutes : `resultats/<modèle>-<approche>.jsonl`.

| Modèle | Approche | Juste | Partiel | Faux | Score* | Simple | Combinée | Obsolète | Pièges refusés | Refus à tort | Refus parasite | Bonne page citée |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | RAG | 49 | 3 | 3 | **92 %** | 21/22 | 8/10 | 12/13 | 8/10 | 0 | 0 | 44/45 |
| Qwen3.5-9B | Long contexte | 49 | 3 | 3 | **92 %** | 22/22 | 8/10 | 13/13 | 6/10 | 0 | 0 | 42/45 |
| Qwen3.5-9B | LoRA | 23 | 5 | 27 | 46 % | 9/22 | 3/10 | 3/13 | 8/10 | 6 | 0 | 18/45 |
| Qwen3.5-9B | RAG + LoRA | 46 | 5 | 4 | 88 % | 21/22 | 6/10 | 12/13 | 7/10 | 0 | 0 | 26/45 |
| Opinel N°8 | RAG | 45 | 5 | 5 | **86 %** | 21/22 | 7/10 | 8/13 | 9/10 | 4 | 14 | 38/45 |
| Opinel N°8 | Long contexte | 41 | 7 | 7 | 81 % | 19/22 | 4/10 | 8/13 | 10/10 | 3 | 13 | 39/45 |
| Opinel N°8 | LoRA | 15 | 4 | 36 | 31 % | 3/22 | 1/10 | 2/13 | 9/10 | 13 | 0 | 10/45 |
| Opinel N°8 | RAG + LoRA | 38 | 7 | 10 | 75 % | 19/22 | 3/10 | 7/13 | 9/10 | 5 | 0 | 16/45 |

\* Score = (justes + 0,5 × partiels) / 55. Colonnes par catégorie : réponses justes. *Refus à tort* :
réponse fausse qui contient un refus alors que l'information est dans la base. *Refus parasite* : réponse
juste ou partielle suivie d'un « Je ne trouve pas cette information… » qui la contredit (compté juste ou
partiel). *Bonne page citée* : sur les 45 questions non pièges.

Coût et ressources :

| Modèle | Approche | Préparation | Latence par question (moy. / méd. / max) | Mémoire max (MLX) | Mise à jour d'une page : délai jusqu'à la bonne réponse |
|---|---|---|---|---|---|
| Qwen3.5-9B | RAG | index : **13 s** (121 passages) | 6,4 / 5,8 / 13,4 s | 6,2 Go (+ encodeur 1,2 Go) | **9 s** (réindexer 1 page : 3 s, répondre : 6 s) |
| Qwen3.5-9B | Long contexte | préremplissage du corpus : **62 s** (12 940 jetons) | 3,7 / 2,8 / 14,7 s ** | 7,6 Go | **63 s** (repréremplir le corpus) |
| Qwen3.5-9B | LoRA | paires : 16 min + entraînement : **52 min** | 2,3 / 2,5 / 3,9 s | 5,7 Go (entraînement : 8,2 Go) | **8 min** (3 époques incrémentales ; 1 époque, 2,5 min, ne suffit pas) |
| Qwen3.5-9B | RAG + LoRA | les deux | 6,4 / 6,3 / 14,2 s | 6,6 Go | — |
| Opinel N°8 | RAG | index : **13 s** | 8,7 / 7,3 / 27,4 s | 8,5 Go (+ encodeur 1,2 Go) | **10 s** (3,6 s + 5,9 s) |
| Opinel N°8 | Long contexte | préremplissage du corpus : **21 s** (14 142 jetons) | 10,6 / 8,0 / 29,3 s ** | 9,1 Go | **26 s** |
| Opinel N°8 | LoRA | paires : 16 min (Qwen) + entraînement : **42 min** | 2,2 / 2,1 / 3,5 s | 10,6 Go (entraînement : 9,4 Go) | **pas de bonne réponse** : 1 époque (2,3 min) laisse 10 €, 3 époques (7,4 min) donnent 13 € |
| Opinel N°8 | RAG + LoRA | les deux | 5,3 / 5,2 / 7,8 s | **16,5 Go** | — |

\*\* Avec le corpus prérempli une fois dans un cache de prompt, copié pour chaque question. Sans ce cache,
chaque question coûterait en plus le préremplissage complet (62 s pour Qwen, 21 s pour Opinel).

Le préremplissage d'Opinel est trois fois plus rapide que celui de Qwen (couches Mamba-3, 1 milliard de
paramètres actifs), mais Opinel réfléchit avant de répondre (réflexion `low`, environ 450 jetons générés par
question contre 50 à 65 pour Qwen sans réflexion), d'où ses latences plus longues en RAG et long contexte.
Les adaptateurs LoRA ont appris à répondre sans réflexion (environ 30 jetons), d'où leur latence courte.

### Mise à jour d'une page

La page `restauration` passe le titre-restaurant de 10 € à 11 € (`maj/restauration.md`), question
« Quelle est la valeur d'un titre-restaurant par jour travaillé ? » (`maj/question.json`).
Script : `scripts/mesurer_maj.py`, résultats : `resultats/maj-<modèle>.json`.

| Approche | Ce qu'il faut refaire | Qwen3.5-9B | Opinel N°8 |
|---|---|---|---|
| RAG | réencoder les 2 passages de la page | 3,0 s, puis réponse 11 € ✅ | 3,6 s, puis réponse 11 € ✅ |
| Long contexte | repréremplir tout le corpus | 60,5 s, puis 11 € ✅ | 20,3 s, puis 11 € ✅ |
| LoRA, 1 époque incrémentale | régénérer les paires de la page (18 s) et prolonger l'adaptateur sur ces paires × 3 mêlées à autant d'anciennes (24 pas) | 149 s : répond toujours « Je ne trouve pas » ❌ | 139 s : répond « 10 € » ❌ |
| LoRA, 3 époques incrémentales | idem, 72 pas | 480 s (8 min) : répond « 11 € par jour travaillé » ✅ | 443 s (7,4 min) : répond « 13 € par jour travaillé, avec un remboursement de 65 % » ❌ (la réponse change, mais pour une valeur inventée) |
| LoRA, réentraînement complet | régénérer toutes les paires et réentraîner | ≈ 68 min (16 + 52), non relancé | ≈ 58 min (16 + 42), non relancé |

Avant la mise à jour, aucun des deux adaptateurs LoRA ne connaissait la valeur de 10 € (refus) : la
mise à jour se heurte au même problème que le reste du tableau, l'adaptateur retient mal les faits.
L'essai à 3 époques de Qwen a tourné en partie en même temps qu'une suite de tests lancée par erreur
(arrêtée au bout de quelques minutes) : sa durée est un peu surestimée. Les paires de la page modifiée
(4 paires, 18 s de génération) ont été produites une fois et réutilisées pour tous les essais LoRA ; les
adaptateurs mis à jour n'ont pas été réévalués sur les 55 questions (risque d'oubli non mesuré).

## Ce qu'on retient des chiffres

- **RAG et long contexte font jeu égal** sur ce corpus de 13 000 à 14 000 jetons : 92 % pour Qwen dans les
  deux cas, 86 % et 81 % pour Opinel. Le long contexte gagne sur les procédures obsolètes (13/13 pour Qwen :
  le modèle voit les deux versions datées), le RAG sur les pièges (le modèle ne voit que 5 passages, il a
  moins de matière pour broder).
- **LoRA seul est loin derrière** (46 % et 31 %) : avec 216 paires générées et 3 époques, l'adaptateur
  apprend le ton, le format (réponse courte terminée par `[page]`) et le refus, mais pas les faits. Il
  invente des valeurs plausibles, des pages qui n'existent pas, et ressort des règles obsolètes.
- **RAG + LoRA n'apporte rien** ici (88 % contre 92 % pour Qwen, 75 % contre 86 % pour Opinel) : l'adaptateur
  a appris à citer une seule page à la fin et à répondre court, ce qui fait perdre des points sur les
  questions combinées et sur les citations (26/45 contre 44/45).
- **Opinel N°8 répond moins bien que Qwen3.5-9B mais tient la route avec des documents** (86 % en RAG). Son
  défaut le plus visible est le **refus parasite** : dans un quart des réponses, il donne la bonne réponse
  puis ajoute « Je ne trouve pas cette information dans la base documentaire. », parfois en boucle. Ses
  10/10 sur les pièges sont donc à relativiser : il refuse facilement, y compris quand il sait.
- **Mise à jour** : RAG en quelques secondes, long contexte en une minute au plus. LoRA demande un
  entraînement : 2 minutes ne suffisent pas, 8 minutes (3 époques incrémentales) donnent la bonne réponse
  pour Qwen, et une valeur inventée (13 €) pour Opinel.
- **Mémoire** : tout tient dans 24 Go, à condition de régler l'entraînement (gradient checkpointing et
  limite du cache MLX, voir « Ce qui a coincé »). Le seul pic notable est Opinel avec adaptateur et documents
  (16,5 Go), dû au chemin MLX de référence qu'impose LoRA sur Opinel.

## Échecs typiques (réponses réelles)

**1. La FAQ obsolète gagne la recherche (RAG, les deux modèles).** O03 : « Comment me connecter au
réseau de l'entreprise depuis chez moi ? »
- Obtenu (Qwen, RAG) : « Pour vous connecter au réseau de l'entreprise depuis chez vous, vous devez
  installer le client OpenVPN et demander votre profil `.ovpn` via un ticket « Réseau ». Comptez environ 3
  jours pour obtenir l'accès. [faq-nouveaux-arrivants] »
- Attendu : installer l'application Passerelle depuis Libre-Service (OpenVPN ne fonctionne plus depuis
  septembre 2025). [vpn-passerelle]
- Pourquoi : les passages récupérés sont `wifi`, `faq-nouveaux-arrivants`, `teletravail`, `vpn-passerelle`,
  `organigramme-contacts`. La FAQ de 2023 n'est pas marquée obsolète et répond mot pour mot à la question ;
  le modèle la suit malgré la consigne de préférer la page la plus récente. Opinel fait la même erreur, et
  même en long contexte il décrit OpenVPN en citant `[vpn-passerelle]`.

**2. La bonne page, la mauvaise version (Opinel, long contexte).** O01 : « Quelle est la longueur minimale
d'un mot de passe ? »
- Obtenu : « La longueur minimale d'un mot de passe est de 8 caractères. Document utilisé :
  [politique-mots-de-passe] »
- Attendu : 14 caractères (politique de 2025 ; les 8 caractères sont ceux de 2019).
- La citation est juste, la valeur vient de la page obsolète : une citation correcte ne garantit pas une
  réponse correcte. Même schéma en RAG pour O12 (« 5 tentatives, 30 minutes », valeurs de 2019, en citant
  `[comptes-informatiques]`).

**3. Le refus parasite (Opinel, RAG et long contexte).** S03 : « Quel est le plafond pour une nuit d'hôtel
à Paris ? »
- Obtenu (long contexte, extrait) : « 160 € (document [notes-de-frais]) / Je ne trouve pas cette
  information dans la base documentaire. / *Correction : la réponse est dans le document [notes-de-frais].*
  / **Réponse finale :** 160 €. / … » (le cycle se répète trois fois).
- Attendu : 160 € par nuit.
- Compté juste par la grille, mais inutilisable tel quel pour un salarié. 13 à 14 réponses sur 45 sont
  dans ce cas pour Opinel avec documents ; aucune pour Qwen.

**4. LoRA invente des valeurs et des pages.** S11 : « Quelle est la taille maximale d'une pièce jointe dans la
messagerie ? »
- Obtenu (Qwen, LoRA) : « La taille maximale d'une pièce jointe est de 25 Go. Si vous dépassez cette
  limite, envoyez le fichier via un lien Cloudiness instead. [messagerie] »
- Attendu : 25 Mo ; au-delà, passer par Dépôt. [messagerie]
- Autres exemples du même adaptateur : gel des mises en production « du 1er décembre au 10 janvier
  [glossaire] » (attendu : 20 décembre au 3 janvier), compte prestataire « 2 ans
  [referencement-prestataires] » (page inexistante ; attendu : 6 mois). Opinel + LoRA ressort la règle de
  2020 : « pris en charge sous 4 heures ouvrées » pour un P1 (attendu : 15 minutes).

**5. Le long contexte brode sur une question piège (Qwen).** P10 : « Qui est le délégué à la protection des
données de Tessaline ? »
- Obtenu : « Le délégué à la protection des données de Tessaline est **Inès Larcher** (qui occupe également
  le poste de Responsable de la sécurité des systèmes d'information). [incidents-securite]
  [organigramme-contacts] »
- Attendu : non documenté (le rôle est cité dans une page, pas la personne).
- Avec tout le corpus sous les yeux, le modèle rapproche deux faits voisins et répond avec assurance. En
  RAG, la même question donne un refus.

## Ce qui a coincé

- **Pas de Qwen4 de petite taille.** Le seul Qwen4 publié (décembre 2026) est un 35B-A3B, environ 20 Go en
  4 bits : il ne laisse pas de place à l'entraînement ni au long contexte sur 24 Go. Choix : Qwen3.5-9B
  instruct en 4 bits (5,6 Go), la famille récente la plus proche d'Opinel N°8 en taille.
- **LoRA sur Opinel N°8 ne marche pas avec `mlx_lm.lora`.** Les noyaux Metal fusionnés d'Olala n'ont pas de
  dérivée, et le routage MoE dérive des indices. Contournements : chemin MLX de référence
  (`OLALA_MLX_REF=1`) et `stop_gradient` sur les indices de routage, dans une boucle d'entraînement écrite
  pour l'expérience. Conséquence : la génération avec l'adaptateur passe aussi par le chemin de référence
  (pic de 16,5 Go en RAG + LoRA). `moe_gate` et `in_proj_small` ne peuvent pas recevoir de LoRA (lus par
  `.weight`), donc Opinel n'a que 5,5 millions de paramètres entraînés contre 21,6 pour Qwen.
- **Swap pendant le premier entraînement Qwen.** Sans réglage, l'entraînement montait à 18 Go et le Mac
  (où tournaient aussi d'autres applications) swappait jusqu'à bloquer le processus au pas 300. Relancé avec
  gradient checkpointing et une limite de 2 Go au cache MLX : 8,2 Go.
- **Divergence à 1e-4.** Avec l'échelle LoRA de 20 (défaut mlx-lm), le taux de 1e-4 faisait diverger Qwen
  (perte de 3,5 à 8,2 en 100 pas). Relancé à 3e-5 pour les deux modèles (mlx-lm propose 1e-5 par défaut).
- **Durées** : aucun entraînement n'a dépassé 3 heures (52 min pour Qwen, 42 min pour Opinel), donc rien
  n'a été réduit. La lenteur (environ 30 jetons/s pour Qwen, 110 pour Opinel) vient des lots d'un exemple,
  du checkpointing et, pour Opinel, du chemin de référence.
- **Embeddings sur CPU** : 177 s en bfloat16 ; passés sur le GPU (MPS, float32) : 10 s.

## Limites de l'expérience

- **Un seul corpus, petit et propre.** 55 pages, 13 000 à 14 000 jetons : il tient entièrement dans le
  contexte des deux modèles. Avec 10 ou 100 fois plus de pages, le long contexte ne tiendrait plus (Opinel
  plafonne à 32 768 jetons) et le préremplissage deviendrait le coût dominant ; le RAG passerait à l'échelle,
  pas le long contexte.
- **Un seul passage par configuration**, en décodage glouton : pas de barre d'erreur. Un écart de 2 ou 3
  questions (4 à 5 points) n'est pas significatif.
- **Jeu de test écrit par la même personne que le corpus**, donc des questions plutôt bien formulées ; les
  vrais utilisateurs posent des questions plus vagues.
- **Notation par expressions régulières** : relue, avec 3 corrections manuelles, mais elle peut encore
  compter juste une réponse qui contient la bonne valeur parmi des erreurs, ou rater une formulation
  correcte inattendue. Le refus est détecté par des formules (« ne trouve pas », « aucune information »…).
- **LoRA dans une configuration modeste** : 216 paires générées automatiquement (4 à 12 par page, sans
  relecture), 3 époques, rang 16 sur 16 couches. Plus de paires par fait (reformulations), plus d'époques ou
  un rang plus élevé amélioreraient sans doute la mémorisation ; l'expérience mesure ce que donne une
  première tentative raisonnable, pas le meilleur LoRA possible. Les paires sont générées par Qwen3.5-9B, ce
  qui peut avantager Qwen à l'entraînement (même style).
- **Les paires des pages obsolètes sont gardées** (avec la mention « ancienne procédure ») : c'est ce que
  ferait une équipe qui ne relit pas ses données, et c'est une des causes des réponses obsolètes de LoRA.
- **Mêmes réglages pour les deux modèles**, alors qu'ils ne réagissent pas pareil : Opinel garde sa
  réflexion `low` (défaut du projet) et Qwen la désactive ; Opinel aurait peut-être moins de refus parasites
  avec une autre consigne ou une autre réflexion, ce qui n'a pas été essayé.
- **Latences** : la latence long contexte suppose un cache de prompt prérempli (un seul utilisateur, un
  seul corpus en mémoire). La latence RAG comprend la recherche (environ 50 ms) et le préremplissage des
  passages. Les mesures ont été prises sur un Mac où tournaient d'autres applications (dont un autre
  serveur de modèle, environ 3 Go) ; un seul processus MLX à la fois.
- **Mémoire** : pic MLX seulement ; l'encodeur d'embeddings (PyTorch, 1,2 Go de poids) s'ajoute en RAG.

## Ajout : faut-il une base vectorielle, et marquer les pages obsolètes aide-t-il ?

Mesuré le 18 décembre 2026, mêmes machine, questions, passages, encodeur, k = 5, consigne et notation que le
RAG ci-dessus. Qdrant 1.20.4 en **serveur local** (pas le mode embarqué du client Python), sans GPU ni cloud. La
règle d'étiquetage, les variantes et les réglages ont été commités avant les mesures ([`ETIQUETAGE.md`](ETIQUETAGE.md)).
Aucun paramètre n'a été réglé sur les 55 questions.

**En bref**

- **Qdrant seul ne change rien aux réponses.** Il renvoie les mêmes passages que numpy sur les 55 questions.
- **Exclure les pages obsolètes ne change pas le score** (92 % pour Qwen, 89 % pour Opinel, avec ou sans filtre).
  Le filtre corrige de vraies erreurs chez Opinel, mais d'autres réponses se dégradent.
- **La recherche hybride n'apporte pas de gain visible** sur ce corpus.
- **L'erreur O03 (VPN) résiste au filtre prévu**, car elle vient d'une page en partie périmée, la FAQ de 2023.

### Scores

| Modèle | Recherche | Juste | Partiel | Faux | Score | Simple | Combinée | Obsolète | Pièges | Mieux que le témoin | Moins bien |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | Qdrant dense (témoin) | 49 | 3 | 3 | 92 % | 21/22 | 8/10 | 12/13 | 8/10 | | |
| Qwen3.5-9B | dense + filtre | 49 | 3 | 3 | 92 % | 21/22 | 8/10 | 12/13 | 8/10 | aucune | aucune |
| Qwen3.5-9B | hybride + filtre | 48 | 4 | 3 | 91 % | 21/22 | 8/10 | 11/13 | 8/10 | aucune | O05 |
| Qwen3.5-9B | hybride sans filtre | 50 | 2 | 3 | 93 % | 21/22 | 8/10 | 13/13 | 8/10 | O03 | C05 |
| Qwen3.5-9B | dense + filtre strict | 50 | 3 | 2 | 94 % | 21/22 | 8/10 | 13/13 | 8/10 | O03, C05 | C10 |
| Qwen3.5-9B | hybride + filtre strict | 51 | 3 | 1 | 95 % | 21/22 | 8/10 | 13/13 | 9/10 | O03, C05, P08 | C10 |
| Opinel N°8 | Qdrant dense (témoin) | 47 | 4 | 4 | 89 % | 21/22 | 8/10 | 9/13 | 9/10 | | |
| Opinel N°8 | dense + filtre | 46 | 6 | 3 | 89 % | 21/22 | 6/10 | 10/13 | 9/10 | O05, O12 | C03, C05, S21 |
| Opinel N°8 | hybride + filtre | 43 | 6 | 6 | 84 % | 21/22 | 5/10 | 9/13 | 8/10 | O12 | C03, C05, C09, O02, P08 |
| Opinel N°8 | hybride sans filtre | 44 | 5 | 6 | 85 % | 21/22 | 6/10 | 8/13 | 9/10 | aucune | C05, C09, O07 |
| Opinel N°8 | dense + filtre strict | 45 | 6 | 4 | 87 % | 21/22 | 5/10 | 10/13 | 9/10 | O05, O12 | C03, C05, C10, S21 |
| Opinel N°8 | hybride + filtre strict | 45 | 8 | 2 | 89 % | 21/22 | 4/10 | 11/13 | 9/10 | O05, O08, O12 | C03, C05, C09, C10 |

Le *filtre* exclut les 7 pages obsolètes. Le *filtre strict* exclut aussi les 2 pages en partie périmées. « Mieux »
et « moins bien » comparent la note de chaque question (juste, partiel, faux) à celle du témoin.
Détail : `resultats/comparaison-qdrant.json`.

**Aucun de ces écarts n'est significatif.** Le plus favorable (Qwen, hybride + filtre strict) est de 3 questions
gagnées pour 1 perdue, le plus défavorable (Opinel, hybride + filtre) de 1 gagnée pour 5 perdues. Un test des signes
donne p = 0,6 et p = 0,2, sans même corriger pour les dix comparaisons.

**Le témoin et l'ancien RAG.** Le tableau du haut donne 86 % à Opinel en RAG, contre 89 % ici pour le témoin,
aux passages pourtant identiques. Ce n'est pas un effet de Qdrant : la relecture a trouvé des erreurs de la notation
automatique qui touchaient aussi l'ancien RAG (O02 et C01 comptées fausse et partielle alors qu'elles sont justes,
S21 comptée partielle pour un simple refus). Relu de la même façon, l'ancien RAG obtient 88 %. L'ancien tableau n'a
pas été modifié. Les variantes Qdrant ont reçu 14 corrections manuelles, toutes motivées dans
`corrections_manuelles.json`.

**Bruit d'Opinel.** À température 0, Qwen redonne exactement les mêmes textes, pas Opinel. Sur quatre passes aux
passages identiques (ancien RAG, témoin, deux répétitions), 13 à 21 réponses sur 55 diffèrent d'une passe à l'autre,
mais les notes bougent très peu : 47 justes à chaque fois, et seule S21 change. Ce bruit peut expliquer S21,
pas les autres questions qui changent avec une variante. Il ne dit pas non plus si le résultat tiendrait sur d'autres questions.

### Recherche seule

Sur les 45 questions dont la réponse est dans la base :

| Recherche | Au moins une bonne page dans les 5 passages | Toutes les pages attendues | Passages obsolètes récupérés (sur 275) | Passages de pages partielles | Temps de recherche (médiane / p95) |
|---|---|---|---|---|---|
| numpy | 45 | 41 | 26 | 19 | 0,02 / 0,03 ms |
| Qdrant dense | 45 | 41 | 26 | 19 | 1,3 / 1,6 ms |
| dense + filtre | 45 | 42 | 0 | 19 | 1,3 / 1,6 ms |
| hybride + filtre | 45 | 43 | 0 | 28 | 1,3 / 1,6 ms |
| hybride sans filtre | 44 | 41 | 21 | 26 | 1,3 / 1,6 ms |
| dense + filtre strict | 45 | 41 | 0 | 0 | 1,3 / 1,5 ms |
| hybride + filtre strict | 45 | 42 | 0 | 0 | 1,3 / 1,5 ms |

- **Témoin** : mêmes passages dans le même ordre sur 55 questions sur 55 ; l'écart de score maximal est de 1,4 × 10⁻⁷
  (arrondi). Il n'y a donc aucun écart à expliquer.
- **La marge était faible** : la recherche dense trouvait déjà une bonne page à chaque fois. Les manques portent sur
  la deuxième page de questions combinées. Par catégorie, toutes les pages attendues sont trouvées pour 22 questions
  simples sur 22 partout, et pour les questions combinées : 6/10 en dense, 7/10 avec filtre, 8/10 en hybride + filtre.
- **L'hybride sans filtre perd la page `vpn-passerelle` sur O03** (12/13 sur les questions à page obsolète).
- **Mieux chercher n'a pas suffi à mieux répondre** : l'hybride + filtre trouve le plus de pages attendues, et c'est
  la variante la moins bien notée pour les deux modèles.

### Temps, mémoire et mise à jour

| | numpy | Qdrant (serveur local) |
|---|---|---|
| Encoder la question (médiane) | 37 ms | 38 ms |
| Chercher (médiane) | 0,02 ms | 1,3 ms |
| Recherche et génération, moyenne par question : Qwen / Opinel | 6,4 / 8,7 s | 6,2 à 6,7 / 8,2 à 8,9 s |
| Mémoire de la recherche | 0,5 Mo de vecteurs | serveur : 75 Mo |
| Charger les 121 passages, vecteurs denses déjà calculés | — | 0,95 s |
| Mise à jour d'une page | 3,0 à 3,6 s (avec rechargement de l'index) | 1,9 s d'encodage + 0,02 s d'écriture |
| Changer le statut d'une page | non mesuré | 5 ms, sans réencodage |

Le temps de réponse est presque entièrement de la génération : la recherche en représente moins de 1 %, encodage de
la question compris. Après la mise à jour de `restauration`, les deux modèles répondent 11 € au lieu de 10 €, en
9 secondes environ au total, comme avec numpy. Les deux durées de mise à jour ne sont pas strictement comparables :
celle de Qdrant suppose les encodeurs déjà chargés (4,3 s). Résultats : `resultats/maj-qdrant.json`.

### Les questions qui changent

- **O03** (se connecter depuis chez soi) : **le filtre prévu ne la corrige pour aucun des deux modèles**. Les pages
  obsolètes sont bien exclues, mais la FAQ reste, parce qu'elle contient aussi des réponses valables, et elle dit
  toujours d'installer OpenVPN. Avec le filtre strict, Qwen répond juste (Passerelle). Opinel reste faux : il propose
  le Wi-Fi interne, alors que la page `vpn-passerelle` est dans ses passages. Sans filtre, l'hybride
  corrige aussi Qwen, mais par un détour : il trouve la page OpenVPN de 2022, qui annonce elle-même être obsolète et
  nomme sa remplaçante.
- **O01** (longueur du mot de passe) : **rien à corriger**. Elle était déjà juste en RAG pour les deux modèles et le
  reste partout. L'erreur citée plus haut venait du long contexte d'Opinel.
- **O12** (tentatives avant verrouillage) : le succès le plus net. Opinel donne les valeurs de 2019 dans les quatre
  passes sans filtre et en hybride sans filtre, et les bonnes avec les quatre variantes filtrées.
- **O05** (congés d'août) : avec un filtre, Opinel ne parle plus du formulaire papier. Il donne souvent 2 semaines
  de délai au lieu de 4 (partiel), et reste faux en hybride + filtre.
- **O08** (numéro du Point Info) : Opinel donne l'ancien numéro, sauf en hybride + filtre strict.
- **O02** (renouvellement du mot de passe) : en hybride + filtre, Opinel répond « Oui, tous les 90 jours » en citant
  la FAQ. Encore une page en partie périmée.
- **C10** (arrivée à Nantes et guichet) : le filtre strict la rend partielle pour les deux modèles, car il exclut
  `support-informatique`, dont seul le numéro de téléphone est périmé. C'est le coût mesuré de ce filtre.
- **C03, C05 et C09** : Opinel perd des points dans plusieurs variantes, par exemple en oubliant les trois devis (C03)
  ou en donnant 10 € au lieu de 25 € (C09). Les passages et leur ordre changent, et sa réponse avec.

### Ce que l'étiquetage demande

La règle : `obsolete` si la page se dit archivée ou si une page plus récente la remplace en entier, `partielle` si une
page plus récente contredit une partie de son contenu, `en_vigueur` sinon. Résultat : 46 pages en vigueur,
2 partielles, 7 obsolètes.

- **La date ne suffit pas**, et les pages ne se signalent pas toutes : 2 des 7 pages obsolètes le disent dans leur
  en-tête, 4 sont déclarées remplacées par la page récente, et `achats-2020` n'est signalée nulle part. Il faut donc
  lire toutes les pages et comparer celles qui traitent du même sujet.
- **Le travail est permanent** : chaque publication peut rendre obsolète une autre page, en tout ou en partie. Il
  faut quelqu'un qui connaisse le sujet, et une étape « quelles pages celle-ci remplace-t-elle ? » à la publication.
- **Ce temps humain n'a pas été mesuré** : c'est Claude qui a étiqueté ce corpus, après l'avoir écrit.
- **Une page en partie périmée n'a pas de bon statut.** Dans la FAQ de 2023, 4 réponses sur 6 sont périmées. La garder
  laisse l'erreur O03 ; l'exclure perd les réponses valables. Étiqueter chaque passage ne suffirait pas : la FAQ tient en
  un seul passage. Il faudrait la découper question par question, ou la corriger. Cette solution n'a pas été testée.

### Ce qui a coincé

- **La notation automatique** avait des erreurs dans les deux sens. Sans relecture, le filtre aurait semblé corriger
  O02 chez Opinel alors que la réponse du témoin était déjà juste.
- **Opinel n'est pas reproductible mot pour mot** à température 0. Deux répétitions du témoin ont été ajoutées pour
  chiffrer ce bruit, avant d'avoir vu les scores des variantes.

### Ce qu'on peut affirmer, et ce qu'on ne peut pas

**Sur ce corpus**, on peut affirmer que :

- une base vectorielle n'est pas nécessaire : pour 121 passages, un fichier numpy donne les mêmes passages aussi vite
  à l'échelle d'une réponse ;
- le filtre de statut fait ce qu'on lui demande (aucun passage obsolète récupéré) et supprime certaines réponses
  périmées d'Opinel, sans améliorer le score global ;
- les pages en partie périmées échappent à un statut par page.

On ne peut pas affirmer que :

- le marquage améliore les réponses en général : l'hypothèse n'est ni confirmée ni réfutée, 55 questions ne suffisent pas ;
- le filtre strict ou l'hybride est meilleur : leurs écarts sont trop petits ;
- Qdrant est lent ou rapide : à 121 passages, la recherche est presque exhaustive et l'on mesure surtout l'aller-retour
  HTTP. Son intérêt possible (grand volume, accès simultanés, filtres et mises à jour sans code maison) n'a pas été testé ;
- les droits d'accès fonctionnent : ils n'ont pas été mesurés.

**Biais** : l'étiqueteur avait écrit le corpus et les questions, et connaissait déjà l'erreur O03. La règle a été fixée
avant les mesures pour limiter ce biais, pas pour le supprimer.
