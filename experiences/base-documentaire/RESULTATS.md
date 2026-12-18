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
