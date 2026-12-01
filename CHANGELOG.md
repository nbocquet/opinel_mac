# Journal des versions

## À venir

- Tap Homebrew du dépôt pour installer le lanceur de la v1.0.1, Python 3.12
  et Git ; `opinel setup` prépare les environnements et les poids séparément.
  Le README décrit l'utilisation, la mise à jour et la désinstallation.
- Données Homebrew dans le dossier utilisateur : modèles et caches communs,
  environnements isolés par version, conservation lors de la désinstallation.
- Tests du lanceur et CI dédiée à l’installation/audit/test de la formule,
  sans télécharger de modèles.

## 1.0.1 — 1er décembre 2026

- `./opinel setup` : après Ctrl+C, attend la fin de l'étape en cours (pip,
  téléchargement, conversion) au lieu de la tuer au bout d'un quart de seconde.
- Les messages d'erreur donnent les chemins complets, dont celui de
  l'environnement à supprimer.
- Les messages reprennent le nom de la commande indiqué par `OPINEL_COMMAND`,
  pour un lanceur installé hors du dépôt.

## 1.0.0 — 30 novembre 2026

Première version : Olala v1.0 mini 7A1B Opinel N°8 en local sur Mac
Apple Silicon, sur le GPU. La livraison est l'archive des sources ; les poids se
téléchargent à part.

### Fonctionnalités

- Installation en une commande, `./opinel setup` : environnements Python,
  poids N°8 et conversion MLX.
- Backend MLX qui charge les poids INT8 de N°8 sans les requantifier, avec le
  module Olala d'OVH. Un backend PyTorch (CPU ou MPS) reste la référence.
- Cache d'attention **complet par défaut** sur tous les Mac Apple Silicon,
  pour le chat, la génération, le serveur et le décodage spéculatif. Le cache
  factorisé reste une option expérimentale explicite.
- Chat interactif : historique, réflexion masquée, réponse au fil de l'eau,
  cache de prompt et envoi d'un document par `/lire`.
- Décodage spéculatif Télégraphe (`--speculatif`), avec retour arrière exact et
  choix du chemin de vérification selon la puce.
- Serveur compatible OpenAI, `./opinel serve` : streaming, appels d'outils et
  clé d'API facultative.
- Série de benchmarks comparable d'une machine à l'autre
  (`scripts/bench_suite.py`).
- `./opinel --version` et tests unitaires en CI sur macOS arm64.

### Corrections avant publication

- Contrôle de Host/Origin, POST JSON obligatoire, nombres non finis refusés.
- Connexions et attente de génération bornées ; journaux sans URL sensibles.
- Transformers 5.20.1 dans les deux environnements, contre 5.8.0.
- Dialogue synthétique Saint-Genis/Pouilly en remplacement du dialogue personnel.
- Précision des mesures et de l’arrondi BF16 des échelles N°8.

### Performances mesurées

Machines à 24 Go, séries du 27 novembre 2026
([synthèse](benchmarks/summary.md)). Les gains sont ceux du décodage
spéculatif rapporté au décodage normal du même run.

| Machine | Décodage normal | Greedy K = 3 | Échantillonné K = 2 | Chat varié |
|---|---|---|---|---|
| Mac mini M4 | 61,0 tokens/s | ×1,32 | ×1,16 | ×1,08 |
| MacBook Air M5 | 77,7 tokens/s | ×1,32 | ×1,24 | ×1,13 |

Le MacBook Air n'a pas de ventilateur : sous charge prolongée, son débit baisse.
Ces mesures précèdent le passage au cache complet par défaut ; elles ne
constituent pas une mesure de performances de ce nouveau réglage. Le cache
complet peut consommer davantage de mémoire et réduire le gain spéculatif
sur M5 (sur la comparaison K = 3 documentée dans `SUIVI.md`, ×1,19 en
factorisé contre ×1,08 en complet).

Fidélité (M5) : même premier choix que la référence PyTorch FP32 dans 98,7 % des
cas sur 12 395 pas exploitables (62 prompts × au plus 256 tokens) ;
GSM8K à 95,0 % sur les 300 premières questions du test, en réflexion `low` ([détails](SUIVI.md)).

### Limites connues

- **Qualité du modèle** : tutoiement et vouvoiement mal respectés, erreurs
  factuelles et de bon sens, corrections de l'utilisateur souvent ignorées,
  argot parfois mal compris. Ces défauts se retrouvent avec la référence.
- **Une génération à la fois** : au plus trois demandes attendent, pendant
  30 secondes, avant un refus 503. Au plus 16 connexions sont traitées.
- **Contexte d'au plus 32 768 tokens** avec MLX (2 048 avec PyTorch).
- **Texte seulement** dans les messages du serveur ; `tool_choice` limité à
  `auto` et `none`.
- **Contexte long** : aucun chemin n'accumule les angles Mamba-3 sans les
  replier, mais les calculs divergent d'un chemin à l'autre (à 30 000 tokens,
  écart médian des angles d'environ 0,25 à 0,29 rad). Avec le cache d'attention
  factorisé, auparavant choisi par défaut sur M5, la vérification spéculative
  avec retour arrière s'écarte davantage : environ 0,71 rad, et 2,2 à 2,4 sur
  les logits des cinq premiers choix (0,10 à 0,12 avec le cache complet à la
  même position). Un M4 en cache factorisé reproduit l'écart du M5 : il tient
  au type de cache, pas à la puce ; son
  origine exacte reste à trouver
  ([#32](https://github.com/nbocquet/opinel_mac/issues/32)). La v1 conserve
  donc le cache complet par défaut. `OLALA_TPA_CACHE=factored` permet
  d'essayer le chemin expérimental ; `OLALA_TPA_CACHE=auto` peut également
  le réactiver sur M5. `OLALA_TPA_CACHE=full` fixe le réglage de la v1 même
  si l'environnement avait été configuré autrement. Le premier choix
  restait identique aux cinq positions mesurées ; l'effet sur la qualité des
  réponses n'est pas mesuré ([détails](SUIVI.md)).
- **Matériel testé** : M4 et M5 avec 24 Go. 16 Go devraient suffire, mais ce
  n'est pas testé.
