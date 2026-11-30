# Journal des versions

## 1.0.0 — 29 novembre 2026

Première version taguée : Olala v1.0 mini 7A1B Opinel N°8 en local sur Mac
Apple Silicon, sur le GPU. La livraison est l'archive des sources ; les poids se
téléchargent à part.

### Fonctionnalités

- Installation en une commande, `./opinel setup` : environnements Python,
  poids N°8 et conversion MLX.
- Backend MLX qui charge les poids INT8 de N°8 sans les requantifier, avec le
  module Olala d'OVH. Un backend PyTorch (CPU ou MPS) reste la référence.
- Chat interactif : historique, réflexion masquée, réponse au fil de l'eau,
  cache de prompt et envoi d'un document par `/lire`.
- Décodage spéculatif Télégraphe (`--speculatif`), avec retour arrière exact et
  choix du chemin de vérification selon la puce.
- Serveur compatible OpenAI, `./opinel serve` : streaming, appels d'outils et
  clé d'API facultative.
- Série de benchmarks comparable d'une machine à l'autre
  (`scripts/bench_suite.py`).
- `./opinel --version` et tests unitaires en CI sur macOS arm64.

### Performances mesurées

Machines à 24 Go, séries du 27 novembre 2026
([synthèse](benchmarks/summary.md)). Les gains sont ceux du décodage
spéculatif rapporté au décodage normal du même run.

| Machine | Décodage normal | Greedy K = 3 | Échantillonné K = 2 | Chat varié |
|---|---|---|---|---|
| Mac mini M4 | 61,0 tokens/s | ×1,32 | ×1,16 | ×1,08 |
| MacBook Air M5 | 77,7 tokens/s | ×1,32 | ×1,24 | ×1,13 |

Le MacBook Air n'a pas de ventilateur : sous charge prolongée, son débit baisse.

Fidélité (M5) : même premier choix que la référence PyTorch FP32 dans 98,7 % des
cas ; GSM8K à 95,0 % en réflexion `low` ([détails](SUIVI.md)).

### Limites connues

- **Qualité du modèle** : tutoiement et vouvoiement mal respectés, erreurs
  factuelles et de bon sens, corrections de l'utilisateur souvent ignorées,
  argot parfois mal compris. Ces défauts se retrouvent avec la référence.
- **Une requête à la fois** : le serveur met les autres en attente.
- **Contexte d'au plus 32 768 tokens** avec MLX (2 048 avec PyTorch).
- **Texte seulement** dans les messages du serveur ; `tool_choice` limité à
  `auto` et `none`.
- **Contexte long** : aucun chemin n'accumule les angles Mamba-3 sans les
  replier, mais les calculs divergent d'un chemin à l'autre (à 30 000 tokens,
  écart médian des angles d'environ 0,25 à 0,29 rad). Avec le cache d'attention
  factorisé, choisi par défaut sur M5, la vérification spéculative avec retour
  arrière s'écarte davantage : environ 0,71 rad, et 2,2 à 2,4 sur les logits des
  cinq premiers choix (0,10 avec le cache complet). Un M4 en cache factorisé
  reproduit l'écart du M5 : il tient au type de cache, pas à la puce ; son
  origine exacte reste à trouver
  ([#32](https://github.com/nbocquet/opinel_mac/issues/32)). Le premier choix
  restait identique aux cinq positions mesurées ; l'effet sur la qualité des
  réponses n'est pas mesuré ([détails](SUIVI.md)).
- **Matériel testé** : M4 et M5 avec 24 Go. 16 Go devraient suffire, mais ce
  n'est pas testé.
