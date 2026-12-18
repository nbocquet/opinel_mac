# Étiquetage des pages et protocole Qdrant

Écrit et commité **avant** la première mesure avec Qdrant (voir l'historique git).

## Règle

Chaque page reçoit une **date** (lue dans son en-tête) et un **statut** :

| Statut | Critère |
|---|---|
| `obsolete` | La page est marquée « Obsolète » ou « Archivée », ou une page plus récente traite de la même procédure et la remplace en entier. |
| `partielle` | La page n'est pas remplacée en entier, mais au moins une de ses affirmations est contredite par une page plus récente. |
| `en_vigueur` | Aucun des deux cas. |

L'ancienneté seule ne suffit pas : une vieille page que rien ne contredit reste en vigueur. Tous les
passages d'une page héritent de son statut. Les étiquettes sont dans `etiquettes.json`, produit par
`scripts/etiqueter.py`, avec le motif et les pages remplaçantes. Le corpus n'est pas modifié.

Résultat sur les 55 pages : 46 en vigueur, 2 partielles, 7 obsolètes.

## Deux filtres

- **Filtre principal** (`filtre`) : exclut `obsolete` et garde `partielle`. C'est le choix prudent, qui ne
  perd aucune information valable.
- **Filtre strict** (`strict`) : ne garde que `en_vigueur`. Il sert à mesurer ce que coûte ou rapporte
  l'exclusion des pages en partie périmées.

**Biais connu.** L'étiqueteur (Claude) avait écrit le corpus et les questions, et connaissait déjà les erreurs du
premier RAG, dont O03, causée par la FAQ. L'étiquetage n'est donc pas aveugle. Pour limiter ce biais, la règle
ne mentionne aucune question, et le filtre principal garde la FAQ, ce qui ne favorise pas l'hypothèse testée.

## Protocole fixé d'avance

- Mêmes passages et mêmes vecteurs que le RAG numpy (chargés depuis `index/`), même encodeur, k = 5, mêmes
  consignes, génération et notation.
- Variantes : `qdrant_dense` (témoin), `qdrant_dense_filtre`, `qdrant_hybride_filtre`, `qdrant_hybride`,
  et, pour les pages partielles, `qdrant_dense_strict` et `qdrant_hybride_strict`.
- Lexical : BM25 de FastEmbed (`Qdrant/bm25`, langue française, réglages par défaut), IDF calculé par Qdrant.
- Hybride : 20 candidats par branche, filtre appliqué dans chaque branche, fusion RRF avec le réglage par
  défaut du serveur. Ces valeurs sont choisies sans essai sur les 55 questions.
- Comparaison principale : chaque variante contre `qdrant_dense`, question par question. Un écart de 2 ou
  3 questions ne sera pas présenté comme significatif.
