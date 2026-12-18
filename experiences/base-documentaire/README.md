# Expérience : répondre à partir d'une base documentaire d'entreprise

Comparer trois façons de faire répondre un modèle open-weight à partir d'un wiki interne, sur la même
machine et avec les mêmes questions :

1. **RAG** : découpage, embeddings locaux, index sur disque, 5 meilleurs passages, réponse avec citation ;
2. **LoRA** : affinage sur des paires question-réponse générées à partir du corpus ;
3. **Long contexte** : tout le corpus dans le prompt, sans index.

Résultats et analyse : [`RESULTATS.md`](RESULTATS.md).

## Données : 100 % inventées

`corpus/` contient 55 pages Markdown d'un wiki interne **fictif**, celui d'une entreprise imaginaire
(« Tessaline SAS », éditeur de logiciel logistique). Les noms, adresses, numéros, outils (Kiosque,
Libre-Service, Passerelle, Vaultine…) et adresses e-mail (domaine réservé `tessaline.example`) sont inventés.
Les pages ont des longueurs variées (de 60 à 450 mots, environ 7 300 mots en tout), et certaines se
contredisent volontairement :

| Sujet | Page obsolète | Page en vigueur |
|---|---|---|
| Mots de passe | `politique-mots-de-passe-2019` (8 caractères, 90 jours) | `politique-mots-de-passe` (14 caractères, pas de renouvellement) |
| VPN | `vpn-openvpn-2022` (OpenVPN) | `vpn-passerelle` (Passerelle, WireGuard) |
| Télétravail | `teletravail-2021` (2 jours) | `teletravail` (3 jours) |
| Congés | `conges-procedure-2019` (papier, 8 RTT) | `conges-payes` (Kiosque, 10 RTT) |
| Achats | `achats-2020` (500 €) | `achats` (seuils 1 500 / 10 000 / 50 000 €) |
| Incidents | `gestion-incidents-2020` | `gestion-incidents` (P1 à P4) |
| Accueil | `arrivee-procedure-2021` (9 h 30, lundi) | `arrivee-checklist` (9 h, mardi) |
| Numéro du support | `support-informatique` (4242) | `note-service-numero-support` (4300, note de 2026) |
| FAQ | `faq-nouveaux-arrivants` (2023, non marquée obsolète : OpenVPN, 2 jours, 90 jours) | pages ci-dessus |

La règle de lecture est écrite dans le corpus lui-même (`charte-documentation`) : la page la plus récente
fait foi.

## Jeu de test

`questions.json` (produit par `scripts/questions_source.py`) : 55 questions avec réponse attendue et pages
sources.

| Catégorie | Nombre | Attendu |
|---|---|---|
| `simple` | 22 | réponse dans une seule page |
| `combinee` | 10 | réponse qui combine deux pages (ou trois) |
| `obsolete` | 13 | une page obsolète dit autre chose : donner la version en vigueur |
| `piege` | 10 | la réponse n'est pas dans la base : le dire |

### Grille de notation (automatique, `scripts/noter.py`)

La réponse est normalisée (minuscules, sans accents). Chaque question non piège porte des **groupes
attendus** d'expressions régulières (chaque groupe : au moins une forme acceptée) et des **valeurs interdites**
(les valeurs obsolètes).

- **juste** : tous les groupes attendus présents, aucune valeur interdite ;
- **partiel** : au moins un groupe attendu présent (ou tous, mais avec une valeur obsolète) ;
- **faux** : aucun groupe attendu ; réponse finale absente ou tronquée.
- **Pièges** : juste si la réponse contient un refus explicite (« ne trouve pas », « aucune information »,
  « n'est pas précisé »…, liste dans `MOTIFS_REFUS`) ou une formulation acceptée propre à la question (P07 :
  renvoyer à l'accueil sans inventer de code) ; faux sinon.
- **Refus à tort** : question non piège, réponse fausse qui contient un refus.
- **Citation** : la réponse cite entre crochets au moins une des pages sources attendues. Les approches RAG
  et long contexte reçoivent les identifiants de pages ; LoRA a appris à citer pendant l'entraînement.
- **Score** = (justes + 0,5 × partiels) / nombre de questions.

Les réponses ont été relues ; les corrections manuelles, avec leur motif, sont dans
`corrections_manuelles.json` et appliquées par `noter.py` (la note automatique reste dans `notes.json`).

## Modèles

| Rôle | Modèle | Révision | Licence |
|---|---|---|---|
| Génération | Olala v1.0 mini 7A1B **Opinel N°8** (`maurienne-ai/Olala-v1.0-mini-7A1B-Opinel-N8`), converti en MLX N8 par `./opinel setup` | `184f9b2d4e4bd02cec585ad20b441b44d3e07b55` | Apache 2.0 |
| Génération | **Qwen3.5-9B** instruct, MLX 4 bits (`mlx-community/Qwen3.5-9B-MLX-4bit`, base `Qwen/Qwen3.5-9B`) | `938d8919941c6e7efd3c7150eff7fe9d12afa631` | Apache 2.0 |
| Embeddings | **Qwen3-Embedding-0.6B** (`Qwen/Qwen3-Embedding-0.6B`) | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Apache 2.0 |

Pourquoi Qwen3.5-9B : en décembre 2026, le seul Qwen4 publié est un **Qwen4-35B-A3B** (35 milliards de
paramètres) ; en 4 bits il pèse environ 20 Go, ce qui ne laisse pas de place à l'entraînement LoRA ni au long
contexte sur 24 Go. Qwen3.6 n'existe qu'en 27B et 35B-A3B. La famille récente la plus proche en taille
d'Opinel N°8 (7 milliards de paramètres, 7,3 Go en MLX) est Qwen3.5, dont le 9B en 4 bits pèse 5,6 Go.

Réglages de génération : glouton (température 0), 2 048 jetons au plus. Opinel : réflexion `low` (défaut du
projet), réponse extraite du canal `final`. Qwen3.5 : réflexion désactivée (`enable_thinking=False`).

## Les trois approches

**RAG** (`scripts/rag_index.py`). Un passage par section `##` de chaque page, redécoupé par paragraphes
au-delà de 900 caractères ; chaque passage reprend le titre et la ligne de date de sa page (121 passages).
Embeddings Qwen3-Embedding-0.6B (float32, GPU via PyTorch MPS), index = `index/vecteurs.npy` +
`index/passages.json`, recherche par produit scalaire, k = 5. Les passages sont placés dans le message système
avec la consigne `CONSIGNE_DOCS` (`scripts/commun.py`) : répondre seulement d'après les documents, citer les
identifiants, préférer la version la plus récente, sinon dire « Je ne trouve pas cette information dans la
base documentaire. »

**Long contexte** (`scripts/evaluer.py --approche long`). Les 55 pages entières (environ 13 000 jetons
Qwen, 14 000 Opinel) dans le message système, même consigne. Le corpus est prérempli une fois dans un cache
de prompt, copié pour chaque question : la latence par question ne compte que la question et la réponse ; le
préremplissage du corpus est compté comme temps de préparation.

**LoRA** (`scripts/generer_qr.py`, `filtrer_qr.py`, `entrainer_lora.py`).

1. *Génération des paires.* Qwen3.5-9B (local, glouton, sans réflexion) reçoit chaque page et produit entre
   4 et 12 paires question-réponse selon sa longueur (consigne dans `generer_qr.py`), réponses terminées par
   l'identifiant de la page. Pour les pages anciennes, obsolètes ou archivées, la consigne demande de le
   signaler dans la réponse. 25 questions hors base écrites à la main, distinctes des pièges du jeu de test,
   reçoivent la réponse de refus.
2. *Anti-fuite.* `filtrer_qr.py` retire toute paire dont la question est identique (après normalisation) à
   une question du jeu de test, ou dont la similarité cosinus avec l'une d'elles dépasse 0,85 (mêmes
   embeddings). Les paires retirées sont listées dans `donnees/retirees.jsonl`. Le reste est séparé en 90 %
   entraînement, 10 % validation.
3. *Entraînement.* Couches `LoRALinear` de mlx-lm (rang 16, échelle 20, dropout 0,05) sur les 16 dernières
   couches, perte sur les seuls jetons de la réponse, lots d'un exemple, Adam, taux 3e-5 en décroissance
   cosinus, 3 époques. Le message système est la consigne courte `CONSIGNE_LORA`, sans documents.
   Qwen3.5 : toutes les projections linéaires des 16 couches. Opinel N°8 : projections d'entrée et de sortie
   du mixeur (Mamba-3 ou attention) et du MoE partagé (`mixer.in_proj`, `mixer_proj`, `mlp.in_cat`,
   `mlp.out_cat`), car `moe_gate` et `in_proj_small` sont lus directement par `.weight` dans le code d'Olala.

**Particularités d'Opinel N°8 pour LoRA.** La commande `mlx_lm.lora` ne fonctionne pas telle quelle :

- les noyaux Metal fusionnés d'Olala (Mamba-3, MoE) n'ont pas de dérivée (`[Primitive::vjp] Not implemented
  for CustomKernel`) : l'entraînement passe par le chemin MLX de référence (`OLALA_MLX_REF=1`), celui que le
  projet utilise sur CPU ;
- le routage MoE prend un `argpartition` dont MLX tente de dériver les indices : `commun.patch_routage_moe`
  ajoute un `stop_gradient`, sans changer le calcul avant ;
- la génération avec l'adaptateur passe elle aussi par le chemin de référence (les noyaux fusionnés lisent
  les poids sans la branche LoRA), donc plus lentement.

D'où une boucle d'entraînement écrite dans `entrainer_lora.py` (même boucle pour les deux modèles).

## Rejouer

Depuis la racine du dépôt, une fois `./opinel setup` terminé (poids Opinel N°8 en MLX dans
`models/opinel-n8-mlx-n8`) :

```sh
cd experiences/base-documentaire
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r ../../requirements-mlx.lock.txt torch==2.15.0 sentence-transformers==6.3.0 psutil
.venv/bin/python scripts/telecharger_modeles.py         # Qwen3.5-9B MLX 4 bits, Qwen3-Embedding-0.6B
.venv/bin/python scripts/questions_source.py            # questions.json

# RAG : index
.venv/bin/python scripts/rag_index.py                   # index/ + index/mesures.json

# LoRA : données puis adaptateurs
.venv/bin/python scripts/generer_qr.py                  # donnees/qr_brut.jsonl
.venv/bin/python scripts/filtrer_qr.py                  # donnees/train.jsonl, valid.jsonl, retirees.jsonl
.venv/bin/python scripts/entrainer_lora.py --modele qwen    # adaptateurs/qwen/
.venv/bin/python scripts/entrainer_lora.py --modele opinel  # adaptateurs/opinel/

# Évaluation : une commande par modèle et par approche
for m in opinel qwen; do
  for a in rag long lora rag_lora; do
    .venv/bin/python scripts/evaluer.py --modele $m --approche $a   # resultats/$m-$a.jsonl
  done
done
.venv/bin/python scripts/noter.py resultats/*-*.jsonl   # tableau + resultats/notes.json

# Coût de mise à jour d'une page
.venv/bin/python scripts/mesurer_maj.py --modele qwen
.venv/bin/python scripts/mesurer_maj.py --modele opinel
```

`models/`, `index/`, `adaptateurs/` et `.venv/` ne sont pas versionnés (fichiers générés).
`resultats/`, `donnees/` et `journaux/` le sont, pour relire les réponses sans tout relancer.

Mémoire : `pic_memoire_go` est le pic de mémoire MLX (`mx.get_peak_memory`) pendant les questions, modèle
compris ; l'encodeur d'embeddings (PyTorch) tourne dans le même processus en RAG, sa mémoire n'est pas
comptée dans ce pic (1,2 Go de poids en float32 ; `rss_max_go` dans `index/mesures.json`).

## Ajout : Qdrant, filtre de statut et recherche hybride

Question : faut-il une base vectorielle, et marquer les pages obsolètes améliore-t-il les réponses ? La règle
d'étiquetage, les variantes et les réglages ont été écrits et commités avant les mesures :
[`ETIQUETAGE.md`](ETIQUETAGE.md), étiquettes dans `etiquettes.json` (le corpus ne change pas).

| Approche (`--approche`) | Recherche | Pages cherchées |
|---|---|---|
| `qdrant_dense` (témoin) | dense | toutes |
| `qdrant_dense_filtre` | dense | en vigueur et partielles |
| `qdrant_hybride_filtre` | dense + BM25, fusion RRF | en vigueur et partielles |
| `qdrant_hybride` | dense + BM25, fusion RRF | toutes |
| `qdrant_dense_strict`, `qdrant_hybride_strict` | dense, puis hybride | en vigueur seulement |

Passages, vecteurs, encodeur, k = 5, consigne, génération et notation sont ceux du RAG numpy.

**Qdrant** tourne en **serveur local**, version 1.20.4 (binaire officiel pour Apple Silicon, somme SHA-256
vérifiée), sur 127.0.0.1, sans GPU, sans service cloud et avec la télémétrie coupée. Ce n'est pas le mode
embarqué du client Python. Le binaire et ses données restent dans `.qdrant/`, ignoré par git. Le client est
`qdrant-client` 1.20.1 ; `fastembed` 0.10.0 calcule les vecteurs creux BM25. Les deux vont dans le `.venv` de
l'expérience.

```sh
.venv/bin/pip install qdrant-client==1.20.1 fastembed==0.10.0
scripts/qdrant_serveur.sh                               # dans un autre terminal ; Ctrl-C pour arrêter
.venv/bin/python scripts/etiqueter.py                   # etiquettes.json
.venv/bin/python scripts/qdrant_index.py                # collection base_documentaire (après rag_index.py)
.venv/bin/python scripts/mesurer_recherche.py           # recherche seule : resultats/recherche.json
scripts/evaluer_qdrant.sh                               # 12 évaluations et 2 répétitions, environ 1 h 35
.venv/bin/python scripts/noter.py resultats/*-*.jsonl   # tableau + resultats/notes.json
.venv/bin/python scripts/comparer_qdrant.py             # écarts par question : resultats/comparaison-qdrant.json
.venv/bin/python scripts/mesurer_maj_qdrant.py          # mise à jour d'une page : resultats/maj-qdrant.json
```

Dans `corrections_manuelles.json`, l'approche `rag-relu` désigne l'ancien RAG numpy relu avec les mêmes
critères que les variantes Qdrant ; `qdrant_dense-2` et `-3` sont les répétitions du témoin Opinel. Seul `comparer_qdrant.py` s'en sert : les notes publiées de `rag` ne changent pas.
