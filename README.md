# Opinel sur Mac Apple Silicon

*[English version](README.en.md)*

[![Tests](https://github.com/nbocquet/opinel_mac/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nbocquet/opinel_mac/actions/workflows/tests.yml)

Faire tourner **[Olala v1.0 mini 7A1B Opinel N°8](https://huggingface.co/maurienne-ai/Olala-v1.0-mini-7A1B-Opinel-N8)**,
un modèle de langue français, en local sur un Mac Apple Silicon, sur le GPU,
sans serveur ni connexion après l'installation.

Olala v1.0 mini 7A1B est un modèle hybride (couches Mamba-3 et attention, avec
un mélange d'experts) : 7 milliards de paramètres au total, environ 1 milliard
actifs par token. Opinel N°8 en est la version 8 bits (INT8) publiée par
l'équipe Opinel. Son moteur officiel, un fork de vLLM, demande CUDA : il ne
tourne pas tel quel sur Mac.

**Ce que ce projet apporte :** les codes INT8 de N°8 sont chargés dans MLX
**sans requantification**, avec les échelles arrondies en BF16, et Télégraphe,
le drafter de décodage spéculatif de l'équipe, est porté en MLX avec un retour arrière exact. Le
moteur réutilise le module Olala d'OVH pour MLX/Metal.

## Version 1.0.1

Version **1.0.1**, publiée le 1er décembre 2026 : voir la
[release GitHub](https://github.com/nbocquet/opinel_mac/releases/tag/v1.0.1)
et le [journal des versions](CHANGELOG.md)
pour les fonctionnalités, les performances mesurées et les limites connues.

**Ce qui marche**

- Un **chat interactif** en français sur le GPU du Mac, avec un historique,
  une réflexion masquée et une réponse affichée au fil de l'eau.
- **Environ 77 tokens/s** en décodage sur un MacBook Air M5 à froid, et 60
  sur un Mac mini M4, pour environ 9 Go de mémoire au plus fort. Le MacBook
  Air n'a pas de ventilateur : sous charge prolongée, il descend à 55-65
  tokens/s (voir les [benchmarks](benchmarks/summary.md)).
- **Le décodage spéculatif** (`--speculatif`) accélère d'environ 10 % un chat
  réel, et jusqu'à 25 % les réponses courtes. Il s'adapte tout seul à la puce.
- **Une fidélité mesurée.** Les codes INT8 N°8 sont conservés sans
  requantification ; les échelles FP32 sont arrondies en BF16, donc les poids
  déquantifiés ne sont pas identiques bit à bit. L’accord top-1 avec PyTorch
  FP32 est de 98,7 % sur 12 395 pas exploitables (62 prompts, continuations
  d’au plus 256 tokens). Cela mesure la parité numérique, pas la véracité.
  Sur les 300 premières questions du jeu de test GSM8K (sur 1 319), le score
  est de 95,0 % en réflexion `low` ; ce n’est pas le score du test complet.

Ces performances ont été mesurées avant le choix du cache complet par défaut
pour la v1. Le changement peut réduire le gain du décodage spéculatif sur M5
et augmenter la mémoire du cache ; ces chiffres ne sont pas de nouvelles
mesures de la configuration v1.

**Les limites du modèle lui-même**

Ces défauts viennent du modèle, pas de son portage sur Mac. Les mêmes erreurs
apparaissent avec la référence, et l'équipe Opinel les a confirmées.

- **Le tutoiement et le vouvoiement** demandés explicitement ne sont pas
  respectés de façon fiable.
- **Les erreurs factuelles et de bon sens** (exemple : aller à pied faire le
  plein de la voiture), y compris avec une réflexion longue.
- **Les corrections de l'utilisateur** ne sont souvent pas prises en compte.
- **L'argot et les régionalismes** sont parfois mal compris (« ça farte ? »).

Il s'agit d'un petit modèle (environ 1 milliard de paramètres actifs par
token) : vérifier ce qu'il affirme.

**Cache d'attention de la v1**

MLX utilise le **cache complet par défaut**, sur M4 comme sur M5, en chat,
en génération, sur le serveur et avec `--speculatif`. Aucune option n'est
nécessaire. On peut aussi le fixer explicitement :

```sh
OLALA_TPA_CACHE=full ./opinel chat --backend mlx --speculatif
```

Le cache factorisé reste expérimental : la vérification avec retour arrière
diverge davantage à 30 000 tokens, sur M4 comme sur M5. Son effet sur la
qualité des réponses longues reste à mesurer
([suivi #32](https://github.com/nbocquet/opinel_mac/issues/32)).
`OLALA_TPA_CACHE=factored` permet de l'essayer explicitement ; le choix
`auto` peut également le réactiver sur M5. Ces deux réglages remplacent le
défaut prudent de la v1.

## Prérequis

- Un Mac Apple Silicon. Testé sur M5 et M4 avec 24 Go. Le chat utilise
  environ 9 Go au plus fort ; un Mac de 16 Go devrait suffire, mais ce n'est
  pas testé.
- Python 3.12 arm64, par exemple `/opt/homebrew/bin/python3.12`.
- Environ 7 Go à télécharger (poids N°8), puis 7,5 Go pour la version MLX, et
  1 Go pour Télégraphe.
- Le Mac branché sur secteur : sur batterie, macOS bride le GPU.

## Installation

### Avec Homebrew

Le dépôt sert de tap pour la **v1.0.1** (Mac Apple Silicon) :

```sh
brew tap nbocquet/opinel https://github.com/nbocquet/opinel_mac.git
brew install nbocquet/opinel/opinel
opinel setup
opinel chat --backend mlx
```

Homebrew installe le lanceur, Python 3.12 et Git. `opinel setup` installe les
**deux environnements Python verrouillés**, puis télécharge et convertit les
poids : une connexion Internet et l’espace disque indiqués dans les prérequis restent
nécessaires. `opinel --version` et `opinel --help` fonctionnent avant cette étape.

**Utilisation.** La commande `opinel` remplace `./opinel` partout dans ce README,
depuis n’importe quel dossier :

```sh
opinel setup                          # une fois, puis après chaque mise à jour
opinel chat --backend mlx             # chat interactif
opinel chat --backend mlx --speculatif
opinel serve --backend mlx            # serveur compatible OpenAI
opinel doctor --backend mlx           # vérifie l’installation
opinel --version
```

`opinel setup` peut être relancé sans risque : il reprend où il s’est arrêté.
Un second `opinel setup` lancé pendant le premier attend sa fin ; les autres
commandes ne sont pas bloquées.

**Où sont les fichiers.** Dans `~/Library/Application Support/Opinel`
(modifiable avec `OPINEL_HOME`) : `models/` et `.cache/` sont partagés entre les
versions, et `versions/<version>/` contient les sources et les deux environnements
de chaque version.

**Mettre à jour.**

```sh
brew update
brew upgrade nbocquet/opinel/opinel
opinel setup
```

Les anciens dossiers de `versions/` peuvent ensuite être supprimés (Opinel
arrêté) pour récupérer l’espace de leurs environnements ; `models/` et `.cache/`
restent.

**Désinstaller.** `brew uninstall opinel` (puis `brew untap nbocquet/opinel`)
conserve les données. Pour tout effacer, supprimer ensuite
`~/Library/Application Support/Opinel` (ou `OPINEL_HOME`) : cela retire aussi les
poids téléchargés.

**Version 1.0.0.** Ses messages d’erreur supposent une installation depuis les
sources : lire `./opinel` comme `opinel`, et chercher les `.venv` et `.venv-mlx`
qu’ils désignent dans `versions/<version>/`, pas dans le dossier courant. Depuis la
**1.0.1**, les messages disent `opinel` et donnent les chemins complets.

Ce tap fournit un lanceur d’installation ; il n’est pas une formule de
`homebrew/core` avec toutes les bibliothèques Python installées par Homebrew.

### Depuis les sources

```sh
./opinel setup
```

La commande vérifie le Mac et Python, crée les deux environnements (`.venv`,
qui télécharge et convertit les poids, et `.venv-mlx`, qui fait tourner le
chat), télécharge les poids N°8 (environ 7 Go), les transcrit au format MLX
dans `models/opinel-n8-mlx-n8`, puis lance `./opinel doctor --backend mlx`.
On peut la relancer à tout moment : ce qui est déjà en place et valide est
sauté. Si Python 3.12 n'est pas à `/opt/homebrew/bin/python3.12` ni dans le
`PATH` : `./opinel setup --python CHEMIN` (ou la variable `OPINEL_PYTHON`).

<details>
<summary>Installation manuelle, étape par étape</summary>

```sh
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
/opt/homebrew/bin/python3.12 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.lock.txt

./opinel download          # poids Opinel N°8, environ 7 Go
./opinel convert-mlx       # transcription au format MLX, dans models/opinel-n8-mlx-n8
./opinel doctor --backend mlx
```

</details>

Le modèle est épinglé à une révision précise et ses fichiers sont vérifiés.
Les poids de Télégraphe sont téléchargés au premier lancement de
`--speculatif`. Une fois tout téléchargé, `--offline` évite tout accès au
réseau.

## Utilisation

```sh
./opinel chat --backend mlx --speculatif
```

Taper un message puis Entrée. « Olala prépare sa réponse… » s'affiche pendant
la réflexion, puis la réponse vient au fil de l'eau.

| Dans le chat | Effet |
|---|---|
| `/lire <fichier> [question]` | envoyer tout un fichier texte, suivi d'une question (par défaut : le résumer) |
| `/reset` | effacer l'historique |
| `/quit` ou Ctrl-D | quitter |
| Ctrl-C pendant une réponse | l'interrompre |

Options utiles :

| Option | Effet |
|---|---|
| `--speculatif` | décodage spéculatif Télégraphe, plus rapide, mêmes réponses qu'en mode normal |
| `--reasoning-effort low\|medium\|high` | durée de la réflexion masquée (`low` par défaut) |
| `--temperature 0` | réponses déterministes (par défaut 0,8, top-p 0,9, top-k 40, comme la fiche du modèle) |
| `--context-length N` | taille de la fenêtre de contexte, jusqu'à 32 768 tokens |
| `--offline` | aucun accès réseau |

Pour un long document, agrandir la fenêtre : `--context-length 32768`. Avec la
fenêtre par défaut (11 264 tokens), il reste environ 7 000 tokens pour
l'historique et les documents, soit une vingtaine de pages.

Pour une seule question, sans chat :

```sh
./opinel generate --backend mlx --prompt "Combien font 7 × 8 ?"
```

Sous chaque réponse, une ligne indique la vitesse, le nombre de tokens et la
mémoire utilisée. L'historique reste en mémoire, sans être enregistré sur
disque ; les échanges les plus anciens sont retirés quand la fenêtre est
pleine.

Sans `--backend mlx`, le lanceur utilise une version PyTorch, bien plus lente
(environ 7 tokens/s sur GPU, 14 Go de mémoire). Elle sert de référence pour
les vérifications.

## Serveur compatible OpenAI

`./opinel serve` expose le modèle par une API HTTP compatible OpenAI, pour
brancher un client existant (SDK `openai`, outil de chat, script) sur le Mac.
Il demande le backend MLX et n'utilise que la bibliothèque standard de Python.

```sh
./opinel serve --backend mlx --speculatif
```

Le serveur écoute par défaut sur `http://127.0.0.1:8000/v1` (machine locale
seulement) et fournit `POST /v1/chat/completions` et `GET /v1/models` (un seul
modèle, `opinel-n8`). Le champ `model` des requêtes est ignoré.

Les POST exigent `Content-Type: application/json` (415 sinon), sans nombres
NaN ou infinis. `Host` doit désigner localhost, l’adresse d’écoute ou son IP ;
avec `--host 0.0.0.0`, utiliser l’IP du serveur pour l’accès réseau. Les noms
DNS non configurés et les `Origin` différents de l’URL HTTP du serveur sont refusés
(403), sans CORS. curl et les SDK sans Origin restent utilisables.

Le serveur accepte au plus 16 connexions traitées simultanément ; les connexions
supplémentaires sont fermées. Les lectures/écritures socket ont un délai
d’inactivité de 30 secondes. Une génération s’exécute à la fois, avec au plus
3 demandes en attente pendant 30 secondes (503 si la file est pleine ou le
délai dépassé). Ces limites ne bornent pas la durée du calcul GPU. Les journaux
contiennent seulement les routes connues, sans paramètres d’URL ni corps.

| Option | Effet |
|---|---|
| `--host ADRESSE` | adresse d'écoute (`127.0.0.1` par défaut) ; une autre adresse sans clé d'API déclenche un avertissement |
| `--port N` | port HTTP (8000 par défaut) |
| `--api-key CLÉ` | exige `Authorization: Bearer <clé>` (sinon 401) ; vaut aussi `OPINEL_API_KEY` |
| `--speculatif [K]`, `--context-length N`, `--max-new-tokens N`, `--reasoning-effort`, `--temperature`, `--top-p`, `--top-k`, `--instructions`, `--no-prompt-cache`, `--offline` | comme pour le chat ; les réglages d'échantillonnage et de réflexion servent de valeurs par défaut aux requêtes qui n'en donnent pas |

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Combien font 7 × 8 ?"}]}'

# Au fil de l'eau (SSE), avec le décompte des tokens à la fin
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"stream": true, "stream_options": {"include_usage": true},
       "messages": [{"role": "user", "content": "Raconte une blague."}]}'
```

Avec une clé d'API, ajouter `-H "Authorization: Bearer <clé>"`. Avec le SDK
Python `openai` :

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="inutile-sans-cle")
reponse = client.chat.completions.create(
    model="opinel-n8",
    messages=[{"role": "user", "content": "Combien font 7 × 8 ?"}],
)
print(reponse.choices[0].message.content)
```

**Paramètres pris en charge :** `messages` (rôles `system`, `developer`, `user`,
`assistant`, `tool` ; contenu texte seulement ; `system`/`developer` en tête de
conversation uniquement), `stream`, `stream_options.include_usage`,
`max_tokens` ou `max_completion_tokens`, `temperature`, `top_p`, `top_k`,
`seed`, `stop` (jusqu'à 4 chaînes), `reasoning_effort` (`none`, `minimal`,
`low`, `medium`, `high`), `tools`, `tool_choice` et `parallel_tool_calls`. La
réflexion est renvoyée à part, dans `reasoning_content`. Sans limite donnée,
le budget par défaut est réduit à la place que le prompt laisse dans la fenêtre.

**Paramètres refusés** (erreur 400, `invalid_request_error`, avec le champ en
cause dans `param`) : `n` différent de 1, `logprobs`, `top_logprobs`,
`response_format` autre que `text`, `presence_penalty` et `frequency_penalty`
non nuls, parts de contenu autres que du texte, `max_tokens` au-delà de la
limite du serveur. Un prompt trop long pour la fenêtre donne une 400 de code
`context_length_exceeded`. Les autres erreurs : 401 (clé absente ou
invalide, code `invalid_api_key`), 404 (route inconnue), 413 (corps de plus
de 16 Mio).

**Appels d'outils.** Les outils se déclarent comme chez OpenAI (`tools`, avec
des `function`) ; le modèle répond alors par `tool_calls` et
`finish_reason: "tool_calls"`, et le client renvoie le résultat dans un
message `tool` portant `tool_call_id`.

- `tool_choice` : `auto` (par défaut) ou `none` seulement. `required` ou un
  outil imposé demanderaient un décodage contraint : erreur 400.
- `parallel_tool_calls: false` : seul le premier appel est gardé (rien ne
  contraint le décodage).
- `functions` et `function_call`, obsolètes, sont refusés (400) : utiliser
  `tools` et `tool_choice`.
- Les `id` des appels (`call_<hex>`) sont uniques sur tout le serveur.

**Une requête à la fois.** Une seule génération tourne sur le GPU : les autres
requêtes attendent leur tour. Le cache de prompt du chat est partagé entre
les requêtes : quand un tour reprend le début du précédent, seul le nouveau
bout est prérempli (`--no-prompt-cache` le désactive). Le journal sur
`stderr` donne les tokens préremplis, dont ceux repris.

Pour vérifier un serveur lancé, `scripts/check_serve.py` rejoue ces exemples
(réponse unique, streaming, un refus, une boucle d'outils, le SDK si `openai`
est installé, et l'authentification avec `--api-key`) :
`.venv-mlx/bin/python scripts/check_serve.py [--api-key CLÉ]`.

## Mesurer sa machine

```sh
caffeinate -dimsu .venv-mlx/bin/python scripts/bench_suite.py --machine <puce>-<pseudo>
```

La série dure environ 45 minutes. Les résultats des machines déjà mesurées sont
dans [`benchmarks/summary.md`](benchmarks/summary.md), et le protocole dans
[`benchmarks/README.md`](benchmarks/README.md). Les contributions d'autres Mac
sont les bienvenues par pull request.

## Pour aller plus loin

- [`SUIVI.md`](SUIVI.md) : le journal technique, avec la conversion N°8, la
  parité numérique, les évaluations, le décodage spéculatif, les mesures
  détaillées et les pistes restantes.
- [`evaluation/README.md`](evaluation/README.md) : les suites d'évaluation et
  leurs règles de relecture.
- [Issue #1](../../issues/1) : les échanges avec l'équipe Opinel.

Tests unitaires :

```sh
.venv/bin/python -m unittest discover -s tests
.venv-mlx/bin/python -m unittest discover -s tests
```

La CI GitHub Actions les lance sur chaque pull request et sur `main`, sans modèle ni GPU.
`./opinel --version` affiche la version.

## Licences

Le code de ce dépôt est sous licence [Apache 2.0](LICENSE) ; voir aussi
[`NOTICE`](NOTICE). Le module Olala d'OVH, sous licence MIT, est dans
`vendor/ovh_olala/` avec sa licence. Les poids d'Opinel N°8 et de Télégraphe
(Apache 2.0) ne sont pas dans le dépôt : téléchargés à part, ils gardent leurs
fichiers `LICENSE` et `NOTICE`.
