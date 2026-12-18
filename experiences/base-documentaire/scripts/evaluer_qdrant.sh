#!/bin/sh
# Les 6 variantes Qdrant sur les 2 modèles, l'une après l'autre (un seul processus GPU à la fois).
set -u
cd "$(dirname "$0")/.."
for a in qdrant_dense qdrant_dense_filtre qdrant_hybride_filtre qdrant_hybride qdrant_dense_strict qdrant_hybride_strict; do
  for m in qwen opinel; do
    [ -f resultats/$m-$a.mesures.json ] || .venv/bin/python scripts/evaluer.py --modele $m --approche $a > journaux/evaluer-$m-$a.log 2>&1
    echo "$(date +%H:%M:%S) $m $a code $?"
  done
done
# Bruit d'Opinel : deux répétitions du témoin, aux passages identiques (ajoutées après le premier témoin,
# avant de noter les variantes, parce qu'Opinel n'est pas reproductible mot pour mot à température 0).
mkdir -p resultats/repetitions
for n in 2 3; do
  s=resultats/repetitions/opinel-qdrant_dense-$n
  [ -f $s.mesures.json ] || .venv/bin/python scripts/evaluer.py --modele opinel --approche qdrant_dense --sortie $s.jsonl > journaux/evaluer-opinel-qdrant_dense-$n.log 2>&1
  echo "$(date +%H:%M:%S) opinel qdrant_dense répétition $n code $?"
done
