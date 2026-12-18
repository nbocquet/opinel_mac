#!/bin/sh
# Chaîne complète après l'index et les données (voir README.md). Journaux dans journaux/.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -f adaptateurs/qwen/adapters.safetensors ] || $PY scripts/entrainer_lora.py --modele qwen > journaux/entrainer_qwen.log 2>&1
[ -f adaptateurs/opinel/adapters.safetensors ] || $PY scripts/entrainer_lora.py --modele opinel > journaux/entrainer_opinel.log 2>&1
for m in qwen opinel; do
  for a in rag long lora rag_lora; do
    [ -f resultats/$m-$a.mesures.json ] || $PY scripts/evaluer.py --modele $m --approche $a > journaux/evaluer-$m-$a.log 2>&1
  done
done
for m in qwen opinel; do
  $PY scripts/mesurer_maj.py --modele $m > journaux/maj-$m.log 2>&1
done
$PY scripts/noter.py resultats/*-*.jsonl > resultats/tableau.md
