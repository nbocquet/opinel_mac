#!/bin/sh
# Serveur Qdrant local (binaire officiel épinglé) dans .qdrant/, ignoré par git. Rien n'est installé sur le système.
# Usage : scripts/qdrant_serveur.sh   (reste au premier plan ; Ctrl-C pour arrêter)
set -eu
cd "$(dirname "$0")/.."
VERSION=v1.20.4
SHA=35dd9ce3b22d4f5b6404997032b7fae0fc20fcce522d81ecaafb9a084658bea8
mkdir -p .qdrant/bin
if [ ! -x .qdrant/bin/qdrant ]; then
  curl -fsSL -o .qdrant/q.tgz "https://github.com/qdrant/qdrant/releases/download/$VERSION/qdrant-aarch64-apple-darwin.tar.gz"
  echo "$SHA  .qdrant/q.tgz" | shasum -a 256 -c -
  tar -xzf .qdrant/q.tgz -C .qdrant/bin qdrant
fi
cd .qdrant
export QDRANT__SERVICE__HOST=127.0.0.1 QDRANT__SERVICE__HTTP_PORT=6333 QDRANT__SERVICE__GRPC_PORT=6334
export QDRANT__STORAGE__STORAGE_PATH=./storage QDRANT__STORAGE__SNAPSHOTS_PATH=./snapshots
export QDRANT__TELEMETRY_DISABLED=true
exec ./bin/qdrant
