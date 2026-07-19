#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '52496f2d9aeb4fa9556d3886aba74a591242eb610c42ac90332896a4a0a031e0' "$ENTRY" \
  'd092fcb40754110254525806ca9b77049c96261ea0463d294a9538c45857a844' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
