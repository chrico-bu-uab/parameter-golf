#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '52496f2d9aeb4fa9556d3886aba74a591242eb610c42ac90332896a4a0a031e0' "$ENTRY" \
  'b77594b2d49af2be25a828ed78014a08f3a69f8e2630393f5f027755f4cf6ab2' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
