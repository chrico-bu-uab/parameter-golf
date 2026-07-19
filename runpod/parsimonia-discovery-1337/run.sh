#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '8520a292ebc6235608109cb0877e6db8ca2a81b21ccce41a405adeb03eb04b1e' "$ENTRY" \
  '5c244b7b88b08cc19a8769113241948ea18747664ad1d00d65b62f12a072524b' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
