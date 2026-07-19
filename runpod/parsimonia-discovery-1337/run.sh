#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '3a0ad2e10090908e5eef771f5d7f8788f44bfc97fab4b980ac67516bd2bc2515' "$ENTRY" \
  '5d4801f35b8ebff0c36c028d010e20aa30274831840569b857775d7b64f21e53' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
