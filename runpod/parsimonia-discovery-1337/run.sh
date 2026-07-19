#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '3a0ad2e10090908e5eef771f5d7f8788f44bfc97fab4b980ac67516bd2bc2515' "$ENTRY" \
  '60c39a7b28ea9e68f6a6f65c58b95ab5395d4e4b6002c5071e5ba2d1cfbe70b9' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
