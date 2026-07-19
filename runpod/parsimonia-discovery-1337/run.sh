#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '3a0ad2e10090908e5eef771f5d7f8788f44bfc97fab4b980ac67516bd2bc2515' "$ENTRY" \
  '70bcbd4280efcd61bbc81d7494fd3049da3f1761913ef4222617fd1d14460883' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
