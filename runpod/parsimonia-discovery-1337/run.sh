#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '3a0ad2e10090908e5eef771f5d7f8788f44bfc97fab4b980ac67516bd2bc2515' "$ENTRY" \
  'ce2013bf4fc6164109b0c876bc82e005c6d652deb24040efb465ffcc02b23dd7' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
