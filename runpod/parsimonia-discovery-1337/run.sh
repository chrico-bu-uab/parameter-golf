#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '5de211a5d30573ec4a0485049b0ca14ffa69d09813c4255a6cec7979a809119f' "$ENTRY" \
  'f2a864fd72943fad431826089aebd855f5748cd475e52a9377770b56ff5bf3a4' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
