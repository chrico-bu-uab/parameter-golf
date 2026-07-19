#!/bin/sh
set -eu

ROOT=/workspace/job
ENTRY="$ROOT/runpod/parsimonia-discovery-1337/remote_entrypoint.py"
MANIFEST="$ROOT/runpod/parsimonia-discovery-1337/remote-input-manifest.json"

printf '%s  %s\n' \
  '5de211a5d30573ec4a0485049b0ca14ffa69d09813c4255a6cec7979a809119f' "$ENTRY" \
  'f9bffafa60b9196f55083aa3581d53b4ccf9802617e139f28bf8bb72a64aae89' "$MANIFEST" | sha256sum -c -

exec python3 "$ENTRY"
