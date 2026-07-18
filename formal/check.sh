#!/bin/sh
# Fail-closed check for the Parsimonia Lean companion.
#
# Exits nonzero unless every guard passes AND a `lake build` of the
# pinned toolchain succeeds. Any missing tool, missing pin, placeholder
# proof, or pinned build failure is a failure; there is no partial-credit path.
set -eu

cd "$(dirname "$0")"

fail() {
  echo "FAIL: $1" >&2
  exit 1
}

[ -f lean-toolchain ] || fail "lean-toolchain pin is missing"
[ -f lakefile.lean ] || fail "lakefile.lean is missing"
[ -f lake-manifest.json ] || fail "lake-manifest.json is missing"
[ -f ParsimoniaProofs.lean ] || fail "aggregate ParsimoniaProofs.lean is missing"
[ -f ParsimoniaProofs/NullResolution.lean ] || fail "NullResolution.lean is missing"

if grep -rnE '(^|[^A-Za-z_])(sorry|admit)([^A-Za-z_]|$)|^[[:space:]]*axiom[[:space:]]' \
    ParsimoniaProofs; then
  fail "placeholder proof or ad-hoc axiom found; nothing is checked"
fi

LAKE="${HOME}/.elan/bin/lake"
[ -x "${LAKE}" ] || fail "lake not found at ${LAKE}; install elan first"

"${LAKE}" build || fail "lake build did not succeed"

echo "OK: ParsimoniaProofs built with the pinned toolchain $(cat lean-toolchain)"
