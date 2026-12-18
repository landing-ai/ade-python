#!/usr/bin/env bash
# Fail if this change adds a break to the RELEASED public API of landingai_ade.
# Baseline = last release tag: released surface is the promise to users; merged-but-
# unreleased surface stays mutable.
#
# Only breaks this change adds count: those the code has against the release, minus those main
# (where this branch forks from it) already has. A break approved with the label and merged then
# stops failing every later PR until the next release moves the baseline past it.
#
# Exemption: a change to the *value* of a public constant (e.g. adding an entry to the
# ENVIRONMENTS / V2_ENVIRONMENTS maps) is additive configuration, not an API-signature
# break, so griffe's "Attribute value was changed" breakages are treated as non-breaking.
# A genuine intentional break can still be approved via the `breaking-change-approved`
# PR label (see .github/workflows/pr-gates.yml).
set -uo pipefail

baseline="$(git describe --tags --abbrev=0 --match 'v*' 2>/dev/null || true)"
if [ -z "$baseline" ]; then
  echo "surface-lock: no release tag found; skipping (nothing released yet)."
  exit 0
fi
# Fail closed: without main there is nothing to subtract, and guessing would hide breaks.
base="$(git merge-base HEAD origin/main)" || {
  echo "surface-lock: cannot find where this branch forks from origin/main" >&2
  exit 1
}

# The breaks of the code at $1 (the working tree when empty) against the release, one per line,
# without line numbers, so the same break on a shifted line is still the same break.
# griffe exits 1 and writes to stderr both for breaks and for its own errors (a traceback), so
# any line that is not a `path:line: object: description` break makes this fail: otherwise the
# same error on both sides would subtract to nothing and pass.
breaks() {
  local report
  report="$(uv run griffe check landingai_ade --against "$baseline" ${1:+--base-ref "$1"} --search src -f oneline 2>&1)" &&
    return 0
  report="$(printf '%s\n' "$report" | grep -vE '^[[:space:]]*$')"
  if grep -qvE '^[^[:space:]:][^:]*:[0-9]+: ' <<<"$report"; then
    echo "surface-lock: griffe failed on ${1:-the working tree}:" >&2
    printf '%s\n' "$report" | tail -n 20 >&2
    return 1
  fi
  printf '%s\n' "$report" | sed -E 's/^([^:]*):[0-9]+:/\1:/' | sort -u
}

echo "surface-lock: checking landingai_ade against $baseline, for breaks main ($base) does not have"
head_breaks="$(breaks "")" || exit 1
base_breaks="$(breaks "$base")" || exit 1
new="$(comm -23 <(printf '%s\n' "$head_breaks") <(printf '%s\n' "$base_breaks") | grep -vE '^[[:space:]]*$' || true)"

# Drop attribute-value-only changes (additive public constants); anything left is a real
# signature/API break.
breaking="$(printf '%s\n' "$new" | grep -vi 'Attribute value was changed' | grep -vE '^[[:space:]]*$' || true)"

if [ -n "$base_breaks" ]; then
  echo "surface-lock: already on main, not counted:"
  printf '%s\n' "$base_breaks" | sed 's/^/  (on main) /'
fi
if [ -z "$breaking" ]; then
  echo "surface-lock: no new breaking changes."
  exit 0
fi

echo "surface-lock: BREAKING changes to the released public API:"
printf '%s\n' "$breaking"
exit 1
