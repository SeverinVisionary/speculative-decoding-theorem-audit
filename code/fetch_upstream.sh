#!/bin/sh
# Fetches each repository listed in repos.tsv at its pinned commit into ./upstream/<name>, read-only use.
# No upstream code is redistributed in this deposit. The full 40-hex commit id is the integrity check: git verifies
# the content against it, and the script refuses a checkout whose HEAD differs. Needs git and network access.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:-"$here/upstream"}
mkdir -p "$dest"
tail -n +2 "$here/repos.tsv" | cut -f3,4 | while IFS="$(printf '\t')" read -r url sha; do
  name=$(basename "$url")
  d="$dest/$name"
  [ -d "$d/.git" ] || git init -q "$d"
  git -C "$d" fetch -q --depth 1 "$url" "$sha"
  git -C "$d" checkout -q FETCH_HEAD
  got=$(git -C "$d" rev-parse HEAD)
  [ "$got" = "$sha" ] || { echo "MISMATCH $name: $got != $sha" >&2; exit 1; }
  echo "ok $name $sha"
done
