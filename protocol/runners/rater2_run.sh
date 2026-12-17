#!/bin/bash
# Second rater. usage: rater2_run.sh <scratch_root> <out_dir> <parallel> id...
# Each paper is rated in its own directory that holds only paper.tex, so the rater sees no audit record.
# Model: gpt-6.2-sol at xhigh (a different model family from the first auditor and its guard readers).
set -u
ROOT=$1; OUT=$2; PAR=$3; shift 3
HERE=$(cd "$(dirname "$0")/.." && pwd)
CODEX=codex
mkdir -p "$OUT" "$ROOT/r2" "$ROOT/txt"
one() {
  i=$1
  [ -s "$OUT/$i.md" ] && return 0
  d="$ROOT/r2/$i"; mkdir -p "$d"
  if [ ! -s "$d/paper.tex" ]; then
    (cd "$HERE" && python3 -I frame/dump_tex.py "$ROOT/src" "$i" "$ROOT/txt" >/dev/null 2>&1)
    cp "$ROOT/txt/$i.tex" "$d/paper.tex" || { echo "$i NO-TEX"; return 1; }
  fi
  "$CODEX" exec -m gpt-6.2-sol -c model_reasoning_effort=xhigh --sandbox read-only --skip-git-repo-check \
    -C "$d" --output-last-message "$OUT/$i.md" "$(cat "$HERE/prompts/RATER2.md")" < /dev/null > "$OUT/$i.log" 2>&1
  echo "$i exit $? $(grep -m1 '^verdict:' "$OUT/$i.md" 2>/dev/null)"
}
export -f one; export ROOT OUT HERE CODEX
printf '%s\n' "$@" | xargs -P "$PAR" -I{} bash -c 'one {}'
