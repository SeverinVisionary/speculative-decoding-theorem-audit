#!/bin/bash
# Strictness runs (protocol.md A10). usage: strict_run.sh <scratch_root> <out_dir> <family: sol|gem> <arm> <parallel>
# One fresh run per paper in a directory that holds only paper.tex. The statement to check is taken from
# samples/A10_SAMPLE.tsv (column 3) and substituted into prompts/STRICT_<arm>.md.
set -u
ROOT=$1; OUT=$2; FAM=$3; ARM=$4; PAR=$5
HERE=$(cd "$(dirname "$0")/.." && pwd)
CODEX=codex
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)   # absolute: the Gemini run changes directory
one() {
  i=$1; res=$2; tag="$FAM.$ARM.$i"
  [ -s "$OUT/$tag.md" ] && return 0
  d="$ROOT/strict/$tag"; mkdir -p "$d"; cp "$ROOT/r2/$i/paper.tex" "$d/paper.tex" || { echo "$tag NO-TEX"; return 1; }
  prompt=$(RES="$res" python3 -I -c 'import os,sys; sys.stdout.write(open(sys.argv[1]).read().replace("{RESULT}", os.environ["RES"]))' "$HERE/prompts/STRICT_$ARM.md")
  if [ "$FAM" = sol ]; then
    "$CODEX" exec -m gpt-6.2-sol -c model_reasoning_effort=xhigh --sandbox read-only --skip-git-repo-check \
      -C "$d" --output-last-message "$OUT/$tag.md" "$prompt" < /dev/null > "$OUT/$tag.log" 2>&1
  else
    (cd "$d" && agy -p "$prompt" --model gemini-4-argon-high --mode plan --sandbox < /dev/null > "$OUT/$tag.md" 2> "$OUT/$tag.log")
  fi
  echo "$tag exit $? $(grep -m1 '^verdict:' "$OUT/$tag.md" 2>/dev/null)"
}
export -f one; export ROOT OUT FAM ARM HERE CODEX
awk -F'\t' 'NR>1{print $1"\t"$3}' "${SAMPLE_FILE:-$HERE/samples/A10_SAMPLE.tsv}" | while IFS=$'\t' read -r i res; do printf '%s\0%s\0' "$i" "$res"; done \
  | xargs -0 -n 2 -P "$PAR" bash -c 'one "$0" "$1"'
