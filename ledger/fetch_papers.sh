#!/bin/sh
# Downloads the arXiv source of every audited paper at the version read (versions.tsv) into ./papers/<id>v<n>.
# The deposit does not redistribute any paper. Needs network access; arXiv asks for at most one request per 3 s.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:-"$here/papers"}; mkdir -p "$dest"
tail -n +2 "$here/versions.tsv" | while IFS="$(printf '\t')" read -r id v stratum verdict; do
  [ "$v" = "" ] && continue
  f="$dest/${id}v$v.tar"
  [ -s "$f" ] || { curl -fsSL "https://arxiv.org/e-print/${id}v$v" -o "$f"; sleep 3; }
  echo "$id v$v"
done
