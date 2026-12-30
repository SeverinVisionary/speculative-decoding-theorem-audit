#!/bin/sh
# Negative control for reproduce.sh. Each case copies the deposit, changes one thing, and requires
# `reproduce.sh --no-negative` to exit non-zero with the expected step failing. The copies run every step and every
# witness script, as the main run does. The untampered run of reproduce.sh is the positive baseline. SHA256SUMS is
# skipped in the copies (REPRO_SKIP_SUMS=1), so a case can only fail through the content checks; FRAME.sha256 is
# still checked. Each tamper leaves the edited script's own assertions passing, so the value check must catch it.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
work=$(mktemp -d) || exit 1
trap 'rm -rf "$work"' EXIT
ok=0; n=0
case_run() {  # name, expected failing step, python snippet that edits the copy (cwd = copy)
  n=$((n + 1)); d="$work/c$n"; cp -R "$here" "$d"
  (cd "$d" && "$PY" -c "$3") || { echo "negative control $1: tamper did not apply"; return; }
  out=$(cd "$d" && REPRO_SKIP_SUMS=1 sh reproduce.sh --no-negative 2>&1); rc=$?
  if [ "$rc" -ne 0 ] && printf '%s\n' "$out" | grep -q "FAILED: .*$2"; then
    echo "negative control $1: caught by $2"; ok=$((ok + 1))
  else
    echo "negative control $1: NOT caught (exit $rc)"
  fi
  rm -rf "$d"
}
edit() { printf 'p=%s\nt=open(p).read()\nassert t.count(%s)==1\nopen(p,"w").write(t.replace(%s,%s))\n' "$1" "$2" "$2" "$3"; }
case_run "witness: SSS line prints the optimum in place of the sampler's law" "expect_witnesses" "$(edit "'witnesses/c_2508.15044.py'" "'print(\"   SSS output\", P,'" "'print(\"   SSS output\", S,'")"
case_run "HOLDS search: accepted mass changed in the sampler law" "expect_witnesses" "$(edit "'witnesses/c_2302.01318.py'" "'(min(p[x], q[x]) if p[x] > 0 else 0)'" "'(p[x] if p[x] > 0 else 0)'")"
case_run "wisp model: MLP false-alarm rate 0.425 -> 0.435" "expect_witnesses" "$(edit "'wisp_model/c_consequences.py'" "'F(425, 1000)),'" "'F(435, 1000)),'")"
case_run "a10: random design seed changed" "expect_witnesses" "$(edit "'a10/c_consequences_A10.py'" "'random.Random(19324)'" "'random.Random(19325)'")"
case_run "frame: query file changed after the digests were fixed" "check_digests" "open('protocol/frame/QUERY.txt', 'a').write(' ')"
case_run "ledger: a HOLDS verdict changed to FAILS-substantive" "check_ledger" "$(edit "'ledger/LEDGER.tsv'" "'2607.27248\tU\tThm (routing superiority)\tHOLDS\t'" "'2607.27248\tU\tThm (routing superiority)\tFAILS\tsubstantive'")"
case_run "ledger: an A2(iii) exclusion row dropped" "check_ledger" "p = 'ledger/LEDGER.tsv'; L = open(p).read().split('\\n'); k = [l for l in L if '\\t2608.09660\\t' in l]; assert len(k) == 1; L.remove(k[0]); open(p, 'w').write('\\n'.join(L))"
case_run "data: SmolLM2 mean TV 0.184 -> 0.194" "sss_table" "$(edit "'sss/result_v2.jsonl'" "'\"tv_mean\": 0.18416058744731428'" "'\"tv_mean\": 0.19416058744731428'")"
case_run "data: run 4 drafter mean length raised" "run4_table" "$(edit "'run4/result_v4.jsonl'" "'\"paper\": 2.471867838229517'" "'\"paper\": 2.571867838229517'")"
case_run "data: run 6 SSS ratio of one family changed" "run6_table" "$(edit "'run6/result_v6.jsonl'" "'\"ratio_of_means\": 0.4512'" "'\"ratio_of_means\": 0.4712'")"
case_run "data: run 6 one drafter given a sampling offset (gate)" "run6_table" "p = 'run6/result_v6.jsonl'; L = open(p).read().split('\\n'); import json; t, f, j = L[0].split(' ', 2); o = json.loads(j); n = sorted(o['rows'][0])[0]; [r[n].__setitem__('diag_sum', r[n]['diag_sum'] + 0.05 * r[n]['diag_n']) for r in o['rows'] if n in r]; o['m1']['drafters'][n]['diag_mean'] += 0.05; L[0] = t + ' ' + f + ' ' + json.dumps(o); open(p, 'w').write('\\n'.join(L))"
case_run "labels: one A10 paper moved out of the comparison group" "score_readers" "$(edit "'readers/A10_labels.tsv'" "'2412.18910\tother'" "'2412.18910\tother_'")"
case_run "citations: one sentence relabelled as using a false result" "cite_table" "$(edit "'cite/citing_records.tsv'" "'\t2\t2\t0\n'" "'\t2\t2\t1\n'")"
echo "negative control: $ok of $n tampered copies caught"
[ "$ok" -eq "$n" ]
