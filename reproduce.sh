#!/bin/sh
# Reruns every CPU check of the deposit and asserts the numbers the paper prints, then runs the negative control
# (tools/negative_control.sh), which tampers copies of the deposit and requires this script to fail on each.
# Exit 0 only if every check passes and every tampered copy fails.
# Options: --no-negative  skip the negative control (used inside the tampered copies).
# Environment: PYTHON (default python3); REPRO_SKIP_SUMS=1 skips the SHA256SUMS check (tampered copies only).
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
neg=1; [ "${1:-}" = "--no-negative" ] && neg=0
fail=0
step() { echo "== $*"; "$@" || { echo "FAILED: $*"; fail=1; }; }
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), "Python 3.9 or later"' || exit 1
"$PY" -c 'import numpy, scipy' 2>/dev/null || { echo "numpy and scipy are required (two witness scripts and run6/run6_table.py)"; exit 1; }
step "$PY" tools/check_digests.py
step "$PY" ledger/check_ledger.py
step "$PY" tools/expect_witnesses.py .
step "$PY" sss/sss_table.py
step "$PY" run4/run4_table.py
step "$PY" run6/run6_table.py
step "$PY" readers/score_readers.py
step "$PY" cite/cite_table.py
if [ "$fail" -ne 0 ]; then echo "REPRODUCE: FAILED"; exit 1; fi
echo "REPRODUCE: all checks passed"
if [ "$neg" -eq 1 ]; then
  sh tools/negative_control.sh || { echo "NEGATIVE CONTROL: FAILED (a tampered copy passed)"; exit 1; }
fi
exit 0
