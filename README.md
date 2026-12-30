# Where speculative-decoding guarantees break: audit records

Records for the paper "Where Speculative-Decoding Guarantees Break" (Hanyu Yang). The paper audits one formal
result in each of 60 speculative-decoding papers drawn from arXiv by a fixed rule, and reports ten results that are
false inside their own printed hypotheses. This deposit holds the frame and draw, the ledger, the exact witness
scripts, the real-model runs, the reader labels, the code and citation screens, and the scripts that recompute the
numbers the paper prints from these records.

Run `sh reproduce.sh` from this directory. It reruns every witness script and every table script on CPU and asserts
the numbers listed below, except where a section says a value is an input label or a closed form. Then it runs a
negative control on tampered copies, and it exits 0 only if all of that passes. It takes a few minutes for the main
run and longer for the negative control (`--no-negative` skips it). GPU runs are documented, not re-run.

Dependencies: Python 3.9 or later. Two HOLDS search scripts (`witnesses/c_2411.05289.py`,
`witnesses/c_2603.09983.py`) also need numpy and scipy. `run6/run6_table.py` needs numpy. Everything else uses the standard library. The GPU scripts in
`sss/`, `run4/` and `run6/` need torch, transformers and datasets and a GPU, and are not run by `reproduce.sh`.

Papers are named by arXiv id. `ledger/versions.tsv` gives the version that was read. No paper text is
redistributed except short quotations of the audited statements in witness docstrings
(`ledger/fetch_papers.sh` downloads the sources). "Q38F" (written "Q38-F" in prompt headers) is the study
identifier. It appears in the hash salts of the draw and the samples, and the salts cannot change without changing
the draw.

## protocol/

What was run: the frame build, the draw, and the reader runs. `protocol.md` states the protocol and its amendments
A1 to A12. They were committed to a private repository before the runs they govern. This deposit is a later single
commit and does not itself timestamp them.

| File | Holds |
|---|---|
| `frame/QUERY.txt`, `frame/build_ids.py`, `frame/make_frame.py` | query strings, listing and frame build (961 ids in `frame/ids.txt`) |
| `frame/meta.tsv` | arXiv metadata per id, including the version read (`latest`) |
| `frame/has_formal*.tsv`, `frame/fetch_detect.py`, `frame/dump_tex.py` | inclusion detector and its output. Rows whose source column reads `tex-refetched`, `no-source-404` or `pdf-text-search`, or whose value carries `(manual)`, were set by hand (A6) |
| `frame/touched.txt`, `frame/touched_v1_buggy.txt` | stratum T list, and the first list that A4 replaced. 24 of the 384 lines of `touched.txt` are number fragments, not arXiv ids (`protocol.md`) |
| `frame/draw_order.tsv`, `frame/FRAME.sha256` | draw order and the digests fixed before the draw |
| `prompts/` | extraction, guard, blind-rater and frozen-statement prompts, verbatim |
| `runners/` | records of how the blind-rater and frozen-statement runs were made. They need the readers' clients and accounts and are not run here |
| `samples/` | samples of A7/A9, A10 and A12 |

Command: `cd protocol && shasum -a 256 -c frame/FRAME.sha256`.

## ledger/

| File | Holds |
|---|---|
| `LEDGER.tsv` | one row per paper touched, sorted by draw rank: rank, stratum, selected result, verdict, sub-label, error type, witness script, row source. `gate_n` numbers the 60 audited papers in draw order. Free-text working notes are not included. |
| `versions.tsv` | arXiv version read for every ledger row |
| `check_ledger.py` | checks draw order, ranks and strata against the frame, checks coverage, and asserts the counts |

Rows outside the 60 are EXCLUDED (the sub-label gives the rule letters, (a) to (d) of `protocol.md`), NOT-IN-FRAME
(the inclusion detector matched, but extraction found no numbered formal statement, or only statements that define
a quantity, A2(ii) and A6), or stratum T papers met in the draw. Those are T-STRATUM, TOUCHED-BY-NAME (A3), or
HOLDS for four papers classified before A4 moved them to T. Five
exclusions recorded in the text of amendment A2(iii) were missing from the working ledger. The deposit ledger adds
them with `row_source` naming the amendment. `check_ledger.py` asserts that every stratum-U paper up to rank 574
whose detector result is not "no" has a row.

Numbers: 60 audited papers from draw ranks 1 to 574 (450 in U, 124 in T). Verdicts: HOLDS 37, FAILS-substantive 11
(10 without 2608.24411), UNVERIFIABLE 9, trivial gap 2, OVERSTATED 1. Two substantive failures fall among the first
20 (the stop rule). 2608.24411 stays outside the count by a reporting decision fixed in amendment A7 before any
reader run. No exclusion rule covers it. Command:
`python3 ledger/check_ledger.py`.

## witnesses/

One exact script per audited result (`c_<arXiv id>.py`, exact `fractions.Fraction` arithmetic unless the output
says float), plus the repair checks (`c_repairs.py`, `c_R10.py`), the instance sizes (`c_shallow.py`) and the
adjudication of the three flags admitted under A10 (`c_strict_adj.py`). `stratum_T/` holds the two directed checks
from stratum T. In script comments, "root" means the first auditor, and R1 to R10 are the repairs in the paper's
appendix. Some comments name working files of the audit (PLAN.md, REPAIRS.md, SHALLOW.md, CONSEQUENCES.md) that
are not part of this deposit. `protocol/protocol.md` restates the protocol, and the tables below give the numbers
the scripts reproduce.

| Number in the paper | Script |
|---|---|
| 2510.20064 Thm 3: estimator 15/8 against 2; drafters 29/16 and 27/16 ranked as 27/16 and 29/16; Thm 4 part 2 loses 184/8281 | `c_2510.20064.py`, `c_2510.20064_reversal.py`, `c_2510.20064_thm4.py` |
| 2508.15044 Thm 1: SSS gives (1/3, 2/3), the optimum is (1/4, 3/4) | `c_2508.15044.py` |
| 2601.11652 Thm 1: false-alarm rate 2/5 against 1/2, waste 3/5 against 11/32 | `c_2601.11652.py` |
| 2604.15244 Thm 1: probability 1/2 against a claimed bound 2/3 | `c_2604.15244.py` |
| 2605.18817 Prop. 1: per-row TV 1/4 against a bound below 1.1/L for L at least 5; Cor. 1 | `c_2605.18817.py`, `c_2605.18817_cor1.py` |
| 2606.12370 Prop. 1: max probability is not a function of entropy, and three tokens suffice | `c_2606.12370.py`, `c_repairs.py` (three tokens) |
| 2506.03700 Lemma: \|V\| = 2, d = 1 | `c_2506.03700.py` |
| 2407.09722 Thm 3.5: ratio (3/2)(5/3)^(1/8), about 1.599, against a bound below sqrt(202/99), about 1.4284 | `c_strict_adj.py` (A) |
| 2509.11628 Thm 1: first-order error against claimed order m+1 | `c_strict_adj.py` (B), `c_2509.11628_fixed.py` |
| 2501.19324 Prop. 2.3: threshold fails in the slack regime | `c_2501.19324.py`, `c_strict_adj.py` (C) |
| 2608.24411 (outside the count): lossy under a rejection-dependent proxy | `c_2608.24411.py` |
| MTAD Cor. 3.3: limiting perplexity 20/11 against 5/3 | `c_2407.09722.py` |
| PAD Lemma 1: utility 23/50 against 27/50 | `stratum_T/c_2511.00351_pad.py` |
| LibraSpec Thm 3.4: objective falls from 2/3 to 1/2 | `stratum_T/c_2608.08721_libraspec.py` |
| Estimator picks a worse drafter in 1.7% to 9.3% of random pools, mean length lost below 0.1% | `c_shallow.py` |

Command: `python3 tools/expect_witnesses.py`. It runs every script in `witnesses/`, `wisp_model/` and `a10/` and
requires exit 0. For the scripts listed in its `EXPECT` table it also requires the values above in the output. For
the HOLDS searches in that table it requires the zero-violation line and the number of instances searched. The other
witness scripts are checked for exit 0 only. They hold UNVERIFIABLE or OVERSTATED material or carry their own
assertions, and `tools/expect_witnesses.py` prints how many there are. A HOLDS search is a search that found no
counterexample, not a proof. `c_2609.34538.py` replays the speculative step and compares it with the target's
greedy output. The paper's proposition is true by construction once verification evaluates the target's
conditionals, so this script exercises that construction rather than testing a claim that could fail.

## sss/

What was run: run 2 on a Colab T4 (`real_models_v2.py`, 50 minutes). Roles were chosen so that the hypothesis of
2508.15044 Thm 1 holds exactly: reference Qwen2.5-1.5B, SFT draft Qwen2.5-0.5B, aligned draft
Qwen2.5-0.5B-Instruct, and the SmolLM2 and Qwen3 analogues. No reward model is involved. The reward is defined as
log(instruct/base), under the normalised reading of the theorem's hypothesis. At every position of sampled texts the
SSS output law (closed form) is compared with the optimum. `result_v2.jsonl` holds the output and `run_v2.log` the
log, with the session id and the credential-lookup warnings removed by the deposit build.

Numbers: mean per-token TV to the optimum 0.044, 0.184 and 0.082 for Qwen2.5, SmolLM2 and Qwen3, which is 0.33,
0.46 and 0.36 of the mean distance from the reference to the optimum. For 2606.12370 a linear fit of max
probability on entropy gives R^2 0.87 to 0.89. Each per-prefix distance is exact, but the means average over the
sampled prefixes, so they depend on how those prefixes were sampled. For Qwen2.5 this run sampled them with the
model's repetition penalty of 1.1 (the defect described under `run4/`). The 2510.20064 rows of this run are invalid
for Qwen2.5. Since v1.1 the paper takes these figures from `run6/`. Command: `python3 sss/sss_table.py`.

## run4/

What was run: run 4 on a Colab T4 (`real_models_v4.py`, 33 minutes). It measures the bias of the 2510.20064
estimator on drafter pools for Qwen2.5, SmolLM2 and Qwen3 at K = 2, 4, 8. Texts are sampled by a manual loop from
the softmax of the raw logits, and the run checks that mean(gamma_1 - a_1) is near 0. `result_v4.jsonl` holds the
output and `run_v4.log` the log (session id and credential-lookup warnings removed).

Numbers: the estimator ranks every pool in the true order at every K. The bias is at most 1.6% of the expected
tokens per round (accepted draft tokens plus the bonus token), which is how the run defines it. Relative to accepted
draft tokens only, the largest bias is 2.06% (Qwen2.5-Coder-0.5B-Instruct at T = 1.0, K = 8). Since v1.1 the
paper takes these figures from `run6/`. Command: `python3 run4/run4_table.py`.

`INVALID_runs_1-3/` keeps runs 1 and 3 (run 2 is in `sss/`). In runs 1 and 2 the Qwen2.5 target text was not
sampled from the model's distribution, because the model's generation config sets a repetition penalty of 1.1 and
`generate` applied it. Run 3 found this through the covariance identity R1c: for Qwen2.5 the direct bias and the
covariance estimate disagree by about 3x (0.143 against 0.043 for one drafter), while they agree for SmolLM2 and
Qwen3. Every 2510.20064 bias estimate and ranking reversal from runs 1 to 3 is withdrawn. `run4_table.py` asserts
the run 3 disagreement as well. The docstring of `real_models.py` names an L4, but run 1 ran on a T4 (its log).

## run6/

What was run: run 6 on a Colab A100 (`real_models_v6.py`, 75 minutes), the same code as run 5 with 480 prompts
(320 Alpaca, 160 GSM8K) disjoint from run 5's 120, sampling seed 1087 and a 140-minute cap in place of 58. Every metric uses the softmax the
sampling loop drew from, no prompt is dropped, and each text stops at the first EOS id of any kind. One script
measures all three real-model figures the paper prints: the 2510.20064 estimator bias and ranking, the 2508.15044 SSS
distance to the optimum (as in `sss/`), and the 2606.12370 entropy against max probability. `result_v6.jsonl` holds
the output, with per-prompt rows. `run_v6.log` is the script's own progress log (run 6 was started inside an existing session, so the log
has no session lines), with the three `RESULT_JSON` lines removed. They are the lines of `result_v6.jsonl`, and the
push SHA-256 in the log matches that file.

Numbers: the estimator ranks every pool in the true order at every K, with bias at most 0.8% of the expected tokens
per round (1.08% of accepted draft tokens only, SmolLM2-135M-Instruct at K = 8). The SSS mean per-token TV to the
optimum is 0.044, 0.181 and 0.080 for Qwen2.5, SmolLM2 and Qwen3, which is 0.34, 0.45 and 0.36 of the reference's
distance. The entropy fit gives R^2 0.87 to 0.90. In v1.1 of the paper these replace the `sss/` and `run4/` figures.
Command: `python3 run6/run6_table.py`.

Gate. Run 5 (`run5_failed_gate/`, L4, 30 minutes, 120 prompts) had a gate fixed before it ran with three conditions
per drafter: |mean(gamma - a)| < 0.002, a 95% interval of that mean covering 0, and the K = 2 direct bias lying inside
the 95% interval of the covariance estimate. 9 of 14 drafters failed it: 6 the 0.002 threshold, 1 the interval
(SmolLM2-360M base, [+0.0004, +0.0078]) and 7 the covariance condition. The first condition was below the noise at
120 prompts, and the third treats the direct bias as fixed although it is noisier than the covariance estimate. Run 5
is reported as failed, and its figures are not used (they are close to run 6's except the bias maximum, 1.17%).

The run 6 gate was chosen after run 5 failed and fixed before run 6 ran: for each of the 14 drafters, the Bonferroni
(1 - 0.05/14) prompt-bootstrap interval (B = 20000) of mean(gamma - a) and of the direct bias minus the covariance
estimate must both cover 0. Every change from run 5's gate makes it easier to pass. All 14 drafters pass it. Under
run 5's gate, run 6 fails 5 of 14 drafters. At an unadjusted 95% level, one drafter fails: Qwen2.5-Coder-0.5B-Instruct
at T = 1.0, whose direct-minus-covariance interval is [+0.0001, +0.0080]. The direct bias of that drafter is 2.7
times its covariance estimate in run 6 (0.0065 against 0.0024) and 2.3 times in run 5 (0.0066 against 0.0029), the
same kind of disagreement that exposed the repetition-penalty defect of runs 1 to 3, though the gap is 0.004 against
0.100 there. The pattern is not limited to that drafter. In both runs four of the five Qwen2.5 drafters have a positive
mean(gamma - a) and a direct bias about two to three times the covariance estimate. The drafters of a family share
one target sample, so these are not independent results. A per-family check added after review pools the drafters of
each family: its 95% interval of mean(gamma - a) covers 0 in all three families (Qwen2.5 +0.0007, [-0.0010, +0.0025]). Its estimator bias stays
within the 0.8% bound. The gate's intervals for mean(gamma - a) have half-widths of 0.002 to 0.004, so a sampling
defect smaller than that would pass. `run6_table.py` asserts each of these statements. The
preregistration texts of runs 5 and 6 were committed to a private repository before each run; this deposit does not
timestamp them. The deposit build changed two lines of each script: the default dataset name of the result upload is
redacted and the docstring line pointing to the preregistration is rewritten. The run 5 docstring says T4, but run 5
ran on an L4 (its log).

## wisp_model/

`c_consequences.py`, part (1): a waste model for 2601.11652 in terms of recall s and false-alarm rate f
(independent positions, K_max = 8). With the paper's offline rates (the script uses recall 0.8011 for the MLP and
labels it 0.80) the MLP predictor wastes 0.33 tokens per round and the tree predictors 2.04, so the paper's choice of
the MLP is not reversed. Part (2) is the SSS family of `witnesses/c_shallow.py` at a few reward ratios. Command:
`python3 wisp_model/c_consequences.py`.

## a10/

`c_consequences_A10.py`: consequences of the three statements admitted under A10. Part (1) computes the loss of
2501.19324 on its 539 suboptimal instances, and `reproduce.sh` asserts it. Parts (2) and (3) print closed forms
that the script does not derive: the understatement factor 1 + N/k of 2509.11628 (it follows from the error bound
R9 checked in `witnesses/c_repairs.py`) and the ratio 1.5989 against sqrt(202/99) = 1.4284 for 2407.09722 (derived in `witnesses/c_strict_adj.py`, A).
Command: `python3 a10/c_consequences_A10.py`.

## readers/

Labels extracted from the reader runs, one row per paper and arm. The full reader replies are not included.

| File | Holds |
|---|---|
| `rater2_labels.tsv` | blind rater `gpt-6.2-sol`: eligibility, selected result, verdict, and whether the result matches the ledger's, for the 60 audited papers and 8 excluded ones |
| `A10_labels.tsv` | frozen-statement runs on the 20 papers of A10, four arms |
| `A12_labels.tsv` | charitable runs on the other 40 (A12) and the later literal runs on the same 40 |
| `literal40_common_flags.tsv` | the six literal flags common to both readers on the 40, with their class |
| `score_readers.py` | recomputes Table readers and asserts it |

Numbers: four-class agreement 14/43 (kappa 0.14) and 22/60 (kappa 0.18). The rater chose a different result in 8
of 60. All 28 runs on the seven known failures give FAILS-substantive. On the 13 other statements of A10 each pair
gives FAILS of any kind, then FAILS-substantive: Sol literal 9/13 and 7/13, Sol charitable 3/13 and 3/13, Gemini
literal 5/12 and 2/12, Gemini charitable 2/12 and 2/12. With the second retry on 2407.09722, which was outside the
protocol, Gemini literal gives 6/13 FAILS of any kind and Gemini charitable 3/13 FAILS-substantive. Under the
charitable instruction both readers flag ten papers across the 60, nine of them within the protocol. These ten are
the counted failures by construction, because A11 admitted exactly the reader-flagged papers whose flags an exact
script re-derived. The count is therefore 7 failures found before the reader runs and 3 admitted after them, and
the overlap is not independent agreement. A12 flags 2/40 per reader, none shared, with one Gemini abstention. The
literal runs on the 40 flag 19 (Sol) and 9 (Gemini), 6 in common.
The first auditor was Claude Fable 5.2 and Claude Opus 5.5. Guard reads used Sonnet.
Command: `python3 readers/score_readers.py`.

## code/

What was done: the repositories of seven of the ten papers were read at a pinned commit and not run.
`repos.tsv` lists each repository, commit, file and line range, what the code computes there and how that relates
to the failed statement. `measured.tsv` records, for all ten papers, whether the experiments measure the property
that fails. None does. `fetch_upstream.sh` fetches the repositories at the pinned commits. No upstream code is
included.

## cite/

What was done: the Semantic Scholar Graph API was queried on 2026-11-24 for citing records and citing sentences of
the ten papers. Each sentence was labelled by reading it against the false result, and a keyword screen checked the
labels. That screen is not shipped. `citing_records.tsv` has one row per citing record with its counts. Its two
label columns (`n_guarantee_contexts`, `n_uses_result`) are inputs that `cite_table.py` asserts but cannot
recompute. The sentences are not redistributed. `fetch_contexts.py` re-fetches them.

Numbers: 232 citing records with 229 distinct titles, 420 citing sentences, 45 records without any sentence, no
sentence labelled as using a false result, and 3 sentences in 2 papers that mention a guarantee (all for
2510.20064). Of the 232 records 175 cite RSD or SpeCa, 34 cite the four papers whose headline claim changes, and
2605.18817 has none. Command: `python3 cite/cite_table.py`.

## cost/

`gpu_runs.tsv`: the six GPU runs, their GPU, the minutes to their last result, their status and what each is used
for. `run4/run4_table.py` (runs 1 to 4) and `run6/run6_table.py` (runs 5 and 6) check the minutes against the result files and the GPU against the logs. All exact checks
ran on one CPU in seconds to a minute each.

## Not claimed

- **No error rate.** The sample was not built to estimate how often results in the field are false, and no rate
  or interval is given for the field.
- **HOLDS is not a proof.** It records that no counterexample was found under a charitable reading of the paper's
  notation. Two planned checks never ran: a seeded-error calibration and an arm asking readers for executable
  witnesses. Some HOLDS verdicts may therefore be wrong.
- **The count depends on readings.** It drops to nine without 2606.12370 or without 2501.19324, and to eight
  without both. 2407.09722 counts under a reading of its bound in which the leading entropy is a single-token
  entropy and the mean block length is 2 or 3 (`witnesses/c_strict_adj.py`, A). 2509.11628 counts under a reading
  of its O(k^3/N^3) remainder as uniform in N at fixed k (`witnesses/c_strict_adj.py`, B). Three of the ten entered
  the count only through reader flags under A11. 2608.24411 is outside the count by the reporting decision of A7, fixed before any reader run. The later reader split
  on its proxy corroborates that decision but is not its reason.
- **The SSS runs use a constructed reward.** No reward model exists in them. The reward is log(instruct/base) under
  the normalised reading of 2508.15044's hypothesis.
- **No human adjudicated the verdicts.** The first auditor, a model, issued them.
- **Effect on experiments unknown.** None of the ten papers measures the property that fails, and the seven
  repositories were read, not run. The real-model runs use small open models, one temperature and per-token
  distances. Sequence-level distances were not measured.
- **The citation screen is incomplete and not recomputable.** The index is partial, 45 records had no citing
  sentence, the labels were checked by keyword only, and the keyword screen is not shipped.
- **No author of an audited paper was contacted.**

## Licences

Code (files ending in `.py` or `.sh`) is licensed under the MIT License, see `LICENSE`. Data and documentation,
that is every other file, are licensed under CC BY 4.0, see `LICENSE-DOCS`. arXiv metadata in
`protocol/frame/meta.tsv` and the citing-record titles in `cite/citing_records.tsv` come from arXiv and Semantic
Scholar and remain under their providers' terms. `CITATION.cff` and `.zenodo.json` state the same split.

## Citation

See `CITATION.cff`.
