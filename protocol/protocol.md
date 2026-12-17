# Audit protocol

This file states the preregistered protocol and its twelve amendments (A1 to A12) as they were applied. The
protocol was fixed on 2026-11-19, before any paper outside the touched list was opened. Each amendment was dated and
written before the runs it governs, except where a line below says otherwise. The protocol and the amendments were
committed to a private working repository at those dates. This deposit is a later single commit, so it does not
itself timestamp them. Only `frame/FRAME.sha256` fixes content that the draw depends on.

## Frame

- Listing: the arXiv export API, retrieved once on 2026-11-19 by `frame/build_ids.py`. Query strings are in
  `frame/QUERY.txt`: title or abstract contains "speculative decoding", "speculative sampling", "speculative
  generation" or "assisted generation", first version submitted 2023-01-01 to 2026-10-31.
- Category filter (`frame/make_frame.py`): primary or cross-list in cs.* or stat.ML. Result: 961 ids
  (`frame/ids.txt`), with metadata in `frame/meta.tsv`. The column `latest` is the version at frame build and is
  the version that was read.
- Inclusion: at least one numbered theorem, lemma, proposition or corollary, detected on the TeX source by
  `frame/fetch_detect.py` (`frame/has_formal.tsv`, then `frame/has_formal_full.tsv` for all of stratum U).
- Exclusions, by rule: (a) not about draft-then-verify generation, (b) security as the main topic, (c) survey or
  position paper without results of its own, (d) withdrawn.

## Strata and draw

- Stratum T holds every arXiv id that appeared in the records of earlier rounds of this project (not public) before
  this audit, whatever was said about them. Stratum U is the rest of the frame. Only U enters the count.
- `frame/touched.txt` is the list of those ids, made by an id regular expression over the earlier records. It has
  384 lines. 360 are arXiv ids, 187 of them in the frame. The other 24 lines (for example `2046.98886`) are number
  fragments that the regular expression matched but that are not arXiv ids, so they cannot match any frame paper.
  The file is pinned by `frame/FRAME.sha256` and ships unedited.
- Draw order: ascending SHA-256 of the string `Q38F-2026-11-19|<id>` (`frame/draw_order.tsv`). Papers are taken
  in this order. A paper is skipped only by an exclusion rule, and the ledger records the skip. Five exclusions
  recorded in the text of A2(iii) were missing from the working ledger. The deposit ledger adds them, marked in its
  column `row_source`.
- `frame/FRAME.sha256` fixes the id list, the touched list, the draw order and the query. Check it from inside
  `protocol/` with `shasum -a 256 -c frame/FRAME.sha256`.

## Unit and verdicts

- One result per paper, chosen in this order: the numbered result the abstract refers to, else the first one named
  in the contribution list, else the first numbered theorem, proposition, then lemma (main text before appendix,
  A2). A result that restates a cited theorem without a new proof is skipped.
- Verdicts: HOLDS (no counterexample found, not a proof), FAILS with sub-label substantive or trivial-gap,
  OVERSTATED (the statement holds but a prose claim about it is false on an exact instance), UNVERIFIABLE with a
  reason code. Only FAILS-substantive counts.
- A FAILS verdict needs three things: an exact script whose instance satisfies every printed hypothesis
  (`witnesses/`), a neutral guard read of the statement by a second model (prompt `prompts/GUARD.md`), and the
  first auditor's own reading of the statement and proof in the TeX.
- Extraction records were made with `prompts/EXTRACT.md`. They quote the papers at length and are not shipped.

## Stop rules

- After the first 20 U papers: stop if at most one is FAILS-substantive. Two were found (2510.20064, 2606.12370).
- A5 added a second rule at 40 papers: stop if papers 21 to 40 add no FAILS-substantive. They added two, so the
  sample ran to 60 papers (draw rank 574).

## Amendments

- **A1 (2026-11-19, frame build).** Listing from the export API rather than the HTML search pages. Inclusion and
  exclusions evaluated lazily in draw order on stratum U.
- **A2 (2026-11-19).** (i) Unit rule order fixed for papers whose results are all in an appendix. (ii) The
  inclusion regex was tightened so that `Property` environments do not match. A paper the detector matched but whose
  extraction found no numbered formal statement is logged NOT-IN-FRAME and does not count. (iii) Exclusions decided
  from title and abstract: 2608.01718 (a, b), 2601.21116 (a, c), 2610.05978 (a), 2608.09660 (a), 2505.04916 (a).
- **A3 (2026-11-19).** A paper named in earlier records without an arXiv id was moved to T by hand. Scope cases the
  title and abstract do not settle are decided from the extraction record.
- **A4 (2026-11-19, bug fix).** The first touched list missed part of the earlier records, because the search tool
  used did not support the word-boundary pattern `\b`. It had 154 lines, all arXiv ids, 113 of them in the frame.
  The rebuilt list has 384 lines, 360 of them arXiv ids and 187 in the frame (`frame/touched.txt`, the old one kept
  as `frame/touched_v1_buggy.txt`). The strata were regenerated. Six drawn papers moved to T, none of them a FAILS or
  UNVERIFIABLE verdict. The draw order did not change.
- **A5 (2026-11-20, committed 09:42 Pacific time, before any paper beyond draw rank 218 was opened).** Continue to
  60 U papers ("tier 2", the second sample size), with the stop rule at 40. Guard reads on every FAILS and
  OVERSTATED candidate and on HOLDS verdicts where `int(sha256("Q38F-GUARD|<id>")[:8], 16) % 3 == 0`. One cost line
  was added to `prompts/EXTRACT.md` on the same date (its line 8). The prompt was otherwise unchanged from its
  freeze on 2026-11-19, so its header "frozen before the first paper" holds for every line except that one.
- **A6 (2026-11-20, logged during processing).** Watermarking and backdoor papers excluded under (b). Propositions
  that only define a quantity are not formal results, and papers with only such statements are logged NOT-IN-FRAME.
  The stop rule at 40 did not fire.
- **A7 (2026-11-20).** Blind second rater: `gpt-6.2-sol` at xhigh effort, prompt `prompts/RATER2.md`, one fresh
  run per paper in a directory holding only the TeX. The rater chooses the result itself and sees no audit file.
  Sample `samples/rater2_SAMPLE.tsv`, drawn by `sha256("Q38F-R2|<id>")`: all 23 U papers with a first verdict other
  than HOLDS, the first 20 of the 37 U HOLDS papers in hash order, and the first 8 of the 28 excluded or NOT-IN-FRAME
  papers then in the working ledger (eligibility only). A7 also fixed, before any rater run, that 2608.24411 is reported but
  not counted. No exclusion rule (a) to (d) covers it, so this is a reporting decision taken before any reader run,
  not a rule of the original protocol. The later split between readers on its proxy (A12,
  `readers/literal40_common_flags.tsv`) corroborates the decision but is not its reason.
- **A8 (2026-11-20).** The rater's new substantive flags were checked by the first auditor with exact scripts and
  guard reads. Ledger change: 2604.15244 UNVERIFIABLE to FAILS-substantive. The rater's flag on 2407.09722 concerns
  Cor. 3.3, not the ledger's unit, and is reported outside the count.
- **A9 (2026-11-21).** The blind rater was extended to the 17 HOLDS papers outside the A7 sample, so all 60 papers
  are rated. Count before the next stage: 7 (8 with 2608.24411).
- **A10 (2026-11-21).** Frozen-statement runs. Sample `samples/A10_SAMPLE.tsv`: the 7 known failures and the 13
  other papers with the smallest `sha256("Q38F-A10-" + id)`. Each reader is told the result to check, by the first
  auditor's short name for it. Readers `gpt-6.2-sol` (xhigh) and `gemini-4-argon-high`, each under
  `prompts/STRICT_literal.md` and `prompts/STRICT_charitable.md`, one fresh run per paper and arm
  (`runners/strict_run.sh`). A charitable-arm FAILS-substantive flag changes the ledger only if an exact script
  re-derives it inside the printed hypotheses. Not done: an executable-witness arm and a seeded-error calibration.
- **A11 (2026-11-21, after the A10 runs).** Ledger changes under A10: 2407.09722 and 2509.11628 UNVERIFIABLE to
  FAILS-substantive, 2501.19324 trivial-gap to substantive. Count: 10 (11 with 2608.24411). Deviations: a runner
  path fix before any Gemini output, one Gemini run stopped after 16 minutes, and the two Gemini runs on
  2407.09722 missing after the single allowed retry. Those two were produced later by a second retry that the
  protocol did not allow. `readers/score_readers.py` reports the Gemini figures with and without them.
- **A12 (2026-11-21).** The charitable instruction applied to the other 40 audited papers
  (`samples/A12_SAMPLE40.tsv`), same rule as A10. A failure that holds only under a reading the paper does not fix
  is recorded as reading-dependent and not counted. On 2026-11-24 the literal instruction was also run on the same
  40 papers. Its flags were classified, not re-derived (`readers/literal40_common_flags.tsv`).

## Prompts and runners

The files in `prompts/` are the prompts exactly as sent, including their first line. Their headers carry the
study identifier and name `PLAN.md`, the working file that held this protocol. It is not part of the deposit, and
this file restates it. The runner scripts in `runners/` record how the reader runs were made. The deposit build
renamed their working paths to the deposit's layout, but they still need the readers' command-line clients, accounts
and a scratch directory of paper sources, so they are records and are not run by `reproduce.sh`.
