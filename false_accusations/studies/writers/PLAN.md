# Does checking more of a writer's work make a false accusation more likely? Plan of the text study

Version 1, 29 December 2026. Fixed before any detector was run on the texts of this study. The texts have been drawn
(`build.py`, no detector involved). Later changes go under "Changes", with the reason and what had been seen by then.

This is the second half of one project. The first half asks the same question about chess players
(`../confirm/PREREGISTRATION.md`; result: honest players keep a persistent offset of 58 rating points, 36 to 73).

## The question
AI-text detectors are set so that, say, 1% of single honest texts are flagged. When one text is unclear, the natural
step is to look at more texts by the same person. That helps only if a person's scores vary around the same average as
everyone else's. If some honest writers score high every time, their texts are not independent evidence.

With rho the share of score variance that belongs to the writer, k combined texts have a spread sqrt(1 + (k - 1) rho)
times too large, and the share of honest writers flagged at a threshold z becomes 1 - Phi(z / sqrt(1 + (k - 1) rho)).

Pilot (`../authors_pilot`, exploratory, one detector, 266 bloggers): rho = 0.13; flags rose from 1.2% to 4.0% at 10
texts. The pilot's writers are excluded here. Its result is the reason for this study and is not part of it.

## What is already known
- One-text false positives differ between groups of writers and styles: 2608.26710, 2612.17477, 2502.12611, 2502.04528.
- Garland (2603.20254) proves that not knowing a student's own style forces false accusations; no per-person data.
- Sequential tests for streams of text promise a false-alarm rate for any length: Chen and Wang (2410.22318), TriBet
  (2612.09335, which repairs shifts between domains). Their human streams are drawn from a pool, not from one person.
- Hyatt et al. (2025, doi 10.1152/advan.00235.2024) combine several detectors on one text. We combine several texts.
- Not found: a measurement of the per-writer share, or of false flags as one real person's texts accumulate. Search of
  29 December 2026, not exhaustive; to be repeated before submission.

## Texts (all written before 1 November 2022, a month before ChatGPT)
| Source | Writers | Texts each | Rule |
|---|---|---|---|
| blogs: Blog Authorship Corpus, 1999-2004 | 1,000 of 1,888 | 20 | |
| answers: 8 Stack Exchange sites, 2009-2022 | 1,000 of 1,667 | 20 | never edited after the cutoff; code and quotations removed |
| abstracts: arXiv, 1992-2022 | 1,000 of 1,427 | 10 | one author, first name written out, last version before the cutoff |
| reviews: IMDb62 | 61 of 61 | 200 | long records only (question 4) |

Common rules: at least 700 characters and 110 words, English by common words, one text per writer and day, openings
that occur twice dropped, white space collapsed. Drawn with a fixed seed. Every text is cut to its first 128 tokens
(Qwen3 tokenizer); 22 of 62,200 are shorter and are scored whole.

SHA-256 of the drawn files:
- abstracts cc9938c4c8a1776889737a375e12571e64dfea6ea0f1b63c1d83c544be561828
- answers ed8899571037373fe815b0c3acaa2319329affaaccba42068f7384e78d8ff6e8
- blogs 4be1e359d002bfdfa3d177bcb3524da26d0c650aa3ccae1edf640b9cc9b85dd6
- reviews 1d911c779398df63d204264a590baabccb512c00ad6d35e94292eb801aeb77cc

## Detectors
1. Fast-DetectGPT, analytic form, Qwen3-0.6B-Base (da87bfb6).
2. Binoculars, the same model as observer and Qwen3-0.6B (c1899de2) as performer. Not the authors' Falcon-7B pair,
   which does not fit the 4 GB GPU.
3. Desklib v1.01 (5fdea974), trained classifier, DeBERTa-large; its card reports the top place on the RAID benchmark.
4. RADAR (4ff1f23a), trained classifier, RoBERTa-large.
Trained classifiers are read as logits. Before use, each must reproduce a reference: detector 1 and 2 the numbers of
`experiments/33-34`; detector 3 and 4 their published example or, failing that, separate human from machine text on
RAID's calibration split in the documented direction. No commercial detector is tested.

## Measures (`measure.py`, tested on made-up data)
Writers are split in half at random. Half A turns each score into its normal rank score and sets the thresholds; half B
is judged. All figures are means over 200 splits. The false-flag level is alpha = 1%; 5% is also reported.
Rules compared after k texts: first text only; any text over the bar; combined (sum / sqrt(k)); combined, corrected by
the writer share of half A; combined, with the bar set on half A's writers instead of their texts.

## Questions, predictions and decisions
Twelve cells: four detectors by the first three sources, at k = 10.

1. (Primary) Is the combined rule's false-flag share above what the same texts give when dealt to writers at random?
   Permutation test, 2,000 deals, 10 splits each, Holm correction over the twelve cells, level 0.05. Size: 95% interval
   from 2,000 bootstrap draws of writers, drawn within each half so that no writer is in both.
   - "General" is claimed if at least 9 cells reject, with at least 2 in every source and 2 for every detector.
   - "Depends on detector or source" if some reject but not that many. "Not found" if none does.
   - A share below twice alpha is called small, whatever its p-value.
2. Does the writer share alone predict the inflation? The formula above, with rho from half A. Supported if the
   prediction lies in the observed 95% interval in at least 10 of 12 cells. Also shown for k = 2, 5 and 20.
3. Do the corrections work? For each correction, honest writers flagged at 1%, pooled over the sources for each
   detector (about 1,500 judged writers). "Restored" if the 95% interval contains 1% and ends below 2%.
   What they cost: power against AI text, below.
4. Does a promise that holds for any length survive one real person? Sequential likelihood ratio, plain and with a
   writer offset learned from half A, flagged when it ever reaches 1 / alpha, alpha 5% and 1%, up to 20 texts and, for
   reviews, 200. "Broken" only if the 95% interval of the share of honest writers flagged lies above alpha. Reviews
   have 61 writers, so leave-one-writer-out replaces the halves, and the interval will be wide.
5. Does a sample of known writing help? 5 texts estimate the writer's own shrunken offset, 5 others are judged, against
   the corrected rule on the same 5. (In chess it did not help: the offsets were too small to learn.)

## Power against AI text
Abstracts only, where AI versions of the same human text exist. A cheater is an honest writer whose raw scores are
raised by the change seen from a human abstract to its AI version, drawn at random from pairs; this keeps subject and
writer fixed. Pairs: HAT-Bench abstracts, original against fully revised (v0 and v8), by GPT-5.4, Gemini 2.5 Flash and
Qwen3-8B, reported one by one; and RAID abstracts from the same title. Half or all of the texts are AI.
Desklib was trained on RAID, and detectors 1 and 2 are built on Qwen3, so those pairs are shown but not relied on.
Rules are compared at an equal, real false-flag rate of 1%, as well as at their own promised bars.

## Other explanations of a writer effect
- R1 Subject: each site's or arXiv archive's mean removed (blogs: the writer's stated industry).
- R2 Time: pairs of texts at least 365 days apart (answers and abstracts).
- R3 A few odd writers: without the 2% highest and 2% lowest.
- R4 The rank step: raw standardised scores.
- R5 Early text only: does a 256-token cut change the share? Fast-DetectGPT, blogs.
R1 failing would not remove the false flags. It would change their cause from "style" to "subject".

## Transfer
Corrections learned on one source, judged on another. Descriptive: this is what a user without local data would get.

## Limits to state
Public writing, not school essays; no open set found has enough essays per student. Blogs and reviews are old. arXiv
names can merge two people, which lowers the share. One person may answer on two sites. Accounts can be shared.
Small scoring models. 128 tokens. "Writer" includes habits of topic and format. Revised or generated text is not a real
cheater. One study cannot give a rate for any named product.

## Ethics
Only totals are published. Writers are coded and the texts stay in a private folder. Nothing is said about any person.
Texts are not redistributed; the scripts that rebuild the sample are.

## Computing
About 8 million tokens. At the pilot's speed on this laptop (1,080 tokens a second) detector 1 needs about 2 hours.
Each stage can stop and resume.

## Order of work
1. Scoring code, checked against the references on RAID texts only.
2. Full analysis code, run from end to end on made-up scores, then fixed.
3. Scoring of the study's texts. 4. Analysis, run once. 5. Paper and the audit tool, which reuses `measure.py`.

## Changes
29 December 2026, while writing the scoring code. No text of this study had been scored.
1. Reference checks of detectors 3 and 4 use RAID's test split: its calibration split, named above, has no machine
   text. Results of all checks: detectors 1 and 2 match the earlier scorer (r = 0.9999); 3 and 4 match their authors'
   own steps to 1e-6; AUC on RAID abstracts and news at 128 tokens: 0.80 and 0.73, 0.82 and 0.75, 0.99 and 0.99
   (Desklib was trained on RAID), 0.85 and 0.81.
2. The language models run in float16, not bfloat16 as in the pilot. Against float32, bfloat16 moved a score by 0.09 sd
   (median) and float16 by 0.004 (`precision.py`).
3. The pairs for the power section are fixed (`build_pairs.py`): 500 each from GPT-5.4, Gemini 2.5 Flash and RAID, 249
   from Qwen3-8B, both texts at least 700 characters. SHA-256
   3ad2ddd2af82ed534a19322db8da5045c1166f07e194f9682c207fcd82668234
4. Time, measured: about 3.5 hours for all four detectors on this laptop.

30 December 2026, while writing the analysis code. Still no text of this study had been scored; all of this comes from
made-up scores (`analyze.py --fake`, `test_analyze.py`, `coverage.py`).
5. Scoring starts before [an outside expert] has seen the plan, because they are away until next month. The eligible writers who
   were not drawn (888 blogs, 667 answers, 427 abstracts) stay unread as a reserve. Any idea that comes up after the
   results, theirs or ours, is tested there with its own plan.
6. Question 6, added: what are k texts by one writer worth? In theory k / (1 + (k - 1) rho) independent texts, never more
   than 1 / rho however many are read. Reported: the worth seen and implied for every cell, and up to 200 texts for the
   reviews. Descriptive, no test. The same formula links this study to the chess one.
7. Bootstrap intervals average ten halvings of each drawn sample of writers, with copies of a writer kept in one half. A
   single halving per draw added the luck of the halving, so a working correction could be called "not restored". In
   100 made-up studies the new interval held the truth 99 times: slightly cautious.
8. R3 is reported next to what the same trimming does when no writer is odd, because trimming lowers any share.
9. Question 4 on the three main sources uses the texts in the order they were written.
10. In the power section, "equal rate" means a bar set on half A's honest writers for each rule.

1 January 2027, during scoring. No score had been looked at; only the number of finished files.
11. Scoring code: texts longer than 128 tokens are scored in half-size batches, because the 256-token pass (R5) ran out
    of GPU memory on its first batch. Nothing changes for the 128-token scores. On RAID texts at 256 tokens, batches
    of 4 and of 2 differ by at most 0.009 sd. Scoring was interrupted twice (30 December, 1 January) and
    resumed; finished parts were kept.
