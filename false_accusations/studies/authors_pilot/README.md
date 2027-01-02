# Pilot: do individual writers carry a persistent offset in AI-text detection scores?

Written 2026-12-29 before any score was computed. EXPLORATORY: decides only whether a full study is worth designing.
Not a result to quote.

Question. Fast-DetectGPT's score is compared with one threshold for all human writers. If some honest writers score
high in every text, checking several of their texts raises the chance of a false accusation instead of lowering it.
This is the same question as `../confirm/PREREGISTRATION.md` question 1, with writers in place of chess players.

Data. Blog Authorship Corpus (posts from 1999-2004, so no post was written by a language model). Random places in the
file; a writer counts with 10 or more English posts of 700+ characters on 10 different dates; 10 posts are drawn
(seeded). First 128 tokens of each post, Qwen3-0.6B-Base.

Measures.
1. z per post: the Fast-DetectGPT analytic score (positive = machine-like).
2. Share of post-to-post variance that belongs to the writer: mean product of centred scores over pairs of different
   posts by one writer, over the total variance; bootstrap over writers; permutation of posts among writers as null.
3. Writers are split in half at random. Half A sets the threshold on single posts (1% false flags) and the mean and sd
   of a post. Half B: share of writers flagged when their 1, 2, 5, 10 posts are combined as sum((z-mean)/sd)/sqrt(k)
   at that same threshold, against the same share after posts are shuffled among writers. Averaged over 200 splits.

Decision. Worth a full study if the interval for 2 excludes zero and the 10-post false-flag share in 3 is at least
twice the shuffled share. Otherwise drop the idea.

Only totals are reported; no post or writer id leaves the data folder.

## Outcome (2026-12-29, exploratory)
266 writers, 2,660 posts. Writer share of variance 0.132 [0.097, 0.164], permutation p = 0.0002. At a threshold set for
1% false flags on single posts, honest writers flagged after combining 1 / 2 / 5 / 10 posts: 1.2 / 1.4 / 2.3 / 4.0%
(shuffled among writers: 1.1 / 0.9 / 1.0 / 1.1%). Both decision criteria met.
Post hoc (`checks.py`): 10-post share interval [2.3, 6.7]%; without 9 writers with repeated openings 4.6%; writer share
0.120 without the top 2% of writers, 0.061 without the top and bottom 5%.
Limits: one scorer, one detector, one corpus from 2004, 128 tokens per post; topic and format are part of "writer".
The first scoring attempt timed out (memory); batch sizes were lowered, nothing else changed.
