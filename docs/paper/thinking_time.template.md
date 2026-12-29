# Is Thinking Bad for You? A Held-Out Test of Regan's Time and Quality Finding in Online Rapid Chess

**Dilip Nallamasa** · Department of Computer Science and Engineering, University at Buffalo

*Draft for review by Prof. Kenneth W. Regan. Authorship is to be agreed with him before any submission. Every number below is generated from `data/artifacts/thinking_time.json` and
`thinking_depth.json`; the build stops if a claim in the text is no longer supported by them.*

## Abstract

Regan's CSE 702 seminar asks how the quality of a decision relates to the time taken to make it, "both time available
and time consumed". In in-person classical chess he finds that moves made within seconds have a far higher intrinsic
performance rating than moves made after long thought, and calls the result "Thinking Is Bad For You". We test the
finding on {{tt_n_pos}} held-out positions from {{tt_n_games}} Lichess games, mostly 10-minute rapid, in which Stockfish
valued every legal move. Human models of move choice, Regan's loglog-linear link fitted per rating band on separate
training games, give each position a projected probability that the player finds the best move. The best-move rate
minus that projection was {{tt_fast_res}} percentage points for moves made in under 2 seconds ({{tt_fast_res_ci}}) and
{{tt_slow_res}} points for moves made after 30–60 seconds ({{tt_slow_res_ci}}). Each doubling of the time spent
changed this difference by {{tt_slope}} points ({{tt_slope_ci}}) after controlling for two measures of difficulty, the
model's expected loss and a utility-only entropy, and for time left and rating; those controls explain
{{tt_explained}} of the slope. The decline holds within every entropy tertile and, in an analysis added
afterwards, when each player is compared only with themselves ({{tt_slope_within}} points per doubling). Time left on
the clock did not detectably change how often the best move was found ({{tt_h2}} points with under a minute left
against five or more; {{tt_h2_ci}}), but players under a minute lost more value than projected. A follow-up with the
value of every move at every search depth from 1 to 12 finds that long thinks go disproportionately to positions where
a shallow search misjudges the best move; that hidden difficulty explains {{dp_share}} of the slope, and the rest
remains. Long thinks in this data are not explained by the difficulty that depth-12 engine values measure, and only
partly by difficulty that shows across search depths.

## 1 Introduction

Regan's model of chess decisions gives every legal move a probability from its engine value, using two parameters
fitted to players of each rating (Regan and Haworth, 2011). Fitting the same parameters to any set of moves gives an
intrinsic performance rating (IPR): the rating of the players whose choices those moves most resemble. In a 2024
colloquium (Regan, 2024) he computed IPRs on moves selected by thinking time. For players rated 2000–2200 at the
World Senior Team Championship, moves made within 10 seconds gave an IPR of about 3235, and moves made after 5 to 15
minutes about 1235 to 1460; for players under 8 years old the pattern was the same. Positions his model rates as
more hazardous did not take longer, but positions with higher entropy of move values, a measure proposed by students
in his seminar, took longer and were played worse. On his seminar page he writes that "the findings regarding
thinking time are surprising" and that "the model needs some further tuning to get a more-precise fix on the magnitude
of these phenomena"; the seminar lists the question openly: "What is the relationship between the quality of decisions
and the time to make them, both time available and time consumed?"

Sunde, Zegners and Strittmatter (2022) found in professional chess that faster decisions are associated with better
performance, and Anderson, Kleinberg and Mullainathan (2016) studied how skill, time and difficulty predict errors in
online games. The obvious objection to all of these is selection: players think longest about the positions they find
hardest, so long thinks may only mark hard positions. This note asks whether the finding holds on a different
population, and whether difficulty that can be measured from engine values explains it. Its contributions:

1. **A held-out test.** The human models are fitted on separate training games (our companion study of Regan's link)
   and only evaluated here, so the residuals are out of sample.
2. **Time consumed and time available, separately**, from Lichess clock times for every move.
3. **A test of the difficulty explanation**: the same residuals with controls for the model's expected loss (Regan's
   hazard) and a utility-only entropy, within entropy tertiles, and within players.

## 2 Data

The positions come from the test split of a benchmark built for a separate project: {{tt_n_bench}} Lichess games
with no player shared between training and test. The {{tt_n_games}} test games ({{tt_share_600}} of them 10 minutes with no
increment) give {{tt_n_pos}} positions from move 9 onward, each with a Stockfish value at depth 12 for every legal move
and the clock time after every move. The time spent on a move is the player's clock before it (their clock after their
previous move) minus the clock after it, plus any increment, clipped at zero; the time left is the clock before it.
The median move took {{tt_med_spent}} seconds and the 95th percentile {{tt_p95_spent}} seconds.

## 3 Method

**Projection.** For each position, the human model for the player's rating band (1000–1399, 1400–1799, 1800–2199,
2200–2699) gives probabilities to all legal moves from their value losses δ_i, using Regan's loglog-linear link
p_i = p_1^exp((δ_i / s)^c). Its projected best-move rate π is the total probability of the moves of best value. The
parameters come from maximum-likelihood fits on {{tt_train_pos}} positions of {{tt_train_games}} separate training
games; nothing is refitted here. Regan's link projects the best-move rate closely here (actual {{tt_ev_act}}% against
projected {{tt_ev_proj}}%, where the two-parameter softmax projects {{tt_ev_proj_sm}}%); the softmax serves as a
robustness check.

**Outcomes.** The primary outcome is the best-move residual M − π per move, where M = 1 if the played move has the
best value: positive means the player found the best move more often than the model projects for that position and
rating. The secondary outcome is the scaled-difference residual, projected minus actual loss on Regan's scale
ln(1 + |v|); positive means less value lost than projected. The model projects more loss than players incur overall
(by {{tt_asd_offset}} on this scale), so only differences in this residual between groups of moves are interpreted.

**Difficulty.** Hazard is the model's expected scaled loss Σ p_i δ_i, Regan's measure of difficulty. H_U is the
entropy of weights proportional to exp(−δ_i / {{tt_tau}} pawn) over the legal moves: high when many moves are close to the
best. It uses the values only, as the entropy of Regan's seminar does, but it is our own definition, not his.

**Pre-specified tests.** The plan was written in the analysis script before it was first run; time bins were chosen
from the distribution of time spent and time left, not from any outcome. H1, Regan's finding: in an ordinary least
squares regression of M − π on log₂(1 + seconds spent), with H_U, log hazard, time-left bins and rating band as
controls, the coefficient on time is negative with a 95% interval below zero. H2, time pressure: the mean residual with
under a minute left is below that with five minutes or more. Intervals come from a bootstrap over games
({{tt_n_boot}} resamples), since moves in one game are not independent. One analysis was added after the first run
and is marked post hoc: the same regression with every variable demeaned within each player's game.

## 4 Results

![Figure 1](../figures/thinking_time.png)

*Figure 1. Best-move rate minus the rate projected by the human model for the player's rating, with 95% intervals
from a bootstrap over games. A: by time spent. B: by time spent, within tertiles of the entropy H_U. C: by time left.*

### 4.1 Fast moves beat the model; long thinks fall short

{{tt_table_spent}}

Moves made in under 2 seconds ({{tt_n_fast}} positions) found the best move {{tt_fast_act}}% of the time, against a
projected {{tt_fast_proj}}%. After 30–60 seconds ({{tt_n_slow}} positions) the rate fell to {{tt_slow_act}}% against a
projected {{tt_slow_proj}}%, and for the {{tt_n_long}} moves that took a minute or more the difference was
{{tt_long_res}} points ({{tt_long_res_ci}}). Without controls, each doubling of the time spent changes the residual by
{{tt_slope_raw}} points ({{tt_slope_raw_ci}}).

### 4.2 Measured difficulty does not explain it

Entropy does rise with time spent: mean H_U is {{tt_hu_fast}} for moves under 2 seconds and {{tt_hu_slow}} for moves
of 30–60 seconds (correlation with log time {{tt_r_hu}}). Hazard does not: the model's expected loss is
{{tt_hz_fast}} for the fastest moves and {{tt_hz_slow}} for 30–60 seconds (correlation {{tt_r_hz}}), which matches
Regan's observation that hazardous positions do not take longer. With both measures, time left and rating band as
controls, the slope is {{tt_slope}} points per doubling ({{tt_slope_ci}}), so H1 holds and the controls explain
{{tt_explained}} of the raw slope. Within entropy tertiles (Figure 1B), moves of 30 seconds or more fall short of
projection in every tertile, with differences from {{tt_hu_slow_min}} to {{tt_hu_slow_max}} points.

The tertiles also show where the advantage of fast moves comes from. In low-entropy positions, where one move stands
out, moves under 5 seconds differ from projection by {{tt_hu0_0}} points; in the middle and high tertiles they are
close to projection ({{tt_hu1_0}} and {{tt_hu2_0}}). A plausible reading is that a model that sees only values underrates how
obvious a standout move is, so part of "fast is good" is the model's error on easy positions. The shortfall after long
thought is about the same in every tertile.

### 4.3 Within players and with another link

Comparing each player only with themselves in the same game (post hoc) gives a slope of {{tt_slope_within}} points
per doubling ({{tt_slope_within_ci}}), so the effect does not come from slow players being weaker than their ratings.
With the two-parameter softmax in place of Regan's link, the controlled slope is {{tt_slope_sm}} points
({{tt_slope_sm_ci}}). With Regan's link and the scaled-difference residual as the outcome, it is {{tt_slope_asd}} per
doubling ({{tt_slope_asd_ci}}): long thinks also lose more value than projected.

### 4.4 Time available

{{tt_table_left}}

H2 is not supported. With under a minute left ({{tt_n_press}} positions) the best-move residual differs from that with
five minutes or more by {{tt_h2}} points ({{tt_h2_ci}}). The secondary outcome does show time pressure: the
scaled-difference residual differs by {{tt_h2_asd}} ({{tt_h2_asd_ci}}): players short of time did not find the best
move detectably less often, but they lost more value than projected.

### 4.5 Difficulty that shows only at depth (follow-up)

The first explanation discussed in Section 5, difficulty that a depth-12 value does not show, can be measured, so we
measured it. `experiments/38` recomputed the value of every legal move at each search depth from 1 to 12; the depth-12
values reproduce those used above exactly in all {{dp_n}} positions. `experiments/39`, whose plan was fixed before these
profiles were computed, summarises each position in two ways. HIDDEN is how far below its best rival a shallow search
(depths 1–6) rates the truly best move, averaged over those depths on Regan's scale; it is above zero in
{{dp_share_hidden}} of positions. TRAP marks positions in which a move that a shallow search prefers loses at least half
a pawn at depth 12 ({{dp_share_trap}} of positions).

{{dp_table}}

Long thinks do go to such positions. From moves under 5 seconds to moves of 30 seconds or more, mean HIDDEN rises from
{{dp_hid_fast}} to {{dp_hid_slow}} and the share of TRAP positions from {{dp_trap_fast}} to {{dp_trap_slow}}
(correlations with log time {{dp_r_hid}} and {{dp_r_trap}}). Adding both measures to the controls of H1 changes the
slope from {{tt_slope}} to {{dp_slope}} points per doubling (change {{dp_delta}}, {{dp_delta_ci}}): hidden difficulty
explains {{dp_share}} of the slope, and most of it remains.

The split by HIDDEN shows where the effect sits. Relative to projection, the shortfall after long thought appears
only where the best move is misjudged at some shallow depth ({{dp_h1_2}} points, {{dp_h1_2_ci}}); where it is best at
every depth, long thinks do not differ detectably from projection ({{dp_h0_2}}, {{dp_h0_2_ci}}). But the drop from fast to slow moves is larger where
nothing is hidden ({{dp_drop0}} points against {{dp_drop1}}), because there fast moves beat projection by
{{dp_h0_0}} points: a model that sees only depth-12 values underrates how readily a best move that is visible at every
depth is found, which is the kind of effect Regan's h term is meant to capture. Finally, long thinks are not simply
falling for shallow traps. Among moves that missed the best move, the share that chose a move a shallow search rated best falls
from {{dp_fell_fast}} for moves under 5 seconds to {{dp_fell_slow}} for moves of 30 seconds or more: quick misses are
more often the shallow favourite, and misses after long thought more often something else.

## 5 Discussion

The direction of Regan's finding holds on a different population, at a different time control, with models fitted on
other games: on online rapid games rated 1000–2700, quick moves beat the human model's projection and long thinks fall
short of it. The magnitudes are not comparable with his IPRs. We measure in percentage points of the best-move rate
because our four rating bands, fitted on {{tt_train_games}} games, are too coarse for a reliable conversion to an
Elo-scale IPR.

The difficulty explanation, in the form depth-12 engine values can measure, fails. Long thinks happen in positions of
higher entropy, but the model's expected loss is if anything lower there, and controlling for both leaves almost all
of the slope ({{tt_explained}} explained). Three explanations remain that the main analysis cannot separate:

1. **Difficulty invisible at depth 12.** Some positions are hard because shallow and deep analysis disagree: a trap,
   or a resource that appears only deep in the tree. Regan's full model has a term h for this, which uses values at
   several depths and is not modelled here. Players who sense such a position think longer and may still err.
2. **Choosing among close options takes longer.** In drift-diffusion accounts, which Sunde, Zegners and Strittmatter
   (2022) find consistent with their chess data, a decision takes long when the options feel close, and close options
   are the ones where the best move is most often missed.
3. **A long think as a symptom.** A player may think long because a plan has just gone wrong, so the long think marks
   a position already misjudged.

Section 4.5 tests the first directly: difficulty that shows across search depths explains {{dp_share}} of the slope.
Fitting Regan's h itself, rather than our two summaries of the depth profile, is the natural next step.

For cheating detection the finding is a caution. Regan's model projects matches from engine values alone. An honest
player who moves quickly in clear positions tends to match the engine more often than that projection, and a player
who thinks long tends to match it less, so time use is a source of variation between honest players that the projection does
not include.

## 6 Limitations

- Online rapid games (mostly 10 minutes, no increment) by players rated 1000–2700, not in-person classical games.
- The human models use depth-12 values and no depth term h; the follow-up summarises the depth profile with two
  measures of our own (HIDDEN, TRAP) rather than fitting h. The models were fitted on {{tt_train_games}} training games.
- Observational: no claim that thinking longer causes worse moves.
- Lichess clocks have whole-second resolution, and online move times include network delay; moves made in under
  2 seconds can include premoves.
- Few long thinks: {{tt_n_long}} moves of a minute or more, so the intervals for that bin are wide.
- H_U is our own utility-only entropy, analogous to but not the measure of Regan's seminar.
- The z-scores in the artifact are not corrected for dependence between moves; all intervals quoted here come from
  the bootstrap over games, which accounts for it.

## 7 Reproducibility

```
.venv/Scripts/python experiments/29_all_move_values.py --split train --games 120   # Stockfish values, every legal move
.venv/Scripts/python experiments/29_all_move_values.py --split test
.venv/Scripts/python experiments/30_loglog_vs_softmax.py                 # human models, fitted on training games
.venv/Scripts/python experiments/36_thinking_time.py                     # this study
.venv/Scripts/python experiments/37_figures_thinking_time.py
.venv/Scripts/python experiments/38_depth_profile.py --split test --workers 8   # values at depths 1-12 (~1.3 h)
.venv/Scripts/python experiments/39_thinking_depth.py                    # the depth follow-up
.venv-latent/Scripts/python scripts/report/build_paper_thinking.py --pdf
```

## Acknowledgments

The author thanks Prof. Kenneth W. Regan, under whom this work was done, for weekly research meetings over two semesters.

## References

1. K. W. Regan and G. M. Haworth. Intrinsic chess ratings. *AAAI*, 2011.
2. K. W. Regan. Time and difficulty. Colloquium, Rochester Institute of Technology, 18 November 2024.
   https://cse.buffalo.edu/~regan/Talks/RITNov2024np.pdf
3. K. W. Regan. CSE 702 seminar: Analyzing cognitive tendencies from chess data. University at Buffalo.
   https://cse.buffalo.edu/~regan/ChessSeminar/
4. U. Sunde, D. Zegners and A. Strittmatter. Speed, quality, and the optimal timing of complex decisions: Field
   evidence. arXiv:2201.10808, 2022.
5. A. Anderson, J. Kleinberg and S. Mullainathan. Assessing human error against a benchmark of perfection. *KDD*,
   2016.
6. D. Nallamasa. Does the softmax fail for chess? A held-out test of Regan's loglog-linear model of human move choice.
   Draft, [loglog_link.md](loglog_link.md).
