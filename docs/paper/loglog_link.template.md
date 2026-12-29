# Does the Softmax Fail for Chess? A Held-Out Test of Regan's Loglog-Linear Model of Human Move Choice

**Dilip Nallamasa** · Department of Computer Science and Engineering, University at Buffalo

*Draft of {{date}} for review by Prof. Kenneth W. Regan. Authorship is to be agreed with him before any submission.*

{{paper_status}}

## Abstract

Models of human move choice in chess give each legal move a probability computed from its engine value. Machine
learning almost always uses the softmax (multinomial logit), in which log-odds fall linearly in the value a move
loses. Regan's intrinsic-rating model instead uses a loglog-linear link, p_i = p_1^exp((δ_i/s)^c), and Regan has said
that the softmax "does not work for chess". We test the two links head to head on held-out human decisions from
Lichess rapid and classical games. Stockfish values every legal move; both links are fitted per Elo band at equal
parameter counts; and differences are measured with a paired bootstrap over games. With two parameters each, the
links predict held-out moves equally well: the difference in mean negative log-likelihood (loglog minus softmax) is
{{ll_d_LL2}} nats, 95% CI {{ll_d_LL2_ci}}. Per Elo band, {{ll_band_summary}}. With one parameter each,
softmax is clearly better, so Regan's exponent *c* is what makes the loglog link competitive. The links differ in
calibration instead. The loglog link reproduces the per-band best-move match rate more closely (mean absolute error
{{ll_ev_mae_LL2}} against {{ll_ev_mae_SM2}}), while softmax better reproduces the average scaled error and the
frequency of large blunders. We also note that the loglog link, unlike softmax, violates independence from irrelevant
alternatives. The data support a narrower claim than "softmax does not work": the choice of link matters for the
aggregate statistics a fair-play test compares, not for move-level likelihood.

## 1 Introduction

Chess is a useful model system for human decision-making: every decision is recorded, the set of options is known,
and a strong engine supplies a near-objective value for each option [8, 9]. A model of human move choice maps those
values to probabilities. Such models are used to estimate a player's skill from the quality of their moves rather
than their results, and to test whether a player's agreement with an engine is higher than their skill predicts. Regan
and coauthors built both on a model of this kind [1–3].

The usual choice in machine learning is the softmax, p_i ∝ exp(−δ_i/s), where δ_i is the value move *i* loses
relative to the best move. It is the multinomial logit of econometrics [6] and the quantal response of game theory
[7]. Regan's model uses a different link, in which the log of a probability, not the probability itself, falls off
exponentially in the scaled loss. In an April 2026 talk he states that the softmax "log-linear model", ubiquitous in
AI, "does not work for chess" [4].

That claim can be tested directly. We fit both links to the same decisions, at equal parameter counts, and compare
them on held-out games by likelihood and by calibration. Our contributions are:

1. a held-out, likelihood-based comparison of the two links, per Elo band, with paired bootstrap intervals;
2. a calibration analysis on the two aggregate statistics Regan's tests use, the best-move match rate and the
   average scaled difference, and on the frequency of moves by value lost;
3. two short derivations, which show that the loglog link depends on the whole set of legal moves and help explain
   why moment fitting is nearly free for the softmax; and
4. an open pipeline in which every number in this paper is generated from result files, with checks that stop the
   build if the data no longer support the text.

## 2 Related work

Regan and Haworth introduced intrinsic ratings, which fit a skill model to the values of the moves a player chose
[1]. Later work compared human and engine move preferences [2] and modelled depth of thinking and satisficing [3].
Regan's current model adds a depth parameter *h* that uses values from several search depths [4]; we do not model
it. Anderson, Kleinberg and Mullainathan measured how the probability of an error depends on skill, time and position
difficulty [8]. Maia predicts human moves from the board itself with a neural network [9, 10]; we use it only as a
reference for how much a board-aware model gains over value-only links. On the choice-model side, the softmax inherits
Luce's choice axiom [5], under which the odds between two options do not depend on the other options available.

## 3 Two links

Let move 1 be the engine's best move and δ_i ≥ 0 the value move *i* loses relative to it, in pawns from the mover's
point of view. Values are either raw or scaled by F(z) = sign(z) ln(1 + |z|), so that a given loss counts less when
one side is already far ahead [1]. Write x_i = (δ_i / s)^c, where *s* > 0 is a sensitivity and *c* > 0 a
consistency parameter.

**Softmax.** p_i = exp(−x_i) / Σ_j exp(−x_j). With *c* = 1 this is the standard logit with scale *s*.

**Loglog-linear.** ln(1/p_i) / ln(1/p_1) = exp(x_i), that is p_i = p_1^exp(x_i), with p_1 fixed by Σ_i p_i = 1. The
name comes from the equivalent form ln ln(1/p_i) − ln ln(1/p_1) = x_i. To compute it, write a_i = exp(x_i) ≥ 1 and
q = ln p_1 < 0, so that ln p_i = q·a_i, and solve g(q) = Σ_i exp(q·a_i) = 1. The function g increases from 0 to *K*
(the number of legal moves) as *q* rises from −∞ to 0, so the root is unique. If n_1 moves tie for best, it lies in
[−ln K, −ln n_1], and Newton's method from −ln n_1 converges in a few steps.

**One difference beyond the shape.** Under softmax, ln(p_i / p_j) = x_j − x_i: the odds between two moves do not
depend on the other moves (Luce's axiom [5]). Under the loglog link, ln(p_i / p_j) = q·(a_i − a_j), and *q* = ln p_1
depends on every legal move. Adding a reasonable alternative raises g(q), which pushes *q* down and separates the
remaining moves more sharply. Put differently, the loglog link lets the whole position set how sharply values
separate moves, which a softmax with fixed *s* cannot do.

Both links are monotone in δ, so both rank the engine's move first, and top-1 accuracy cannot tell them apart.
Likelihood and calibration can.

## 4 Data

**Games.** Lichess standard rated games from August 2026, rapid and classical, with ratings in [1000, 2700) and at
most one game per player. Games are split 60/20/20 by connected components of the player graph, so no player appears
in two splits.

**Decisions.** A decision is eligible if it is at ply 16 or later, has at least two legal moves, and Stockfish rates
the position within ±3 pawns. Only unmodified human decisions are used.

**Values.** Stockfish 19 values *every* legal move (MultiPV equal to the number of legal moves) at fixed depth 12,
with one thread, a 64 MB hash and a fresh hash for each position, so the values do not depend on scheduling. Values
are clipped to ±10 pawns.

**Samples.** Fitting uses a seeded random sample of training games: {{ll_train_pos}} positions from
{{ll_train_games}} games. Evaluation uses whole test games in Lichess-id order, which is random:
{{ll_test_pos}} positions from {{ll_test_games}} of {{ll_test_games_total}} test games so far. Decisions are grouped
into four bands by the mover's rating.

## 5 Fitting and evaluation

**Models.** Softmax and loglog-linear, each with *s* alone (*c* = 1) or with *s* and *c*, on raw or scaled values: eight
models, each fitted separately in every Elo band.

**Maximum likelihood.** Parameters are fitted by L-BFGS-B on log-parameters from two starting points, keeping the
better optimum.

**Regan's moment fit.** For the two-parameter models we also fit Regan's way: *s* and *c* are chosen so that the
projected best-move match rate and average scaled difference (ASD) on the training decisions equal the observed ones.
Here a move counts as a best-move match if it loses nothing, so ties with the engine's move count.

**Recovery check.** On synthetic decisions drawn from each link (n = 2,500), the fit recovers the generating
parameters and prefers the true link. So the comparison can tell the links apart when they differ.

**Held-out evaluation.**

- *Fit:* mean negative log-likelihood (NLL) of the move played, compared in pairs with a percentile bootstrap that
  resamples test games ({{ll_n_boot}} resamples), since moves within a game are dependent.
- *Calibration:* observed against predicted numbers of choices in seven bins of value lost, and per-band projected
  against actual best-move rate and ASD.
- *References:* a uniform choice over legal moves, and Maia-3 (79M parameters), which sees the board but not the
  engine values.

## 6 Results

**Table 1.** Held-out mean NLL relative to softmax (*s*, *c*) on scaled values, whose NLL is {{ll_nll_sm2}} nats
(loglog-linear (*s*, *c*): {{ll_nll_ll2}}; uniform: {{ll_nll_unif}}; Maia-3: {{ll_nll_maia}}). Negative means the
model fits better than softmax (*s*, *c*).

| Model | ΔNLL [95% CI] |
|---|---|
| Loglog-linear (*s*, *c*) | {{ll_d_LL2}} {{ll_d_LL2_ci}} |
| Loglog-linear (*s*, *c*) vs softmax (*s*, *c*), raw values | {{ll_d_LL2_raw}} {{ll_d_LL2_raw_ci}} |
| Softmax (*s*) | {{ll_d_SM1}} {{ll_d_SM1_ci}} |
| Loglog-linear (*s*) | {{ll_d_LL1}} {{ll_d_LL1_ci}} |
| Softmax (*s*, *c*) on raw instead of scaled values | {{ll_d_scale}} {{ll_d_scale_ci}} |
| Loglog-linear (*s*, *c*), Regan's moment fit | {{ll_d_mom_vs_sm2}} {{ll_d_mom_vs_sm2_ci}} |
| Maia-3 79M (sees the board, not engine values) | {{ll_d_maia}} |

**Fit.** With two parameters each, the links fit equally well, on scaled and on raw values. Regan's value scaling
makes no difference to softmax ({{ll_d_scale}} {{ll_d_scale_ci}}), while the loglog link fits slightly better without
it ({{ll_d_ll_scale}} {{ll_d_ll_scale_ci}}). With one parameter each, softmax is clearly better than the loglog link, and adding *c*
helps both. The board-aware Maia-3 is far better than either value-only link, as expected.

**Table 2.** Per-band fits (two-parameter links, scaled values). ΔNLL is loglog minus softmax with a paired bootstrap
over the test games in each band. The last two columns compare actual held-out statistics with each link's projection.

{{ll_band_table}}

The likelihood difference is small in every band (at most {{ll_band_max_abs}} nats). Per band, {{ll_band_summary}}.
The actual best-move rate rises with rating, from {{ll_ev_lo}} in the lowest band to {{ll_ev_hi}} in the highest. The
fitted *s* and *c* trade off against each other, so they are better compared through these projections than one at a
time. Softmax over-projects the best-move rate in every band, and the loglog link's projection is closer
{{ll_n_ev_ll}}. For ASD it is the other way round: softmax is closer {{ll_n_asd_sm}}.

**Table 3.** Observed and predicted numbers of held-out choices by value lost (two-parameter links, scaled values).

{{ll_bins_table}}

![Fit and calibration of the two links](../figures/loglog_vs_softmax.png)

*Figure 1. Left: held-out NLL relative to softmax (s, c), with 95% CIs. Right: observed ÷ predicted number of human
choices in each value-loss bin (1 = calibrated).*

**Calibration.** Neither link is calibrated everywhere.

- The loglog link gets the best-move share right (observed ÷ predicted {{ll_best_LL2}}, against {{ll_best_SM2}} for
  softmax).
- It over-predicts losses of more than 2 pawns ({{ll_blunder_LL2}}, against {{ll_blunder_SM2}}).
- Across all seven bins softmax is the closer of the two (Pearson X² {{ll_x2_SM2}} against {{ll_x2_LL2}}). This is
  descriptive, not a test, because choices within a game are dependent.

**Fitting method.** For the loglog link, the moment fit costs {{ll_d_mom}} {{ll_d_mom_ci}} nats relative to its own
maximum-likelihood fit. For softmax it costs almost nothing ({{ll_d_mom_sm}} {{ll_d_mom_sm_ci}}).

## 7 Discussion

**Fit and calibration answer different questions.** Move-level likelihood does not separate the two-parameter links
on these data. What separates them is where each one puts its probability: the loglog link puts the right mass on the
best move and too much on large blunders, while softmax puts too little on the best move. A fair-play test compares
aggregates, such as the observed best-move match rate against the projected one, so the link matters most exactly
where likelihood cannot see it.

**Why moment fitting is nearly free for softmax.** With *c* fixed, the softmax is an exponential family:
ln p_i = −θ·δ_i^c − ln Z(θ), with θ = s^−c. At the maximum-likelihood θ, the model's expected δ^c therefore equals
the observed mean of δ^c, a moment condition close to matching ASD. The softmax likelihood fit already nearly
satisfies one of Regan's two conditions, and matching both costs it almost no likelihood. The loglog link has no such
structure, and its two criteria pull apart (Table 1).

**How much the projection matters.** As an illustration only, take a 200-move sample at the average actual best-move
rate ({{z_p}}) and treat moves as independent. The standard error of the match rate is then {{z_se}}, so softmax's
mean projection error of {{ll_ev_mae_SM2}} would move a z-score by about {{z_shift_sm}}, against {{z_shift_ll}} for the
loglog link. Regan's tests correct for dependence between moves, which changes these numbers but not the point:
a test is only as accurate as the projection it starts from.

**What is not tested.** Regan's full model replaces δ_i with a depth-adjusted value using values from several search
depths (the *h* parameter) [4]. His claim may concern that model, and his data are in-person classical games analysed
at greater depth. Our result is therefore about the link function alone.

## 8 Limitations

- **Sample size.** {{paper_coverage}}Fitting uses {{ll_train_pos}} positions from {{ll_train_games}} games and
  evaluation {{ll_test_pos}} positions from {{ll_test_games}} games. Parameters are fitted per band, not per player.
- **One engine depth.** Values come from Stockfish 19 at depth 12, a single depth, so the *h* term cannot be fitted.
- **Online games.** Lichess rapid and classical games may differ from over-the-board classical games in time use and
  care.
- **Reconstruction.** The loglog link and moment fit are implemented from Regan's published descriptions and have not
  been checked against his code.

## 9 Reproducibility

Code and generated artifacts: https://github.com/dilipna/regan-chess-research (branch `research-upgrade`).

```
.venv/Scripts/python experiments/29_all_move_values.py --split train --games 120 --workers 10
.venv/Scripts/python experiments/29_all_move_values.py --split test --workers 10
.venv/Scripts/python experiments/30_loglog_vs_softmax.py
.venv/Scripts/python experiments/31_figures_loglog.py
.venv-latent/Scripts/python scripts/report/build_paper.py --pdf
```

The link implementations are tested in `tests/test_loglog_model.py`. This document is generated from
`docs/paper/loglog_link.template.md`, and the build stops if a directional claim in the text is no longer supported
by the results.

## Acknowledgments

The author thanks Prof. Kenneth W. Regan, under whom this work was done, for weekly research meetings over two semesters.

## References

1. K. W. Regan and G. M. Haworth. Intrinsic chess ratings. *AAAI*, 2011.
2. K. W. Regan, T. Biswas and J. Zhou. Human and computer preferences at chess. *MPREF Workshop at AAAI*, 2014.
3. T. Biswas and K. W. Regan. Measuring level-K reasoning, satisficing, and human error in game-play data.
   *ICMLA*, pp. 941–947, 2015.
4. K. W. Regan. Chess research talk slides, April 2026. https://cse.buffalo.edu/~regan/Talks/ChessResearchApr2026np.pdf
5. R. D. Luce. *Individual Choice Behavior: A Theoretical Analysis.* Wiley, 1959.
6. D. McFadden. Conditional logit analysis of qualitative choice behavior. In P. Zarembka (ed.), *Frontiers in
   Econometrics*, Academic Press, 1974.
7. R. D. McKelvey and T. R. Palfrey. Quantal response equilibria for normal form games. *Games and Economic Behavior*
   10(1):6–38, 1995.
8. A. Anderson, J. Kleinberg and S. Mullainathan. Assessing human error against a benchmark of perfection. *KDD*,
   2016.
9. R. McIlroy-Young, S. Sen, J. Kleinberg and A. Anderson. Aligning superhuman AI with human behavior: chess as a
   model system. *KDD*, 2020.
10. Monroe et al. Maia-3 / Chessformer. *ICLR*, 2026.
