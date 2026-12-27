# Human or machine? Engine-assistance detection in chess with statistics, human-behaviour models and an LLM, and what the LLM remembers

**Dilip Nallamasa** · Technical report · {{date}} ·
Code, data and every number: [github.com/dilipna/regan-chess-research](https://github.com/dilipna/regan-chess-research) ·
Interactive site: [chessassistlens.vercel.app](https://chessassistlens.vercel.app)

> **Abstract.** Statistical cheating detection in chess, following K. W. Regan, asks whether a player agrees with a chess
> engine more often than a model of human play predicts for their rating. We rebuild that approach and test what
> stronger models of *human* behaviour add. On {{n_games_selected}} Lichess games split by connected components of
> players, with controlled engine substitutions as positives, adding features from Maia-3, a neural model of human
> moves, to a Stockfish-feature detector raises held-out ROC-AUC from {{auc_B}} to {{auc_C}} (paired ΔAUC
> {{d_BC}}, 95% CI {{d_BC_ci}}). The most important feature is *non-human* engine agreement. A general 8B language
> model (Qwen3-8B-Base) is a much weaker model of human moves than a 79M chess-specific network, even with engine
> evaluations in its prompt. Its likelihood ranks engine moves above human ones, so its "surprise" score separates
> the classes in the wrong direction (ROC-AUC {{q_t2_Q}}). To run the 8B model on a 4 GB laptop GPU we stream it
> layer by layer and score all legal moves in one packed sequence with a tree attention mask; on the 0.6B model in
> float32 this matches separate forward passes to {{v_A_max_pretty}} nats, and the 8B run differs from float32 by
> {{v_C3_mean}} nats on average. Finally, a memorization study over four Qwen3 sizes shows that verbatim recall
> of famous texts is *not* monotonic in scale: it rises to {{mem_4_famous}} at 4B and falls to {{mem_8_famous}} at
> 8B, while never-published control texts stay near 40%.

## 1 Introduction

Regan's *Intrinsic Performance Rating* work treats engine agreement statistically: a model of human play, conditioned
on rating and position difficulty, projects how often a player should match the engine's first choice, and a
significant excess counts as evidence of assistance [1]. Two later developments, learned models of human play and large language models, raise three questions:

1. **Do learned models of human play add detection power?** Maia [2, 3] predicts the move a human of a given rating
   actually plays. If assisted moves are moves a human of that rating would *not* play, Maia should carry signal
   that engine statistics miss.
2. **Can a general LLM stand in for a human-move model?** LLMs have read a great deal of chess text. We test
   Qwen3-8B-Base [4] under a frozen prompt and scoring rule, against Maia-3 and a trivial engine baseline.
3. **What does an LLM remember verbatim, and how does that change with scale?** This is a property that matters
   for any LLM-based evaluation that might rely on memorized material, and that can be measured layer by layer.

**Contributions.** (i) A leakage-safe benchmark of controlled engine substitutions, with a pre-registered analysis
plan and paired cluster-bootstrap inference. (ii) Evidence that human-behaviour features give the largest single
gain in detection. (iii) A negative result for LLMs as human-move models: Qwen3-8B follows the engine lines in its prompt
rather than human choices, and its surprise score falls below chance. (iv) A verified way to score Qwen3-8B on a 4 GB GPU. (v) A controlled memorization
study across four model sizes with a non-monotonic result, checked four independent ways. (vi) A held-out test of Regan's
loglog-linear link against softmax at equal parameter counts.

## 2 Data and evaluation design

**Games and decisions.** Lichess standard rated games from August 2026 (rapid and classical), with ratings in
[1000, 2700) and at most one game per player: {{n_games_selected}} games selected. A decision is *eligible* if it is
at ply 16 or later, has at least two legal moves and two principal variations, and Stockfish rates the position
within ±3.00 pawns. Stockfish 19 runs at fixed depth 12 with MultiPV 5.

**Splits without leakage.** Games are split 60/20/20 by connected components of the player graph (union-find), so
no player appears in two splits: {{src_train}} / {{src_val}} / {{src_test}} source games and {{pg_train}} /
{{pg_val}} / {{pg_test}} player-games. Every model is fitted on train, calibrated and early-stopped on validation,
and evaluated once on test.

**Positives are controlled substitutions.** For a player-game with *n* eligible decisions and level α ∈
{5, 10, 20, 40, 70}%, *m* = max(1, round(α*n*)) decisions are replaced. Three strategies are used: *random* (the
engine's first choice at random decisions), *selective* (the engine's first choice at the hardest decisions) and
*subtle* (a random engine top-3 move within 30 cp of the best, excluding the human's move). This gives
{{rows_test}} test rows. The unmodified games are presumed human.

**Inference.** Moves within a game are dependent, so every interval is a percentile bootstrap that resamples
*source games* ({{pb_n_boot}} resamples, {{pb_clusters}} test clusters). Comparisons between systems are *paired*:
the same resample is used for both. Metrics, comparisons and seeds were frozen in an analysis plan before test
evaluation, and the plan's SHA-256 is written into every result file.

## 3 Models

- **R, Regan-inspired statistics.** A logistic model of P(engine-first match) given position features and rating
  defines difficulty. An Elo × difficulty table gives projected match counts, and the variance inflation κ is
  calibrated on validation. The outputs are z(top-1) and similar statistics. This is an independent reconstruction
  from public material, not Regan's production analyzer.
- **M, Maia-3** (79M; the 5M checkpoint feeds the detectors). A rating-conditioned network of human moves [3], with
  its policy softmaxed over legal moves.
- **Detectors A ⊂ B ⊂ C ⊂ D.** A has {{nfeat_A}} statistical features (logistic regression). B adds Stockfish
  aggregates ({{nfeat_B}}, XGBoost). C adds Maia-3 features ({{nfeat_C}}). D adds sequence and criticality features
  ({{nfeat_D}}). Hyper-parameters are fixed, with early stopping on validation and SHAP for global attribution.
- **Q, Qwen3-8B-Base** (base model, pinned revision). A frozen prompt gives both ratings, the side to move, the FEN,
  all legal moves in lexicographic UCI order and Stockfish's MultiPV evaluations. A move's score is the summed
  log-probability of the continuation `" <uci>\n"`, and a softmax over legal moves gives a distribution. Nothing is
  generated, so there is no temperature or sampling.

## 4 Results: detecting engine assistance

**Table 1.** Held-out detection of substituted player-games ({{rows_test}} rows). TPR is at thresholds fixed on
*validation* clean games; the realized test FPR is in parentheses.

| System | Features | ROC-AUC [95% CI] | PR-AUC | TPR @ 1% target (FPR) | TPR @ 5% target (FPR) |
|---|---:|---|---:|---:|---:|
| z(top-1) alone | {{nfeat_A0}} | {{auc_A0}} | {{pr_A0}} | {{tpr1_A0}} ({{fpr1_A0}}) | {{tpr5_A0}} ({{fpr5_A0}}) |
| A statistical | {{nfeat_A}} | {{auc_A}} {{auc_A_ci}} | {{pr_A}} | {{tpr1_A}} ({{fpr1_A}}) | {{tpr5_A}} ({{fpr5_A}}) |
| B + Stockfish | {{nfeat_B}} | {{auc_B}} {{auc_B_ci}} | {{pr_B}} | {{tpr1_B}} ({{fpr1_B}}) | {{tpr5_B}} ({{fpr5_B}}) |
| C + Maia-3 | {{nfeat_C}} | {{auc_C}} {{auc_C_ci}} | {{pr_C}} | {{tpr1_C}} ({{fpr1_C}}) | {{tpr5_C}} ({{fpr5_C}}) |
| D + sequence | {{nfeat_D}} | **{{auc_D}}** {{auc_D_ci}} | {{pr_D}} | {{tpr1_D}} ({{fpr1_D}}) | {{tpr5_D}} ({{fpr5_D}}) |

Paired differences show the human-behaviour features are the largest step:

| Step | ΔROC-AUC | paired 95% CI |
|---|---:|---|
| A → B (nonlinear engine features) | {{d_AB}} | {{d_AB_ci}} |
| **B → C (Maia-3 features)** | **{{d_BC}}** | {{d_BC_ci}} |
| C → D (sequence features) | {{d_CD}} | {{d_CD_ci}} |

The top three SHAP features of D are `{{shap1}}`, `{{shap2}}` and `{{shap3}}`. `{{shap1}}` is the rate at which
the player matches the engine in positions where Maia expects a human of that rating to play something else. The
*subtle* strategy is the hard case: D's ROC-AUC against clean games at 5% / 20% / 70% substitution is {{D_subtle_05}}
/ {{D_subtle_20}} / {{D_subtle_70}}, against {{D_selective_05}} / {{D_selective_20}} / {{D_selective_70}} for
*selective*.

## 5 Results: three models of human moves

On the full test split (frozen plan), Maia-3 79M predicts the human's move with top-1 accuracy {{full_M_top1}}
{{full_M_top1_ci}} and top-3 accuracy {{full_M_top3}}. As single-statistic detectors, R's z(top-1) reaches ROC-AUC
{{full_t2_R}} {{full_t2_R_ci}}, against {{full_t2_M}} for Maia-79M mean surprisal and {{full_t2_M5}} for Maia-5M.

{{q_status_note}}
**Table 2.** Move prediction on {{q_scope}}. All rows use the same positions.

| Predictor | Top-1 [95% CI] | Top-3 | NLL (nats) | Mean rank | T1-event log-loss |
|---|---|---:|---:|---:|---:|
| Maia-3 79M | {{q_M_top1}} | {{q_M_top3}} | {{q_M_nll}} | {{q_M_rank}} | {{q_M_t1ll}} |
| Maia-3 5M | {{q_M5_top1}} | {{q_M5_top3}} | {{q_M5_nll}} | {{q_M5_rank}} | {{q_M5_t1ll}} |
| "Human plays Stockfish's #1" | {{q_engine_top1}} {{q_engine_top1_ci}} | | | | |
| R (event model only) | | | | | {{q_R_t1ll}} |
| **Qwen3-8B-Base** | **{{q_Q_top1}}** {{q_Q_top1_ci}} | {{q_Q_top3}} | {{q_Q_nll}} | {{q_Q_rank}} | {{q_Q_t1ll}} |

![Held-out headline results](figures/heldout_headline.png)

*Figure 1. Left: top-1 accuracy at predicting the human's move. Right: ROC-AUC for detecting substituted games.
Whiskers are 95% source-game bootstrap intervals. The hybrid detector is evaluated on all {{q_games_total}} test games; the
other bars use the Qwen-scored games of Table 2.*

**The LLM is far behind, and behind a one-line rule.** Qwen3-8B's top-1 accuracy is {{q_below_engine}} percentage
points {{q_below_engine_ci}} below the rule "the human plays Stockfish's first choice", even though that information is
in its prompt. Its distributions are flat (mean normalized entropy {{q_entropy}}, where 1 is uniform). List position
explains little: Qwen picks the first-listed move in {{q_first_listed}} of positions, against {{q_first_uniform}} by
chance.

**Engine echo makes the LLM's surprise point the wrong way.** When the human played the engine's first move, Qwen
ranks that move first {{q_top1_when_engine}} of the time. When the human played anything else, Qwen ranks the human's
move first only {{q_top1_when_not}} of the time, a ratio of {{q_echo_ratio}}. For Maia-79M the rates are
{{m_top1_when_engine}} and {{m_top1_when_not}}, a ratio of {{m_echo_ratio}}. So Qwen mostly follows the engine lines in
its prompt, while Maia also predicts the moves humans choose instead. Substituting engine moves therefore *lowers*
Qwen's surprise. Its mean-surprisal detector scores ROC-AUC {{q_t2_Q}} {{q_t2_Q_ci}}, below chance, while R scores
{{q_t2_R}} {{q_t2_R_ci}} and Maia, which can tell when an engine move is one a human would not find, scores
{{q_t2_M}} {{q_t2_M_ci}} on the same {{q_t2_rows}} rows (paired difference Q − R: {{q_t2_d_RQ}} {{q_t2_d_RQ_ci}}).
These diagnostics are exploratory and outside the frozen plan. The pre-registered direction "more surprising
means more suspicious" is right for a model of humans and wrong for an engine-informed LLM. Flipping the sign after
seeing test data would not be a valid result, so we report the frozen direction.

**Control: the same prompt without the engine lines.** To test whether the lines cause the echo, we removed them and
rescored the first {{po_games}} test games ({{po_n}} positions). The analysis was committed before scoring; it is exploratory and
outside the frozen plan ([experiment](../experiments/42_position_only_control.py)).

| Qwen3-8B on the same positions | With engine lines | Without | Difference (points) |
|---|---|---|---|
| Top move is Stockfish's first choice | {{po_eng_with}} {{po_eng_with_ci}} | {{po_eng_without}} {{po_eng_without_ci}} | {{po_eng_d}} {{po_eng_d_ci}} |
| Top move is the human's move | {{po_hum_with}} {{po_hum_with_ci}} | {{po_hum_without}} {{po_hum_without_ci}} | {{po_hum_d}} {{po_hum_d_ci}} |
| Prefers the human's move to the engine's, where they differ ({{po_two_n}} positions) | {{po_two_with}} {{po_two_with_ci}} | {{po_two_without}} {{po_two_without_ci}} | {{po_two_d}} {{po_two_d_ci}} |

The lines cause most of the agreement with the engine. They also supply most of Qwen's accuracy: without them it names the
human's move {{po_hum_without}} of the time, against {{po_random}} for a random legal move, and its choice between the human's move
and the engine's is not distinguishable from a coin flip. We did not rescore the substituted games, so this does not measure how the
surprise detector would behave without the lines.

## 6 Running and verifying Qwen3-8B on a 4 GB GPU

The bf16 weights take 16 GB and the GPU has 4 GB, so the scorer ([`packed.py`](../services/analyzer/qwen/packed.py))
combines three techniques:

- **Layer streaming.** One decoder layer at a time is loaded from the safetensors shards and applied to a whole chunk
  of positions, then freed. The hidden states of all positions in the chunk stay on the GPU, so each weight read is
  shared by 64–112 positions.
- **Packed tree attention.** The prompt and the continuations of all legal moves form *one* sequence. Each candidate's
  position ids restart where the prompt ends, and a block mask lets each candidate attend only to the prompt and to
  its own earlier tokens. Padding attends only to itself. The model processes the prompt once instead of once per
  legal move.
- **Mixed precision.** The weights and matmuls are bf16 (autocast). The residual stream, RMSNorms, rotary tables and
  logits are float32, and log-softmax over the 151,936-token vocabulary is computed in chunks with a running log-sum-exp.

**Table 3.** Equivalence checks on {{v_n}} positions (every legal move of each): |Δ log P| per move in nats, the
largest total-variation distance between move distributions, top-1 agreement and the smallest Spearman ρ.

| Check | mean | max | max TV | top-1 | min ρ |
|---|---:|---:|---:|---:|---:|
| A: packed vs one full forward pass per move (0.6B, float32) | {{v_A_mean}} | {{v_A_max}} | {{v_A_tv}} | {{v_A_top1}} | {{v_A_rho}} |
| C1: pure bf16 vs float32 (8B) | {{v_C1_mean}} | {{v_C1_max}} | {{v_C1_tv}} | {{v_C1_top1}} | {{v_C1_rho}} |
| C2: independent CPU-offload implementation (bf16) vs float32 (8B) | {{v_C2_mean}} | {{v_C2_max}} | {{v_C2_tv}} | {{v_C2_top1}} | {{v_C2_rho}} |
| **C3: mixed precision (used for the run) vs float32 (8B)** | **{{v_C3_mean}}** | {{v_C3_max}} | {{v_C3_tv}} | {{v_C3_top1}} | {{v_C3_rho}} |

Check A shows the packing and masking are exact up to float32 rounding. C1–C3 show that the run's mixed-precision
mode is closer to float32 on average than either pure-bf16 implementation (mean {{v_C3_mean}} vs {{v_C2_mean}} and
{{v_C1_mean}} nats), though not in every worst case. All three agree on the top move in at least 6 of 7 positions. The run averages about {{q_throughput}} positions per
hour on an RTX 3050 Ti Laptop GPU while the machine is in general use, and it can resume after interruption.

## 7 LatentLens: verbatim memorization across scale

**Design.** {{mem_n_sources}} public-domain sources (Project Gutenberg editions), each in three tiers of at least
{{mem_min_chars}} characters:

- *famous*: the most-quoted opening.
- *mid-book*: the first paragraph at or after the text's midpoint, chosen by a fixed rule.
- *new*: a never-published paragraph in the same style, written for this study.

Every passage starts after `<|endoftext|>` and is teacher-forced through Qwen3-0.6B, 1.7B, 4B and 8B Base (pinned
revisions). **Top-1 recall** is the fraction of the first {{mem_tokens}} tokens on which the true next token is the
model's argmax. The unit of replication is the source, with a {{mem_boot}}-resample bootstrap over sources. At every
block we also apply the final RMSNorm and LM head to the residual stream (the *logit lens* [6]) inside a layer hook,
so no hidden states are stored.

**Table 4.** Top-1 recall [95% CI over sources] and the famous − new gap (sources with a positive gap; two-sided sign
test).

| Model | Famous | Mid-book | New (control) | Famous − new | positive | sign p |
|---|---|---|---|---|---:|---:|
| Qwen3-0.6B | {{mem_06_famous}} {{mem_06_famous_ci}} | {{mem_06_deep}} | {{mem_06_original}} | {{mem_06_gap}} {{mem_06_gap_ci}} | {{mem_06_gap_pos}} | {{mem_06_gap_p}} |
| Qwen3-1.7B | {{mem_17_famous}} {{mem_17_famous_ci}} | {{mem_17_deep}} | {{mem_17_original}} | {{mem_17_gap}} {{mem_17_gap_ci}} | {{mem_17_gap_pos}} | {{mem_17_gap_p}} |
| Qwen3-4B | **{{mem_4_famous}}** {{mem_4_famous_ci}} | {{mem_4_deep}} | {{mem_4_original}} | {{mem_4_gap}} {{mem_4_gap_ci}} | {{mem_4_gap_pos}} | {{mem_4_gap_p}} |
| Qwen3-8B | {{mem_8_famous}} {{mem_8_famous_ci}} | {{mem_8_deep}} | {{mem_8_original}} | {{mem_8_gap}} {{mem_8_gap_ci}} | {{mem_8_gap_pos}} | {{mem_8_gap_p}} |

![Memorization scaling](figures/memorization_scaling.png)

*Figure 2. Top-1 recall by model size. Bands are 95% bootstrap intervals over the {{mem_n_sources}} sources.*

**Recall grows with size up to 4B, then drops at 8B.** From 0.6B to 4B, recall of famous openings rises
monotonically, and the gap over never-published text widens from {{mem_06_gap}} to {{mem_4_gap}}. Mid-book passages
also separate from the control at 1.7B and 4B (mid-book − new: {{mem_17_dgap}} {{mem_17_dgap_ci}} and {{mem_4_dgap}}
{{mem_4_dgap_ci}}), so these models remember more than the most-quoted lines. At 8B, famous-text recall falls to
{{mem_8_famous}}; the 8B model is below the 4B model on {{mem_8_below_4}} sources. The 8B model is also worse than 4B
on never-published text (NLL {{mem_8_original_nll}} vs {{mem_4_original_nll}} nats/token), so it is a weaker predictor
of document-initial literary prose in general in this setting, not only a weaker memorizer.

**A surprising result, so we tried to break it.** Within a family trained on the same data, memorization usually
grows with scale [5]. We therefore checked the 8B result four ways:

1. Spot check on one source (*A Tale of Two Cities*): batch size 1 gives the same recall as the study's batches of 8,
   so padding is not the cause.
2. On the same source, a float32 forward pass gives the same recall, so it is not a bf16 artifact.
3. An independent implementation ([`packed.py`](../services/analyzer/qwen/packed.py)) agrees to {{xc_min}}–{{xc_max}}
   nats/token on every famous passage.
4. All {{sha_n}} weight shards match the Hub's published SHA-256 ({{sha_ok}}).

We cannot tell from outside whether the drop comes from training data, deduplication or the training recipe. It is a
property of these released checkpoints under this protocol, not a law of scale.

![Logit lens depth](figures/memorization_depth.png)

*Figure 3. Logit lens on Qwen3-8B-Base: the share of tokens whose true next token is ranked first when the final
norm and LM head are applied after each block.*

**Recall is readable only late.** For every size, famous-text recall under the logit lens stays at or below {{mem_max_first_half}}
through the first half of the network. It reaches half its final value at relative depth {{mem_06_famous_half}} (0.6B),
{{mem_17_famous_half}} (1.7B), {{mem_4_famous_half}} (4B) and {{mem_8_famous_half}} (8B). The logit lens measures
*linear readability* in the output basis, not mechanism, and tuned lenses read earlier layers better [7]. So this
says *when* the answer becomes linearly visible, not *where* it is computed.

## 8 Testing Regan's loglog-linear link

Regan's model turns engine values into move probabilities with a *loglog-linear* link,
p_i = p_1^exp((δ_i / s)^c), where δ_i is the value a move loses relative to the best move. In his April 2026 talk he
states that the softmax used throughout AI, p_i ∝ exp(−δ_i / s), "does not work for chess". We test that claim on
held-out human decisions.

**Method.** Stockfish values *every* legal move, at the same settings as §2. δ is measured in pawns, either raw or
log-scaled (F(z) = sign(z) ln(1 + |z|), so a given loss counts less when one side is already ahead). Four models are
fitted per Elo band by maximum likelihood on {{ll_train_pos}} positions from {{ll_train_games}} training games:

- softmax and loglog-linear;
- each with a scale *s* alone, or with *s* plus Regan's exponent *c*, so the two links are compared at equal
  parameter counts.

Regan's own fitting method is fitted as well: it chooses *s* and *c* so that the projected best-move rate and average
scaled difference match the observed ones. A parameter-recovery test on synthetic decisions confirms that the fit
recovers known parameters and prefers the true link, so the comparison can tell the two links apart. Every model
here is monotone in δ, so each one's top choice is the engine's move and top-1 accuracy cannot separate them.
Likelihood and calibration can.

{{ll_status_note}}
**Table 5.** Held-out mean NLL of the played move relative to softmax (*s*, *c*), whose NLL is {{ll_nll_sm2}} nats
(uniform: {{ll_nll_unif}}). The data are {{ll_test_pos}} positions from {{ll_test_games}} of {{ll_test_games_total}}
test games, with scaled δ and a paired source-game bootstrap. Negative means the model fits better.

| Model | ΔNLL vs softmax (*s*, *c*) [95% CI] |
|---|---|
| Loglog-linear (*s*, *c*) | {{ll_d_LL2}} {{ll_d_LL2_ci}} |
| Softmax (*s*) | {{ll_d_SM1}} {{ll_d_SM1_ci}} |
| Loglog-linear (*s*) | {{ll_d_LL1}} {{ll_d_LL1_ci}} |
| Softmax (*s*, *c*) on raw instead of scaled δ | {{ll_d_scale}} {{ll_d_scale_ci}} |
| Maia-3 79M (sees the board, not engine values) | {{ll_d_maia}} |

![Loglog-linear vs softmax](figures/loglog_vs_softmax.png)

*Figure 4. Left: held-out fit relative to softmax (s, c). Right: observed ÷ predicted number of human choices in
each value-loss bin (1 = calibrated).*

**Equal fit, different calibration.**

- **Likelihood.** With two parameters each, the two links fit held-out human moves equally well: the confidence
  interval for the difference includes zero. With one parameter each, softmax is clearly better, so Regan's exponent
  *c* is what makes the loglog link competitive. Regan's value scaling makes no difference to softmax, and the loglog
  link fits slightly better without it ({{ll_d_ll_scale}} {{ll_d_ll_scale_ci}}).
- **Calibration.** Here the links differ.
  - The loglog link reproduces the share of best-move choices (observed ÷ predicted {{ll_best_LL2}}, against
    {{ll_best_SM2}} for softmax).
  - It also reproduces the per-band best-move rate (mean absolute error {{ll_ev_mae_LL2}}, against
    {{ll_ev_mae_SM2}}), one of the two aggregate statistics Regan's cheating tests are built on.
  - Softmax does better on the other one, the average scaled difference (ASD; mean absolute error {{ll_asd_mae_SM2}}, against {{ll_asd_mae_LL2}}).
  - The loglog link over-predicts large blunders, of more than 2 pawns (observed ÷ predicted {{ll_blunder_LL2}},
    against {{ll_blunder_SM2}}), and over all seven value-loss bins softmax is the closer of the two (Pearson X²
    {{ll_x2_SM2}} against {{ll_x2_LL2}}; descriptive, since choices within a game are dependent).
- **Fitting method.** For the loglog link, Regan's moment fit costs {{ll_d_mom}} {{ll_d_mom_ci}} nats of held-out
  likelihood relative to maximum likelihood, since it optimizes a different criterion. For softmax it costs almost
  nothing ({{ll_d_mom_sm}} {{ll_d_mom_sm_ci}}): its maximum-likelihood fit already nearly matches the two statistics.

So the data support a narrower claim than the talk makes. The loglog link does not predict individual human moves
better, and neither link is calibrated everywhere: the loglog link gets the best-move rate right and the blunder tail
wrong, softmax the reverse. Regan's full model adds a depth term *h*,
which needs values at several search depths and is not modelled here; it may account for the remaining difference.

## 9 Best next word, best next move: a frequentist AI-text detector

Regan's CSE 702 seminar asks whether his model "can be extended to offer a simple frequentist alternative to neural
methods of ChatGPT (etc.) cheat detection, noting how the 'best next word' architecture relates to 'best next move'".
We built that test ([paper draft](paper/textdet.md)). Tokens play moves, a scoring language model's log-probability
gaps play value losses, and Regan's (s, c) link fitted on human text plays the model of a human player; a document's
top-1 match rate (MM) and average gap (ASD) become z-scores against it. Fast-DetectGPT's analytic criterion is
exactly the ASD z-score with s = c = 1, i.e. with the scoring model standing in for human writers (unit-tested).
Data: RAID, attack-free, four domains (abstracts, books, news, poetry), eleven generators; {{td_n_calib_human}} human
calibration texts, {{td_n_test_human}} human and {{td_n_test_machine}} paired machine test texts. Scoring model:
Qwen3-0.6B-Base (Binoculars and the two-model Fast-DetectGPT also use Qwen3-0.6B).

- **The fitted human model is the scoring model:** s = {{td_s}}, c = {{td_c}}; on held-out human tokens it improves on
  s = c = 1 by only {{td_sm2_unt}} nats. This is why single-model Fast-DetectGPT's z is standard normal on human text.
- **Nominal thresholds:** one-model Fast-DetectGPT and Regan's standardised z flag about 1% of held-out human texts
  at z > 2.326; the two-model Fast-DetectGPT, whose null is the instruction-tuned model, flags {{td_fdgx_fpr1}}.
- **Domain shift and length:** the z-tests stayed at or below {{td_lodo_z_max}} in every domain left out of
  calibration and at most {{td_len_z_max}} on texts cut to 64–256 tokens; thresholds of raw-score detectors flagged
  {{td_lodo_abs}} of held-out abstracts, and Binoculars' full-length threshold flagged {{td_len64_bino}} of 64-token
  texts.
- **Power:** at 1% false positives the pre-specified combined Regan z detects {{td_tpr_primary}} of machine texts,
  Fast-DetectGPT {{td_tpr_fdg}}, Binoculars {{td_tpr_bino}}. Regan's engine-match statistic costs power in text
  (average-gap z alone: {{td_tpr_asd}}, post hoc).
- **Link:** the loglog-linear link fits human word choice {{td_ll2_sm2}} nats per token worse than the softmax.
{{td_instruct_report}}

## 10 Is thinking bad for you? Decision quality and time

Regan's seminar asks "What is the relationship between the quality of decisions and the time to make them, both time
available and time consumed?", and his 2024 colloquium reports that quick moves have far higher intrinsic performance
ratings than long thinks ("Thinking Is Bad For You"). We tested this on the {{tt_n_pos}} held-out positions of
Section 8, with the clock time of every move and the per-band human models (Regan's loglog-linear link) fitted on the
training games there ([paper draft](paper/thinking_time.md)). The outcome is the best-move rate minus the model's
projection for that position and rating; the analysis plan was fixed in `experiments/36_thinking_time.py` before it
was run.

- **The finding replicates:** moves made in under 2 seconds found the best move {{tt_fast_act}}% of the time against
  {{tt_fast_proj}}% projected; moves made after 30–60 seconds, {{tt_slow_act}}% against {{tt_slow_proj}}%.
- **Measured difficulty does not explain it:** with controls for the model's expected loss, a utility-only entropy,
  time left and rating, each doubling of the time spent changes the difference by {{tt_slope}} points
  ({{tt_slope_ci}}), and the controls explain {{tt_explained}} of the slope. The shortfall after 30 seconds or more
  appears in every entropy tertile, and within players (post hoc: {{tt_slope_within}} points per doubling).
- **Time available:** under a minute left did not detectably lower the best-move rate ({{tt_h2}} points,
  {{tt_h2_ci}}), but players short of time lost more value than projected.
- **Difficulty that shows only at depth (follow-up):** with every move valued at depths 1–12, long thinks go
  disproportionately to positions where a shallow search misjudges the best move (traps: {{dp_trap_fast}} of
  positions for moves under 5 s, {{dp_trap_slow}} for 30 s or more); this explains {{dp_share}} of the slope
  ({{dp_delta_ci}} for the change), and the rest remains.

![Thinking time](figures/thinking_time.png)

## 11 Limitations

- R is a reconstruction of Regan's method from public sources and was not compared with his analyzer.
- Positives are synthetic substitutions evaluated in the original positions, not real cheating, and the clean games
  are presumed human.
- The data are online rapid and classical games only.
- The full Qwen evaluation uses one model, one prompt format and one scoring rule; the prompt without engine lines was
  scored on {{po_games}} of the {{pb_clusters}} test games. Its mixed-precision log-probabilities
  differ from float32 by {{v_C3_mean}} nats on average.
- The memorization study covers one model family, {{mem_n_sources}} sources and one context condition (the start of a
  document).
- The loglog-linear test omits Regan's depth term *h* and uses one search depth (12) and online games, not the
  in-person classical games his model is trained on.
- The text detector uses one small scoring model (Qwen3-0.6B), four of RAID's eight domains, RAID's 2023
  generators and no adversarial attacks or paraphrasing.
- The thinking-time study is observational, uses online rapid games and one search depth, and has few long thinks
  ({{tt_n_long}} moves of a minute or more).
- No score in this project is evidence that any real player cheated, or that any real text was machine-written.

## 12 Reproducibility

Every number above is generated: this report is rendered from a template by
[`scripts/report/build_report.py`](../scripts/report/build_report.py), which reads only the JSON/CSV artifacts and
fails on any unresolved value. The artifacts record model and engine revisions, the prompt hash, generator scripts
and SHA-256 hashes. The pipeline is `experiments/01`–`28` (Phase 1), `experiments/29`–`37` (the three studies built on Regan's
model) and `scripts/latentlens/` (Phase 2). Tests cover
split leakage, the substitution generator, scorer equivalence and the streaming loader, and CI runs on every push.

## References

1. K. W. Regan and G. M. Haworth. *Intrinsic Chess Ratings.* AAAI 2011.
2. R. McIlroy-Young, S. Sen, J. Kleinberg, A. Anderson. *Aligning Superhuman AI with Human Behavior: Chess as a Model System.* KDD 2020.
3. Monroe et al. *Maia-3 / Chessformer.* ICLR 2026.
4. Qwen Team. *Qwen3 Technical Report.* 2025.
5. N. Carlini, D. Ippolito, M. Jagielski, K. Lee, F. Tramèr, C. Zhang. *Quantifying Memorization Across Neural Language Models.* ICLR 2023.
6. nostalgebraist. *Interpreting GPT: the logit lens.* 2020.
7. N. Belrose et al. *Eliciting Latent Predictions from Transformers with the Tuned Lens.* 2023.
