# How much can a careful chess cheater hide? Specification fixed before data collection

Written 2026-12-27, before any confirmatory game was downloaded or scored. Changes after this point are listed
under "Deviations" with the reason. The pilot (321 games, `../pilot*.py`) is exploratory and is not part of the
results.

## Why the earlier plan was replaced
`../PLAN.md` proposed 20 games per player from the local Lichess file. That file covers only the first 12 hours of
1 August 2026, so every player's games would come from one day and "fixed strength" could not be told apart from
"that day's form". Games are now downloaded per player and spread over at least 10 different days.

## Questions
1. (Primary) Against a human model at their rating, how large is a player's deviation in move quality that
   persists across days, and what detection floor does it imply for a detector that knows only the rating?
2. How many games does detection take for a given value gain, with and without the player's own history?
3. Which test works best against which cheating style?
4. (Validation) Do accounts that Lichess has since flagged score higher than the rest?

## Data
- Sampling frame: players with at least 5 eligible games in the local file (1 August 2026, 00:00-12:05 UTC), no bots.
- Eligible game: rated standard rapid or classical (base + 40 x increment >= 480 s), Normal or Time forfeit,
  both ratings 1000-2699, neither side a bot, at least 17 plies, not in the earlier study's 2,400 games.
- Account status from `POST /api/users` on 2026-12-27: flagged (`tosViolation`), closed (`disabled`, excluded) or other.
- Games: each candidate's games from 1 June to 1 August 2026 (UTC, inclusive) from the public export, at most the
  200 most recent.
- A candidate qualifies with at least 10 days that each hold at least 2 eligible games. 10 such days and 2 games per
  day are drawn with a per-player seed (20 games).
- Candidates are processed in one seeded random order. Honest group: the first 500 qualifying unflagged players.
  Flagged group: the first 100 qualifying flagged players, or all if fewer.

## Positions and engine
- The player's own moves at ply index 16 to 159 with at least 2 legal moves.
- Skipped if a depth-8 search puts the position beyond +/-500 cp; scored if the depth-10 best move is within +/-300 cp.
- Stockfish 19, 1 thread, 16 MB hash, fresh hash per position, every legal move at depth 10.
  A fixed 5% of positions (by hash of the position id) is repeated at depth 12.
- Move value w = 1 / (1 + exp(-0.00368208 * cp)) from the side to move.

## Human model
Maia-3 79M (pinned revision) at the player's and opponent's ratings, with 8 positions of history, then calibrated:
H(m) proportional to Maia(m)^beta * exp(kappa * w(m)), with log beta = a0 + a1 r + a2 c and kappa = b0 + b1 r + b2 c,
r = (rating - 1800) / 400, c = ln((start + 40 inc) / 600), where start is the player's own first clock reading
(an arena "berserk" halves it). Fitted by maximum likelihood on the honest group,
5 folds split by player. The flagged group uses the fit on all honest players.

## Statistics
Per player-game: T = sum(w_played - E_H w), V = sum Var_H w, n = scored moves. The overall honest mean of
w_played - E_H w is removed from T.

Variance components (per move), honest group:
- persistent: sigma_u^2 = sum T_g T_h / sum n_g n_h over pairs of one player's games on DIFFERENT days
- same-day pairs estimate sigma_u^2 + sigma_day^2
- sum (T_g^2 - V_g) / sum n_g^2 estimates sigma_u^2 + sigma_day^2 + sigma_game^2
95% intervals: percentile bootstrap over players, 10,000 draws. Test of sigma_u^2 > 0: 10,000 permutations of
whole player-games among players within strata of rating (200 points) and time class (rapid, classical).
Negative estimates are reported as they are and set to zero inside formulas.

Decision rule: if the 95% interval for sigma_u^2 includes zero, report no floor and give the upper limit.

Floor and games needed, at false-accusation level alpha (z = 4.265 for 1 in 100,000; also 3.09):
- floor = z * sigma_u (win probability per move)
- games for median detection of a gain delta, 2 games per day:
  G = z^2 (v/n + 2 sigma_day^2 + sigma_game^2) / (delta^2 - z^2 sigma_u^2), infinite at or below the floor;
  v = mean Var_H per move, n = mean scored moves per game.
The normal tail at 1 in 100,000 is an assumption and will be labelled as one.

Rating points: slope of each honest player's mean loss (w_best - w_played) on mean rating, weighted by moves
(player bootstrap). A gain delta equals delta / (-slope) points of move quality.

## Secondary analyses
- S1 Simulated cheaters on the honest players' real positions, at gains of 50, 100, 200 and 400 points:
  (a) exponential tilt of H, the least detectable for its gain; (b) engine's best move with a fixed probability;
  (c) engine's best move only where the expected human loss E_H[w_best - w] exceeds a threshold.
  Plus (d) "human-like engine": calibrated Maia at rating + 200 and + 400, at whatever gain that gives.
  Report share of moves changed, KL divergence per move and power.
- S2 Tests compared at empirical false-flag rates of 1% and 5% (thresholds from honest players' real games), for
  4, 10 and 20 games (whole days drawn within player): value score; engine-match score against H; average loss
  against rating-band norms without a position model; likelihood ratio for the known cheater (an upper bound).
- S3 Player history: first 5 days estimate the player's shrunken offset, last 5 days are tested.
- S4 Clock: add ln((clock before move + 1) / (base + 1)) to beta and kappa; re-estimate the components.
- S5 Sensitivity: uncalibrated Maia; stable ratings only (range within the 20 games <= 150 and mean absolute
  rating change <= 12); flagged players included; depth-12 subset.
- S6 Flagged against unflagged: each player's score over 20 games, AUC with bootstrap interval. Flags are noisy
  labels (not only engine use, dates unknown, games may be clean).

## Implementation choices, fixed before any confirmatory number was computed
- Added descriptive output S0: share of honest players above z = 2.326 and 3.090 as 2, 4, 10 and 20 of their
  games are pooled, with and without the variance components.
- "Engine match" counts any move tied for best at depth 10.
- Simulated cheaters keep a player's real move with probability min(1, q/p) and otherwise draw from the moves the
  cheater favours, so real moves that the cheater would also play are preserved.
- The likelihood-ratio test uses 0.95 q + 0.05 p, so that one deviation cannot clear a cheater.
- Days are drawn whole (2 games each): 30 subsets per player for 4 and 10 games, all 20 games for 20. 40 simulated
  cheaters per setting. Power intervals: 1,000 player bootstrap draws including the threshold.
- Classical means base + 40 x increment >= 1500 s.

## Ethics and limits
Public data only. Usernames stay in a local folder outside the repository and are never published. Nothing is said
about any individual. Limits to state: one human model; the honest group may hold undetected cheaters; regular
players only; a simulated cheater does not change which positions arise; offline analysis only, no playing tool.

## Deviations
No change to the primary question, its estimator or its decision rule.

### Amendment 1: added analyses (29 December 2026)
Added while engine values were still being computed (43,700 of 308,598 positions). The analysis had never been
run on the study's data and no confirmatory number existed. It had been run end to end on made-up data only.

Why. A sequential test (an e-process; for chess, Turk and Polson, arXiv:2606.18544) may be checked after every
move, and promises that an honest player is ever flagged with probability at most alpha. The promise assumes that
an honest player's moves are drawn from the null model. Players with persistent offsets (question 1) break that
assumption. That paper evaluates on simulated games and names dependent, real play as an open problem.

S7, the plain test. For each honest player, moves in time order: the likelihood ratio of the calibrated model
tilted to a gain of 100, 200 or 400 points against the calibrated model, and the equal-weight mixture of the
three. Flagged when it ever reaches 1/alpha, alpha = 0.05 and 0.01. Reported: share of honest players flagged with
an exact 95% interval; the same share for players simulated from the calibrated model on the same positions; both
as games accumulate.
- Prediction: if sigma_u > 0, real players are flagged more often than simulated ones.
- "More false flags than the model implies" is claimed only if the interval lies above the simulated share, and
  "the promise is broken" only if it lies above alpha. With 20 games the second may well not happen: the bound is
  loose when a player's record holds little information.

S8, the hierarchical test. Both sides of the ratio are averaged over an offset per player and one per game
(normal, in tilt units, grid -8 to 8 in steps of 0.1). The two spreads are fitted by maximum likelihood on the
players of the other four folds. Same reports, and power against the tilted cheaters of S1 at the same gain, at
the threshold 1/alpha and at a threshold set on the honest players' maxima, for both tests.
- Prediction: honest players are flagged at most alpha of the time, and less often than by the plain test where
  the two differ, at some cost in power at 1/alpha.
- Limits: the bound is an average over players like the training players, not a promise to each individual; it
  rests on the normal form of the offsets; day effects are absorbed into the game offset.

R1-R3, other explanations of sigma_u^2, with player bootstrap intervals:
- R1 after removing each rating-band x time-class cell's mean (model miscalibration);
- R2 after dropping the 2% of players with the highest mean score, against dropping the 2% with the lowest
  (undetected cheaters: a much larger fall for the top would point to them);
- R3 from pairs of games on different days AND with different colours (opening repertoire).
