# When does a cheating detector accuse an honest person?

AI-text and chess-cheating detectors are set by their error on **one** item: say, 1 honest essay in 100 is wrongly flagged.
But they are used on **people**, who get checked again and again. Some honest people always look a little machine-like, and
for them more evidence makes a false accusation *more* likely. This folder holds two studies that measure the effect, and
`honestflag`, a tool that checks any detector for it.

## What we found

**AI-written text** (4 open detectors, 62,200 texts by 3,061 people, all written before ChatGPT; plan and analysis code fixed
before any of these texts was scored)

![Honest writers flagged after 10 texts, for four detectors and three kinds of writing. Scores simply added up: 5.2% to 8.9%. Bar set on other honest people: about 1%](docs/text.png)

- **More checks, more false accusations.** With the bar set so that 1% of single honest texts are flagged, 5% to 9% of
  honest writers were flagged after 10 texts, and 10% to 15% after 20. This held in all 12 combinations of detector and
  kind of writing (each p = 0.006 after correction for 12 tests).
- **One number predicts it.** Between 11% and 23% of a score's variance belonged to the writer. That share alone
  predicted the false-accusation rate within its 95% interval in 12 of 12 cases. Ten texts were worth only 3 to 5
  independent ones.
- **It can be corrected.** Both corrections brought false accusations back to about 1% for all four detectors.
- **The price is real.** When all 10 texts were AI rewrites by GPT-5.4, the best detector caught 85% of simulated cheaters
  before the correction, and 52% or 49% after it, depending on which of the two corrections is used. The other three caught under 20% either way.
- **A correction does not travel.** A bar set on one kind of writing can fail on another. The worst case, RADAR set on paper
  abstracts and used on blog posts, flagged 94% of honest writers after 10 texts, and still 59% to 72% when corrected.

**Chess** (500 players not flagged by Lichess, 119,717 moves, plan fixed before any game was downloaded)

| | Estimate | 95% interval |
|---|---|---|
| Lasting difference between players of equal rating (1 sd) | 58 rating points | 36 to 73 |
| Gain that no number of games can reveal, at 1 false accusation in 100,000 | 246 points | 153 to 316 |
| Players wrongly flagged by a 1% bar after 20 games | 1.2% | |

So this effect accuses few chess players today. It matters for long records and small gains.

## Audit your own detector

```bash
pip install ./false_accusations                                       # from the repository's top folder
honestflag demo                                                       # the whole idea on made-up data, under a minute
honestflag audit scores.csv --person author --score score --label is_ai
```

You need one row per item, a score (higher = more suspicious) and who it belongs to. The report shows how many honest
people are flagged after 1, 2, 5, 10 and 20 checks, two corrections, and how many cheaters each correction misses. The
columns, the Python interface and the limits are explained in [docs/tool.md](docs/tool.md).

## The idea in one formula

If a share *r* of a score's variance belongs to the person, *k* items are worth only *k* / (1 + (*k* − 1)*r*) independent
ones, and never more than 1/*r*. The formula is the design effect of survey statistics. What is new here is measuring
*r* for real people and real detectors, and testing the corrections that follow.

## How it was checked

- **Plans first.** [Chess](studies/confirm/PREREGISTRATION.md) and [text](studies/writers/PLAN.md): questions, tests and decision
  rules were fixed before the data were scored. Later changes are logged there. The work was done in a private repository
  first, so the order of events rests on those dated logs.
- **Two implementations.** The tool and the study's analysis were written separately and agree on all 3,200 comparisons
  ([crosscheck.py](studies/crosscheck.py)).
- **Made-up data first.** Each analysis had to recover known answers before it saw real scores.
- **Privacy.** Only totals are published. No player or writer is named, and no text is redistributed.

## Limits

Public writing, not school essays. Small open models, and no commercial detector was tested. The chess floor assumes a normal
tail and depends on one model of human play. A flag from any detector is a reason to look closer, never proof.
