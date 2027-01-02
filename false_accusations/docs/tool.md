# honestflag

**Your detector promises to wrongly flag 1% of honest items. How many honest *people* does it flag once you check
ten items from each?**

Detectors of AI-written text, chess cheating, spam or fraud are usually tested one item at a time. In use, the same
person is checked again and again. If some honest people always look a little suspicious, more evidence does not clear
them: it makes the false accusation more certain.

`honestflag` measures this for any detector. It needs only scores and who each item belongs to.

```
pip install .
honestflag audit scores.csv --person author --score score --label is_ai
```

Example on made-up scores, where 13% of the variance was given to the person:

```
600 honest people, 6,000 items. Promised false-alarm rate for one item: 1.0%

12.4% of a score belongs to the person, not the item [10.3, 14.8], p = 0.002
However many items you check, one person's evidence is never worth more than 8.0 independent items

Honest people flagged:
  checks   people   any item   combined  [95% interval]    by share   by people   worth
       1      600       1.1%       1.1%  [ 0.5,  1.6]         1.1%        1.1%     1.0
       2      600       2.2%       1.4%  [ 0.7,  2.1]         1.1%        1.1%     1.8
       5      600       4.8%       3.0%  [ 1.9,  4.3]         1.1%        1.0%     3.3
      10      600       8.7%       5.9%  [ 4.2,  8.7]         1.0%        1.1%     4.7
```

With `--label`, it also shows how many guilty people each rule catches, so you can see what a correction costs.

## The columns

| Column | Rule |
|---|---|
| any item | flag a person if any one item is over the bar |
| combined | add up all items as if they were independent |
| by share | combined, with the bar widened for the person's share of the score |
| by people | combined, with the bar set by comparing with other honest people |
| worth | how many independent items this evidence is worth |

## The idea

If a share `r` of a score's variance belongs to the person, `k` items are worth only `k / (1 + (k - 1) r)` independent
items. That never exceeds `1 / r`, however many items you collect.

## Judging one person

```python
from honestflag import Guard

guard = Guard(honest_scores, honest_people)
verdict = guard.check(scores_of_one_person, alpha=0.01)
verdict.p, verdict.p_naive, verdict.worth
```

Fix the number of items before you look. Checking again after each new item raises the false-alarm rate.

## Limits

- The honest items must really be honest, and similar to the items you will judge. A new topic or language can move
  scores for reasons this tool cannot see.
- A flag is a reason to look closer, never proof.
- "By share" assumes roughly bell-shaped differences between people. "By people" does not, but needs at least
  `1 / alpha` honest people in each half of the data.
- Use hundreds of people. Below 20 it refuses to run.

## Checks

`python -m pytest` runs the tests. `studies/crosscheck.py` compares the tool with a separately written
version of the same rules.
