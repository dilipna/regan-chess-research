import json

import numpy as np
import pytest
from scipy.stats import norm

from honestflag import Guard, audit, person_share, worth
from honestflag.cli import main
from honestflag.core import Groups, Scale, _share, _table

FAST = {"splits": 40, "boot": 40, "deals": 99}


def made_up(people, share, seed, low=20, high=20):
    rng = np.random.default_rng(seed)
    n = rng.integers(low, high + 1, people)
    who = np.repeat(np.arange(people), n)
    return rng.normal(0, share ** .5, people)[who] + rng.normal(0, (1 - share) ** .5, len(who)), who


def test_equal_groups_match_the_plain_formulas():
    x = np.random.default_rng(1).normal(size=(80, 6)).round(1)          # rounded, so there are ties
    x += np.random.default_rng(2).normal(size=(80, 1)).round(1)
    g = Groups.of(x.ravel(), np.repeat(np.arange(80), 6))
    c = np.sort(x, axis=None)
    z = norm.ppf(((np.searchsorted(c, x, "left") + np.searchsorted(c, x, "right")) / 2 + .5) / (len(c) + 1))
    assert np.allclose(Scale(g)(g.values), z.ravel())
    d = z - z.mean()
    assert _share(g.mapped(Scale(g))) == pytest.approx(((d.sum(1) ** 2 - (d ** 2).sum(1)) / 30).mean() / (d ** 2).mean())


def test_rank_table_equals_the_plain_scale():
    s, w = made_up(300, .2, 11, 1, 9)
    g, rest = Groups.of(s.round(1), w), np.array([-9., 0.05, 9.])
    values, rank = np.unique(np.concatenate([g.values, rest]), return_inverse=True)
    table = _table(Groups(rank[:len(g.values)], g.count), len(values))
    assert np.allclose(table[rank], Scale(g)(np.concatenate([g.values, rest])))


@pytest.mark.parametrize("share", [0.0, 0.1, 0.3])
@pytest.mark.parametrize("low,high", [(20, 20), (2, 40)])
def test_recovers_the_true_share(share, low, high):
    assert person_share(*made_up(3000, share, 3, low, high)) == pytest.approx(share, abs=0.025)


def test_order_of_rows_does_not_matter():
    s, w = made_up(200, .2, 4, 2, 9)
    o = np.random.default_rng(0).permutation(len(s))
    assert person_share(s[o], w[o]) == pytest.approx(person_share(s, w))


def test_audit_matches_theory_and_corrections_restore_the_promise():
    a = audit(*made_up(4000, .2, 5, 10, 30), checks=(1, 5, 10), **FAST)
    for k in (1, 5, 10):
        theory = norm.sf(norm.ppf(.99) / np.sqrt(1 + (k - 1) * .2))
        assert a.flagged[k]["combined"] == pytest.approx(theory, rel=.2)
        assert a.flagged[k]["corrected by share"] == pytest.approx(.01, abs=.004)
        assert a.flagged[k]["corrected by people"] == pytest.approx(.01, abs=.004)
    assert a.p == .01 and a.ceiling == pytest.approx(5, rel=.15)


def test_no_alarm_when_people_are_alike():
    p = [audit(*made_up(300, 0, s), checks=(5,), splits=2, boot=2, deals=99).p for s in range(40)]
    assert np.mean(np.array(p) <= .05) <= .15 and .3 < np.mean(p) < .7


def test_guard_keeps_its_promise_and_the_naive_rule_does_not():
    guard, (s, w) = Guard(*made_up(1500, .2, 6)), made_up(3000, .2, 7)
    got = [guard.check(x, .05) for x in s.reshape(-1, 20)]
    assert np.mean([v.flagged for v in got]) == pytest.approx(.05, abs=.02)
    assert np.mean([v.p_naive <= .05 for v in got]) > .15
    assert got[0].basis == "people" and got[0].worth == pytest.approx(worth(guard.share, 20))
    long = guard.check(np.zeros(40))                                     # nobody has 40 items: falls back
    assert long.basis == "share" and not long.flagged


def test_guilty_people_are_counted_apart():
    s, w = made_up(500, .1, 8)
    a = audit(s, w, guilty=(s + 2, w), checks=(1, 10), **FAST)
    assert a.caught[10]["combined"] > .95 and a.flagged[10]["corrected by share"] < .03


def test_people_with_few_items_are_left_out_and_noted():
    a = audit(*made_up(100, .1, 9, 2, 6), checks=(1, 5, 50), **FAST)
    assert a.checks == [1, 5] and a.people_at[5] < 100 and len(a.warnings) == 3


@pytest.mark.parametrize("s,w", [([1, 2], ["a"]), ([1, np.nan], ["a", "a"]), (range(100), range(100)),
                                 (range(10), [0] * 10)])
def test_bad_input_is_refused(s, w):
    with pytest.raises(ValueError):
        audit(s, w)


def test_command_line(tmp_path, capsys):
    s, w = made_up(60, .3, 10, 5, 5)
    f, out = tmp_path / "x.csv", tmp_path / "o.json"
    f.write_text("author,p,ai\n" + "".join(f"w{b},{a},0\nw{b},{a + 3},1\n" for a, b in zip(s, w)))
    assert main(["audit", str(f), "--person", "author", "--score", "p", "--label", "ai", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "60 honest people, 300 items" in text and "Guilty people caught" in text
    assert json.loads(out.read_text())["people"] == 60
    assert main(["audit", str(f), "--person", "nobody"]) == 2 and "no column nobody" in capsys.readouterr().err


def test_demo_tells_the_story(capsys):
    assert main(["demo"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("MADE-UP DATA") and "Corrected, it accuses 1." in text
