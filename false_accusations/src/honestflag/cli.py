"""honestflag audit scores.csv --person author --score score [--label is_ai]"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np

from .core import Audit, audit


def report(a: Audit) -> str:
    def pct(x):
        return "   -  " if x != x else f"{100 * x:5.1f}%"
    lines = [f"{a.people:,} honest people, {a.items:,} items. Promised false-alarm rate for one item: {a.alpha:.1%}", ""]
    lines += [f"{100 * max(a.share, 0):.1f}% of a score belongs to the person, not the item "
              f"[{100 * a.share_ci[0]:.1f}, {100 * a.share_ci[1]:.1f}], p = {a.p:.3g}"]
    if a.share > 0:
        lines += [f"However many items you check, one person's evidence is never worth more than "
                  f"{a.ceiling:.1f} independent items"]
    lines += ["", "Honest people flagged:",
              "  checks   people   any item   combined  [95% interval]    by share   by people   worth"]
    for k in a.checks:
        f, c = a.flagged[k], a.flagged_ci[k]["combined"]
        lines.append(f"  {k:6}   {a.people_at[k]:6,}   {pct(f['any item']):>8}   {pct(f['combined']):>8}  "
                     f"[{100 * c[0]:4.1f}, {100 * c[1]:4.1f}]     {pct(f['corrected by share']):>8}    "
                     f"{pct(f['corrected by people']):>8}   {a.worth[k]:5.1f}")
    if a.caught:
        lines += ["", "Guilty people caught:", "  checks   any item   combined   by share   by people"]
        lines += [f"  {k:6}   " + "   ".join(f"{pct(a.caught[k][r]):>8}" for r in
                  ("any item", "combined", "corrected by share", "corrected by people")) for k in a.checks]
    return "\n".join(lines + [""] + [f"Note: {w}" for w in a.warnings]).rstrip()


def read(path: str, person: str, score: str, label: str | None):
    rows = ([], []), ([], [])
    with open(path, encoding="utf-8-sig", newline="") as f:
        table = csv.DictReader(f)
        missing = [c for c in (person, score, label) if c and c not in (table.fieldnames or [])]
        if missing:
            raise ValueError(f"no column {', '.join(missing)}; the file has {', '.join(table.fieldnames or [])}")
        for n, row in enumerate(table, 2):
            mark = (row[label] or "").strip().lower() if label else "0"
            if mark not in ("0", "1", "true", "false"):
                raise ValueError(f"line {n}: {label} must be 0 or 1, not {mark!r}")
            try:
                value = float(row[score])
            except (TypeError, ValueError):
                raise ValueError(f"line {n}: {row[score]!r} is not a score") from None
            if not (row[person] or "").strip():
                raise ValueError(f"line {n}: no person")
            s, p = rows[mark in ("1", "true")]
            s.append(value), p.append(row[person])
    return rows


def demo() -> str:
    """Made-up scores in which 15% of the variance belongs to the person, and cheaters who score 1.5 sd higher."""
    rng, who = np.random.default_rng(1), np.repeat(np.arange(600), 10)
    style = rng.normal(0, 0.15 ** 0.5, 600)[who]
    honest, cheating = (style + rng.normal(0, 0.85 ** 0.5, len(who)) for _ in range(2))
    a = audit(honest, who, guilty=(cheating + 1.5, who), checks=(1, 2, 5, 10), splits=50, boot=100, deals=199)
    ten = a.flagged[10]
    return (f"MADE-UP DATA: 600 honest people, 10 items each. Some always look a little machine-like.\n\n{report(a)}\n\n"
            f"What to notice: the detector promised 1%. After 10 items each, adding up the evidence accuses "
            f"{100 * ten['combined']:.1f}% of honest\npeople. Corrected, it accuses {100 * ten['corrected by share']:.1f}%, "
            f"and catches {100 * a.caught[10]['corrected by share']:.0f}% of cheaters instead of "
            f"{100 * a.caught[10]['combined']:.0f}%.\nNow try your own: honestflag audit scores.csv --person author --score score")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="honestflag", description="How often does a detector accuse an honest person "
                                 "once you check them more than once?")
    sub = ap.add_subparsers(dest="command", required=True)
    au = sub.add_parser("audit", help="audit a detector from a CSV with one row per item")
    au.add_argument("csv")
    au.add_argument("--person", default="person", help="column naming the person (default: person)")
    au.add_argument("--score", default="score", help="column with the score, higher = more suspicious")
    au.add_argument("--label", help="optional column, 1 for items that should be flagged, 0 for honest ones")
    au.add_argument("--alpha", type=float, default=0.01, help="promised false-alarm rate for one item (0.01)")
    au.add_argument("--checks", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    au.add_argument("--seed", type=int, default=0)
    au.add_argument("--json", help="also write the full result to this file")
    sub.add_parser("demo", help="see the whole idea on made-up data")
    a = ap.parse_args(argv)
    if a.command == "demo":
        print(demo())
        return 0
    try:
        honest, guilty = read(a.csv, a.person, a.score, a.label)
        got = audit(*honest, guilty=guilty if guilty[0] else None, alpha=a.alpha, checks=a.checks, seed=a.seed)
    except (OSError, ValueError) as e:
        print(f"honestflag: {e}", file=sys.stderr)
        return 2
    print(report(got))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(got.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
