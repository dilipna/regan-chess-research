"""Print a results file in short form: python show.py [fake|results]"""
import json, sys
from pathlib import Path
r = json.loads((Path(__file__).parent / "results" / f"{sys.argv[1] if len(sys.argv) > 1 else 'results'}.json").read_text())
f = lambda v: f"{100 * v['value']:.1f} [{100 * v['ci'][0]:.1f}, {100 * v['ci'][1]:.1f}]"  # noqa: E731
print("MADE UP" if r["made up"] else "REAL", "| decisions 1:", r["decisions"]["1"], "| cells", r["decisions"]["cells that reject"], "| 2:", r["decisions"]["2"])
for c in r["cells"]:
    q = c["rates"]["10"]["0.01"]
    print(f"{c['detector']:15s}{c['source']:10s} share {f(c['writer share'])} | 10 texts: combined {f(q['combined'])} dealt {100 * c['flagged if dealt at random']:.1f} "
          f"predicted {100 * q['predicted']['value']:.1f} any {100 * q['any text']['value']:.1f} fixed {100 * q['corrected by share']['value']:.1f}/{100 * q['corrected by writers']['value']:.1f} "
          f"p {c['p after Holm']:.3f} | worth {c['worth']['10']['seen']:.1f}~{c['worth']['10']['implied']:.1f} | seq 5% {f(c['sequential']['plain 0.05'])} {f(c['sequential']['with writer offset 0.05'])}")
for d, x in r["decisions"]["3"].items():
    print(d, {k: (f(v), v["restored"]) for k, v in x.items() if "corr" in k or k == "combined"})
for d, o in r["other"].items():
    print("==", d, "| reviews share", f(o["reviews"]["writer share"]), "| worth", {k: round(v["seen"], 1) for k, v in o["reviews"]["worth"].items()})
    print("   long records", {k: (v["writers flagged"], v["of"]) for k, v in o["reviews"]["sequential"].items()})
    print("   history", {s: [f(v) for v in h.values()] for s, h in o["history"].items()})
    for s, e in o["explanations"].items():
        print("   ", s, {k: (f"{100 * v['value']:.1f}" if isinstance(v, dict) else round(v, 4)) for k, v in e.items()})
    for s, p in o["power"].items():
        print("   ", s, {k.replace(", equal rate", " ="): round(100 * v["value"]) for k, v in p.items()})
    print("    transfer", {k: [round(100 * v[x], 1) for x in ("combined", "corrected by share", "corrected by writers")] for k, v in o["transfer"].items()}, o.get("R5 share at 256 minus 128 tokens", ""))
