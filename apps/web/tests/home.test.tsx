import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { Chess } from "chess.js";
import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import Home from "@/app/page";
import { letterSpots, squareCentre } from "@/components/home/arrows";
import type { SpotData } from "@/components/home/spot";
import { HELDOUT_PATH, withHeldoutQwen, type QwenHeldout } from "@/lib/heldout";
import { preload } from "@/lib/server-data";
import { RESEARCH } from "@/lib/site/research";
import { DATA3, type AssistResults, type MovePrediction, type ThreeBootstrap } from "@/lib/three";

const pub = (u: string) => JSON.parse(readFileSync(path.join(__dirname, "..", "public", u), "utf-8"));
const spot: SpotData = pub("/data/spot_the_human.json");
const held: QwenHeldout = pub(HELDOUT_PATH);

describe("spot the human", () => {
  it("every round offers two different legal moves, and its stored answers follow from the stored probabilities", () => {
    expect(spot.rounds).toHaveLength(40);
    for (const r of spot.rounds) {
      const legal = new Chess(r.fen).moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ""));
      expect(legal).toContain(r.human.uci);
      expect(legal).toContain(r.engine.uci);
      expect(r.human.uci).not.toBe(r.engine.uci);
      expect(r.human.words).not.toBe(r.engine.words);
      expect(new Chess(r.fen).turn()).toBe(r.side[0]);
      if (r.human.maia !== r.engine.maia) expect(r.maia_correct).toBe(Number(r.human.maia > r.engine.maia));
      if (r.human.qwen !== r.engine.qwen) expect(r.qwen_correct).toBe(Number(r.human.qwen > r.engine.qwen));
    }
  });
  it("every set of eight has two positions from each rating band", () => {
    const band = (e: number) => (e < 1400 ? 0 : e < 1800 ? 1 : e < 2200 ? 2 : 3);
    for (let k = 0; k < spot.rounds.length; k += 8) {
      expect(spot.rounds.slice(k, k + 8).map((r) => band(r.elo)).sort()).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    }
  });
});

describe("home page", () => {
  it("shows the exported numbers and does not give away the answers", async () => {
    const html = renderToString(await Home()).replace(/<!-- -->/g, "");
    for (const s of ["0.826", "0.873", "57%", "19%", "39%", "28.9%", "1.3%", "38%", "47%", "+10.7", "95%"]) expect(html).toContain(s);
    expect(html.match(/<h1/g)).toHaveLength(1);
    expect(html).not.toMatch(/pending|not yet run/i);
    expect(html).not.toContain("The chess model was");
  });
  it("shows the repeated-check result with its price and its limits", async () => {
    const html = renderToString(await Home()).replace(/<!-- -->/g, "");
    for (const s of ["8.3%–8.9%", "6.9%–8.0%", "5.2%–6.1%", "11%", "23%", "12 of 12", "85%", "49%", "not student essays"]) expect(html).toContain(s);
  });
  it("is a research record: says under whom, what it does not claim, and links only files that exist", async () => {
    const html = renderToString(await Home()).replace(/<!-- -->/g, "");
    expect(html).toContain(RESEARCH.professor);
    expect(html).toContain("not his production analyzer");
    expect(html).toContain("have not been peer reviewed");
    const files = [...html.matchAll(new RegExp(`href="${RESEARCH.repo}/blob/HEAD/([^"#]+)"`, "g"))].map((m) => m[1]);
    expect(files.length).toBeGreaterThanOrEqual(6);
    for (const f of files) expect(existsSync(path.join(__dirname, "..", "..", "..", f)), f).toBe(true);
  });
});

describe("game arrows", () => {
  it("draws each square where it is, from either side of the board", () => {
    expect(squareCentre("a1", "white")).toEqual([50, 750]);
    expect(squareCentre("h8", "white")).toEqual([750, 50]);
    expect(squareCentre("a1", "black")).toEqual([750, 50]);
  });
  it("keeps the two letters apart and on the board in every round", () => {
    for (const r of spot.rounds) {
      const [a, b] = [r.human, r.engine].map((m) => [squareCentre(m.uci.slice(0, 2), r.side), squareCentre(m.uci.slice(2, 4), r.side)] as [[number, number], [number, number]]);
      const [p, q] = letterSpots(a, b);
      expect(Math.hypot(p[0] - q[0], p[1] - q[1]), r.fen).toBeGreaterThanOrEqual(62);
      for (const v of [...p, ...q]) { expect(v).toBeGreaterThanOrEqual(31); expect(v).toBeLessThanOrEqual(769); }
    }
  });
});

describe("finished Qwen evaluation", () => {
  it("fills only Qwen's entries; the frozen values of the other models are unchanged", async () => {
    const d = await preload([DATA3.movePrediction, DATA3.assistance, DATA3.bootstrap]);
    const mp = d[DATA3.movePrediction] as MovePrediction, ar = d[DATA3.assistance] as AssistResults, bs = d[DATA3.bootstrap] as ThreeBootstrap;
    const mp0: MovePrediction = pub(DATA3.movePrediction), ar0: AssistResults = pub(DATA3.assistance), bs0: ThreeBootstrap = pub(DATA3.bootstrap);
    expect(mp0.models.Q.status).toBe("pending");
    expect(mp.models.Q.metrics.top1_accuracy).toBe(held.task1.models.Q.metrics.top1_accuracy);
    expect(ar.models.Q.roc_auc).toBe(held.task2.models.Q.roc_auc);
    for (const m of ["R", "M", "M5"]) {
      expect(mp.models[m]).toEqual(mp0.models[m]);
      expect(ar.models[m]).toEqual(ar0.models[m]);
      expect(held.task1.models[m].metrics.t1_event_logloss).toBeCloseTo(mp0.models[m].metrics.t1_event_logloss as number, 10);
    }
    bs0.comparisons.forEach((c, i) => { if (c.status === "ok") expect(bs.comparisons[i]).toEqual(c); });
    expect(bs.comparisons.filter((c) => c.status !== "ok").every((c) => c.from === "Q0" || c.to === "Q0")).toBe(true);
    expect(d[HELDOUT_PATH]).toBeUndefined();
  });
  it("is ignored unless it covers every held-out position", () => {
    const data = { [DATA3.movePrediction]: pub(DATA3.movePrediction) };
    const partial = { ...held, coverage: { ...held.coverage, positions: 100 } };
    expect(withHeldoutQwen(data, partial)).toBe(data);
    expect(withHeldoutQwen(data, undefined)).toBe(data);
  });
});
