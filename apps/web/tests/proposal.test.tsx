import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { renderToString } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: () => {} }), usePathname: () => "/latent/proposal" }));

import Home from "@/app/page";
import ProposalPage from "@/app/latent/proposal/page";
import * as P from "@/lib/latent/proposal";
import { PHASES, headerLinks } from "@/lib/site/phases";

const text = (el: React.ReactElement) => renderToString(el).replace(/<!-- -->/g, "").replace(/<[^>]+>/g, " ").replace(/&#x27;/g, "'").replace(/&quot;/g, "\"").replace(/&amp;/g, "&").replace(/\s+/g, " ");
const APP = path.join(__dirname, "..", "src", "app");

describe("site phases", () => {
  it("has exactly two phases, chess then LLMs, and every subsection resolves to a page", () => {
    expect(PHASES.map((p) => p.label)).toEqual(["Chess", "LLMs"]);
    for (const p of PHASES) for (const g of p.groups) for (const l of g.links) {
      const route = l.href.split("#")[0].replace(/^\//, "");
      expect(existsSync(path.join(APP, route, "page.tsx")), l.href).toBe(true);
      expect(l.n.startsWith(`${p.n}.`)).toBe(true);
    }
  });
  it("keeps the meeting pages out of the navigation and the sitemap, while their addresses still work", () => {
    const hidden = ["/latent/professor", "/latent/proposal"];
    const sitemap = readFileSync(path.join(APP, "sitemap.ts"), "utf-8");
    for (const p of PHASES) {
      expect(hidden).not.toContain(p.home);
      for (const l of p.groups.flatMap((g) => g.links)) expect(hidden).not.toContain(l.href);
    }
    for (const r of hidden) {
      expect(sitemap).not.toContain(`"${r}"`);
      expect(existsSync(path.join(APP, r.slice(1), "page.tsx"))).toBe(true);
    }
  });
  it("renders a simple home: the question, the game, the findings, and the full index folded away", async () => {
    const h = text(await Home());
    for (const s of ["Did a person or a machine choose this?", "Can you spot the human?", "What I found", "How it was built", "All pages, by phase"]) expect(h).toContain(s);
    for (const p of PHASES) for (const g of p.groups) for (const l of g.links) expect(h).toContain(l.label);
  });
  it("keeps the structure simple: five chess sections, three Phase 2 groups", () => {
    expect(PHASES[0].groups.flatMap((g) => g.links)).toHaveLength(5);
    expect(PHASES[1].groups.map((g) => g.title)).toEqual(["Research", "Understand the model", "Study material"]);
  });
  it("keeps the header short: only key pages", () => {
    for (const p of PHASES) expect(headerLinks(p).length).toBeLessThanOrEqual(4);
  });
});

describe("/latent/proposal", () => {
  const h = text(<ProposalPage />);
  it("frames the professor's observation without assuming a wall, and states the main question", () => {
    for (const s of ["Professor-reported observation", "86.31%", "86.34%", "about 40 more tokens", "we will", "we shall not", P.FRAMING, P.MAIN_QUESTION, "does not assume that scaling has hit a wall"]) expect(h).toContain(s);
  });
  it("presents five stages in order, with the pipeline and the reproduce-first principle", () => {
    expect(P.STAGES.map((s) => s.n)).toEqual([1, 2, 3, 4, 5]);
    for (const s of P.STAGES) expect(h).toContain(s.title);
    expect(h).toContain("Reproduce first. Interpret second.");
    for (const s of P.PIPELINE) expect(h).toContain(s);
    for (const s of ["Model-native token recall", "Aligned text-span analysis", "relative transformer depth", "Block RMSNorm", "Q/K RMSNorm", P.LATENT_TRACK.question]) expect(h).toContain(s);
    for (const c of P.CATEGORIES) expect(h).toContain(c.text);
    for (const o of P.OUTCOMES) expect(h).toContain(o.result);
  });
  it("invents no values: only the two reported recall figures appear as percentages", () => {
    expect([...new Set(h.match(/\d+(\.\d+)?%/g))].sort()).toEqual(["86.31%", "86.34%"]);
    expect(h).toContain("to confirm");
    expect(h).toContain("to measure");
    expect(h).toContain("Proposal · not yet run");
    expect(h).not.toMatch(/Qwen\/Qwen[^ ]*(14B|27B|32B)/);
  });
  it("ends with the exact pitch and the confirmation list", () => {
    expect(h).toContain(P.PITCH);
    expect(P.CONFIRM).toHaveLength(10);
    for (const c of P.CONFIRM) expect(h).toContain(c);
    expect(P.WHY).toHaveLength(6);
  });
  it("follows the wording rules", () => {
    for (const bad of [/layer knows/i, /layer predicts/i, /larger model is worse/i, /scaling (has )?hit a wall(?<!not assume that scaling has hit a wall)/i, /RMSNorm caused/i, /more information because/i, /model's prediction at layer/i])
      expect(h.replace("does not assume that scaling has hit a wall", "")).not.toMatch(bad);
    expect(h).toContain("intermediate diagnostic projection".replace(/^i/, "I"));
    expect(h).toContain("not treated as an amount of information");
    expect(h).not.toContain("—");
  });
});
