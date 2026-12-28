import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { renderToString } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: () => {} }), usePathname: () => "/" }));

import Home from "@/app/page";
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
  it("offers no page that has been removed", () => {
    for (const p of PHASES) for (const l of p.groups.flatMap((g) => g.links)) expect(["/latent/professor", "/latent/proposal"]).not.toContain(l.href);
    for (const r of ["professor", "proposal"]) expect(existsSync(path.join(APP, "latent", r))).toBe(false);
    expect(readFileSync(path.join(APP, "sitemap.ts"), "utf-8")).not.toMatch(/professor|proposal/);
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
