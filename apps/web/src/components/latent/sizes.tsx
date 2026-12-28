"use client";

import { LineChart } from "./charts";
import { SectionHead } from "./shell";

interface Tier { recall: number; ci95: [number, number] }
export interface MemorySizes {
  sources: number;
  models: { model: string; blocks: number; famous: Tier; deep: Tier; original: Tier; famous_by_depth: number[] }[];
}

// Dark-surface steps checked for contrast and colour-blind separation: one blue ramp for growing size, orange for the
// size that breaks the trend; in the first chart, blue and orange passages against a dashed grey control.
const SIZE_COLORS = ["#256abf", "#3987e5", "#86b6ef", "#d95926"];
const pct = (v: number, d = 1) => `${(100 * v).toFixed(d)}%`;
const short = (model: string) => model.replace("Qwen3-", "");

/** The four-size comparison: how much each size recites, and at what depth the right word appears. */
export function SizeComparison({ data }: { data: MemorySizes }) {
  const { models, sources } = data;
  const best = models.reduce((a, b) => (b.famous.recall > a.famous.recall ? b : a));
  const last = models[models.length - 1];
  const tiers = [
    { key: "famous", label: "Famous opening", color: "#3987e5" },
    { key: "deep", label: "Mid-book passage", color: "#d95926" },
    { key: "original", label: "New text", color: "var(--ink-3)", dash: "5 4" },
  ] as const;
  const step = 100 / (models[0].famous_by_depth.length - 1);
  return (
    <section id="sizes" className="mb-14 scroll-mt-20">
      <SectionHead kicker="Four model sizes" title={`Recall climbs up to ${short(best.model)}, then drops at ${short(last.model)}`}>
        On famous openings, {best.model} predicts {pct(best.famous.recall)} of the next word pieces exactly, and the larger {last.model} only{" "}
        {pct(last.famous.recall)}. Text written for this study, which no model can have seen, stays close to 40% at every size. {sources} public-domain sources,
        three passages each, the same for every model.
      </SectionHead>
      <div className="grid gap-8 lg:grid-cols-2">
        <LineChart title="Next word predicted exactly, by model size" xLabel="model size (parameters)" yLabel="share exact" yDomain={[0, 1]}
          formatX={(i) => short(models[i]?.model ?? "")} formatY={(v) => pct(v, 0)}
          series={tiers.map((t) => ({
            key: t.key, label: t.label, color: t.color, dash: "dash" in t ? t.dash : undefined,
            points: models.map((m, i) => ({ x: i, y: m[t.key].recall })),
          }))} />
        <LineChart title="Famous openings, read after each depth of the model" xLabel="share of the model's blocks" yLabel="share exact" yDomain={[0, 1]}
          formatX={(v) => `${v}%`} formatY={(v) => pct(v, 0)}
          series={models.map((m, k) => ({
            key: m.model, label: short(m.model), color: SIZE_COLORS[k % SIZE_COLORS.length],
            points: m.famous_by_depth.map((y, i) => ({ x: Math.round(i * step), y })),
          }))} />
      </div>
      <div className="scroll-x mt-6 rounded-xl border border-rule" role="region" aria-label="Recall by model size, with 95% intervals" tabIndex={0}>
        <table className="table-lab [&_td]:px-2 [&_th]:px-2 sm:[&_td]:px-3 sm:[&_th]:px-3 [&_th]:!whitespace-normal">
          <thead><tr><th>Qwen3</th><th className="r">Famous opening</th><th className="r">Mid-book passage</th><th className="r">New text</th></tr></thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model}>
                <td className="num">{short(m.model)}</td>
                {tiers.map((t) => (
                  <td key={t.key} className="num r">
                    {pct(m[t.key].recall)}{" "}
                    <span className="block whitespace-nowrap text-ink-3 sm:inline">{Math.round(100 * m[t.key].ci95[0])}–{pct(m[t.key].ci95[1], 0)}</span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 max-w-3xl text-[13px] leading-relaxed text-ink-3">
        Grey ranges are 95% intervals from resampling the {sources} sources, so they are wide. The drop at {last.model} was reproduced by a second, independent
        implementation and after checking the model files against the official release; why it happens is not yet known. The depth chart reads each
        intermediate state through the model&apos;s final layer, which shows when the right word can be read out, not when the model &quot;decides&quot;.
      </p>
    </section>
  );
}
