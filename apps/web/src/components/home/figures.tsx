// The home page's figures, drawn from the exported results. Plain SVG and HTML, in the style of a paper:
// thin marks, ink-coloured text, blue for this project's result and grey for what it is compared with.
import { cn } from "@/lib/utils";

export interface Ci { ci95: [number, number] }
export type Bin = { label: string; n: number; diff: number } & Ci;

const OURS = "var(--engine)", OTHER = "#9aa2af";
const HALO = { stroke: "var(--paper)", strokeWidth: 5, paintOrder: "stroke" } as const;
const pct = (x: number, d = 0) => `${(Math.round(100 * x * 10 ** d + 1e-6) / 10 ** d).toFixed(d)}%`;
export const points = (x: number) => `${x < 0 ? "−" : "+"}${Math.abs(100 * x).toFixed(1)}`;

/** A numbered figure or table with its caption underneath, as in a paper. */
export function Figure({ label, children, caption, className }: { label: string; children: React.ReactNode; caption: React.ReactNode; className?: string }) {
  return (
    <figure className={cn("grid min-w-0 gap-3", className)}>
      {children}
      <figcaption className="caption"><b>{label}.</b> {caption}</figcaption>
    </figure>
  );
}

function Panel({ tag, title, sub, children }: { tag: string; title: string; sub: string; children: React.ReactNode }) {
  return (
    <div className="grid content-start gap-2">
      <p className="text-[13.5px] leading-snug font-semibold text-ink">({tag}) {title}<span className="block font-normal text-ink-3">{sub}</span></p>
      {children}
    </div>
  );
}

/** Figure 1a: detection score of each detector, with its interval, on a zoomed axis. */
function AucDots({ bars }: { bars: ({ key: string; label: string; auc: number } & Ci)[] }) {
  const x = (v: number) => 14 + ((v - 0.8) / 0.1) * 232;
  const names: Record<string, string> = { B_sf: "Engine statistics", C_sf_maia: "+ model of human play", D_sf_maia_seq: "+ order of moves" };
  return (
    <svg viewBox="0 0 300 176" className="w-full" role="img" aria-label={bars.map((b) => `${b.label}: ${b.auc.toFixed(3)}`).join(", ")}>
      {[0.8, 0.85, 0.9].map((v) => (
        <g key={v}>
          <line x1={x(v)} x2={x(v)} y1="8" y2="152" stroke="var(--rule)" />
          <text x={x(v)} y="170" textAnchor="middle" fontSize="11" fill="var(--ink-3)">{v.toFixed(2)}</text>
        </g>
      ))}
      {bars.map((b, i) => {
        const y = 36 + i * 48, color = b.key === "B_sf" ? OTHER : OURS;
        return (
          <g key={b.key}>
            <title>{`${b.label}: ${b.auc.toFixed(3)} (95% interval ${b.ci95[0].toFixed(3)} to ${b.ci95[1].toFixed(3)})`}</title>
            <text x="6" y={y - 13} fontSize="12.5" fill="var(--ink-2)" {...HALO}>{names[b.key] ?? b.label}</text>
            <line x1={x(b.ci95[0])} x2={x(b.ci95[1])} y1={y} y2={y} stroke={color} strokeWidth="2.5" strokeLinecap="round" />
            <circle cx={x(b.auc)} cy={y} r="5" fill={color} stroke="var(--paper)" strokeWidth="2" />
            <text x="296" y={y + 4} textAnchor="end" fontSize="12.5" fontWeight="600" fill="var(--ink)">{b.auc.toFixed(3)}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** Figure 1b: share of human writing each detector wrongly flags, against the 1% it was set to. */
function FalseAlarms({ fast, ours }: { fast: number; ours: number }) {
  const w = (v: number) => (v / 0.3) * 236;
  return (
    <svg viewBox="0 0 300 176" className="w-full" role="img" aria-label={`Wrongly flagged: Fast-DetectGPT ${pct(fast, 1)}, this work ${pct(ours, 1)}; both were set to 1%.`}>
      <line x1={6 + w(0.01)} x2={6 + w(0.01)} y1="10" y2="140" stroke="var(--ink)" strokeDasharray="3 3" />
      <text x={6 + w(0.01) + 4} y="154" fontSize="11" fill="var(--ink-3)">target 1%</text>
      {[["Fast-DetectGPT, recalibrated", fast, OTHER], ["This work", ours, OURS]].map(([name, v, color], i) => {
        const y = 44 + i * 58, value = v as number;
        return (
          <g key={name as string}>
            <title>{`${name}: ${pct(value, 1)} of human writers flagged`}</title>
            <text x="6" y={y - 8} fontSize="12.5" fill="var(--ink-2)" {...HALO}>{name as string}</text>
            <path d={`M6 ${y}h${Math.max(w(value) - 4, 0)}a4 4 0 0 1 4 4v8a4 4 0 0 1-4 4H6z`} fill={color as string} />
            <text x={6 + w(value) + 8} y={y + 13} fontSize="13" fontWeight="600" fill="var(--ink)">{pct(value, 1)}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** Figure 1c: best-move rate minus the rate expected at that rating, by time spent. */
function TimeColumns({ bins }: { bins: Bin[] }) {
  const max = 0.135, zero = 84, h = (v: number) => (Math.abs(v) / max) * 62;
  const short = ["<2", "2–5", "5–10", "10–30", "30–60", "≥60"];
  return (
    <svg viewBox="0 0 300 176" className="w-full" role="img" aria-label={bins.map((b) => `${b.label}: ${points(b.diff)} points`).join(", ")}>
      <line x1="4" x2="296" y1={zero} y2={zero} stroke="var(--rule-strong)" />
      {bins.map((b, i) => {
        const x = 12 + i * 48, up = b.diff >= 0, height = h(b.diff);
        return (
          <g key={b.label}>
            <title>{`${b.label}: ${points(b.diff)} points (${b.n.toLocaleString("en-US")} moves)`}</title>
            <path d={up
              ? `M${x} ${zero}v-${height - 4}a4 4 0 0 1 4-4h20a4 4 0 0 1 4 4v${height - 4}z`
              : `M${x} ${zero}v${Math.max(height - 4, 0)}a4 4 0 0 0 4 4h20a4 4 0 0 0 4-4v-${Math.max(height - 4, 0)}z`}
              fill={up ? OURS : "var(--flag)"} />
            <text x={x + 14} y={up ? zero - height - 6 : zero + height + 15} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--ink)">{points(b.diff)}</text>
            <text x={x + 14} y="170" textAnchor="middle" fontSize="11" fill="var(--ink-3)">{short[i] ?? b.label}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** Figure 1: the three main results side by side. */
export function TeaserFigure({ bars, fast, ours, bins, games }: {
  bars: ({ key: string; label: string; auc: number } & Ci)[]; fast: number; ours: number; bins: Bin[]; games: number;
}) {
  return (
    <Figure label="Figure 1" caption={<>
      Three results. (a) Adding a model of human play (Maia-3) to engine statistics improves the detection of games in which moves were swapped for an
      engine&apos;s (ROC-AUC on {games} games by players the detectors never saw; lines are 95% intervals). (b) Human writing wrongly flagged on kinds of text
      the detectors were not calibrated on, when both aim for 1% (worst case; added after the main comparison). (c) In online games, moves made after long
      thought found the best move less often than players at that rating are expected to.
    </>}>
      <div className="grid gap-8 border-y border-rule py-5 md:grid-cols-3 md:gap-7">
        <Panel tag="a" title="Engine assistance in chess" sub="Detection score, higher is better"><AucDots bars={bars} /></Panel>
        <Panel tag="b" title="Human writers wrongly flagged" sub="AI-text detectors, lower is better"><FalseAlarms fast={fast} ours={ours} /></Panel>
        <Panel tag="c" title="Move quality by thinking time" sub="Seconds spent; points vs. expected"><TimeColumns bins={bins} /></Panel>
      </div>
    </Figure>
  );
}

export interface Bar { label: string; value: number; color: string }

/** Horizontal bars with their values, for a few named shares. */
export function Bars({ bars, max }: { bars: Bar[]; max: number }) {
  return (
    <ul className="grid gap-3 border-y border-rule py-4">
      {bars.map((b) => (
        <li key={b.label} title={`${b.label}: ${pct(b.value, 1)}`} className="grid items-center gap-x-3 gap-y-1 sm:grid-cols-[minmax(0,15rem)_1fr]">
          <span className="text-[13.5px] leading-snug text-ink-2">{b.label}</span>
          <span className="flex items-center gap-2">
            <span className="h-3.5 rounded-r-[4px]" style={{ width: `${(b.value / max) * 85}%`, background: b.color }} />
            <span className="num text-[13.5px] font-semibold text-ink">{pct(b.value)}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

/** Thinking time again, larger: each bar with its 95% interval. */
export function ThinkingRows({ bins }: { bins: Bin[] }) {
  const max = 0.16, at = (v: number) => `${50 + (v / max) * 50}%`;
  return (
    <div className="border-y border-rule py-4">
      <div className="mb-2 grid grid-cols-[4.2rem_1fr_3rem] gap-3 text-[12px] text-ink-3">
        <span>time spent</span>
        <span className="flex justify-between"><span>← worse than expected</span><span>better →</span></span>
        <span />
      </div>
      <ul className="grid gap-1.5">
        {bins.map((b) => (
          <li key={b.label} title={`${b.label}: ${points(b.diff)} points, 95% interval ${points(b.ci95[0])} to ${points(b.ci95[1])}, ${b.n.toLocaleString("en-US")} moves`}
            className="grid grid-cols-[4.2rem_1fr_3rem] items-center gap-3">
            <span className="num text-[13px] text-ink-2">{b.label}</span>
            <span className="relative block h-5">
              <span className="absolute inset-y-0 left-1/2 w-px bg-rule-strong" />
              <span className={cn("absolute top-1 h-3", b.diff >= 0 ? "left-1/2 rounded-r-[4px]" : "right-1/2 rounded-l-[4px]")}
                style={{ width: `${(Math.abs(b.diff) / max) * 50}%`, background: b.diff >= 0 ? OURS : "var(--flag)" }} />
              <span className="absolute top-1.5 h-2 border-x border-ink-2" style={{ left: at(b.ci95[0]), width: `${((b.ci95[1] - b.ci95[0]) / max) * 50}%` }}>
                <span className="absolute top-1/2 h-px w-full bg-ink-2" />
              </span>
            </span>
            <span className="num text-right text-[13px] font-semibold text-ink">{points(b.diff)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Exact next-word recall of four model sizes on famous books and on new text in the same style. */
export function RecallLines({ rows }: { rows: { model: string; famous: number; new: number }[] }) {
  const x = (i: number) => 66 + i * 102, y = (v: number) => 196 - v * 176;
  const series = [
    { key: "famous" as const, name: "Famous books", color: OURS },
    { key: "new" as const, name: "New text, same style", color: OTHER },
  ];
  return (
    <div className="border-y border-rule py-4">
      <p className="mb-1 flex flex-wrap justify-center gap-x-5 text-[12.5px] text-ink-2">
        {series.map((s) => <span key={s.key} className="flex items-center gap-1.5"><span aria-hidden className="h-[3px] w-4 rounded" style={{ background: s.color }} />{s.name}</span>)}
      </p>
      <svg viewBox="0 0 420 224" className="mx-auto w-full max-w-[520px]" role="img"
        aria-label={rows.map((r) => `${r.model}: famous books ${pct(r.famous)}, new text ${pct(r.new)}`).join("; ")}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1="46" x2="396" y1={y(v)} y2={y(v)} stroke="var(--rule)" />
            <text x="40" y={y(v) + 4} textAnchor="end" fontSize="11.5" fill="var(--ink-3)">{pct(v)}</text>
          </g>
        ))}
        {series.map((s) => (
          <g key={s.key}>
            <polyline points={rows.map((r, i) => `${x(i)},${y(r[s.key])}`).join(" ")} fill="none" stroke={s.color} strokeWidth="2" />
            {rows.map((r, i) => (
              <g key={r.model}>
                <title>{`${r.model}, ${s.name.toLowerCase()}: ${pct(r[s.key], 1)}`}</title>
                <circle cx={x(i)} cy={y(r[s.key])} r="4.5" fill={s.color} stroke="var(--paper)" strokeWidth="2" />
                <text x={x(i)} y={y(r[s.key]) + (s.key === "famous" ? -10 : 18)} textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--ink)">{pct(r[s.key])}</text>
              </g>
            ))}
          </g>
        ))}
        {rows.map((r, i) => <text key={r.model} x={x(i)} y="218" textAnchor="middle" fontSize="12" fill="var(--ink-3)">{r.model.replace("Qwen3-", "")}</text>)}
      </svg>
    </div>
  );
}
