// Small charts for the home page. Every bar is labelled by its row and shows its value, so nothing depends on colour:
// the brand colour marks the row the card is about and grey marks what it is compared with.
import { cn } from "@/lib/utils";

export interface Bar { label: string; value: number; text: string; main?: boolean; note?: string }

/** Horizontal bars on one scale from `min` to `max`, with an optional reference line. */
export function Bars({ bars, min = 0, max, mark, caption }: { bars: Bar[]; min?: number; max: number; mark?: { at: number; label: string }; caption: string }) {
  const x = (v: number) => `${Math.max(0, Math.min(100, (100 * (v - min)) / (max - min)))}%`;
  return (
    <figure className="grid gap-3">
      <ul className="grid gap-2.5">
        {bars.map((b) => (
          <li key={b.label} title={b.note} className="grid gap-1">
            <div className="flex items-baseline justify-between gap-3 text-[14px]">
              <span className="text-ink-2">{b.label}</span>
              <span className={cn("num", b.main ? "font-semibold text-ink" : "text-ink-2")}>{b.text}</span>
            </div>
            <div className="relative h-2.5 rounded-r bg-paper-3">
              <div className="h-full min-w-[2px] rounded-r" style={{ width: x(b.value), background: b.main ? "var(--brand)" : "var(--ink-4)" }} />
              {mark && <span aria-hidden className="absolute -top-0.5 h-3.5 w-px bg-ink" style={{ left: x(mark.at) }} />}
            </div>
          </li>
        ))}
      </ul>
      <figcaption className="text-[12.5px] leading-snug text-ink-3">{mark && <><span aria-hidden className="mr-1.5 inline-block h-3 w-px bg-ink align-middle" />{mark.label}. </>}{caption}</figcaption>
    </figure>
  );
}

/** Bars growing left or right from zero. */
export function Diverging({ rows, max, left, right, caption }: {
  rows: { label: string; value: number; text: string; note?: string }[]; max: number; left: string; right: string; caption: string;
}) {
  return (
    <figure className="grid gap-3">
      <div className="grid gap-1.5">
        <div aria-hidden className="grid grid-cols-[4.6rem_1fr_3.2rem] gap-2 text-[12px] text-ink-3">
          <span /><span className="flex justify-between"><span>{left}</span><span>{right}</span></span><span />
        </div>
        <ul className="grid gap-1.5">
          {rows.map((r) => {
            const w = `${(50 * Math.min(Math.abs(r.value), max)) / max}%`;
            return (
              <li key={r.label} title={r.note} className="grid grid-cols-[4.6rem_1fr_3.2rem] items-center gap-2 text-[14px]">
                <span className="text-ink-2">{r.label}</span>
                <span className="relative h-3.5 bg-paper-3">
                  <span className={cn("absolute inset-y-0", r.value < 0 ? "right-1/2 rounded-l" : "left-1/2 rounded-r")} style={{ width: w, background: r.value < 0 ? "var(--viz-2)" : "var(--viz-1)" }} />
                  <span aria-hidden className="absolute inset-y-0 left-1/2 w-px bg-ink-3" />
                </span>
                <span className="num text-right text-ink">{r.text}</span>
              </li>
            );
          })}
        </ul>
      </div>
      <figcaption className="text-[12.5px] leading-snug text-ink-3">{caption}</figcaption>
    </figure>
  );
}

/** Two values per row on a 0 to 100% track. */
export function Pairs({ rows, a, b, caption }: { rows: { label: string; a: number; b: number }[]; a: string; b: string; caption: string }) {
  const pct = (v: number) => `${Math.round(100 * v)}%`;
  return (
    <figure className="grid gap-3">
      <div className="flex flex-wrap gap-x-5 gap-y-1 text-[13px] text-ink-2">
        <span className="flex items-center gap-1.5"><span aria-hidden className="size-2.5 rounded-full bg-brand" />{a}</span>
        <span className="flex items-center gap-1.5"><span aria-hidden className="size-2.5 rounded-full border-2 border-ink-3" />{b}</span>
      </div>
      <ul className="grid gap-2">
        {rows.map((r) => (
          <li key={r.label} className="grid grid-cols-[3rem_1fr_5.6rem] items-center gap-2 text-[14px]">
            <span className="text-ink-2">{r.label}</span>
            <span className="relative h-3">
              <span aria-hidden className="absolute top-1/2 h-px w-full bg-rule-strong" />
              <span aria-hidden className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-ink-4" style={{ left: `${100 * Math.min(r.a, r.b)}%`, width: `${100 * Math.abs(r.a - r.b)}%` }} />
              <span aria-hidden className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-ink-3 bg-paper" style={{ left: `${100 * r.b}%` }} />
              <span aria-hidden className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-brand" style={{ left: `${100 * r.a}%` }} />
            </span>
            <span className="num text-right text-ink">{pct(r.a)} <span className="text-ink-3">/ {pct(r.b)}</span></span>
          </li>
        ))}
      </ul>
      <figcaption className="text-[12.5px] leading-snug text-ink-3">{caption}</figcaption>
    </figure>
  );
}
