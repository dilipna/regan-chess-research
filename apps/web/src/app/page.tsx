import type { Metadata } from "next";
import Link from "next/link";
import { Code2, FileText, Play, ScrollText } from "lucide-react";
import { Contents } from "@/components/home/contents";
import { Bars, Figure, RecallLines, TeaserFigure, ThinkingRows, type Bin, type Ci } from "@/components/home/figures";
import { About, BIBTEX, Limitations, Papers } from "@/components/home/record";
import { SpotTheHuman, type SpotData } from "@/components/home/spot";
import { preload } from "@/lib/server-data";
import { PHASES } from "@/lib/site/phases";
import { RESEARCH } from "@/lib/site/research";
import { cn } from "@/lib/utils";

const TITLE = "Human or Machine? — research by Dilip Nallamasa";
const SUMMARY = "Detecting engine assistance in chess and AI-written text with models of how people actually behave. Results, an interactive demo, code and paper drafts.";

export const metadata: Metadata = {
  title: { absolute: TITLE },
  description: SUMMARY,
  openGraph: { type: "website", siteName: "MoveLens", title: TITLE, description: SUMMARY },
};

const BLOB = `${RESEARCH.repo}/blob/HEAD`;
const HOME = "/data/home.json", SPOT = "/data/spot_the_human.json";

interface HomeData {
  detection: { games: number; bars: ({ key: string; label: string; auc: number } & Ci)[]; gain: { delta: number } & Ci };
  prediction: { positions: number; maia: number; qwen: number; engine_rule: number };
  control: { games: number; human_with: number; human_without: number; random: number };
  thinking: { positions: number; share_explained: number; bins: Bin[] };
  text: { human_docs: number; machine_docs: number; ours: Detector; fast_detectgpt: Detector };
  memory: { model: string; famous: number; new: number }[];
  people: {
    writers: number; detectors: number; cells: number; cells_above: number; cells_predicted: number;
    sources: { label: string; single: Span; ten: Span; corrected: Span }[];
    ten: Span; twenty: Span; share: Span; caught_before: number; caught_after: number;
  };
}
type Span = [number, number];
interface Detector { where: string; fpr: number; tpr: number }

// Home: a research page. Title, the main figure, abstract, a demo, six results, how it was built, papers, limits, citation.
// Every number comes from home.json and spot_the_human.json, which experiments/40 and 41 write from the result files.

const pct = (x: number, d = 0) => `${(Math.round(100 * x * 10 ** d + 1e-6) / 10 ** d).toFixed(d)}%`;
const span = ([lo, hi]: Span, d = 0) => (pct(lo, d) === pct(hi, d) ? pct(lo, d) : `${pct(lo, d)}–${pct(hi, d)}`);
const count = (x: number) => x.toLocaleString("en-US");

const CONTENTS: [string, string][] = [
  ["#abstract", "Abstract"],
  ["#demo", "Demo"],
  ["#results", "Results"],
  ["#method", "How it was built"],
  ["#papers", "Reports and drafts"],
  ["#limitations", "Limitations"],
  ["#about", "About"],
  ["#cite", "Citation"],
];

function Section({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="grid scroll-mt-20 gap-4">
      <h2 id={`${id}-title`} className="font-serif text-[27px] leading-tight font-semibold tracking-tight text-ink">{title}</h2>
      {children}
    </section>
  );
}

function Result({ n, title, children, figure, links }: { n: number; title: string; children: React.ReactNode; figure: React.ReactNode; links: React.ReactNode }) {
  return (
    <article className="grid gap-4">
      <h3 className="font-serif text-[21px] leading-snug font-semibold text-ink"><span className="text-ink-4">{n}.</span> {title}</h3>
      <p className="prose-article">{children}</p>
      {figure}
      <p className="flex flex-wrap gap-x-5 gap-y-1 text-[14px]">{links}</p>
    </article>
  );
}

function Table({ head, rows, ours }: { head: string[]; rows: React.ReactNode[][]; ours: number }) {
  return (
    <div className="scroll-x">
      <table className="w-full border-y border-rule-strong text-[14px]">
        <thead>
          <tr className="border-b border-rule">{head.map((h, i) => <th key={h} scope="col" className={cn("px-2 py-2 font-semibold text-ink", i ? "text-right" : "text-left")}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, k) => (
            <tr key={k} className={cn("border-b border-rule last:border-0", k === ours && "bg-brand-soft")}>
              {r.map((c, i) => i ? <td key={i} className="num px-2 py-2 text-right text-ink">{c}</td> : <th key={i} scope="row" className="px-2 py-2 text-left font-normal text-ink-2">{c}</th>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default async function Home() {
  const d = await preload([HOME, SPOT]);
  const h = d[HOME] as HomeData, spot = d[SPOT] as SpotData;
  const { detection, prediction, control, text, thinking, memory, people } = h;
  const [engineOnly, withHuman] = detection.bars;
  const quick = thinking.bins[0], long = thinking.bins.find((b) => b.label.startsWith("30"))!;
  const famous = (m: string) => pct(memory.find((x) => x.model === m)!.famous);
  const detector: Record<string, string> = { B_sf: "Engine statistics only", C_sf_maia: "+ model of human play (Maia-3)", D_sf_maia_seq: "+ order of moves" };
  return (
    <main className="mx-auto w-full max-w-[1160px] flex-1 px-4 pb-24 sm:px-6">
      <header className="mx-auto grid max-w-[860px] justify-items-center gap-4 pt-12 pb-10 text-center sm:pt-16">
        <p className="text-[13.5px] text-ink-3">Technical report · December 2026</p>
        <h1 className="font-serif text-[42px] leading-[1.08] font-semibold tracking-tight text-ink sm:text-[58px]">Human or Machine?</h1>
        <p className="max-w-2xl font-serif text-[20px] leading-snug text-ink-2 sm:text-[23px]">
          Detecting engine assistance in chess and AI-written text with models of how people actually behave
        </p>
        <p className="mt-2 text-[17px]"><a href={RESEARCH.profile} className="link font-medium">{RESEARCH.author}</a></p>
        <p className="-mt-2 text-[14.5px] leading-relaxed text-ink-3">{RESEARCH.department}<br />{RESEARCH.under}</p>
        <div className="mt-2 flex flex-wrap justify-center gap-2">
          <a className="btn" href={`${BLOB}/docs/TECHNICAL_REPORT.pdf`}><FileText aria-hidden className="size-4" />Technical report</a>
          <a className="btn" href="#papers"><ScrollText aria-hidden className="size-4" />Paper drafts</a>
          <a className="btn" href={RESEARCH.repo}><Code2 aria-hidden className="size-4" />Code</a>
          <a className="btn" href="#demo"><Play aria-hidden className="size-4" />Demo</a>
        </div>
      </header>

      <div className="mx-auto max-w-[1000px]">
        <TeaserFigure bars={detection.bars} fast={text.fast_detectgpt.fpr} ours={text.ours.fpr} bins={thinking.bins} games={detection.games} />
      </div>

      <div className="mt-14 grid justify-center gap-8 xl:grid-cols-[160px_minmax(0,720px)_160px]">
        <Contents items={CONTENTS} />

        <div className="mx-auto grid w-full max-w-[720px] min-w-0 gap-16">
          <Section id="abstract" title="Abstract">
            <p className="prose-article">
              <b className="font-semibold text-ink">Did a person or a machine choose this?</b> Detectors of machine help face that question in chess and in
              writing, and answering it takes a model of what a person would have done. I build such models on top of Prof. Kenneth Regan&apos;s published
              statistics of chess decisions. In chess, adding a model of human play raises engine-assistance detection from {engineOnly.auc.toFixed(3)} to{" "}
              {withHuman.auc.toFixed(3)} ROC-AUC. Carried over to text, the same test wrongly flags at most {pct(text.ours.fpr, 1)} of human writing on unseen kinds of text,
              where a recalibrated Fast-DetectGPT reaches {pct(text.fast_detectgpt.fpr, 1)}, though it catches less AI text. Set to flag 1% of
              single honest texts, four open AI-text detectors flag {span(people.ten)} of honest writers once ten of their texts are checked. I also find that a general language
              model is a weak model of how people play, that long thinks go with worse moves, and that the largest model I tested recites less than smaller ones.
            </p>
            <dl className="grid grid-cols-2 gap-x-6 gap-y-3 border-y border-rule py-4 sm:grid-cols-4">
              {[[count(prediction.positions), "held-out chess positions"], [count(detection.games), "test games, unseen players"],
                [count(text.human_docs + text.machine_docs), "human and AI texts"], ["16 GB", "model run on a 4 GB laptop GPU"]].map(([v, k]) => (
                <div key={k} className="flex flex-col">
                  <dt className="text-[12.5px] leading-snug text-ink-3">{k}</dt>
                  <dd className="num order-first font-serif text-[24px] leading-tight font-semibold text-ink">{v}</dd>
                </div>
              ))}
            </dl>
          </Section>

          <Section id="demo" title="Can you spot the human?">
            <p className="prose-article">
              Each position comes from a real online game. One arrow is the move the player made; the other is the chess engine&apos;s first choice. Pick the
              person&apos;s. You need no chess knowledge, and guessing gets 50%. Two models answer the same positions.
            </p>
            <SpotTheHuman data={spot} />
          </Section>

          <Section id="results" title="What I found">
            <div className="grid gap-14">
              <Result n={1} title="Knowing how people play makes hidden engine moves easier to catch"
                figure={
                  <Figure label="Table 1" caption={<>Detecting games with inserted engine moves, ROC-AUC (0.5 is guessing, 1 is perfect). The human model adds{" "}
                    {`+${detection.gain.delta.toFixed(3)}`} (95% interval +{detection.gain.ci95[0].toFixed(3)} to +{detection.gain.ci95[1].toFixed(3)}), by paired bootstrap over games.</>}>
                    <Table head={["Detector", "ROC-AUC", "95% interval"]} ours={1}
                      rows={detection.bars.map((b) => [detector[b.key] ?? b.label, b.auc.toFixed(3), `${b.ci95[0].toFixed(3)}–${b.ci95[1].toFixed(3)}`])} />
                  </Figure>
                }
                links={<><Link className="link" href="/results#hybrid">All results</Link><a className="link" href={`${BLOB}/docs/TECHNICAL_REPORT.pdf`}>Technical report (PDF)</a></>}>
                I replaced some moves in real games with a chess engine&apos;s and asked detectors which games had been changed. Adding a model of how players at
                that rating behave raised the score on {detection.games} games by players the detectors had never seen.
              </Result>

              <Result n={2} title="A general language model is a poor judge of what people play"
                figure={
                  <Figure label="Figure 2" caption={<>Share of {count(prediction.positions)} held-out positions in which each predicts the move the player made.</>}>
                    <Bars max={0.65} bars={[
                      { label: "Maia-3, a chess model (79M parameters)", value: prediction.maia, color: "var(--human)" },
                      { label: "Always the engine's first choice", value: prediction.engine_rule, color: "var(--engine)" },
                      { label: "Qwen3-8B, a language model (8B)", value: prediction.qwen, color: "var(--llm)" },
                    ]} />
                  </Figure>
                }
                links={<Link className="link" href="/results">Full comparison</Link>}>
                Qwen3-8B has about 100 times the parameters of the chess model, and its prompt included the engine&apos;s evaluations. It still did worse than a
                rule that ignores the player and always names the engine&apos;s first choice. With the evaluations removed, on {control.games} of the games, it
                named the player&apos;s move {pct(control.human_without, 1)} of the time; a random legal move gets {pct(control.random, 1)}.
              </Result>

              <Result n={3} title="A detector of AI-written text with false alarms near the promised rate"
                figure={
                  <Figure label="Table 2" caption={<>Both detectors set to wrongly flag 1% of human writing. Worst case over four unseen domains and three shorter
                    lengths ({text.fast_detectgpt.where} for Fast-DetectGPT, {text.ours.where} for this work); {count(text.human_docs)} human and{" "}
                    {count(text.machine_docs)} machine texts from RAID; scoring model Qwen3-0.6B, instruction-tuned. Added after the main comparison.</>}>
                    <Table head={["Method", "Human writing wrongly flagged", "AI text caught"]} ours={1}
                      rows={[["Fast-DetectGPT, recalibrated", pct(text.fast_detectgpt.fpr, 1), pct(text.fast_detectgpt.tpr)],
                        ["This work", pct(text.ours.fpr, 1), pct(text.ours.tpr)]]} />
                  </Figure>
                }
                links={<a className="link" href={`${BLOB}/docs/paper/textdet.pdf`}>Paper draft (PDF)</a>}>
                Regan&apos;s chess test asks whether a player agreed with the engine more often than people of that strength do. I carried it over to text: a
                language model&apos;s likeliest next word plays the engine&apos;s best move, and a model of human word choice, fitted only on human writing,
                says how often a person would pick it. The price of fewer false alarms is that it catches less AI text.
              </Result>

              <Result n={4} title="Long thinks go with worse moves, and hard positions explain little of it"
                figure={
                  <Figure label="Figure 3" caption={<>Best-move rate minus the rate a model of players at that rating expects, in percentage points, by time spent
                    on the move; thin lines are 95% intervals. {count(thinking.positions)} moves.</>}>
                    <ThinkingRows bins={thinking.bins} />
                  </Figure>
                }
                links={<a className="link" href={`${BLOB}/docs/paper/thinking_time.pdf`}>Paper draft (PDF)</a>}>
                Regan reported this for tournament chess; I found the same pattern in online games. Moves made in under 2 seconds found the best move{" "}
                {Math.abs(100 * quick.diff).toFixed(1)} points more often than expected of players at that rating, and moves made after 30–60 seconds{" "}
                {Math.abs(100 * long.diff).toFixed(1)} points less often. Difficulty that a chess engine can measure accounts for{" "}
                {pct(thinking.share_explained)} of the pattern.
              </Result>

              <Result n={5} title="The largest language model I tested recited less, not more"
                figure={
                  <Figure label="Figure 4" caption={<>Share of exact next words predicted on eight sources, four sizes of Qwen3: famous books and new text in the
                    same style.</>}>
                    <RecallLines rows={memory} />
                  </Figure>
                }
                links={<Link className="link" href="/latent/recall">See it layer by layer</Link>}>
                Recall of famous books climbs from {famous("Qwen3-0.6B")} at 0.6 billion parameters to {famous("Qwen3-4B")} at 4 billion, then falls to{" "}
                {famous("Qwen3-8B")} at 8 billion. The drop held in a second, independent implementation and after checking the model files against the official
                release.
              </Result>

              <Result n={6} title="The more an honest writer is checked, the more likely a false accusation"
                figure={
                  <Figure label="Table 3" caption={<>Honest writers wrongly flagged when the bar is set to flag 1% of single honest texts. Ranges over {people.detectors}{" "}
                    open detectors (Fast-DetectGPT, Binoculars, Desklib, RADAR); {count(people.writers)} writers, all texts from before ChatGPT. Corrected: the bar is set on other
                    honest people instead of single texts. Plan and analysis were fixed before these texts were scored.</>}>
                    <Table head={["Kind of writing", "1 text", "10 texts", "10 texts, corrected"]} ours={-1}
                      rows={people.sources.map((s) => [s.label, span(s.single), span(s.ten, 1), span(s.corrected)])} />
                  </Figure>
                }
                links={<><a className="link" href={`${BLOB}/false_accusations/README.md`}>Study and audit tool</a><a className="link" href={`${BLOB}/false_accusations/studies/writers/PLAN.md`}>Plan</a></>}>
                Some people always write a little like a machine, so more of their texts do not clear them. Between {pct(people.share[0])} and{" "}
                {pct(people.share[1])} of a detector&apos;s score came from who wrote the text, and that share predicted the false-alarm rate in {people.cells_predicted} of{" "}
                {people.cells} tests. The correction has a price: with every text rewritten by GPT-5.4, the best detector caught {pct(people.caught_before)} of simulated
                cheaters before it and {pct(people.caught_after)} after. The detector in result 3 has not been put through this check.
              </Result>
            </div>
          </Section>

          <Section id="method" title="How it was built">
            <ul className="prose-article list-disc space-y-2 pl-5 marker:text-ink-4">
              <li>Games are split by groups of connected players, so no player appears in both training and test; a <a className="link" href={`${BLOB}/tests/test_leakage.py`}>test</a> fails if one does.</li>
              <li>Stockfish values every legal move in the test positions, and chess results carry 95% intervals from resampling whole games.</li>
              <li>Qwen3-8B, 16 GB of weights, runs on a 4 GB laptop GPU: it is <a className="link" href={`${BLOB}/services/analyzer/qwen/packed.py`}>streamed one layer at a time</a> and scores every legal move in a single pass.</li>
              <li>A separate script recomputes the main chess results from saved predictions, and the paper builds stop if a claim no longer matches its data (<Link className="link" href="/engineering">evidence</Link>).</li>
              <li>This site explains each model step by step, in the <Link className="link" href="/chess">chess study</Link> and in an <Link className="link" href="/latent">interactive account of what happens inside a language model</Link>.</li>
            </ul>
          </Section>

          <Section id="papers" title="Reports and paper drafts">
            <Papers />
          </Section>

          <Section id="limitations" title="Limitations">
            <Limitations />
          </Section>

          <Section id="about" title="About this work">
            <About />
          </Section>

          <Section id="cite" title="Citation">
            <pre className="rounded-md border border-rule bg-paper-2 p-4 font-mono text-[12.5px] leading-relaxed whitespace-pre-wrap text-ink-2 [overflow-wrap:anywhere]">{BIBTEX}</pre>
          </Section>

          <details id="all-pages" className="group scroll-mt-20 border-t border-rule pt-5">
            <summary className="cursor-pointer list-none font-serif text-[19px] font-semibold text-ink">
              <span aria-hidden className="mr-2 inline-block text-ink-4 transition-transform group-open:rotate-90">›</span>All pages, by phase
            </summary>
            <div className="mt-5 grid gap-8">
              {PHASES.map((p) => (
                <div key={p.id} id={`phase-${p.n}`} className="grid content-start gap-4">
                  <h3 className="font-serif text-[18px] font-semibold text-ink">Phase {p.n} · {p.label} <span className="font-sans text-[14px] font-normal text-ink-3">({p.plain.toLowerCase()})</span></h3>
                  {p.groups.map((grp) => (
                    <div key={grp.title} className="grid gap-1">
                      <div className="eyebrow">{grp.title}</div>
                      {grp.compact ? (
                        <p className="text-[14px] leading-relaxed text-ink-3">
                          {grp.links.map((l, k) => <span key={l.href}>{k > 0 && <span aria-hidden> · </span>}<Link href={l.href} className="text-ink-2 underline-offset-2 hover:text-ink hover:underline">{l.label}</Link></span>)}
                        </p>
                      ) : (
                        <ul className="grid gap-0.5">
                          {grp.links.map((l) => (
                            <li key={l.href} className="grid grid-cols-[2.5rem_minmax(0,1fr)] gap-2 py-0.5 text-[14.5px]">
                              <span className="num text-ink-4">{l.n}</span>
                              <span>
                                <Link href={l.href} className="link">{l.label}</Link> <span className="text-ink-3">· {l.blurb}</span>
                                {l.parts && <span className="mt-0.5 block text-[13px] text-ink-4">{l.parts.map((x, k) => <span key={x.href}>{k > 0 && " · "}<Link href={x.href} className="hover:text-ink">{x.label}</Link></span>)}</span>}
                              </span>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </details>
        </div>
        <div aria-hidden className="hidden xl:block" />
      </div>
    </main>
  );
}
