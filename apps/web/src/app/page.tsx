import type { Metadata } from "next";
import Link from "next/link";
import { Bars, Diverging, Pairs } from "@/components/home/charts";
import { SpotTheHuman, type SpotData } from "@/components/home/spot";
import { preload } from "@/lib/server-data";
import { PHASES } from "@/lib/site/phases";

export const metadata: Metadata = {
  title: { absolute: "MoveLens: did a person or a machine choose this?" },
  description: "Research on telling human choices from machine choices, in chess and in text, with a game to try it yourself. By Dilip Nallamasa.",
};

const REPO = "https://github.com/dilipna/regan-chess-research";
const DOCS = `${REPO}/blob/HEAD/docs`;
const HOME = "/data/home.json", SPOT = "/data/spot_the_human.json";

interface Ci { ci95: [number, number] }
interface HomeData {
  detection: { games: number; bars: ({ key: string; label: string; auc: number } & Ci)[] };
  prediction: { positions: number; maia: number; qwen: number; engine_rule: number };
  control: { games: number; human_with: number; human_without: number; random: number };
  thinking: { positions: number; share_explained: number; bins: ({ label: string; n: number; diff: number } & Ci)[] };
  text: { human_docs: number; ours: Detector; fast_detectgpt: Detector };
  memory: { model: string; famous: number; new: number }[];
}
interface Detector { where: string; fpr: number; tpr: number }

// Home: try the question yourself, then the five findings with their real numbers, then how it was built.
// Every number comes from home.json and spot_the_human.json, which experiments/40 and 41 write from the result files.

const pct = (x: number, d = 0) => `${(Math.round(100 * x * 10 ** d + 1e-6) / 10 ** d).toFixed(d)}%`;
const points = (x: number) => `${x < 0 ? "\u2212" : "+"}${Math.abs(100 * x).toFixed(1)}`;

function Finding({ area, title, children, chart, href, link }: {
  area: string; title: string; children: React.ReactNode; chart: React.ReactNode; href: string; link: string;
}) {
  return (
    <article className="grid content-start gap-4 rounded-2xl border border-rule bg-paper p-5 sm:p-7">
      <div className="text-[13px] text-ink-3">{area}</div>
      <h3 className="font-serif text-[23px] leading-snug font-semibold text-ink">{title}</h3>
      <p className="text-[15.5px] leading-relaxed text-ink-2">{children}</p>
      {chart}
      <a href={href} className="w-fit text-[14.5px] text-brand underline-offset-4 hover:underline">{link}</a>
    </article>
  );
}

export default async function Home() {
  const d = await preload([HOME, SPOT]);
  const h = d[HOME] as HomeData, spot = d[SPOT] as SpotData;
  const { detection, prediction, control, text, thinking, memory } = h;
  const [engineOnly, withHuman] = detection.bars;
  const range = (c: Ci, f: (x: number) => string) => `95% interval ${f(c.ci95[0])} to ${f(c.ci95[1])}`;
  return (
    <main className="mx-auto grid w-full max-w-[1100px] flex-1 gap-14 px-4 pt-12 pb-24 sm:px-6 sm:pt-16">
      <header className="grid max-w-3xl gap-5">
        <h1 className="font-serif text-[38px] leading-[1.1] font-semibold text-ink sm:text-[52px]">Did a person or a machine choose this?</h1>
        <p className="text-[18px] leading-relaxed text-ink-2">
          I&apos;m Dilip Nallamasa. I test how well models can answer that question, on real chess games and on written text, and what a language model does inside when it answers.
        </p>
        <div className="flex flex-wrap gap-3 text-[15px] font-medium">
          <a href={REPO} className="rounded-lg bg-ink px-4 py-2.5 text-paper transition-opacity hover:opacity-90">Code on GitHub</a>
          <a href={`${DOCS}/TECHNICAL_REPORT.pdf`} className="rounded-lg border border-rule-strong px-4 py-2.5 text-ink transition-colors hover:border-ink">Technical report (PDF)</a>
        </div>
      </header>

      <SpotTheHuman data={spot} />

      <section aria-labelledby="findings-title" className="grid gap-5">
        <h2 id="findings-title" className="font-serif text-[30px] font-semibold text-ink">What I found</h2>
        <div className="grid gap-5 md:grid-cols-2">
          <Finding area="Chess" title="Knowing how people play makes hidden engine moves easier to catch"
            href="/results#hybrid" link="All results"
            chart={<Bars min={0.5} max={1} caption="Score is ROC-AUC. Bars start at 0.5, which is guessing; 1 is perfect."
              bars={detection.bars.map((b) => ({ label: b.label, value: b.auc, text: b.auc.toFixed(3), main: b.key === "C_sf_maia", note: range(b, (x) => x.toFixed(3)) }))} />}>
            I swapped some moves in real games for a chess engine&apos;s and asked detectors which games had been changed. Adding a model of human play raised the
            score from {engineOnly.auc.toFixed(3)} to {withHuman.auc.toFixed(3)} on {detection.games} games by players the detectors had never seen.
          </Finding>

          <Finding area="Chess and language models" title="A general language model is a poor judge of what people play"
            href="/results" link="Full comparison"
            chart={<Bars max={0.7} caption={`How often each one names the human's move, over ${prediction.positions.toLocaleString("en-US")} positions.`}
              bars={[
                { label: "Maia-3, a chess model (79 million parameters)", value: prediction.maia, text: pct(prediction.maia) },
                { label: "Always guess the engine's favourite", value: prediction.engine_rule, text: pct(prediction.engine_rule) },
                { label: "Qwen3-8B, a language model (8 billion)", value: prediction.qwen, text: pct(prediction.qwen), main: true },
              ]} />}>
            The language model is about 100 times larger than the chess model and saw the engine&apos;s evaluations in its prompt. It still did worse than a rule that
            ignores the player and always names the engine&apos;s favourite move. With the evaluations removed, on {control.games} of the games, it named the human&apos;s
            move {pct(control.human_without, 1)} of the time. Picking a legal move at random gets {pct(control.random, 1)}.
          </Finding>

          <Finding area="AI-written text" title="A detector whose false alarms stay close to the promised rate"
            href={`${DOCS}/paper/textdet.pdf`} link="Paper draft (PDF)"
            chart={<Bars max={0.3} mark={{ at: 0.01, label: "The 1% target" }}
              caption="Highest share of human texts wrongly flagged, over four unseen kinds of writing and three shorter lengths. Scoring model: Qwen3-0.6B, instruction-tuned. Added after the main comparison."
              bars={[
                { label: "Fast-DetectGPT, recalibrated", value: text.fast_detectgpt.fpr, text: pct(text.fast_detectgpt.fpr, 1), note: `Worst case: ${text.fast_detectgpt.where}` },
                { label: "This project", value: text.ours.fpr, text: pct(text.ours.fpr, 1), main: true, note: `Worst case: ${text.ours.where}` },
              ]} />}>
            Both detectors were set to wrongly flag 1% of human writing. On new kinds of text, only the one built on Kenneth Regan&apos;s published chess statistics
            stayed near that. The cost is that it catches less AI text: {pct(text.ours.tpr)} against {pct(text.fast_detectgpt.tpr)}.
          </Finding>

          <Finding area="Human decisions" title="Long thinks go with worse moves, and hard positions explain little of it"
            href={`${DOCS}/paper/thinking_time.pdf`} link="Paper draft (PDF)"
            chart={<Diverging max={0.15} left="worse than expected" right="better"
              caption={`How often players found the best move, minus what a model of players at their rating expects, in percentage points. ${thinking.positions.toLocaleString("en-US")} moves.`}
              rows={thinking.bins.map((b) => ({ label: b.label, value: b.diff, text: points(b.diff), note: `${b.n.toLocaleString("en-US")} moves, ${range(b, points)}` }))} />}>
            Regan reported this for tournament chess. I found the same pattern in online games. The difficulty I could measure with a chess engine
            accounted for {pct(thinking.share_explained)} of it.
          </Finding>

          <Finding area="Inside language models" title="The biggest model I tested recited less, not more"
            href="/latent/recall" link="See it layer by layer"
            chart={<Pairs a="Famous books" b="New text in the same style" caption="Share of next words predicted exactly. Eight sources, four sizes of Qwen3."
              rows={memory.map((m) => ({ label: m.model.replace("Qwen3-", ""), a: m.famous, b: m.new }))} />}>
            From 0.6 to 4 billion parameters, Qwen3 recites more and more of famous books. The 8-billion model recites far less. The drop held up in a second,
            independent implementation and after checking the model files against the official release.
          </Finding>

          <article className="grid content-start gap-4 rounded-2xl border border-rule bg-paper p-5 sm:p-7">
            <div className="text-[13px] text-ink-3">Engineering</div>
            <h3 className="font-serif text-[23px] leading-snug font-semibold text-ink">How it was built</h3>
            <ul className="grid gap-4 text-[15.5px] leading-relaxed text-ink-2">
              <li>
                <b className="text-ink">A 16 GB model on a 4 GB laptop GPU.</b> Qwen3-8B is streamed one layer at a time and scores every legal move in a single pass.{" "}
                <a className="text-brand underline decoration-brand/50 underline-offset-4 hover:decoration-brand" href={`${REPO}/blob/HEAD/services/analyzer/qwen/packed.py`}>Code</a>
              </li>
              <li>
                <b className="text-ink">No player in both training and test.</b> Games are split by groups of connected players, and a test fails if one leaks.{" "}
                <a className="text-brand underline decoration-brand/50 underline-offset-4 hover:decoration-brand" href={`${REPO}/blob/HEAD/tests/test_leakage.py`}>Test</a>
              </li>
              <li>
                <b className="text-ink">Numbers you can recompute.</b> A separate script recalculates the main chess results from saved predictions, and the papers refuse to
                build if a claim no longer matches its data.{" "}
                <Link className="text-brand underline decoration-brand/50 underline-offset-4 hover:decoration-brand" href="/engineering">Evidence</Link>
              </li>
            </ul>
          </article>
        </div>
      </section>

      <details id="all-pages" className="group scroll-mt-20 rounded-xl border border-rule bg-paper">
        <summary className="cursor-pointer list-none px-5 py-4 text-[15px] font-medium text-ink">
          <span className="mr-2 inline-block transition-transform group-open:rotate-90">›</span>All pages, by phase
        </summary>
        <div className="grid gap-8 border-t border-rule px-5 py-6 md:grid-cols-2">
          {PHASES.map((p) => (
            <div key={p.id} id={`phase-${p.n}`} className="grid content-start gap-4">
              <h3 className="font-serif text-[20px] font-semibold text-ink">Phase {p.n} · {p.label} <span className="text-[15px] font-normal text-ink-3">({p.plain.toLowerCase()})</span></h3>
              {p.groups.map((grp) => (
                <div key={grp.title} className="grid gap-1">
                  <div className="text-[12px] font-medium tracking-wide text-ink-4 uppercase">{grp.title}</div>
                  {grp.compact ? (
                    <p className="text-[14px] leading-relaxed text-ink-3">
                      {grp.links.map((l, k) => <span key={l.href}>{k > 0 && <span aria-hidden> · </span>}<Link href={l.href} className="text-ink-2 underline-offset-2 hover:text-ink hover:underline">{l.label}</Link></span>)}
                    </p>
                  ) : (
                    <ul className="grid gap-0.5">
                      {grp.links.map((l) => (
                        <li key={l.href} className="grid grid-cols-[2.5rem_minmax(0,1fr)] gap-2 rounded px-1 py-1 text-[14.5px] hover:bg-paper-2">
                          <span className="num text-ink-4">{l.n}</span>
                          <span>
                            <Link href={l.href} className="text-ink hover:underline">{l.label}</Link> <span className="text-ink-3">· {l.blurb}</span>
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
    </main>
  );
}
