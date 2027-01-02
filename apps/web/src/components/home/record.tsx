// The research record: the report and paper drafts, what the work does not claim, under whom it was done, and how to cite it.
import { RESEARCH } from "@/lib/site/research";

const BLOB = `${RESEARCH.repo}/blob/HEAD`;

const PAPERS = [
  {
    title: "Human or machine? Engine-assistance detection in chess with statistics, human-behaviour models and an LLM, and what the LLM remembers",
    status: "Technical report, 2026",
    note: "All the chess and text results, with their intervals.",
    pdf: `${BLOB}/docs/TECHNICAL_REPORT.pdf`, source: `${BLOB}/docs/TECHNICAL_REPORT.md`,
  },
  {
    title: "Best Next Word, Best Next Move: A Frequentist Test for Machine-Written Text from Regan's Model of Chess Decisions",
    status: "Paper draft",
    note: "A chess-cheating test carried over to writing, with a calibrated false-alarm rate.",
    pdf: `${BLOB}/docs/paper/textdet.pdf`, source: `${BLOB}/docs/paper/textdet.md`,
  },
  {
    title: "Is Thinking Bad for You? A Held-Out Test of Regan's Time and Quality Finding in Online Rapid Chess",
    status: "Paper draft",
    note: "The pattern replicates online, and measurable difficulty explains little of it.",
    pdf: `${BLOB}/docs/paper/thinking_time.pdf`, source: `${BLOB}/docs/paper/thinking_time.md`,
  },
  {
    title: "Does the Softmax Fail for Chess? A Held-Out Test of Regan's Loglog-Linear Model of Human Move Choice",
    status: "Paper draft",
    note: "The two links predict moves equally well; they differ in calibration.",
    pdf: `${BLOB}/docs/paper/loglog_link.pdf`, source: `${BLOB}/docs/paper/loglog_link.md`,
  },
];

export function Papers() {
  return (
    <ol className="grid gap-5">
      {PAPERS.map((p) => (
        <li key={p.title} className="grid gap-1">
          <a href={p.pdf} className="font-serif text-[18px] leading-snug font-semibold text-ink underline-offset-3 hover:text-brand hover:underline">{p.title}</a>
          <span className="text-[13.5px] text-ink-3">{RESEARCH.author} · <i>{p.status}</i></span>
          <span className="text-[14.5px] text-ink-2">{p.note}</span>
          <span className="text-[13.5px]"><a className="link" href={p.pdf}>PDF</a> <span className="text-ink-4">/</span> <a className="link" href={p.source}>Markdown</a></span>
        </li>
      ))}
    </ol>
  );
}

export function Limitations() {
  return (
    <ul className="prose-article list-disc space-y-1.5 pl-5 marker:text-ink-4">
      <li>The statistical model is my own reconstruction from Prof. Regan&apos;s public material. It is not his production analyzer.</li>
      <li>The engine moves in the detection tests were inserted on purpose. No real player is accused of anything.</li>
      <li>The move-prediction and thinking-time results come from online games, mostly 10-minute rapid, and may not carry over to tournament play.</li>
      <li>The repeated-check result uses public writing, not student essays, and small open detectors, not commercial ones.</li>
      <li>The paper drafts have not been peer reviewed.</li>
    </ul>
  );
}

export function About() {
  return (
    <p className="prose-article">
      I did this work under <b className="font-semibold text-ink">{RESEARCH.professor}</b> ({RESEARCH.department}), with {RESEARCH.meetings}. It builds
      on his published work on engine assistance in chess: see <a className="link" href={RESEARCH.talk}>his talk</a> and{" "}
      <a className="link" href={RESEARCH.guide}>his user guide</a>. The code, the experiments and the tests that check them are{" "}
      <a className="link" href={RESEARCH.repo}>public on GitHub</a>.
    </p>
  );
}

export const BIBTEX = `@misc{nallamasa2026humanormachine,
  author       = {Nallamasa, Dilip},
  title        = {Human or Machine? Engine-Assistance Detection in Chess with Statistics,
                  Human-Behaviour Models and an {LLM}, and What the {LLM} Remembers},
  year         = {2026},
  howpublished = {Technical report},
  url          = {${BLOB}/docs/TECHNICAL_REPORT.pdf}
}`;
