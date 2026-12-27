"use client";

import { useState } from "react";
import { Board } from "@/components/report/board";
import { cn } from "@/lib/utils";

export interface SpotMove { uci: string; san: string; words: string; maia: number; qwen: number }
export interface SpotRound {
  fen: string; side: "white" | "black"; elo: number; move_number: number;
  human: SpotMove; engine: SpotMove; maia_correct: number; qwen_correct: number; human_first: boolean;
}
export interface SpotData {
  pool: { positions: number; games: number };
  models: { M: { accuracy: number }; Q: { accuracy: number } };
  rounds: SpotRound[];
}

const SET = 8; // two positions from each of the four rating bands
// Two board colours that stay apart for colour-blind readers; each button also names its move in words.
const COLORS = ["#0b5d1e", "#7a1fa2"] as const;
const pct = (x: number) => `${Math.round(100 * x)}%`;
const total = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

export function SpotTheHuman({ data }: { data: SpotData }) {
  const sets = Math.floor(data.rounds.length / SET);
  const [set, setSet] = useState(0);
  const [picks, setPicks] = useState<boolean[]>([]); // one entry per answered round: was the human's move chosen?
  const [shown, setShown] = useState(0); // the round on the board
  const rounds = data.rounds.slice(set * SET, (set + 1) * SET);
  const r = rounds[shown];
  const answered = picks.length > shown;
  const finished = picks.length === SET && shown === SET - 1;
  const options = r.human_first ? [r.human, r.engine] : [r.engine, r.human];
  const seen = rounds.slice(0, picks.length);
  const score = { you: picks.filter(Boolean).length, maia: total(seen.map((x) => x.maia_correct)), qwen: total(seen.map((x) => x.qwen_correct)) };

  const verdict = (correct: number) => (correct === 1 ? "right" : correct === 0 ? "fooled" : "undecided");

  return (
    <section aria-labelledby="spot-title" className="grid gap-6 rounded-2xl border border-rule bg-paper p-5 sm:p-7">
      <div className="grid gap-2">
        <h2 id="spot-title" className="font-serif text-[26px] leading-tight font-semibold text-ink sm:text-[30px]">Can you spot the human?</h2>
        <p className="max-w-2xl text-[16px] leading-relaxed text-ink-2">
          Each position is from a real online game. One arrow is the move the player made. The other is the chess engine&apos;s favourite. Pick the
          human&apos;s. You don&apos;t need to know chess: guessing gets you 50%.
        </p>
      </div>
      <div className="grid items-start gap-6 md:grid-cols-[minmax(0,420px)_1fr]">
        <Board id="spot" fen={r.fen} orientation={r.side} arrows={options.map((m, i) => ({ uci: m.uci, color: COLORS[i] }))} />
        <div className="grid min-w-0 content-start gap-4">
          <p className="text-[14.5px] text-ink-3">
            Position {shown + 1} of {SET} · {r.side === "white" ? "White" : "Black"} to move · player rated {r.elo}
          </p>
          <div role="group" aria-label="Which move did the human play?" className="grid gap-2.5">
            {options.map((m, i) => {
              const isHuman = m === r.human;
              return (
                <button key={`${set}-${shown}-${i}`} type="button" disabled={answered} onClick={() => setPicks([...picks, isHuman])}
                  className={cn("flex min-h-14 items-center gap-3 rounded-xl border px-4 py-3 text-left transition-colors",
                    answered ? (isHuman ? "border-human bg-human-soft" : "border-rule") : "border-rule-strong hover:border-ink hover:bg-paper-2")}>
                  <span aria-hidden className="size-4 shrink-0 rounded-full border border-white/60" style={{ background: COLORS[i] }} />
                  <span className="min-w-0 flex-1 text-[16px] font-medium text-ink">
                    {m.words.charAt(0).toUpperCase() + m.words.slice(1)} <span className="font-normal text-ink-3">{m.san}</span>
                  </span>
                  {answered && <span className="shrink-0 text-[13.5px] text-ink-2">{isHuman ? "Human" : "Engine"}</span>}
                </button>
              );
            })}
          </div>
          <div aria-live="polite" className="grid content-start gap-3 md:min-h-[132px]">
            {answered && (
              <>
                <p className="text-[16px] leading-relaxed text-ink">
                  <b>{picks[shown] ? "Correct." : "That was the engine."}</b> The chess model was {verdict(r.maia_correct)}; the 8B language model was {verdict(r.qwen_correct)}.
                </p>
                {finished ? (
                  <p className="text-[15px] leading-relaxed text-ink-2">
                    Final score: you {score.you}, chess model {score.maia}, language model {score.qwen}, out of {SET}. Over all{" "}
                    {data.pool.positions.toLocaleString("en-US")} such positions in the test games, the chess model gets {pct(data.models.M.accuracy)} and
                    the language model {pct(data.models.Q.accuracy)}, worse than a coin flip.
                  </p>
                ) : (
                  <p className="num text-[14.5px] text-ink-3">So far: you {score.you} · chess model {score.maia} · language model {score.qwen}</p>
                )}
                <button type="button"
                  onClick={() => { if (finished) { setSet((set + 1) % sets); setPicks([]); setShown(0); } else setShown(shown + 1); }}
                  className="w-fit rounded-lg bg-ink px-5 py-2.5 text-[15px] font-medium text-paper transition-opacity hover:opacity-90">
                  {finished ? "Play another eight" : "Next position"}
                </button>
              </>
            )}
          </div>
        </div>
      </div>
      <details className="text-[13.5px] leading-relaxed text-ink-3">
        <summary className="w-fit cursor-pointer hover:text-ink">How this is scored</summary>
        <p className="mt-2 max-w-3xl">
          The positions are a random draw, equal numbers from four rating bands, out of the {data.pool.positions.toLocaleString("en-US")} test positions where the
          human did not play Stockfish&apos;s first choice. A model&apos;s answer is the move it gives the higher probability. The chess model is Maia-3 79M,
          trained on human games. The language model is Qwen3-8B-Base. Its prompt included Stockfish&apos;s evaluations, and it tends to follow them. This test
          was added after the main evaluation.
        </p>
      </details>
    </section>
  );
}
