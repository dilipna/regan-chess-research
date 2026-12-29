"use client";

import { useState } from "react";
import { Board } from "@/components/report/board";
import { cn } from "@/lib/utils";
import { Arrows } from "./arrows";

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
// Amber and violet stay apart for colour-blind readers, and each arrow and button also carries its letter.
const CHOICES = [{ letter: "A", color: "#b45309" }, { letter: "B", color: "#6d28d9" }] as const;
const pct = (x: number) => `${Math.round(100 * x)}%`;
const share = (x: number) => (x < 0.01 ? "<1%" : pct(x));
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

  const verdict = (correct: number) => (correct === 1 ? "right" : correct === 0 ? "wrong" : "undecided");

  return (
    <div className="rounded-lg border border-rule p-4 sm:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <p className="text-[13.5px] text-ink-3">
          <span className="font-semibold text-ink">Position {shown + 1} of {SET}</span> · {r.side === "white" ? "White" : "Black"} to move · player rated {r.elo}
        </p>
        <ol aria-label="Your progress through eight positions" className="flex gap-1">
          {rounds.map((_, i) => {
            const done = i < picks.length;
            return (
              <li key={i} aria-label={`Position ${i + 1}: ${done ? (picks[i] ? "right" : "missed") : i === shown ? "now" : "to come"}`}
                className={cn("h-1.5 w-6 rounded-full", done ? (picks[i] ? "bg-human" : "bg-flag") : i === shown ? "bg-ink" : "bg-paper-3")} />
            );
          })}
        </ol>
      </div>

      <div className="grid items-start gap-5 md:grid-cols-[minmax(0,380px)_minmax(0,1fr)]">
        <div className="relative">
          <Board id="spot" fen={r.fen} orientation={r.side} arrows={[]} />
          <Arrows side={r.side} faded={answered ? options.indexOf(r.engine) : undefined}
            moves={options.map((m, i) => ({ uci: m.uci, ...CHOICES[i] }))} />
        </div>

        <div className="grid min-w-0 content-start gap-3">
          <p className="text-[14.5px] leading-relaxed text-ink-2">Which of the two moves did the person play?</p>
          <div role="group" aria-label="Which move did the human play?" className="grid gap-2">
            {options.map((m, i) => {
              const isHuman = m === r.human;
              return (
                <button key={`${set}-${shown}-${i}`} type="button" disabled={answered} onClick={() => setPicks([...picks, isHuman])}
                  className={cn("grid grid-cols-[1.75rem_minmax(0,1fr)] items-center gap-3 rounded-md border px-3 py-2.5 text-left transition-colors",
                    answered ? (isHuman ? "border-human bg-human-soft" : "border-rule")
                      : "border-rule-strong hover:border-ink hover:bg-paper-2")}>
                  <span aria-hidden className="grid size-7 place-items-center rounded-full text-[13px] font-semibold text-white" style={{ background: CHOICES[i].color }}>{CHOICES[i].letter}</span>
                  <span className="min-w-0">
                    <span className="sr-only">Arrow {CHOICES[i].letter}: </span>
                    <span className="flex flex-wrap items-baseline justify-between gap-x-3">
                      <span className="text-[15px] font-medium text-ink">{m.words.charAt(0).toUpperCase() + m.words.slice(1)} <span className="font-mono text-[12.5px] font-normal text-ink-3">{m.san}</span></span>
                      {answered && <span className={cn("text-[12.5px] font-semibold", isHuman ? "text-human" : "text-ink-3")}>{isHuman ? "Played by the person" : "Engine's first choice"}</span>}
                    </span>
                    {answered && <span className="num mt-0.5 block text-[12.5px] text-ink-3">Probability: Maia-3 {share(m.maia)} · Qwen3-8B {share(m.qwen)}</span>}
                  </span>
                </button>
              );
            })}
          </div>

          <div aria-live="polite" className="grid content-start gap-3 md:min-h-[120px]">
            {answered && (
              <>
                <p className="text-[14.5px] leading-relaxed text-ink-2">
                  <b className={cn("font-serif text-[18px]", picks[shown] ? "text-human" : "text-flag")}>{picks[shown] ? "Correct." : "That was the engine."}</b>{" "}
                  Maia-3 was {verdict(r.maia_correct)}; Qwen3-8B was {verdict(r.qwen_correct)}.
                </p>
                {finished && (
                  <p className="rounded-md bg-paper-2 p-3.5 text-[14px] leading-relaxed text-ink-2">
                    <b className="block text-ink">Final score: you {score.you}, Maia-3 {score.maia}, Qwen3-8B {score.qwen}, out of {SET}.</b>
                    Over all {data.pool.positions.toLocaleString("en-US")} such positions in the test games, Maia-3 gets {pct(data.models.M.accuracy)} and
                    Qwen3-8B {pct(data.models.Q.accuracy)}, worse than a coin flip.
                  </p>
                )}
                <button type="button" className="btn w-fit"
                  onClick={() => { if (finished) { setSet((set + 1) % sets); setPicks([]); setShown(0); } else setShown(shown + 1); }}>
                  {finished ? "Play another eight" : "Next position"} <span aria-hidden>→</span>
                </button>
              </>
            )}
          </div>

          <dl aria-label="Scores so far" className="num flex flex-wrap gap-x-6 gap-y-1 border-t border-rule pt-3 text-[13.5px]">
            {[["You", score.you], ["Maia-3", score.maia], ["Qwen3-8B", score.qwen]].map(([name, value]) => (
              <div key={name as string} className="flex items-baseline gap-1.5">
                <dt className="text-ink-3">{name as string}</dt>
                <dd className="font-semibold text-ink">{value as number}{picks.length > 0 && <span className="font-normal text-ink-3">/{picks.length}</span>}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>

      <details className="mt-4 border-t border-rule pt-3 text-[13px] leading-relaxed text-ink-3">
        <summary className="w-fit cursor-pointer hover:text-ink">How this is scored</summary>
        <p className="mt-2 max-w-3xl">
          The positions are a random draw, equal numbers from four rating bands, out of the {data.pool.positions.toLocaleString("en-US")} test positions where the
          human did not play Stockfish&apos;s first choice. A model&apos;s answer is the move it gives the higher probability. Maia-3 79M is a network trained
          on human games. Qwen3-8B-Base is a general language model; its prompt included Stockfish&apos;s evaluations, and it tends to follow them. This test
          was added after the main evaluation.
        </p>
      </details>
    </div>
  );
}
