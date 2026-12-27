// The completed held-out Qwen3-8B-Base evaluation (experiments/27) lives in its own result file. The original
// three-model files are frozen: scripts/verify_cpu_artifacts.py checks their hashes and that their Qwen entries are
// empty. So the site fills those entries in memory, and only when the evaluation covers every held-out game.
import { DATA3, type AssistModel, type AssistResults, type Comparison, type ModelResult, type MovePrediction, type ThreeBootstrap } from "./three";

export const HELDOUT_PATH = "/data/qwen_heldout_results.json";

export interface QwenHeldout {
  status: string;
  coverage: { source_games: number; source_games_total: number; positions: number; positions_total: number };
  task1: { models: Record<string, ModelResult>; paired_differences: Comparison[] };
  task2: { models: Record<string, Omit<AssistModel, "status">>; paired_differences: Omit<Comparison, "task" | "metric" | "status">[] };
}

const isComplete = (h: QwenHeldout | undefined): h is QwenHeldout =>
  h?.status === "complete" && h.coverage.positions === h.coverage.positions_total;

/** Returns the same data with Qwen's entries filled; every other model's values are left as they are in the frozen files. */
export function withHeldoutQwen(data: Record<string, unknown>, held: QwenHeldout | undefined): Record<string, unknown> {
  if (!isComplete(held)) return data;
  const out = { ...data };
  const mp = out[DATA3.movePrediction] as MovePrediction | undefined;
  if (mp) out[DATA3.movePrediction] = { ...mp, models: { ...mp.models, Q: held.task1.models.Q } };
  const ar = out[DATA3.assistance] as AssistResults | undefined;
  if (ar) {
    const q: AssistModel = { ...ar.models.Q, ...held.task2.models.Q, status: "ok" };
    out[DATA3.assistance] = { ...ar, models: { ...ar.models, Q: q } };
  }
  const bs = out[DATA3.bootstrap] as ThreeBootstrap | undefined;
  if (bs) {
    const done: Comparison[] = [
      ...held.task1.paired_differences,
      ...held.task2.paired_differences.map((d) => ({ ...d, task: "task2" as const, metric: "roc_auc", status: "ok" as const })),
    ];
    const comparisons = bs.comparisons.map((c) =>
      c.status === "ok" ? c : done.find((d) => d.status === "ok" && d.task === c.task && d.metric === c.metric && d.from === c.from && d.to === c.to) ?? c);
    out[DATA3.bootstrap] = { ...bs, comparisons };
  }
  return out;
}
