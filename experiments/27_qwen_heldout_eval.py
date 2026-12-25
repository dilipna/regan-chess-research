"""Held-out evaluation of Qwen3-8B-Base on every FULLY SCORED test source game (interim or complete).

Uses the frozen evaluation code of experiments/14_three_model_eval.py unchanged (same metrics, same paired
source-game cluster bootstrap, same plan file and hash); only the set of source games differs while scoring is in
progress. Positions are scored in the order of data/interim/three_model/positions_test.jsonl, which is sorted by
Lichess game id; Lichess ids are random strings, so the scored games at any moment are a random subset of the 321
test source games (whole games, never parts of one). When all 321 are scored this is the complete held-out result.

Compared on exactly the same positions / rows:
  R   Regan-inspired reconstruction (event predictions; z(top-1) for Task 2)
  Q   Qwen3-8B-Base, frozen prompt with Stockfish lines (experiments/25, packed + layer-streamed, mixed precision)
  M   Maia-3 79M (and M5, Maia-3 5M, secondary)
  SF  trivial reference: "the human plays the engine's first line" (accuracy = observed engine-match rate)
Extra diagnostics (not in the frozen plan, labelled exploratory): how often Qwen's top move equals the engine's first
line (engine echo), and Qwen top-1 accuracy split by whether the human played the engine move.

Low-FPR recall needs validation thresholds (validation split not scored yet); ROC-AUC needs only test rows.
Output: data/artifacts/qwen_heldout_results.json (+ apps/web/public/data/)
Run:    .venv/Scripts/python experiments/27_qwen_heldout_eval.py
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "services"))
from analyzer import config  # noqa: E402
from analyzer.compare.dists import MODEL_LABELS, maia_dist, validate  # noqa: E402
from analyzer.qwen.prompt import PROMPT_HASH  # noqa: E402
from analyzer.qwen.scorer import QWEN_MODEL_ID, normalize  # noqa: E402

SCRIPT = "experiments/27_qwen_heldout_eval.py"
TM = config.INTERIM / "three_model"
spec = importlib.util.spec_from_file_location("e14", HERE / "14_three_model_eval.py")
E14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E14)


def load_scored(condition: str) -> dict[str, dict]:
    p = config.INTERIM / "qwen" / condition / "test.jsonl"
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue                                   # a record being written right now
        assert r["model_id"] == QWEN_MODEL_ID and r["prompt_hash"] == PROMPT_HASH[condition], "mixed configurations"
        out[r["position_id"]] = r
    return out


def main():
    t0 = time.time()
    t_all = pd.read_parquet(TM / "targets_test.parquet")
    q = load_scored("regan_aligned")
    q0 = load_scored("position_only")
    per_game = t_all.groupby("source_game_id")["position_id"].apply(set)
    full = sorted(g for g, pids in per_game.items() if pids <= set(q))
    if not full:
        raise SystemExit("no fully scored test source game yet")
    full_q0 = set(g for g in full if per_game[g] <= set(q0))
    t = t_all[t_all["source_game_id"].isin(full)].reset_index(drop=True)
    print(f"{len(full)}/{len(per_game)} source games fully scored ({len(t)} of {len(t_all)} positions)", flush=True)

    d = {"M": {}, "M5": {}, "Q": {}, "Q0": None}
    for r in t.itertuples():
        for m in ("M", "M5"):
            d[m][r.position_id] = validate(maia_dist(m, r.source_game_id, r.ply), r.fen, m)
        d["Q"][r.position_id] = validate(normalize(q[r.position_id]["logprob"]), r.fen, "Q")
    if full_q0 == set(full):
        d["Q0"] = {pid: validate(normalize(q0[pid]["logprob"]), fen, "Q0") for pid, fen in zip(t["position_id"], t["fen"])}

    # ---------------- Task 1 (frozen code)
    boot1 = E14.GameBootstrap(t["source_game_id"].to_numpy(), E14.SEED, E14.N_BOOT)
    t1_models, t1_diffs, pm = E14.task1(t, d, boot1)

    # trivial engine reference + engine-echo diagnostics (exploratory)
    sf1 = t["sf_moves"].map(lambda s: list(s)[0])
    human_is_engine = (t["played_move_uci"] == sf1).to_numpy()
    q_top = t["position_id"].map(lambda p: max(d["Q"][p], key=d["Q"][p].get))
    m_top = t["position_id"].map(lambda p: max(d["M"][p], key=d["M"][p].get))
    q_hit = (q_top == t["played_move_uci"]).to_numpy()
    m_hit = (m_top == t["played_move_uci"]).to_numpy()
    games = t["source_game_id"]
    b_sf = boot1.means(games, pd.Series(human_is_engine.astype(float)))
    b_q = boot1.means(games, pd.Series(q_hit.astype(float)))
    b_echo = boot1.means(games, pd.Series((q_top == sf1).to_numpy().astype(float)))
    diag = {
        "engine_first_line_as_move_predictor": {"top1_accuracy": float(human_is_engine.mean()),
                                                "ci95": [float(np.percentile(b_sf, 2.5)), float(np.percentile(b_sf, 97.5))]},
        "qwen_minus_engine_reference_top1": {"delta": float(q_hit.mean() - human_is_engine.mean()),
                                             "ci95": [float(np.percentile(b_q - b_sf, 2.5)),
                                                      float(np.percentile(b_q - b_sf, 97.5))]},
        "qwen_top_move_equals_engine_first_line": {"rate": float((q_top == sf1).mean()),
                                                   "ci95": [float(np.percentile(b_echo, 2.5)), float(np.percentile(b_echo, 97.5))]},
        "maia_top_move_equals_engine_first_line": float((m_top == sf1).mean()),
        "top1_when_human_played_engine_move": {"Q": float(q_hit[human_is_engine].mean()),
                                               "M": float(m_hit[human_is_engine].mean()), "n": int(human_is_engine.sum())},
        "top1_when_human_did_not": {"Q": float(q_hit[~human_is_engine].mean()), "M": float(m_hit[~human_is_engine].mean()),
                                    "n": int((~human_is_engine).sum())},
        "note": "exploratory, not in the frozen plan; same positions as Task 1",
    }
    # prompt-format diagnostics (exploratory): candidates are listed in lexicographic UCI order in the prompt
    first, k_inv, ent = [], [], []
    for p in t["position_id"]:
        moves = sorted(d["Q"][p])
        pr = np.array([d["Q"][p][m] for m in moves], dtype=float)
        first.append(float(pr.argmax() == 0))
        k_inv.append(1.0 / len(moves))
        ent.append(float(-(pr * np.log(np.clip(pr, 1e-30, None))).sum() / np.log(len(moves))))
    diag["qwen_list_position"] = {
        "top_move_is_first_listed": float(np.mean(first)), "uniform_expectation": float(np.mean(k_inv)),
        "mean_normalized_entropy": float(np.mean(ent)),
        "note": "entropy / log(number of legal moves): 1 = uniform over the listed moves"}

    # ---------------- Task 2: ROC-AUC on every test row of the fully scored games (frozen scoring functions)
    with open(config.PROCESSED / "decisions.pkl", "rb") as fh:
        decs = pickle.load(fh)
    with open(config.PROCESSED / "variant_choices.pkl", "rb") as fh:
        choices = pickle.load(fh)
    te = pd.read_parquet(config.ARTIFACTS / "test_predictions.parquet",
                         columns=["variant_id", "game_id", "color", "label", "strategy", "level", "realized_alpha", "z_t1"])
    te = te[te["game_id"].isin(full)].reset_index(drop=True)
    te = E14.variant_scores(te, choices, decs, {k: v for k, v in d.items() if v is not None})
    y = te["label"].to_numpy()
    cols = {"R": "z_t1", "Q": "ms_Q", "M": "ms_M", "M5": "ms_M5"}
    if d["Q0"] is not None:
        cols["Q0"] = "ms_Q0"
    t2 = {m: {"label": MODEL_LABELS[m], "roc_auc": E14.auc(y, te[c].to_numpy(float)), "score_column": c}
          for m, c in cols.items()}
    for m in ("Q", "M", "M5", "Q0"):
        if m in t2:
            t2[m]["secondary_excess_surprisal_auc"] = E14.auc(y, te[f"mxs_{m}"].to_numpy(float))
    idx = te.groupby("game_id").indices
    gl = te["game_id"].unique()
    rng = np.random.default_rng(E14.SEED + 1)
    boot = {m: np.empty(E14.N_BOOT) for m in cols}
    for b in range(E14.N_BOOT):
        ix = np.concatenate([idx[g] for g in rng.choice(gl, len(gl), replace=True)])
        for m, c in cols.items():
            boot[m][b] = E14.auc(y[ix], te[c].to_numpy(float)[ix])
    for m in cols:
        t2[m]["roc_auc_ci95"] = [float(np.percentile(boot[m], 2.5)), float(np.percentile(boot[m], 97.5))]
    t2_diffs = [{"from": a, "to": b, **E14.summarize_diff(t2[a]["roc_auc"], t2[b]["roc_auc"], boot[a], boot[b], False)}
                for a, b in [("R", "Q"), ("R", "M"), ("Q", "M"), ("Q0", "Q")] if a in cols and b in cols]

    complete = len(full) == len(per_game)
    out = {"generator": SCRIPT, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "plan_version": E14.PLAN["version"], "plan_sha256": E14.PLAN_HASH,
           "status": "complete" if complete else "interim",
           "coverage": {"source_games": len(full), "source_games_total": int(len(per_game)), "positions": int(len(t)),
                        "positions_total": int(len(t_all)), "task2_rows": int(len(te)),
                        "sampling": "test source games in Lichess-id order (ids are random); whole games only"},
           "qwen_runtime": json.loads((config.INTERIM / "qwen" / "regan_aligned" / "test.runtime.json").read_text()),
           "task1": {"models": t1_models, "paired_differences": t1_diffs},
           "task1_exploratory_engine_diagnostics": diag,
           "task2": {"models": t2, "paired_differences": t2_diffs,
                     "note": "ROC-AUC of mean surprisal of the evaluated moves (R: z(top-1)); low-FPR recall needs "
                             "validation thresholds and is not reported here"},
           "bootstrap": {"n_boot": E14.N_BOOT, "seed_task1": E14.SEED, "seed_task2": E14.SEED + 1,
                         "cluster": "source game"},
           "verification": "data/artifacts/qwen_packed_verification.json"}
    js = json.dumps(E14._clean(out) if hasattr(E14, "_clean") else out, indent=1, default=float)
    (config.ARTIFACTS / "qwen_heldout_results.json").write_text(js)
    if config.WEB_DATA.exists():
        shutil.copy(config.ARTIFACTS / "qwen_heldout_results.json", config.WEB_DATA / "qwen_heldout_results.json")
    M = t1_models
    print(f"Task 1 top-1: Qwen {M['Q']['metrics']['top1_accuracy']:.3f} {M['Q']['ci95']['top1_accuracy']} | "
          f"Maia-79M {M['M']['metrics']['top1_accuracy']:.3f} | engine-#1 reference "
          f"{diag['engine_first_line_as_move_predictor']['top1_accuracy']:.3f}")
    print(f"Task 1 NLL: Qwen {M['Q']['metrics']['mean_nll']:.3f} | Maia-79M {M['M']['metrics']['mean_nll']:.3f}")
    print(f"Task 1 T1-event log-loss: R {M['R']['metrics']['t1_event_logloss']:.3f} | Q {M['Q']['metrics']['t1_event_logloss']:.3f}"
          f" | M {M['M']['metrics']['t1_event_logloss']:.3f}")
    print("Task 2 AUC: " + "  ".join(f"{m} {v['roc_auc']:.3f} [{v['roc_auc_ci95'][0]:.3f},{v['roc_auc_ci95'][1]:.3f}]"
                                     for m, v in t2.items()))
    print(f"engine echo: Qwen top = SF#1 in {diag['qwen_top_move_equals_engine_first_line']['rate']:.1%} "
          f"(Maia {diag['maia_top_move_equals_engine_first_line']:.1%}) | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
