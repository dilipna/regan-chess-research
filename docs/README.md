# Documentation index

**Start here:** the [technical report](TECHNICAL_REPORT.md) ([PDF](TECHNICAL_REPORT.pdf)). It is generated from
[`report/TECHNICAL_REPORT.template.md`](report/TECHNICAL_REPORT.template.md) by
[`scripts/report/build_report.py`](../scripts/report/build_report.py); edit the template, not the output.

**Paper drafts**, each generated from its template with the same numbers as the report:

| Draft | Question |
|---|---|
| [AI-text detection](paper/textdet.md) ([PDF](paper/textdet.pdf)) | Can Regan's chess-cheating test flag AI-written text at a promised false-alarm rate? |
| [Thinking time](paper/thinking_time.md) ([PDF](paper/thinking_time.pdf)) | Do longer thinks go with better moves, and does difficulty explain it? |
| [Loglog vs softmax](paper/loglog_link.md) ([PDF](paper/loglog_link.pdf)) | Which formula better describes how players choose moves? |

## Research record

| Document | What it covers |
|---|---|
| [methodology.md](methodology.md) | What each model computes, engine settings, prompt and scoring rule, metrics |
| [experiment_protocol.md](experiment_protocol.md) | Data selection, splits, controlled substitutions, evaluation protocol |
| [limitations.md](limitations.md) | Caveats and what the results do not show |
| [RESULTS.md](RESULTS.md) | Full Phase-1 detector tables (generated from `data/artifacts/metrics.json`) |
| [THREE_MODEL_RESULTS.md](THREE_MODEL_RESULTS.md) | Regan-style statistics vs Maia-3 vs Qwen3-8B under the frozen plan |
| [AUDIT.md](AUDIT.md) | Consistency audit of artifacts against the code |
| [DETAILED_README.md](DETAILED_README.md) | Earlier long-form README: every pipeline step and design decision |
| [figures/](figures) | Generated figures (SVG + PNG) |

## Engineering

| Document | What it covers |
|---|---|
| [ENGINEERING_CASE_STUDY.md](ENGINEERING_CASE_STUDY.md) | Making a result recomputable and an interrupted GPU job safe to resume |
| [cpu-verification.md](cpu-verification.md) | Rechecking saved scores without a GPU, and exactly what that proves |
| [extraction-checkpoints.md](extraction-checkpoints.md) | How the checkpoints work |
| [DEPLOY.md](DEPLOY.md) | Deploying the website |

LLM-internals results are in [`results/latentlens/`](../results/latentlens), with background in
[QWEN3_FROM_ZERO_TO_INTERNALS.md](QWEN3_FROM_ZERO_TO_INTERNALS.md).

## Learning material served by the site

The LLM and AI-security study guides (`LLM_END_TO_END_MASTERY.md`, `LLM_CONFUSION_PAIRS.md`, `AI_SECURITY_*`,
`AI_RED_TEAM_CHECKLIST.md`, `DAILY_LLM_REVIEW.md`, `CAREER_AI_SECURITY_MAP.md`) are rendered on the site's learning pages.
[`docs-sync.test.ts`](../apps/web/tests/docs-sync.test.ts) checks they match the site's copies, so they stay in this folder.

## Working notes

[notes/](notes) holds dated plans, demo scripts and study notes. They describe the project as it was on their date.
