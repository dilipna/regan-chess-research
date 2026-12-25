# Documentation index

**Start here:** the [technical report](TECHNICAL_REPORT.md) ([PDF](TECHNICAL_REPORT.pdf)). It is generated from
[`report/TECHNICAL_REPORT.template.md`](report/TECHNICAL_REPORT.template.md) by
[`scripts/report/build_report.py`](../scripts/report/build_report.py); edit the template, not the output.

**Paper draft:** [*Does the Softmax Fail for Chess?*](paper/loglog_link.md) ([PDF](paper/loglog_link.pdf)), a held-out
test of Regan's loglog-linear move-choice model against softmax. Generated from
[`paper/loglog_link.template.md`](paper/loglog_link.template.md) by
[`scripts/report/build_paper.py`](../scripts/report/build_paper.py), with the same numbers as the report.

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

## LatentLens (Phase 2: LLM internals)

[LATENTLENS_REDESIGN.md](LATENTLENS_REDESIGN.md) · [LATENTLENS_IMPLEMENTATION_PLAN.md](LATENTLENS_IMPLEMENTATION_PLAN.md) ·
[LATENTLENS_STORYBOOK.md](LATENTLENS_STORYBOOK.md) · [QWEN3_FROM_ZERO_TO_INTERNALS.md](QWEN3_FROM_ZERO_TO_INTERNALS.md) ·
results in [`results/latentlens/`](../results/latentlens)

## Running and presenting

[DEPLOY.md](DEPLOY.md) · [LOCAL_DEMO_RUNBOOK.md](LOCAL_DEMO_RUNBOOK.md) · [DEMO_SCRIPT.md](DEMO_SCRIPT.md) ·
[REGAN_5_MINUTE_DEMO.md](REGAN_5_MINUTE_DEMO.md) · [PROFESSOR_REGAN_TECHNICAL_WALKTHROUGH.md](PROFESSOR_REGAN_TECHNICAL_WALKTHROUGH.md)

## Learning material served by the site

The LLM and AI-security study guides (`LLM_END_TO_END_MASTERY.md`, `LLM_CONFUSION_PAIRS.md`, `AI_SECURITY_*`,
`AI_RED_TEAM_CHECKLIST.md`, `DAILY_LLM_REVIEW.md`, `CAREER_AI_SECURITY_MAP.md`) are rendered on the site's learning pages;
[`apps/web/tests/docs-sync.test.ts`](../apps/web/tests/docs-sync.test.ts) checks they match the site's copies, so they stay
in this folder. Other personal study notes: [STUDY_GUIDE.md](STUDY_GUIDE.md), [LLM_MASTERY_CHECKLIST.md](LLM_MASTERY_CHECKLIST.md).
