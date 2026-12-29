# Best Next Word, Best Next Move: A Frequentist Test for Machine-Written Text from Regan's Model of Chess Decisions

**Dilip Nallamasa** · Department of Computer Science and Engineering, University at Buffalo

*Draft{{td_status}} for review by Prof. Kenneth W. Regan. Authorship is to be agreed with him before any submission. Every number below is generated from the result artifacts
(`data/artifacts/textdet_q06.json`, `textdet_q06i.json` and `textdet_q17.json`); the build stops if a claim in the
text is no longer supported by them.*

## Abstract

Regan's statistical model of chess decisions detects computer assistance by asking whether a player agreed with
the engine more often, and lost less value, than a fitted model of human players of that rating predicts; its
z-scores are used in cheating cases because their false-positive rate is known. Regan has asked whether the same
model gives "a simple frequentist alternative to neural methods" of detecting machine-written text, since a language
model's best next word plays the role of an engine's best next move. We build that test. Tokens become moves, the
scoring language model's log-probability gaps become value losses, and Regan's two-parameter link, fitted on human
text only, becomes a model of human word choice; a document is flagged when its top-1 match rate and average gap
are improbably machine-like. We show that the analytic criterion of Fast-DetectGPT is exactly the average-gap half of this
test with the human model replaced by the language model itself (s = c = 1). On {{td_n_test_human}} held-out human and
{{td_n_test_machine}} paired machine texts from RAID (four domains, eleven generators), {{td_abstract_findings}}

## 1 Introduction

Published detectors of machine-written text mostly report how well they separate human from machine text, usually as
an AUROC. A teacher, editor or court needs something different: the probability that an honest writer is flagged.
Detectors of chess cheating faced the same demand earlier. Regan's model of chess decisions (Regan and Haworth,
2011; Regan, Biswas and Zhou, 2014) answers it by fitting how human players of a given strength choose among
moves, as a function of how much value each move loses according to an engine, and then expressing a player's
agreement with the engine as a z-score against that model. Because the model is fitted on human play only, the
z-score has a known distribution for honest players, and a threshold on it carries an interpretable
false-positive rate.

Regan's CSE 702 seminar lists, as an open question, whether this model "can be extended to offer a simple frequentist
alternative to neural methods of ChatGPT (etc.) cheat detection, noting how the 'best next word' architecture relates
to 'best next move' in game play". This paper answers it with a working detector and a held-out evaluation. Our
contributions:

1. **The mapping** (Section 3): a language model's next-token distribution plays the engine, log-probability gaps
   play value losses, and Regan's softmax or loglog-linear link with parameters (s, c), fitted on human text, plays
   the model of a human player. The two statistics of his test become the top-1 match rate (MM) and the average gap
   (ASD) of a document.
2. **A connection** (Section 3.3): the analytic criterion of Fast-DetectGPT (Bao et al., 2024) is the ASD z-score of
   this test with s = c = 1, that is, with the scoring model itself standing in for human writers. Regan's
   framework therefore says what Fast-DetectGPT's null hypothesis is and how to replace it with one fitted to people.
3. **A calibration study** (Section 6): whether nominal thresholds deliver their nominal false-positive rates on
   held-out human text, in-domain, for domains left out of calibration, and for shorter texts, compared with
   Fast-DetectGPT, Binoculars (Hans et al., 2024) and five simpler zero-shot detectors.
4. **A second test of Regan's link** (Section 6.4): whether his loglog-linear link describes human word choice better
   than the softmax, the question our companion paper asks of human move choice.

## 2 Related work

*Zero-shot detectors* score a text with a language model and no training on machine text: average log-likelihood
and log-rank (Gehrmann et al., 2019; Mitchell et al., 2023), GLTR's rank histograms (Gehrmann et al., 2019),
DetectLLM's log-likelihood log-rank ratio (LRR; Su et al., 2023), DetectGPT's probability curvature (Mitchell et
al., 2023) and its sampling-free version Fast-DetectGPT (Bao et al., 2024), and Binoculars, which divides perplexity
by the cross-perplexity between two related models (Hans et al., 2024). RAID (Dugan et al., 2024) showed that such
detectors are fragile across generators, decoding strategies and domains.

*False positives.* Liang et al. (2023) found commercial detectors flag non-native English writing far more often
than native writing. Zhu et al. (2025) bound false-positive rates with conformal prediction, and AdaDetectGPT (Zhou
et al., 2025) learns a witness function for logit-based detectors with guarantees on its error rates. Both use
human calibration data, as we do; neither uses a parametric model of human choice, and neither relates its
statistic to Fast-DetectGPT's null hypothesis. Watermarking (Kirchenbauer et al., 2023) gives exact z-tests but only
for text generated with a watermark.

*Chess.* Regan's model fits, per rating, a link from value loss to choice probability; his companion seminar asks
whether it transfers to text. Our companion paper tests his loglog-linear link against the softmax on held-out human
chess moves and finds equal likelihood but different calibration.

## 3 From moves to tokens

### 3.1 The mapping

| Chess (Regan) | Text (this paper) |
|---|---|
| position | the text so far |
| legal moves | vocabulary tokens (the K = 64 most likely, plus a pooled tail) |
| engine's best move | the scoring model's most likely next token |
| value loss δ_i of move i | gap g_i = log q(best) − log q(i), in nats |
| engine-match rate (MM) | share of tokens that are the model's top token |
| average scaled difference (ASD) | average gap of the tokens actually written |
| model of a player of rating R, parameters (s, c) | model of human writers, parameters (s, c) fitted on human text |
| adjustment for dependent moves | standardisation on human calibration documents |
| z-score of a set of games | z-score of a document |

### 3.2 The human model and the test

For token position t with gaps g_{t,i}, the softmax link gives p_{t,i} ∝ exp(−(g_{t,i}/s)^c) and Regan's
loglog-linear link gives p_{t,i} = p_{t,1}^exp((g_{t,i}/s)^c), with p_{t,1} fixed by normalisation. Tokens ranked
below K are pooled: their m_t = r_t / q_{t,K} tokens (r_t their total probability) are each given the K-th gap, so
that with s = c = 1 the softmax link reproduces the scoring model's distribution exactly. (s, c) are fitted by
maximum likelihood on the written tokens of human calibration texts.

For a document of n tokens, with M_t = 1 if token t is the model's top token and G_t its gap,

  z_MM = (Σ M_t − Σ π_t) / √(Σ π_t (1 − π_t)),   z_ASD = (Σ μ_t − Σ G_t) / √(Σ v_t),

where π_t, μ_t and v_t are the top-1 probability and the mean and variance of the gap under the fitted human model.
Both are positive when the text agrees with the scoring model more than human writing does. They are combined as
z = (z_MM + z_ASD) / √(2 + 2ρ), ρ their correlation on calibration documents, and z is standardised by its mean and
standard deviation on calibration documents. That last step plays the role of Regan's adjustment for the dependence
between a player's moves: consecutive tokens are not independent, so the raw z-scores are overdispersed.

### 3.3 Fast-DetectGPT is the special case s = c = 1

With s = c = 1 and no pooling the softmax link is the scoring model, p_{t,i} = q_t(i). Then μ_t − G_t =
log q_t(x_t) − E_{q_t}[log q_t] and v_t = Var_{q_t}[log q_t], so

  z_ASD = (Σ_t log q_t(x_t) − Σ_t E_{q_t} log q_t) / √(Σ_t Var_{q_t} log q_t),

which is Fast-DetectGPT's analytic criterion with the same model for sampling and scoring (Bao et al., 2024,
Section 3). The identity is checked numerically in `tests/test_textdet.py`. Fast-DetectGPT therefore tests the null
hypothesis that the text was *sampled from the scoring model*. Regan's framework replaces it with the hypothesis
that it was *written by a person*, through the fitted (s, c) and the standardisation on human texts. Whether
that changes anything is an empirical question, answered in Section 6.

## 4 Data

RAID (Dugan et al., 2024; MIT licence), attack-free rows of the training split, read through the Hugging Face
dataset viewer, which exposes four of RAID's eight domains: abstracts, books, news and poetry. Per domain, 800
human texts were drawn at random and split by source text into calibration and test halves
({{td_n_calib_human}} calibration and {{td_n_test_human}} test human texts in all). For every test source, two
machine texts written from the same title or prompt were drawn uniformly from RAID's 34 combinations of generator
(GPT-2, GPT-3, ChatGPT, GPT-4, Cohere, Cohere-chat, Llama-2-chat, Mistral, Mistral-chat, MPT, MPT-chat), decoding
(greedy or sampling) and repetition penalty, giving {{td_n_test_machine}} machine texts ({{td_n_poetry_machine}} in
poetry, where the exposed part of RAID lacks many generations). Whitespace was collapsed in every text, because
RAID's human abstracts keep hard line breaks that machine text lacks. Texts are cut to their first 512 tokens
(median {{td_tok_med_h}} tokens for human and {{td_tok_med_m}} for machine texts). The design was fixed in code
(`experiments/32_textdet_data.py`) before any detector was run.

## 5 Detectors and evaluation

**Scoring models.** Qwen3-0.6B-Base (Yang et al., 2025) scores every detector; Binoculars and the two-model
Fast-DetectGPT also use its instruction-tuned sibling Qwen3-0.6B. A second run with Qwen3-1.7B-Base checks the
single-model detectors at a larger scale. Logits are computed in float32.

**Baselines.** Average log-likelihood, average log-rank, average entropy, LRR, GLTR's top-1 share, Fast-DetectGPT's
analytic criterion with one model and with the instruction-tuned sampler, and Binoculars (perplexity under the
instruction-tuned model over the cross-perplexity, as in the reference implementation). Every score is oriented
so that higher means more machine-like, fixed in advance.

**Thresholds.** A frequentist test uses a nominal threshold: z > 2.326 targets 1% false positives. We apply it to
Regan's standardised z, to Fast-DetectGPT's raw z (as its form suggests) and to Fast-DetectGPT standardised the same
way as Regan's z. Every detector is also given a calibration-set threshold: the finite-sample 99th percentile of
its scores on human calibration texts (split conformal), which guarantees at most 1% false positives on
exchangeable human text and lets detectors without a z-scale be compared at equal false-positive rates.

**Evaluation.** False-positive rate on test human texts; true-positive rate on test machine texts; AUROC.
*Leave-one-domain-out:* fit, standardise and set thresholds on three domains, test on the fourth. *Length:*
score only the first 64, 128 or 256 tokens of each test text, with thresholds from full-length calibration.
Intervals: 95% bootstrap over test sources (each human text with its two machine texts),
{{td_n_boot}} resamples, shared by all detectors so that differences are paired. The primary detector and every
analysis were fixed in code before test scores were computed (`experiments/34_textdet_eval.py`).

## 6 Results

![Figure 1](../figures/textdet_q06.png)

*Figure 1. (A) Share of held-out human texts flagged at each detector's 1% threshold, in-domain, with each domain
left out of calibration, and on texts cut to their first 64, 128 or 256 tokens. Blue: fewer false positives than
promised; red: more. (B) Share of machine texts flagged at a 1% false-positive rate, with 95% intervals. Scoring
model Qwen3-0.6B-Base.*

### 6.1 For a base model, the fitted human model is the scoring model

Fitted on {{td_fit_tokens}} human calibration tokens, the two-parameter softmax link has s = {{td_s}} and
c = {{td_c}}. On held-out human tokens it improves on the untempered scoring model (s = c = 1) by
{{td_sm2_unt}} nats per token ({{td_sm2_unt_ci}}): statistically detectable and practically nil. The base model is
already calibrated to human writing in these domains, so the null hypothesis of Fast-DetectGPT, "sampled from the
scoring model", is to within a ten-thousandth of a nat the human model that Regan's procedure would fit. This is
the reason the single-model Fast-DetectGPT behaves like a proper frequentist test below.

### 6.2 Nominal thresholds on human text

| Statistic on held-out human texts | mean | SD | flagged at z > 1.645 (5%) | at z > 2.326 (1%) |
|---|---|---|---|---|
{{td_ztable}}

Single-model Fast-DetectGPT and Regan's standardised z are close to standard normal on held-out human text, and
their nominal thresholds deliver their nominal rates. The two-model Fast-DetectGPT, with the instruction-tuned model
as sampler, is not: its z-scores have standard deviation {{td_fdgx_sd}}, and the threshold meant to flag 1% of human
texts flags {{td_fdgx_fpr1}}. Its null hypothesis is "sampled from the instruction-tuned model", which is not a model
of human writing; a raw z-score is only as good as the model of honest writers behind it.

### 6.3 Domain shift and short texts

Calibration and test texts rarely come from the same population in practice. With each domain left out of
calibration (Figure 1A), the z-tests stayed at or below {{td_lodo_z_max}} false positives in every held-out domain.
Detectors without a per-token null model did not: with thresholds set on the other three domains, held-out
abstracts were flagged at {{td_lodo_abs}}. The same detectors were over-conservative on books and news, flagging at most
{{td_lodo_bn_max}} of human texts and correspondingly fewer machine texts. Cutting texts short has the same effect on Binoculars, whose
full-length threshold flags {{td_len64_bino}} of human texts at 64 tokens and {{td_len128_bino}} at 128, while the
z-tests stay between {{td_len_z_min}} and {{td_len_z_max}} at every length: a z-score carries its length in its
denominator, a ratio of averages does not.

### 6.4 Detection power

| Detector (1% false-positive rate) | machine texts flagged | 95% CI | AUROC |
|---|---|---|---|
{{td_power_table}}

The pre-specified Regan detector flags {{td_tpr_primary}} of machine texts at a 1% false-positive rate, against
{{td_tpr_fdg}} for Fast-DetectGPT ({{td_tpr_diff_fdg}} points, {{td_tpr_diff_fdg_ci}}) and {{td_tpr_bino}} for
Binoculars. The loss comes from Regan's second statistic. Taken alone (post hoc), the average-gap z flags
{{td_tpr_asd}}, close to Fast-DetectGPT, which is the same statistic without the pooled tail; the match-rate z flags
{{td_tpr_mm}}. A plausible reading: in chess, agreeing with the engine's first choice is informative because strong
moves are few; in text, the top token is often one of several near-equivalent words, and whether a writer picked exactly that one
carries less evidence than how far down the list the writer went. LRR has the highest AUROC ({{td_auroc_lrr}}) and is
also the detector whose threshold failed worst under domain shift (Section 6.3).

{{td_instruct_section}}

### 6.6 Regan's loglog-linear link does not fit word choice

On held-out human tokens the two-parameter loglog-linear link is {{td_ll2_sm2}} nats per token worse than the
softmax ({{td_ll2_sm2_ci}}). In our companion study of chess the two links fit held-out human moves equally well.
The softmax is the language model's own output layer, trained to match human text, so it is not surprising that it
describes human word choice; the loglog link's advantage in chess, getting the rate of best moves right, has no
counterpart here because the softmax already gets the top-token rate right (Section 6.2, match-rate z near
standard normal).

## 7 Discussion

Regan's question has a positive answer, with a twist. His model does give a simple frequentist test for
machine-written text, and the strongest zero-shot frequentist detector in the literature, Fast-DetectGPT, already is
that test with the human model set to the scoring model. Fitting the model to human text, as Regan does for chess
players, confirms that this choice is right for a base model (s ≈ c ≈ 1), explains why Fast-DetectGPT's z-scores
are standard normal on human text, and identifies when they are not: when the null model is not a model of people,
as with an instruction-tuned sampler. What does not transfer from chess is the engine-match statistic and the
loglog-linear link.

The practical lesson concerns false positives, the quantity that matters to the person accused. Thresholds
calibrated on one population of human writing did not hold on another for any detector without a per-token null
model, and Binoculars' threshold did not hold on short texts. A per-token null fitted to people (Fast-DetectGPT's
implicitly, Regan's explicitly) carried its false-positive rate across domains and lengths in these data. A
detector to be used on individuals should report a z-score against a stated model of human writing and the
evidence that the model fits the population being tested, as Regan's chess reports do.

## 8 Limitations

* **One small scoring model.** Qwen3-0.6B detects RAID's generators less well than the 7B scorers in the original
  papers; absolute detection rates are lower than published ones, and comparisons between detectors are the
  result. {{td_q17_note}}
* **Four of RAID's eight domains**, those exposed by the dataset viewer, and RAID's 2023 generators. No adversarial
  attacks or paraphrasing were tested.
* **Human texts may be in the scoring model's training data.** That would make human text look more predictable;
  it cannot inflate the false-positive rates reported here, because calibration and test texts come from the same
  sources, but it may make the fitted human model look better than it would on new writing.
* **Precision.** False-positive rates near 1% from 1,600 human test texts carry a 95% interval of about ±0.5
  points, ±1 point per domain; intervals for every rate are in the result artifacts.
* **Post hoc analyses** (the average-gap and match-rate z-scores alone, the two-model Fast-DetectGPT at its nominal
  threshold, the instruction-tuned scorer) were added after the pre-specified result was seen, and are labelled as
  such.

## 9 Reproducibility

```
.venv/Scripts/python experiments/32_textdet_data.py                  # RAID texts (cached API pages)
.venv-latent/Scripts/python experiments/33_textdet_score.py --tag q06  # per-token statistics (GPU)
.venv/Scripts/python experiments/34_textdet_eval.py --tag q06          # fits, detectors, bootstrap
.venv/Scripts/python experiments/35_figures_textdet.py --tag q06       # Figure 1
.venv-latent/Scripts/python scripts/textdet/detect.py "any text"      # score one text
```

The identity of Section 3.3 and the normality of z under the fitted model are unit tests (`tests/test_textdet.py`).

## Acknowledgments

The author thanks Prof. Kenneth W. Regan, under whom this work was done, for weekly research meetings over two semesters.

## References

1. K. W. Regan and G. M. Haworth. Intrinsic chess ratings. *AAAI*, 2011.
2. K. W. Regan, T. Biswas and J. Zhou. Human and computer preferences at chess. *MPREF Workshop at AAAI*, 2014.
3. K. W. Regan. CSE 702 seminar: Analyzing cognitive tendencies from chess data. University at Buffalo.
   https://cse.buffalo.edu/~regan/ChessSeminar/
4. G. Bao, Y. Zhao, Z. Teng, L. Yang and Y. Zhang. Fast-DetectGPT: Efficient zero-shot detection of
   machine-generated text via conditional probability curvature. *ICLR*, 2024.
5. A. Hans, A. Schwarzschild, V. Cherepanova, H. Kazemi, A. Saha, M. Goldblum, J. Geiping and T. Goldstein. Spotting
   LLMs with Binoculars: Zero-shot detection of machine-generated text. *ICML*, 2024.
6. L. Dugan, A. Hwang, F. Trhlik, J. M. Ludan, A. Zhu, H. Xu, D. Ippolito and C. Callison-Burch. RAID: A shared
   benchmark for robust evaluation of machine-generated text detectors. *ACL*, 2024.
7. E. Mitchell, Y. Lee, A. Khazatsky, C. D. Manning and C. Finn. DetectGPT: Zero-shot machine-generated text
   detection using probability curvature. *ICML*, 2023.
8. S. Gehrmann, H. Strobelt and A. M. Rush. GLTR: Statistical detection and visualization of generated text.
   *ACL System Demonstrations*, 2019.
9. J. Su, T. Y. Zhuo, D. Wang and P. Nakov. DetectLLM: Leveraging log rank information for zero-shot detection of
   machine-generated text. *Findings of EMNLP*, 2023.
10. W. Liang, M. Yuksekgonul, Y. Mao, E. Wu and J. Zou. GPT detectors are biased against non-native English
    writers. *Patterns* 4(7), 2023.
11. X. Zhu, Y. Ren, Y. Cao, X. Lin, F. Fang and Y. Li. Reliably bounding false positives: A zero-shot
    machine-generated text detection framework via multiscaled conformal prediction. arXiv:2505.05084, 2025.
12. H. Zhou, J. Zhu, P. Su, K. Ye, Y. Yang, S. A. O. B. Gavioli-Akilagun and C. Shi. AdaDetectGPT: Adaptive
    detection of LLM-generated text with statistical guarantees. *NeurIPS*, 2025.
13. J. Kirchenbauer, J. Geiping, Y. Wen, J. Katz, I. Miers and T. Goldstein. A watermark for large language models.
    *ICML*, 2023.
14. A. Yang et al. (Qwen Team). Qwen3 technical report. arXiv:2505.09388, 2025.

