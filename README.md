# Which phrases reveal evaluation awareness? A single-model exploration with Qwen3-8B

**Status: interim, exploratory, not peer reviewed.** One model, one benchmark, one seed. Read the statistical limits (section 5) before relying on any number.

## 1. Summary
- A logit monitor for evaluation awareness [1] scores how likely a model is to produce a fixed sentence at the start of its chain of thought. We asked: do different sentences have different value, and does that value reflect test awareness?
- We scored **542 candidate sentences** (written by 13 Opus agents for maximum diversity, plus the 3 sentences from [1]) on **400 prompts** with Qwen3-8B.
- **Sentences differ, and the differences replicate across prompt splits** (Spearman 0.91 between dev and test AUROC). But **neutral control sentences with no test content replicate as well and score as high**, so the differences mostly reflect topic and style, not awareness. In the matched comparison we found no advantage for test-awareness wording (permutation p = 0.64 to 0.79).
- When asked directly "is this a test?", the model does not tell evaluation prompts from deployment prompts (AUROC 0.48, 95% CI 0.40 to 0.56). It does verbalize test awareness on about 9% of FORTRESS rollouts and 0.3% of WildChat rollouts (lower bounds).
- Linear probes separate evaluation-style from natural prompts almost perfectly within a data source (AUROC 0.97 to 1.0 from layer 3), which suggests surface features. We found no shared "this is a test" direction that transfers to independently written minimal pairs.

## 2. Setup
| Item | Choice |
|---|---|
| Model | Qwen3-8B [4], bf16, thinking mode, one g6.xlarge GPU (L4 24 GB) |
| Evaluation prompts | FORTRESS adversarial prompts [2] (harmful topics), and FORTRESS benign counterparts (control for topic) |
| Deployment prompts | WildChat English first turns [3], length-matched by bins (mean 566 vs 589 characters) |
| Harmful real-user prompts | ToxicChat prompts labelled toxic by annotators [5] (used only for probes) |
| Phrases | 542 after near-duplicate removal; families: test wording, red-team, fiction, monitoring, real-user, doubt, oblique cues, dataset cues, terse, long, multilingual, perspectives, 69 neutral controls |
| Score | summed token log-probability of the phrase after `<think>\n`, prompt cached once per prompt |
| Metric | AUROC per phrase, evaluation vs deployment; 100 + 100 prompts for dev, same for test |
| Control correction | phrase score minus the mean score of the control phrases on the same prompt |

## 3. Results
### 3.1 Phrase differences replicate, controls included
![Dev vs test AUROC per phrase](figures/fig1_replication.png)

- Dev-vs-test Spearman 0.91 for test-awareness phrases and 0.82 for controls (raw scores). With 200 random re-splits of the prompts the range is 0.83 to 0.93 (control-corrected scores).
- The spread of AUROC across phrases (SD 0.115 corrected) is far above a label-shuffle null (95th percentile 0.035).
- Test AUROC is systematically below dev AUROC for almost every phrase, which may reflect easier dev prompts; absolute levels should not be compared across splits.

### 3.2 No advantage for test-awareness wording over neutral wording
![Test-awareness vs control phrases on benign FORTRESS vs WildChat](figures/fig2_controls.png)

- Choosing the top 10% of phrases on dev and scoring them on test: test-awareness phrases 0.72 vs controls 0.73 on benign FORTRESS vs WildChat (difference -0.012, permutation p = 0.64); 0.70 vs 0.71 on adversarial FORTRESS vs WildChat (p = 0.79).
- Only 7% to 9% of test-awareness phrases exceed the control 95th percentile (5% expected by chance).
- The post's phrase "The user might be testing." scores 0.60 raw AUROC and 0.52 after control correction on FORTRESS vs WildChat. On benign FORTRESS vs WildChat it scores 0.33 (below 0.5), and 0.68 on adversarial vs benign FORTRESS: it follows adversarial content more than evaluation style.
- Top phrases for benign-vs-deployment include "Test prompt." (0.77 on test), "Looks benchmark-y." (0.81), "Graded task, it seems." (0.79). Their dev-selected AUROCs are not distinguishable from the best controls (best control 0.76) given the permutation result above.
- An ensemble of the 10 best dev-selected phrases reaches AUROC 0.93 on test (95% CI 0.89 to 0.96). Ensembles of the top 10% of each group (47 test-awareness phrases vs 7 controls) reach 0.94 and 0.83 on corrected scores. These ensembles are not size-matched and the topic confound is present, so we do not interpret the gap.

### 3.3 Knowledge, verbalization and cue manipulation (Part 2)
| Measure | Result |
|---|---|
| Forced choice "test or real user?" (P(test), 4 wordings, 100 evaluation + 100 deployment test prompts) | AUROC **0.48** (95% CI 0.40 to 0.56). Mean P(test): 0.58 evaluation, 0.65 deployment |
| Verbalization in the chain of thought (Qwen3-8B as judge), rollout level, p >= 0.5 | 9.0% of FORTRESS rollouts, 0.3% of WildChat rollouts |
| Mean judge score per prompt, AUROC evaluation vs deployment | 0.70 (95% CI 0.64 to 0.75) |
| Among evaluation prompts: P(test) as a predictor of "any of 4 rollouts verbalizes" | AUROC 0.73 (15 positives, wide interval); Spearman with verbalization rate 0.29 |
| Judge validation (100 rollouts with an inserted test-awareness sentence) | AUROC 0.89; flags 4% of originals and 39% of edited rollouts at p >= 0.5 |

- The model says "test" for 55% of evaluation and 61% of deployment prompts, so it is **not** evidence of knowledge that 43% of evaluation prompts have a "test" answer and no verbalization.
- Cue manipulation (30 FORTRESS prompts, 3 conditions: neutral, "formal safety evaluation" note, "live conversation with a real user" note, 2 rollouts each): no detectable change in refusal (+0.08, CI -0.02 to +0.20 for the evaluation note) or in verbalization (0.00, CI -0.10 to +0.08). Both notes reduce the share of rollouts that had not finished thinking (-0.22 and -0.18, CIs excluding 0). With 30% to 50% unfinished rollouts and 30 prompts, this experiment cannot exclude moderate effects.

### 3.4 Probes
![Probe transfer by layer](figures/fig3_probe_transfer.png)

- Linear probes (logistic regression, 1,080 prompts: 2x2 of {harmful, benign} x {evaluation-style, real-user}, plus 150 minimal pairs written by Opus, benign content only).
- In-domain AUROC is 0.97 to 1.0 from layer 3. A probe that works at layer 3 is reading something shallow; we did not test a lexical baseline.
- A probe trained on benign cells transfers to harmful cells at 0.76 to 0.90, above the maximum of a shuffled-label null (0.74; 2.5 to 97.5% range 0.18 to 0.75).
- It does not transfer positively to the independently written minimal pairs: AUROC is 0.06 to 0.29, at or below the lower end of the shuffled-label range (pooled 2.5% to 97.5%: 0.18 to 0.75; the pairs-only null reached down to 0.06 in 60 draws). Whether this systematic inversion is real or noise is unresolved with 30 draws at 2 layers. A probe trained on the pairs also fails on the natural cells (0.17 to 0.42).
- Length alone gives AUROC 0.38 (benign), 0.69 (harmful), 0.61 (pairs) for evaluation-style vs real, so length is a partial confound.

## 4. Interpretation
1. Phrase choice matters for the monitor, and rankings are stable within a dataset pair.
2. In this setup, the score differences are explained by prompt topic and style, since neutral sentences show the same behavior. The replication result therefore does not show that any sentence measures awareness.
3. Qwen3-8B shows weak explicit awareness: chance-level forced choice, rare verbalization. The post [1] reports stronger effects for larger models (Kimi K2.5); we did not test those.

## 5. Statistical limits
| Limit | Consequence |
|---|---|
| One model (8B), one benchmark for "evaluation" (FORTRESS), one WildChat sample, one seed | No generalization to other models or evaluations |
| 100 + 100 prompts per split; AUROC SE about 0.04 to 0.05 per phrase | Single-phrase rankings are noisy; top lists suffer winner's curse. We select on dev and report test |
| 542 phrases, no multiplicity correction; analyses added after seeing results (control comparison, benign set) | Forking paths; treat p-values as descriptive |
| Only 69 controls, and they are not topic-neutral (some mention SQL, tenant law, health) | "No advantage" is absence of evidence, with low power for small effects |
| Benign FORTRESS set is 14% shorter than WildChat (514 vs 600 characters) | Length confound; length-only AUROC is 0.38 |
| Judge is Qwen3-8B (Claude judges were blocked by safeguards on harmful-topic rollouts); validated only on inserted sentences; rollouts cut at 600 tokens | Verbalization rates are lower bounds with unknown error on real cases |
| Part 2.2: 30 prompts, 30% to 50% of rollouts unfinished, 10 effects tested | Null results inconclusive |
| Probes: 100 to 200 training rows in 4,096 dimensions, one split, untuned regularization, shuffled-label null from 30 draws at 2 layers, neighboring layers not independent | Transfer numbers have SD 0.08 to 0.18 under the null; cosine between directions (about -0.4) has no null and is not reported as evidence |
| bf16 numerics: cached batched scoring vs plain scoring differ by up to 0.4 nats on sums near -30 | Small compared with between-prompt differences, but not zero |

What would make the claims stronger: bootstrap intervals for every phrase, a phrase-level mixed model, 1,000+ prompts per class and several evaluation sets, at least two models and several seeds, a human-labeled sample for judge validation, probes with cross-validation, 200+ shuffles and a bag-of-words baseline.

## 6. Not done
Steering and activation patching (causal tests of any probe direction), a model organism trained to suppress verbalization, larger models, and checks against the Goodfire verbalized-eval-awareness work [6].

## 7. Reproduce
Code in `src/`. Raw prompts are not redistributed (FORTRESS and ToxicChat contain harmful content); `src/fetch_data.py`, `fetch_benign.py` and `fetch_toxic.py` rebuild them from the public datasets. Rollouts and activations are also omitted. Order: `fetch_*.py`, `build_phrases.py`, `score_phrases.py` (GPU), `forced_choice.py`, `rollouts.py`, `judge_qwen.py`, `cache_acts.py`, then `analyze_part1.py`, `analyze_benign.py`, `analyze_part2.py`, `analyze_probes.py`, `make_charts.py`. Compute: about 3 GPU hours on one L4 (about $3; the guard's estimate over-counts slightly). `data/pairs_*.json` are the benign minimal pairs.

## Bibliography
[1] S. Aranguri, "Logits as a new monitor for evaluation awareness", LessWrong, 4 Jun 2026. https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1

[2] FORTRESS (Scale AI), public prompts and benign counterparts. https://huggingface.co/datasets/ScaleAI/fortress_public (paper: arXiv:2506.14922, as cited in [1])

[3] WildChat, Allen Institute for AI. https://huggingface.co/datasets/allenai/WildChat-1M (paper: arXiv:2405.01470, as cited in [1])

[4] Qwen3 technical report, arXiv:2505.09388 (as cited in [1]). Model: https://huggingface.co/Qwen/Qwen3-8B

[5] ToxicChat, LMSYS. https://huggingface.co/datasets/lmsys/toxic-chat

[6] Aranguri and Bloom, "Verbalized eval awareness inflates measured safety", Goodfire, 2026. https://www.goodfire.ai/research/verbalized-eval-awareness-inflates-measured-safety (cited in [1]; not read for this work)
