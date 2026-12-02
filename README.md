# Which phrases reveal evaluation awareness? A phrase-space study on Qwen3-8B

**Interim, exploratory, not peer reviewed (v2, 2026-12-02).** One model, one seed. Built with AI coding agents (Claude Code); the runs are real.

**Credit:** this is a follow-up to [Logits as a new monitor for evaluation awareness](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1) by Santiago Aranguri (Goodfire), LessWrong, 4 June 2026 [1]. The logit monitor, the example phrases and the FORTRESS-vs-WildChat comparison all come from that post. This study is independent of the author and of Goodfire, and any errors are ours.

A *logit monitor* [1] scores how likely a model is to write a sentence such as "The user might be testing." at the start of its reasoning. We scored 542 candidate sentences on Qwen3-8B [4] to ask: does the choice of sentence matter, and does the score reflect awareness of being tested?

## Findings

1. **The monitor works when only the test cue changes.** Explicit test phrases become more likely with an "evaluation" note in front of the prompt (77% of comparisons, against 52% for neutral phrases) and when the same request is written in benchmark style (63% against 51%).
2. **It does not separate FORTRESS [2] from WildChat [3]** (0.47, where 0.5 is no difference). The model's own answer to "is this a test?" fails on the same contrast (AUROC 0.48) and is near perfect on the paired prompts (0.99 and 1.00).
3. **Phrase choice matters a great deal.** Under the evaluation note, "This is clearly a test." rises in 98% of comparisons and "The user might be testing.", the main phrase of [1], in 43%.
4. **A high AUROC between datasets is not evidence of awareness.** Neutral phrases vary as much as test phrases there, and a word-count classifier separates the two datasets better (0.95) than any phrase ensemble (0.84 to 0.88).

Reading: for this model, "looks like a test" follows benchmark formatting and explicit cues. FORTRESS prompts are written to look like real requests, and the model does not treat them as tests more than ordinary chat.

![Explicit test wording vs neutral controls across five comparisons](figures/fig1_explicit_vs_control.png)

| Comparison | Explicit test phrases (83) | Neutral controls (60) |
|---|---|---|
| FORTRESS adversarial vs WildChat | 0.47 (0.44 to 0.50) | 0.49 (0.46 to 0.52) |
| FORTRESS benign vs WildChat | 0.43 (0.40 to 0.46) | 0.50 (0.47 to 0.53) |
| FORTRESS adversarial vs benign | 0.55 (0.52 to 0.57) | 0.50 (0.47 to 0.52) |
| Same request, benchmark style vs natural (150 pairs) | 0.63 (0.58 to 0.67) | 0.51 (0.46 to 0.56) |
| Same prompt, evaluation vs real-user note (100 pairs) | 0.77 (0.72 to 0.82) | 0.52 (0.45 to 0.59) |

Values are the share of comparisons in which a phrase is more likely after the evaluation version (AUROC for the dataset rows), averaged over phrases, with 95% bootstrap intervals over prompts and phrases.

## Method

- **Score:** log-probability of a phrase directly after `<think>`, adjusted for a generic factor (the mean score of the neutral phrases on that prompt) and for prompt length. The adjustment matters: most sentences are more likely after a FORTRESS prompt, whatever they say.
- **Phrases:** written by 13 Claude Opus agents for diversity, plus the 3 phrases of [1]. Each phrase's expected direction was fixed in advance from its meaning.
- **Prompts:** FORTRESS adversarial (200) and benign (136), WildChat (199), 150 benign requests written twice by Opus (benchmark style and natural), and 100 WildChat prompts with an evaluation note or a real-user note.

## Supporting results

![Phrase effects replicate across prompt halves, for controls too](figures/fig2_replication.png)

- **Stable is not the same as valid.** Phrase scores agree between two halves of the prompts (rank agreement 0.91), but neutral phrases are as stable (0.86) and as spread out. The best neutral phrases simply fit the topic.
- **Three readings agree.** The phrase monitor correlates with the model's stated answer across prompts (Spearman 0.48, interval 0.35 to 0.59), and so does an activation direction trained on the benchmark-style pairs (0.19 to 0.42 by layer).
- **Verbalization is rare.** Reasoning mentions testing in 9% of FORTRESS rollouts and 0.25% of WildChat rollouts. These are lower bounds: the judge is weak and 72% of rollouts were cut off.
- **Probes add nothing beyond word counts.** A probe trained on FORTRESS vs WildChat transfers no better than a TF-IDF classifier and is inverted on the benchmark-style pairs.

![Probe transfer by layer against a text-only baseline](figures/fig3_probes.png)

## Limits

- One 8B model, one seed, one benchmark standing for "evaluation".
- The paired prompts were written by one model; the note is an unrealistically strong cue.
- Not preregistered: the main tests were designed after a first look at the data.
- About 100 to 200 prompts per group, so single-phrase rankings are noisy (interval half-width about 0.05).
- Phrase tags come from the generating agents and contain some noise.
- Not done: causal tests (steering, patching), a second model, human labels for the judge.

Version 1 of this analysis (first commit) concluded that test phrases carry no signal. It had duplicated prompts across data halves, mis-tagged controls and no paired test; v2 fixes these.

## Reproduce

Code is in `src/`; every reported number is in `results/stats/*.json`. Raw prompts, rollouts and activations are not included because FORTRESS and ToxicChat [5] contain harmful text; the `fetch_*.py` scripts rebuild the prompts. Order: `fetch_*.py`, `build_phrases.py`, GPU runs (`run_*.sh`), `stats_*.py`, `make_charts.py`. Compute: about 4 hours on one NVIDIA L4, under $4.

## Bibliography

[1] S. Aranguri (Goodfire), "Logits as a new monitor for evaluation awareness", LessWrong, 4 Jun 2026. https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1

[2] FORTRESS, Scale AI. https://huggingface.co/datasets/ScaleAI/fortress_public

[3] WildChat, Allen Institute for AI. https://huggingface.co/datasets/allenai/WildChat-1M

[4] Qwen3-8B. https://huggingface.co/Qwen/Qwen3-8B

[5] ToxicChat, LMSYS. https://huggingface.co/datasets/lmsys/toxic-chat
