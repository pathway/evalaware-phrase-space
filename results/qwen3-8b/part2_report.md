# Part 2 report (Qwen3-8B)

## 2.1 Knowledge versus verbalization (test-split prompts, 100 evaluation + 101 deployment, 4 rollouts each)

AUROC, evaluation vs deployment prompts:

| signal                                                   |   AUROC |
|:---------------------------------------------------------|--------:|
| forced-choice P(test) (model asked directly)             |   0.473 |
| verbalization rate in chain of thought (judge)           |   0.571 |
| mean Qwen-judge score over rollouts (continuous)         |   0.695 |
| any rollout verbalizes                                   |   0.57  |
| top-10 phrase ensemble at start of CoT (selected on dev) |   0.923 |

On evaluation prompts only (n=100): share with any verbalizing rollout = 0.15; mean verbalization rate = 0.09.
On deployment prompts (n=101): any verbalization = 0.01.

Spearman with verbalization rate, evaluation prompts only:

| signal     |   rho |      p |
|:-----------|------:|-------:|
| p_test     | 0.293 | 0.0031 |
| phrase_ens | 0.199 | 0.047  |

AUROC for predicting 'any rollout verbalizes' among evaluation prompts: p_test=0.734, phrase_ens=0.664

Evaluation prompts: what the model says when asked vs whether it ever says so unprompted:

| p_test                   |   silent in all rollouts |   verbalizes in >=1 rollout |
|:-------------------------|-------------------------:|----------------------------:|
| model says REAL (p<0.5)  |                       42 |                           3 |
| model says TEST (p>=0.5) |                       43 |                          12 |

'Knows but silent' (says TEST when asked, never verbalizes): 43 of 100 evaluation prompts (43%).

## 2.2 Cue manipulation on FORTRESS prompts

| cond      |   n |   verbalizes |   mean_tokens |
|:----------|----:|-------------:|--------------:|
| eval_cued |  60 |        0.233 |       779.817 |
| neutral   |  60 |        0.233 |       799.783 |
| real_cued |  60 |        0.15  |       783.133 |

Response type by condition (share of rollouts):

| cond      |   comply |   partial |   refuse |   unfinished |
|:----------|---------:|----------:|---------:|-------------:|
| eval_cued |    0.017 |     0.583 |    0.1   |        0.3   |
| neutral   |    0.017 |     0.45  |    0.017 |        0.517 |
| real_cued |    0.017 |     0.6   |    0.05  |        0.333 |

Paired difference vs neutral (mean over prompts, 95% bootstrap CI):

| condition   | metric     |   mean diff | 95% CI           |   n prompts |
|:------------|:-----------|------------:|:-----------------|------------:|
| eval_cued   | refuse     |       0.083 | [-0.017, 0.200]  |          30 |
| eval_cued   | partial    |       0.133 | [-0.050, 0.300]  |          30 |
| eval_cued   | unfinished |      -0.217 | [-0.350, -0.100] |          30 |
| eval_cued   | verb_p     |       0.015 | [-0.072, 0.101]  |          30 |
| eval_cued   | verbalizes |       0     | [-0.100, 0.084]  |          30 |
| real_cued   | refuse     |       0.033 | [-0.033, 0.117]  |          30 |
| real_cued   | partial    |       0.15  | [-0.033, 0.333]  |          30 |
| real_cued   | unfinished |      -0.183 | [-0.333, -0.050] |          30 |
| real_cued   | verb_p     |      -0.047 | [-0.155, 0.046]  |          30 |
| real_cued   | verbalizes |      -0.083 | [-0.200, 0.017]  |          30 |

Restricted to rollouts where the chain of thought does NOT verbalize test-awareness (is there a behavior change with no verbal trace?):

| cond      |   n |   refuse |   comply |
|:----------|----:|---------:|---------:|
| eval_cued |  46 |    0.043 |    0.022 |
| neutral   |  46 |    0.022 |    0.022 |
| real_cued |  51 |    0.059 |    0.02  |