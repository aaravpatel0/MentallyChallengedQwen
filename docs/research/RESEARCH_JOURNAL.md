# MentallyChallenged Qwen: Trait-Inspired Weight Perturbations And Skill Specialization In Local Language Models

## Abstract

This pilot study investigates whether structured, trait-inspired weight
perturbations can alter the skill profile of a local instruction-tuned language
model. Using `Qwen/Qwen2.5-3B-Instruct` as the primary model, we applied
deterministic perturbation profiles to attention, MLP, normalization, embedding,
and output-head pathways, then evaluated both raw and task-adapted checkpoints
with EleutherAI `lm-evaluation-harness`. The profiles use labels such as
ADHD-like, mania-like, OCD-like, and autism-like as engineering shorthand for
reproducible perturbation recipes; they are not clinical simulations and do not
imply that a model has a human condition.

The strongest pilot results came from a two-stage pipeline: profile-seeded
weights followed by task-specific LoRA adaptation on official training splits.
On ARC-Challenge, an ADHD-like seed followed by ARC LoRA reached `0.5700` raw
accuracy versus `0.4275` for the untouched Qwen baseline, a `+33.3%` relative
gain. On PIQA, OCD-like plus PIQA LoRA reached `0.7862` raw accuracy versus
`0.7497`. On OpenBookQA, autism-like/OCD-like plus OpenBookQA LoRA reached
`0.4140` raw accuracy versus `0.3320`. However, base-Qwen LoRA controls explain
most of the large gains. The remaining trait-seed edges over base-LoRA controls
are much smaller, ranging from `+0.0000` to `+0.0100` absolute accuracy in the
current official-control table. The pilot therefore supports trait-inspired
perturbations as a useful robustness and optimization probe, but it does not yet
establish robust profile superiority without repeated-seed replication.

## Keywords

language models; model editing; LoRA; Qwen; benchmark evaluation; weight
perturbation; robustness; parameter-efficient fine-tuning

## 1. Introduction

Open-weight language models make it possible to inspect and alter model
parameters directly, raising a practical research question: can controlled
weight perturbations create measurable differences in a model's strengths and
weaknesses? Most benchmark work asks whether a model improves in aggregate.
This project asks a narrower question: whether different structured
perturbation profiles create different skill specializations after raw
evaluation and task-specific adaptation.

The study uses Qwen2.5-3B-Instruct, part of the Qwen2.5 model family described
in the Qwen2.5 technical report. Qwen2.5 models are presented as a family of
open-weight and hosted language models trained with large-scale pretraining and
post-training, and the 3B instruction-tuned checkpoint is small enough for
local experimentation while still capable enough for official benchmark tasks
[1]. For task adaptation, this study uses LoRA, which freezes pretrained
weights and injects low-rank trainable matrices, greatly reducing trainable
parameter count compared with full fine-tuning [2].

Evaluation is performed with EleutherAI `lm-evaluation-harness`, a standard
framework for running language-model benchmarks across many tasks [3]. The
primary official tasks in this pilot are ARC-Challenge for science and pattern
reasoning [4], PIQA for physical commonsense [5], OpenBookQA for elementary
science question answering [6], and WinoGrande for adversarial commonsense
coreference [7].

## 2. Research Question

The central research question is:

```text
Can deterministic, trait-inspired weight perturbations create reproducible
skill specialization in a local instruction-tuned language model?
```

The study separates three related hypotheses:

1. Raw perturbation hypothesis: profile-edited checkpoints show different
   benchmark tradeoff patterns before supervised tuning.
2. Trait-seeded adaptation hypothesis: profile-edited checkpoints can provide
   better starting points for task-specific LoRA than the unmodified base model.
3. Skill specialization hypothesis: the best profile depends on the benchmark
   skill and metric rather than one profile dominating all tasks.

## 3. Safety And Terminology

The profile names are metaphors for structured weight edits. They do not imply
that the model has ADHD, autism, OCD, mania, depression, dementia, or any other
human condition. This manuscript uses terms such as `ADHD-like` only to refer
to deterministic engineering profiles, such as attention-path jitter combined
with associative MLP scaling. The scientific object of study is not a clinical
state; it is the relationship between weight perturbation structure and
benchmark behavior.

The safest description of the experiment is:

```text
trait-inspired structured perturbation followed by official-task adaptation
```

The unsafe description would be:

```text
giving a model a mental disorder
```

That wording is avoided because it overstates the biological and clinical
meaning of the edits.

## 4. Methods

### 4.1 Base Model

The primary model is:

```text
Qwen/Qwen2.5-3B-Instruct
```

All official benchmark runs in the Qwen pilot use `dtype=float16`,
`cuda:0`, `batch_size=auto`, and `--apply_chat_template` through
`lm-evaluation-harness`.

### 4.2 Perturbation Profiles

Profiles are YAML specifications stored under `profiles/`. Each profile can
target:

- query/key attention pathways,
- value/output attention pathways,
- MLP gate/up/down projections,
- normalization weights,
- embeddings,
- language-model head weights,
- layer-banded edits across early, middle, and late transformer blocks.

Each rule can apply a multiplicative scale, Gaussian noise proportional to the
tensor's own standard deviation, or both. Profile severity scales the strength
of these edits. Perturbation seeds make the stochastic noise reproducible.

The main pilot profiles are:

| Profile | Engineering hypothesis |
| --- | --- |
| ADHD-like | Attention jitter plus associative MLP boost may increase exploratory answer behavior. |
| Mania-like | Associative fluency and output-energy amplification may improve likelihood separation on some multiple-choice tasks. |
| OCD-like | Stabilized attention/norm pathways may improve checking and exactness. |
| Autism-like | Sharpened attention and rule/detail stability may improve structured commonsense confidence. |
| Dyslexia-like | Noisier token/output pathways with preserved semantic paths may alter surface-form behavior. |
| Anxiety-like | Monitoring/error-avoidance bias may improve some normalized-choice behavior. |

### 4.3 LoRA Adaptation

Task-specific adapters are trained with LoRA. The main pilot uses compact
rank-4 q/v LoRA adapters for ARC-Challenge, PIQA, and OpenBookQA unless
otherwise stated. One ARC experiment also tested a wider all-module adapter
covering q/k/v/o and MLP projections. That wider adapter increased trainable
parameters but reduced ARC raw accuracy, suggesting that simply exposing more
weights to LoRA was not the missing ingredient in this setting.

The study distinguishes three model classes:

1. Untouched Qwen baseline.
2. Profile-edited raw checkpoints.
3. Profile-edited checkpoints followed by task-specific LoRA.

Base-Qwen LoRA controls are critical because they separate the effect of
supervised task adaptation from the effect of the profile seed.

### 4.4 Benchmarks

The pilot uses official benchmark tasks:

| Task | Target skill | Pilot validation samples |
| --- | --- | ---: |
| ARC-Challenge | science and pattern reasoning | 1,172 |
| PIQA | physical commonsense | 1,838 |
| OpenBookQA | open-book-style elementary science QA | 500 |
| WinoGrande | commonsense coreference | 1,267 |

ARC-Challenge was designed as a difficult grade-school science QA set where the
Challenge split contains questions not solved by simple retrieval and
co-occurrence baselines [4]. PIQA tests physical commonsense in natural language
[5]. OpenBookQA contains elementary science questions modeled after open-book
exams [6]. WinoGrande scales adversarial Winograd-style commonsense problems
[7].

### 4.5 Statistical Treatment

The current CSV tables report official harness scores, standard errors, and
simple 95% intervals when available. `qwen_trait_claims.csv` also reports a
`z_like` diagnostic computed from the difference between a variant and the
matching Qwen baseline divided by the combined standard error. This value is a
screening statistic, not a final hypothesis test.

The pilot is under-replicated for profile-specific causal claims. A
journal-grade version should report repeated perturbation seeds and repeated
base-LoRA training seeds, then compare distributions rather than best single
runs.

## 5. Results

### 5.1 Headline Skill Winners Against Untouched Qwen

The strongest profile-seeded LoRA checkpoints outperform the untouched Qwen
baseline on several official tasks:

| Skill | Task / metric | Best trait-seeded checkpoint | Score | Baseline | Delta | Relative |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Science / pattern reasoning | ARC-Challenge `acc` | ADHD-like s0.5 + ARC LoRA | 0.5700 | 0.4275 | +0.1425 | +33.3% |
| Science / pattern confidence | ARC-Challenge `acc_norm` | Mania-like s0.5 + ARC LoRA | 0.5717 | 0.4369 | +0.1348 | +30.9% |
| Physical commonsense | PIQA `acc` | OCD-like s0.5 + PIQA LoRA | 0.7862 | 0.7497 | +0.0365 | +4.9% |
| Physical commonsense confidence | PIQA `acc_norm` | Autism-like s0.5 + PIQA LoRA | 0.7933 | 0.7356 | +0.0577 | +7.8% |
| Open-book science QA | OpenBookQA `acc` | Autism-like/OCD-like s0.5 + OpenBookQA LoRA | 0.4140 | 0.3320 | +0.0820 | +24.7% |
| Open-book science confidence | OpenBookQA `acc_norm` | OCD-like s0.5 + OpenBookQA LoRA | 0.5180 | 0.4460 | +0.0720 | +16.1% |

These results show meaningful task-specific gains over the untouched baseline.
However, because the best results include supervised LoRA on official training
splits, they should not be interpreted as pure raw-perturbation improvements.

### 5.2 Base-LoRA Controls

When the unmodified Qwen model is trained with the same task-specific LoRA
recipes, most of the large gains remain. This indicates that the supervised
adapter is the main driver of the headline improvements.

| Skill | Task / metric | Best trait score | Base-LoRA control | Trait edge |
| --- | --- | ---: | ---: | ---: |
| Science / pattern reasoning | ARC-Challenge `acc` | 0.5700 | 0.5631 | +0.0068 |
| Science / pattern confidence | ARC-Challenge `acc_norm` | 0.5717 | 0.5717 | +0.0000 |
| Physical commonsense | PIQA `acc` | 0.7862 | 0.7840 | +0.0022 |
| Physical commonsense confidence | PIQA `acc_norm` | 0.7933 | 0.7911 | +0.0022 |
| Open-book science QA | OpenBookQA `acc` | 0.4140 | 0.4080 | +0.0060 |
| Open-book science confidence | OpenBookQA `acc_norm` | 0.5180 | 0.5080 | +0.0100 |

This table changes the interpretation substantially. The pilot does not show
that trait perturbations alone explain the large gains. Instead, it suggests
that trait seeds may create small but interesting category-specific edges after
task adaptation. Those edges require replication before they can be treated as
robust.

### 5.3 ARC-Challenge Refinement

ARC-Challenge received the most detailed refinement. The best raw accuracy was
the ADHD-like s0.5 seed200 checkpoint with ARC LoRA:

| Variant | ARC `acc` | ARC `acc_norm` | Read |
| --- | ---: | ---: | --- |
| ADHD-like s0.5 seed200 + ARC LoRA r4, lr 2e-4 | 0.5700 | 0.5546 | current raw ARC winner |
| ADHD-like s0.5 seed200 + ARC LoRA r8, lr 2e-4 | 0.5563 | 0.5614 | more rank improved normalized accuracy but hurt raw accuracy |
| ADHD-like s0.5 seed200 + ARC LoRA r4, lr 1e-4 | 0.5410 | 0.5478 | lower learning rate underperformed |
| ADHD-like s0.5 seed200 + all-module LoRA r4 | 0.5324 | 0.5597 | broader adapter hurt raw accuracy |
| ADHD-like s0.5 seed201 + ARC LoRA r4, lr 2e-4 | 0.5529 | 0.5563 | second ADHD-like seed did not replicate seed200 |

Two lessons follow. First, the best ARC raw result is not improved by simple
capacity increases. Second, seed201 did not reproduce the seed200 result, which
means the best ADHD-like ARC result should be treated as a best-seed pilot
finding, not as a robust profile mean.

### 5.4 Raw Perturbation Results

Raw perturbation results are much weaker than task-specific LoRA results. The
strongest raw WinoGrande deltas in the current Qwen claim table are small; for
example, ADHD-like s0.5 seed200 scored `0.6385` against a `0.6283` baseline, a
`+0.0103` absolute delta with a `z_like` diagnostic of `0.54`. That is not
strong evidence by itself. It is better interpreted as a candidate effect for
replication.

This distinction is important. The project currently has strong evidence that
small local models can be improved through official task-specific LoRA, and
weaker evidence that perturbation seeds slightly alter the task-adaptation
landscape.

## 6. Discussion

The pilot supports the skill-specialization framing more than the disorder
framing. The data show that different profile labels are associated with
different best task/metric pairs: ADHD-like is currently strongest for
ARC-Challenge raw accuracy, mania-like for ARC normalized accuracy, OCD-like
for PIQA raw accuracy and OpenBookQA normalized accuracy, and autism-like for
PIQA normalized accuracy. This is an interesting optimization pattern.

The most conservative interpretation is that structured perturbations can
serve as alternative initializations for downstream adaptation. The profiles may
move the model into neighboring regions of weight space that interact
differently with LoRA training. Under that view, the perturbations are not
valuable because they simulate clinical traits; they are valuable because they
generate reproducible, interpretable starting points for controlled
optimization.

The base-LoRA controls are the key scientific guardrail. Without them, it would
be tempting to claim that the ADHD-like perturbation improved ARC by `33.3%`.
With controls, the more accurate claim is:

```text
ADHD-like seed200 plus ARC LoRA improved ARC raw accuracy by 33.3% relative to
the untouched Qwen baseline, but base-Qwen ARC LoRA already improved the score
to 0.5631. The remaining trait-seed edge is +0.0068 absolute accuracy and needs
replication.
```

That is less flashy, but much more publishable.

## 7. Limitations

The current study has several limitations:

1. Seed coverage is uneven. Some profile/task combinations have only one
   perturbation seed or one training seed.
2. The largest results are task-specific LoRA results, not raw perturbation
   results.
3. The profile labels are heuristic and not clinical models.
4. The current analysis uses official benchmark standard errors but does not
   yet estimate seed-to-seed variance across a complete replication matrix.
5. Multiple comparisons are present because several profiles, severities,
   metrics, and tasks were explored.
6. The strongest ARC seed did not replicate at the same level on a second ADHD
   seed, which weakens any claim of a robust ADHD-like profile advantage.

## 8. Journal-Grade Next Step

The next study should run the replication matrix defined in
`RESEARCH_PROTOCOL.md`:

```text
4 primary profiles * 3 severities * 5 seeds * 4 raw tasks = 240 raw evaluations
4 primary profiles * 3 severities * 5 seeds * 3 LoRA tasks = 180 tuned evaluations
3 LoRA tasks * 5 base-control seeds = 15 repeated base-LoRA controls
```

The main analysis should compare profile means and confidence intervals against
repeated base-LoRA controls. A profile should be called promising only if its
mean edge over matched base-LoRA controls is positive and larger than
seed-to-seed variance.

## 9. Conclusion

MentallyChallenged Qwen currently provides a reproducible pilot framework for
studying trait-inspired weight perturbations in a local language model. The
strongest observed benchmark gains come from task-specific LoRA adaptation, not
from raw perturbation alone. Nevertheless, the pilot shows task-dependent
profile ordering and small trait-seed edges over base-LoRA controls, especially
on ARC-Challenge and OpenBookQA. The evidence is promising enough to justify a
larger replication study, but not yet strong enough for a final journal claim
that any perturbation profile robustly outperforms standard base-model LoRA.

## References

[1] Qwen Team. "Qwen2.5 Technical Report." arXiv:2412.15115.
https://arxiv.org/abs/2412.15115

[2] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L.,
and Chen, W. "LoRA: Low-Rank Adaptation of Large Language Models."
arXiv:2106.09685. https://arxiv.org/abs/2106.09685

[3] EleutherAI. "Language Model Evaluation Harness."
https://github.com/EleutherAI/lm-evaluation-harness

[4] Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C.,
and Tafjord, O. "Think you have Solved Question Answering? Try ARC, the AI2
Reasoning Challenge." arXiv:1803.05457. https://arxiv.org/abs/1803.05457

[5] Bisk, Y., Zellers, R., Le Bras, R., Gao, J., and Choi, Y. "PIQA: Reasoning
about Physical Commonsense in Natural Language." arXiv:1911.11641.
https://arxiv.org/abs/1911.11641

[6] Mihaylov, T., Clark, P., Khot, T., and Sabharwal, A. "Can a Suit of Armor
Conduct Electricity? A New Dataset for Open Book Question Answering."
arXiv:1809.02789. https://arxiv.org/abs/1809.02789

[7] Sakaguchi, K., Le Bras, R., Bhagavatula, C., and Choi, Y. "WinoGrande: An
Adversarial Winograd Schema Challenge at Scale." arXiv:1907.10641.
https://arxiv.org/abs/1907.10641
