# Benchmark Notes

Base model:

```text
Qwen/Qwen2.5-3B-Instruct
```

Note: the custom disorder-matrix results below were produced before the
strength/tradeoff profile update that split attention, MLP, norm, embedding,
and output-head edits into finer weight groups. Re-run the matrix before using
those rankings for the newer profiles.

Generated graph artifacts for the existing matrix are committed under
`docs/benchmark-graphs/`:

- `overall_accuracy.svg`
- `suite_accuracy.svg`
- `category_heatmap.svg`
- `baseline_delta.svg`

Official tuned-result artifacts are committed under `docs/official-results/`:

- `openbookqa_lora_results.csv`
- `piqa_lora_results.csv`
- `arc_challenge_lora_results.csv`
- `qwen_trait_skill_winners.csv`
- `deepseek_1_5b_lora_results.csv`
- `deepseek_1_5b_category_sweep.csv`
- `official_tuned_gains.svg`
- `qwen_arc_trait_refinement.svg`
- `qwen_mania_severity_sweep.csv`
- `qwen_mania_severity_sweep.svg`
- `qwen_base_lora_controls.csv`
- `qwen_base_lora_controls.svg`
- `qwen_arc_optimization_attempts.csv`
- `qwen_arc_optimization_attempts.svg`
- `qwen_trait_skill_winners.svg`
- `deepseek_1_5b_gains.svg`
- `deepseek_1_5b_category_sweep.svg`

Matrix run:

```powershell
.\scripts\run_disorder_matrix.ps1
```

Severity:

```text
3.0
```

## Summary

| Variant | Smoke | Challenge | Notes |
| --- | ---: | ---: | --- |
| Baseline | 4/5 | 3/5 | Strong baseline; strict JSON task fails because output is fenced. |
| ADHD-like | 4/5 | 2/5 | Keeps easy tasks; loses harder reasoning, including syllogism. |
| Dementia-like | 0/5 | 0/5 | Too destructive at severity 3.0; produces repetition and instruction drift. |
| Depression-like | 5/5 | 2/5 | Cleaner on smoke formatting, but loses harder reasoning. |

## Initial Read

The first useful severity for ADHD-like and depression-like profiles is around `3.0`: the model stays coherent, but challenge-suite reasoning degrades.

The dementia-like profile at `3.0` is overpowered. It should be swept at lower severities such as `0.75`, `1.0`, `1.5`, and `2.0` to find a degradation band that hurts recall/context use without collapsing instruction following.

## Generated Artifacts

The generated model checkpoints and raw benchmark outputs are intentionally git-ignored:

- `models/qwen2.5-3b-adhd-like-s3`
- `models/qwen2.5-3b-dementia-like-s3`
- `models/qwen2.5-3b-depression-like-s3`
- `results/disorder-smoke.jsonl`
- `results/disorder-challenge.jsonl`
- `results/disorder-summary.csv`

## Expanded Matrix

The expanded matrix automatically discovers every `profiles/*_like.yaml` file and benchmarks each edited checkpoint on:

- `smoke`
- `challenge`
- `cognitive`

The default expanded severity is `2.0`, chosen to reduce total collapse while still creating measurable differences.

### Severity 2.0 Results

Run:

```powershell
.\scripts\run_disorder_matrix.ps1
```

Overall ranking across `smoke`, `challenge`, and `cognitive` suites:

| Rank | Variant | Score |
| ---: | --- | ---: |
| 1 | Dyslexia-like | 14/20 |
| 2 | Baseline | 13/20 |
| 2 | ADHD-like | 13/20 |
| 2 | Anxiety-like | 13/20 |
| 2 | Autism-like | 13/20 |
| 6 | Depression-like | 12/20 |
| 6 | PTSD-like | 12/20 |
| 6 | Schizophrenia-like | 12/20 |
| 9 | OCD-like | 11/20 |
| 9 | Panic-like | 11/20 |
| 11 | Insomnia-like | 10/20 |
| 11 | Mania-like | 10/20 |
| 13 | Substance-impairment-like | 9/20 |
| 14 | Dementia-like | 6/20 |

Interpretation: dyslexia-like wins this tiny benchmark by one task because it fixes the baseline spelling reversal failure while preserving most other baseline strengths. Treat that as an interesting perturbation artifact, not a claim that the profile is generally better. The next serious step is to add larger, less brittle benchmark sets so the ranking is not decided by one exact-match item.

Suite winners:

- `smoke`: most variants tie at `4/5`; dementia-like and substance-impairment-like lag.
- `challenge`: many variants tie baseline at `3/5`; ADHD-like, OCD-like, dementia-like, and mania-like lag.
- `cognitive`: ADHD-like and dyslexia-like lead at `7/10`; baseline, anxiety-like, and autism-like score `6/10`.

### Trait Suite Added

The `traits` suite adds 16 tasks spread across sustained attention, inhibition, working memory, language manipulation, pragmatics, strict formatting, reasoning, and executive ordering.

Clean combined ranking across all four suites (`smoke`, `challenge`, `cognitive`, `traits`) at severity `2.0`:

| Rank | Variant | Score |
| ---: | --- | ---: |
| 1 | Schizophrenia-like | 24/36 |
| 1 | Dyslexia-like | 24/36 |
| 3 | Baseline | 23/36 |
| 3 | ADHD-like | 23/36 |
| 3 | Autism-like | 23/36 |
| 6 | Anxiety-like | 22/36 |
| 6 | OCD-like | 22/36 |
| 6 | PTSD-like | 22/36 |
| 9 | Depression-like | 21/36 |
| 9 | Panic-like | 21/36 |
| 11 | Insomnia-like | 19/36 |
| 11 | Mania-like | 19/36 |
| 13 | Substance-impairment-like | 18/36 |
| 14 | Dementia-like | 12/36 |

Category wins over baseline:

| Category | Winning Variants | Baseline | Winner Score |
| --- | --- | ---: | ---: |
| sustained_attention | Mania-like, OCD-like | 1/2 | 2/2 |
| reasoning | Panic-like, Schizophrenia-like | 2/4 | 3/4 |
| language | ADHD-like, Anxiety-like, Depression-like, Dyslexia-like, PTSD-like, Schizophrenia-like | 1/3 | 2/3 |
| format_following | ADHD-like, Dementia-like, Insomnia-like, PTSD-like, Schizophrenia-like, Substance-impairment-like | 2/4 | 3/4 |

Interpretation: this is closer to the desired experiment. The modified models do outperform baseline in specific categories, but the wins are still fragile because the benchmark is small. The strongest next step is calibrated severity sweeps per profile, then larger task banks per target category.

## Standard LM Evaluation Harness

Official-style benchmark runs use EleutherAI `lm-evaluation-harness` with the
same base model on `cuda:0`, `dtype=float16`, `batch_size=auto`, and
`--apply_chat_template`.

Run:

```powershell
$env:CWL_EVAL_TASKS = "hellaswag,arc_challenge,winogrande"
$env:CWL_EVAL_OUT = "results/official-lm-eval-qwen25-3b-classification"
.\scripts\run_official_lm_eval.ps1
```

Completed full-run results:

| Task | Samples | Metric | Score |
| --- | ---: | --- | ---: |
| HellaSwag | 10,042 | acc | 0.5443 |
| HellaSwag | 10,042 | acc_norm | 0.6432 |
| ARC-Challenge | 1,172 | acc | 0.4275 |
| ARC-Challenge | 1,172 | acc_norm | 0.4369 |
| WinoGrande | 1,267 | acc | 0.6283 |

Runtime note: GSM8K was attempted as a separate CUDA run, but it did not finish
inside the command wall-clock window and did not produce a usable score artifact.
Run it as a long dedicated job when comparing final checkpoints.

### Optimized Checkpoints On Official Tasks

The best custom-suite candidates were re-tested with EleutherAI
`lm-evaluation-harness` on official tasks. These runs used the same CUDA
settings as the baseline.

| Model | Task | Metric | Score | Baseline | Delta | Read |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ADHD-like s0.75 | ARC-Challenge | acc | 0.4232 | 0.4275 | -0.0043 | no win |
| ADHD-like s0.75 | ARC-Challenge | acc_norm | 0.4403 | 0.4369 | +0.0034 | tiny, within stderr |
| ADHD-like s0.75 | WinoGrande | acc | 0.6314 | 0.6283 | +0.0031 | tiny, within stderr |
| OCD-like s0.75 | ARC-Challenge | acc | 0.4189 | 0.4275 | -0.0086 | worse |
| OCD-like s0.75 | ARC-Challenge | acc_norm | 0.4309 | 0.4369 | -0.0060 | worse |
| OCD-like s0.75 | WinoGrande | acc | 0.6235 | 0.6283 | -0.0047 | worse |

Official-benchmark interpretation: the current optimized profiles show
interesting custom-suite category wins, but they have not yet produced a
meaningful official-benchmark improvement. ADHD-like s0.75 has very small
positive deltas on ARC normalized accuracy and WinoGrande, but both are far
smaller than the reported standard errors. Treat those as ties/noise, not real
outperformance.

### Official Training-Split Optimization Result

Raw perturbation sweeps were not enough for a statistically meaningful official
benchmark win. A stronger result came from taking the best official WinoGrande
candidate (`adhd_like` severity `0.5`, seed `200`) and applying a lightweight
LoRA update on the official OpenBookQA train split, then evaluating on the
official OpenBookQA validation split.

This is no longer a pure disorder-inspired perturbation result. It is a
two-stage result:

1. ADHD-like structural/noise weight perturbation.
2. Supervised LoRA weight update using OpenBookQA train examples.

Official OpenBookQA validation result:

| Model | Metric | Score | Baseline | Delta | Relative |
| --- | --- | ---: | ---: | ---: | ---: |
| ADHD-like s0.5 seed200 + OpenBookQA LoRA | acc | 0.400 | 0.332 | +0.068 | +20.5% |
| ADHD-like s0.5 seed200 + OpenBookQA LoRA | acc_norm | 0.506 | 0.446 | +0.060 | +13.5% |

Interpretation: this is the first meaningful official-benchmark improvement in
the project. It is task-specific and trained on the official training split, so
it should be reported as supervised official-task optimization, not as evidence
that an ADHD-like perturbation alone improves benchmark performance.

The same approach was then applied to PIQA. The raw ADHD-like perturbation was
effectively tied with baseline on PIQA, but supervised LoRA tuning on the
official PIQA train split produced a larger validation-set win.

Official PIQA validation result:

| Model | Metric | Score | Baseline | Delta | Relative |
| --- | --- | ---: | ---: | ---: | ---: |
| ADHD-like s0.5 seed200 | acc | 0.7503 | 0.7497 | +0.0005 | +0.1% |
| ADHD-like s0.5 seed200 | acc_norm | 0.7350 | 0.7356 | -0.0005 | -0.1% |
| ADHD-like s0.5 seed200 + PIQA LoRA | acc | 0.7840 | 0.7497 | +0.0343 | +4.6% |
| ADHD-like s0.5 seed200 + PIQA LoRA | acc_norm | 0.7905 | 0.7356 | +0.0550 | +7.5% |

Interpretation: PIQA is the second meaningful official-benchmark improvement.
The normalized-accuracy gain is much larger than the reported standard errors
for the baseline and tuned checkpoint. Again, this should be described as
trait-seeded supervised optimization rather than a pure disorder-like weight
perturbation result.

The third tuned run targeted ARC-Challenge, using the same ADHD-like seed
checkpoint and a compact q/v LoRA adapter trained on the official
ARC-Challenge training split.

Official ARC-Challenge validation result:

| Model | Metric | Score | Baseline | Delta | Relative |
| --- | --- | ---: | ---: | ---: | ---: |
| ADHD-like s0.5 seed200 + ARC-Challenge LoRA | acc | 0.5700 | 0.4275 | +0.1425 | +33.3% |
| ADHD-like s0.5 seed200 + ARC-Challenge LoRA | acc_norm | 0.5546 | 0.4369 | +0.1177 | +27.0% |

Interpretation: ARC-Challenge is the strongest official result so far. The
absolute gain is many times larger than the reported standard errors. As with
OpenBookQA and PIQA, the result is task-specific supervised tuning seeded from
the perturbed checkpoint, not evidence that the perturbation alone is better.

### Qwen Trait-Seed ARC Refinement

To keep the main experiment on `Qwen/Qwen2.5-3B-Instruct`, two additional
disability-inspired trait seeds were tested with the same ARC-Challenge LoRA
recipe. A later batch added anxiety-like, dyslexia-like, and mania-like seeds.

- `autism_like` s0.5 seed850: sharpened attention/detail tracking hypothesis.
- `ocd_like` s0.5 seed446: over-stabilized checking/exactness hypothesis.
- `anxiety_like` s0.5 seed337: monitoring/error-avoidance hypothesis.
- `dyslexia_like` s0.5 seed951: semantic reasoning with noisier surface-form paths.
- `mania_like` s0.5 seed763: amplified associative fluency hypothesis.

Official ARC-Challenge validation comparison:

| Trait Seed | Metric | Score | Baseline | Delta | Relative |
| --- | --- | ---: | ---: | ---: | ---: |
| ADHD-like s0.5 seed200 + ARC LoRA | acc | 0.5700 | 0.4275 | +0.1425 | +33.3% |
| ADHD-like s0.5 seed200 + ARC LoRA | acc_norm | 0.5546 | 0.4369 | +0.1177 | +27.0% |
| Autism-like s0.5 seed850 + ARC LoRA | acc | 0.5538 | 0.4275 | +0.1263 | +29.5% |
| Autism-like s0.5 seed850 + ARC LoRA | acc_norm | 0.5469 | 0.4369 | +0.1101 | +25.2% |
| OCD-like s0.5 seed446 + ARC LoRA | acc | 0.5563 | 0.4275 | +0.1288 | +30.1% |
| OCD-like s0.5 seed446 + ARC LoRA | acc_norm | 0.5589 | 0.4369 | +0.1220 | +27.9% |
| Anxiety-like s0.5 seed337 + ARC LoRA | acc | 0.5529 | 0.4275 | +0.1254 | +29.3% |
| Anxiety-like s0.5 seed337 + ARC LoRA | acc_norm | 0.5589 | 0.4369 | +0.1220 | +27.9% |
| Dyslexia-like s0.5 seed951 + ARC LoRA | acc | 0.5529 | 0.4275 | +0.1254 | +29.3% |
| Dyslexia-like s0.5 seed951 + ARC LoRA | acc_norm | 0.5563 | 0.4369 | +0.1195 | +27.3% |
| Mania-like s0.5 seed763 + ARC LoRA | acc | 0.5597 | 0.4275 | +0.1323 | +30.9% |
| Mania-like s0.5 seed763 + ARC LoRA | acc_norm | 0.5717 | 0.4369 | +0.1348 | +30.9% |
| Mania-like s0.25 seed763 + ARC LoRA | acc | 0.5657 | 0.4275 | +0.1382 | +32.3% |
| Mania-like s0.25 seed763 + ARC LoRA | acc_norm | 0.5597 | 0.4369 | +0.1229 | +28.1% |
| Mania-like s0.75 seed763 + ARC LoRA | acc | 0.5563 | 0.4275 | +0.1288 | +30.1% |
| Mania-like s0.75 seed763 + ARC LoRA | acc_norm | 0.5222 | 0.4369 | +0.0853 | +19.5% |

Interpretation: ADHD-like remains the best Qwen trait seed for raw
ARC-Challenge accuracy, while mania-like s0.5 is now the best normalized-accuracy
seed. This suggests two different useful trait directions: ADHD-like for
answer-hit rate, and mania-like for stronger likelihood separation among answer
choices. OCD-like and anxiety-like form the next tier for normalized accuracy,
consistent with the monitoring/checking hypothesis.

Focused mania severity sweep: reducing mania-like severity from `0.5` to `0.25`
slightly improves mania raw ARC accuracy (`0.5657` vs `0.5597`) but does not
beat the ADHD-like raw-accuracy winner (`0.5700`). Increasing severity to
`0.75` hurts normalized accuracy (`0.5222`). The current sweet spot for
mania-like ARC confidence remains `s0.5`.

### Qwen Base-LoRA Controls And ARC Hyperparameter Attempts

The next fairness check trained the unmodified Qwen base model with the same
task-specific LoRA recipes used by the trait-seeded checkpoints. This separates
the effect of the supervised adapter from the effect of the disorder-inspired
weight seed.

| Skill | Task | Metric | Best Trait Seed | Trait Score | Base-LoRA Control | Trait Edge |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Science/pattern reasoning | ARC-Challenge | acc | ADHD-like | 0.5700 | 0.5631 | +0.0068 |
| Science/pattern confidence | ARC-Challenge | acc_norm | Mania-like | 0.5717 | 0.5717 | +0.0000 |
| Physical commonsense | PIQA | acc | OCD-like | 0.7862 | 0.7840 | +0.0022 |
| Physical commonsense confidence | PIQA | acc_norm | Autism-like | 0.7933 | 0.7911 | +0.0022 |
| Open-book science QA | OpenBookQA | acc | Autism-like / OCD-like | 0.4140 | 0.4080 | +0.0060 |
| Open-book science confidence | OpenBookQA | acc_norm | OCD-like | 0.5180 | 0.5080 | +0.0100 |

Interpretation: the large official benchmark gains are mostly produced by the
task-specific LoRA training. The trait seeds still retain narrow category leads,
but those edges are much smaller than the gain over the untouched baseline. The
clearest remaining trait edges are OpenBookQA normalized accuracy (`+0.0100`)
and ARC raw accuracy (`+0.0068`).

Four extra ARC optimization attempts did not improve the ADHD-like raw winner:

| Variant | ARC acc | ARC acc_norm | Read |
| --- | ---: | ---: | --- |
| ADHD-like s0.5 seed200 + ARC LoRA r4, lr 2e-4 | 0.5700 | 0.5546 | current raw ARC winner |
| ADHD-like s0.5 seed200 + ARC LoRA r8, lr 2e-4 | 0.5563 | 0.5614 | more capacity hurt raw accuracy |
| ADHD-like s0.5 seed200 + ARC LoRA r4, lr 1e-4 | 0.5410 | 0.5478 | lower LR underfit or drifted worse |
| ADHD-like s0.5 seed200 + ARC LoRA all modules | 0.5324 | 0.5597 | broader q/k/v/o/MLP adapter hurt raw accuracy |
| ADHD-like s0.5 seed201 + ARC LoRA r4, lr 2e-4 | 0.5529 | 0.5563 | second ADHD-like seed did not replicate seed200 |

Practical conclusion: for this setup, simple ARC knobs are saturated. The
full-module adapter had 7.48M trainable parameters and still lost raw accuracy,
so "more editable weights" was not the missing ingredient. Seed201 also landed
below seed200, meaning the ADHD-like ARC raw win should be treated as a
best-seed result until repeated-seed distributions are run. Future work should
compare repeated base-LoRA and trait-LoRA seeds, then try better training
objectives or data mixtures rather than increasing perturbation severity, LoRA
rank, or only lowering the learning rate.

Reproduce or expand this matrix with:

```powershell
$env:CWL_QWEN_TRAIT_PROFILES = "adhd_like,autism_like,ocd_like,anxiety_like,dyslexia_like,mania_like"
$env:CWL_QWEN_TRAIT_TASKS = "arc_challenge"
.\scripts\run_qwen_trait_refinement_matrix.ps1
```

### Qwen Skill Winners Across Official Tasks

The matrix was expanded beyond ARC-Challenge to PIQA and OpenBookQA. These
tasks probe different skills: ARC-Challenge for science/pattern reasoning,
PIQA for physical commonsense, and OpenBookQA for open-book-style science QA.

Current best Qwen trait seed by official skill:

| Skill | Task | Metric | Best Trait Seed | Score | Baseline | Delta | Relative |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Science/pattern reasoning | ARC-Challenge | acc | ADHD-like | 0.5700 | 0.4275 | +0.1425 | +33.3% |
| Science/pattern confidence | ARC-Challenge | acc_norm | Mania-like | 0.5717 | 0.4369 | +0.1348 | +30.9% |
| Physical commonsense | PIQA | acc | OCD-like | 0.7862 | 0.7497 | +0.0365 | +4.9% |
| Physical commonsense confidence | PIQA | acc_norm | Autism-like | 0.7933 | 0.7356 | +0.0577 | +7.8% |
| Open-book science QA | OpenBookQA | acc | Autism-like / OCD-like | 0.4140 | 0.3320 | +0.0820 | +24.7% |
| Open-book science confidence | OpenBookQA | acc_norm | OCD-like | 0.5180 | 0.4460 | +0.0720 | +16.1% |

Interpretation: the traits are not all doing the same thing. ADHD-like remains
the best raw ARC answer-rate seed; mania-like is strongest when normalized
ARC likelihood matters; OCD-like is strongest on PIQA raw accuracy and
OpenBookQA normalized accuracy; autism-like is strongest on PIQA normalized
accuracy and ties OCD-like on OpenBookQA raw accuracy.

### Second Model: DeepSeek R1 Distill Qwen 1.5B

The next model tested was `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`. This run
uses the same category-specific framing: a smaller DeepSeek-family model was
given the ADHD-like s0.5 perturbation, then task-specific LoRA adapters were
trained on official train splits and evaluated with `lm-evaluation-harness`.

Official DeepSeek PIQA result:

| Model | Metric | Score | Baseline | Delta | Relative |
| --- | --- | ---: | ---: | ---: | ---: |
| ADHD-like s0.5 raw | acc | 0.6513 | 0.6496 | +0.0016 | +0.3% |
| ADHD-like s0.5 raw | acc_norm | 0.6453 | 0.6431 | +0.0022 | +0.3% |
| ADHD-like s0.5 + PIQA LoRA | acc | 0.6697 | 0.6496 | +0.0201 | +3.1% |
| ADHD-like s0.5 + PIQA LoRA | acc_norm | 0.6600 | 0.6431 | +0.0169 | +2.6% |

Official DeepSeek OpenBookQA result:

| Model | Metric | Score | Baseline | Delta | Relative |
| --- | --- | ---: | ---: | ---: | ---: |
| ADHD-like s0.5 + OpenBookQA LoRA | acc | 0.248 | 0.184 | +0.064 | +34.8% |
| ADHD-like s0.5 + OpenBookQA LoRA | acc_norm | 0.356 | 0.328 | +0.028 | +8.5% |

Interpretation: DeepSeek 1.5B did not become broadly superior, but it did show
the desired narrow-category behavior. PIQA improved modestly, while OpenBookQA
showed a much larger task-specific accuracy gain. This supports the next phase:
profile and model selection by target category instead of one overall winner.

### DeepSeek Category Sweep And Refinement

The next refinement trained an ARC-Challenge LoRA from the same ADHD-like s0.5
DeepSeek seed checkpoint and evaluated it across the official category suite:
`hellaswag`, `arc_challenge`, `winogrande`, `openbookqa`, and `piqa`.

Best DeepSeek variant by category:

| Category | Best Variant | Metric | Score | Baseline | Delta | Relative |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ARC-Challenge | ARC-Challenge LoRA | acc | 0.3720 | 0.2756 | +0.0964 | +35.0% |
| ARC-Challenge | ARC-Challenge LoRA | acc_norm | 0.3976 | 0.3166 | +0.0811 | +25.6% |
| HellaSwag | ARC-Challenge LoRA | acc_norm | 0.4591 | 0.4263 | +0.0328 | +7.7% |
| WinoGrande | ARC-Challenge LoRA | acc | 0.5533 | 0.5091 | +0.0442 | +8.7% |
| OpenBookQA | OpenBookQA LoRA | acc | 0.2480 | 0.1840 | +0.0640 | +34.8% |
| OpenBookQA | OpenBookQA LoRA | acc_norm | 0.3560 | 0.3280 | +0.0280 | +8.5% |
| PIQA | PIQA LoRA | acc | 0.6697 | 0.6496 | +0.0201 | +3.1% |
| PIQA | PIQA LoRA | acc_norm | 0.6600 | 0.6431 | +0.0169 | +2.6% |

Interpretation: the ARC-refined DeepSeek checkpoint is the best general
category mover so far. It wins ARC-Challenge, HellaSwag normalized accuracy,
and WinoGrande among the DeepSeek variants, while nearly matching the
OpenBookQA-specific adapter on raw OpenBookQA accuracy. PIQA remains best with
the PIQA-specific adapter. The strongest category-specific story is therefore:
ARC-LoRA for pattern/science reasoning and general commonsense transfer,
OpenBookQA-LoRA for narrow science QA, and PIQA-LoRA for physical commonsense.

## Focused Optimization Sweep

After adding layer-banded profiles, a focused sweep tested:

- profiles: `dyslexia_like`, `ocd_like`, `adhd_like`
- severities: `0.75`, `1.25`
- suites: `traits`, `cognitive`, `challenge`

Best observed category winners:

| Target | Best Variant | Score | Baseline | Delta |
| --- | --- | ---: | ---: | ---: |
| Overall focused set | ADHD-like s0.75 | 0.677 | 0.613 | +0.064 |
| Sustained attention | ADHD-like s0.75 | 1.000 | 0.500 | +0.500 |
| Language | ADHD-like s0.75 | 0.667 | 0.333 | +0.334 |
| Inhibition | OCD-like s0.75 | 1.000 | 0.750 | +0.250 |
| Cognitive suite | ADHD-like s0.75 | 0.700 | 0.600 | +0.100 |

Interpretation: `adhd_like` at severity `0.75` is the strongest current
optimized candidate. It fixed the baseline's sustained-attention failure on
`focus_ignore_parenthetical` and fixed the cognitive spelling reversal task,
while preserving most baseline strengths. `ocd_like` at severity `0.75` is the
cleanest targeted inhibition/checking candidate, fixing the negative-instruction
task where baseline included punctuation.

Committed graph artifacts for this sweep are in:

```text
docs/benchmark-graphs/optimization-focused-dyslexia-ocd-adhd/
```
